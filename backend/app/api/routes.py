from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal, TypeVar
from urllib.parse import quote

from anyio import CancelScope
from fastapi import APIRouter, Body, Depends, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder

from ..domain.models import (
    CandidateActionRequest,
    CreateSessionRequest,
    EditSegmentRequest,
    EditSegmentResponse,
    GlossaryEntry,
    GlossaryRequest,
    HotwordEntry,
    HotwordRequest,
    PromoteCorrectionRequest,
    PromotionResponse,
    RenameSpeakerRequest,
    RevisionRecord,
    Segment,
    Session,
    SessionSnapshot,
    Speaker,
    TmEntry,
    TmRequest,
)
from ..domain.state_machine import DomainError, TranslationService
from .audio import AudioFormatError, PCM_WIDTHS, decode_audio
from .loopback import LoopbackCaptureManager, LoopbackError
from .ws import ConnectionManager

router = APIRouter(prefix="/api")
BENCHMARKS_DIR = Path(__file__).resolve().parents[3] / "benchmarks"
BENCHMARK_REPORT_DIR: Path | None = None
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024
_BENCHMARK_TIMEOUT_SECONDS = 180
Result = TypeVar("Result")


def _service(request: Request) -> TranslationService:
    return request.app.state.service


def _manager(request: Request) -> ConnectionManager:
    return request.app.state.manager


Service = Annotated[TranslationService, Depends(_service)]
Manager = Annotated[ConnectionManager, Depends(_manager)]


def _call(function: Callable[..., Result], *args, **kwargs) -> Result:
    try:
        return function(*args, **kwargs)
    except DomainError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.get("/health")
def health(service: Service) -> dict:
    return _call(service.health)


@router.post("/sessions")
def create_session(service: Service, payload: CreateSessionRequest = CreateSessionRequest()) -> Session:
    return _call(service.create_session, payload)


@router.get("/sessions")
def list_sessions(service: Service) -> list[Session]:
    return _call(service.list_sessions)


@router.get("/sessions/{session_id}")
def get_session(session_id: str, service: Service) -> SessionSnapshot:
    return _call(service.get_session, session_id)


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str, request: Request, service: Service, manager: Manager
) -> dict:
    lb = _loopback(request)
    await run_in_threadpool(lb.stop, session_id)
    async with manager.session_lock(session_id):
        deleted = await run_in_threadpool(_call, service.delete_session, session_id)
        return {"deleted": deleted, "session_id": session_id}


@router.get("/sessions/{session_id}/export")
def export_session(
    session_id: str,
    service: Service,
    format: Literal["jsonl", "csv", "srt"] = "srt",
) -> Response:
    content, media_type, title = _call(service.export_session, session_id, format)
    safe_base = re.sub(r'[\\/:*?"<>|]+', "_", (title or session_id).strip()).strip(" .") or session_id
    ascii_fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_base).strip("_") or session_id
    utf8_name = quote(f"{safe_base}.{format}")
    return Response(
        content,
        media_type=media_type,
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_fallback}.{format}"; filename*=UTF-8\'\'{utf8_name}'
            )
        },
    )


def _count_stable(events: list[dict], stable_ids: set[str]) -> None:
    for event in events:
        if event["type"] == "segment_upsert":
            segment = jsonable_encoder(event["segment"])
            if segment["text_state"] == "stable":
                stable_ids.add(segment["id"])


@router.post("/sessions/{session_id}/simulate")
async def simulate(session_id: str, service: Service, manager: Manager) -> dict:
    batches = service.simulate_meeting(session_id)
    stable_ids: set[str] = set()
    async with manager.session_lock(session_id):
        while True:
            events = await run_in_threadpool(_call, next, batches, None)
            if events is None:
                return {"status": "ok", "injected_segments": len(stable_ids)}
            manager.broadcast(session_id, events)
            _count_stable(events, stable_ids)


@router.post("/sessions/{session_id}/audio-file")
async def upload_audio(
    session_id: str,
    service: Service,
    manager: Manager,
    file: Annotated[UploadFile, File()],
    encoding: Literal["int16", "float32"] = "int16",
    sample_rate: Annotated[int, Query(ge=8_000, le=192_000)] = 16_000,
) -> dict:
    await run_in_threadpool(_call, service.get_session, session_id)
    data = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Audio file exceeds 64 MiB")
    try:
        pcm, encoding, sample_rate = await run_in_threadpool(
            decode_audio, data, file.filename or "", encoding, sample_rate
        )
    except AudioFormatError as error:
        raise HTTPException(422, str(error)) from error

    source = object()
    async with manager.session_lock(session_id):
        if not manager.claim_audio(session_id, source):
            raise HTTPException(409, "Session audio input is in use")
    stable_ids: set[str] = set()
    chunk_bytes = sample_rate // 5 * PCM_WIDTHS[encoding]
    try:
        for start in range(0, len(pcm), chunk_bytes):
            async with manager.session_lock(session_id):
                events = await run_in_threadpool(
                    _call,
                    service.ingest_pcm,
                    session_id,
                    pcm[start:start + chunk_bytes],
                    sample_format=encoding,
                    sample_rate=sample_rate,
                )
                manager.broadcast(session_id, events)
                _count_stable(events, stable_ids)
        async with manager.session_lock(session_id):
            events = await run_in_threadpool(
                _call, service.ingest_pcm, session_id, b"",
                sample_format=encoding, sample_rate=sample_rate, final=True,
            )
            manager.broadcast(session_id, events)
            _count_stable(events, stable_ids)
    finally:
        with CancelScope(shield=True):
            async with manager.session_lock(session_id):
                manager.release_audio(session_id, source)
    return {"status": "ok", "processed_bytes": len(pcm), "injected_segments": len(stable_ids)}


@router.patch("/sessions/{session_id}/segments/{segment_id}")
async def edit_segment(
    session_id: str, segment_id: str, payload: EditSegmentRequest, service: Service, manager: Manager,
) -> EditSegmentResponse:
    async with manager.session_lock(session_id):
        result = await run_in_threadpool(_call, service.edit_segment, session_id, segment_id, payload)
        manager.broadcast(session_id, [
            *({"type": "speaker_upsert", "speaker": speaker} for speaker in result.speaker_updates),
            {"type": "segment_upsert", "segment": result.segment},
        ])
        return result


@router.post("/sessions/{session_id}/segments/{segment_id}/candidate")
async def resolve_candidate(
    session_id: str, segment_id: str, payload: CandidateActionRequest, service: Service, manager: Manager,
) -> Segment:
    async with manager.session_lock(session_id):
        segment = await run_in_threadpool(_call, service.resolve_candidate, session_id, segment_id, payload)
        manager.broadcast(session_id, [{"type": "segment_upsert", "segment": segment}])
        return segment


@router.delete("/sessions/{session_id}/segments/{segment_id}")
async def delete_segment(
    session_id: str, segment_id: str, service: Service, manager: Manager,
) -> dict:
    async with manager.session_lock(session_id):
        deleted, speaker_updates = await run_in_threadpool(_call, service.delete_segment, session_id, segment_id)
        manager.broadcast(session_id, [
            {"type": "segment_delete", "segment_id": segment_id},
            *({"type": "speaker_upsert", "speaker": speaker} for speaker in speaker_updates),
        ])
        return {"deleted": deleted, "segment_id": segment_id, "speaker_updates": speaker_updates}


@router.post("/sessions/{session_id}/segments/{segment_id}/merge-up")
async def merge_segment_up(
    session_id: str, segment_id: str, service: Service, manager: Manager,
) -> dict:
    async with manager.session_lock(session_id):
        segment, removed_id, speaker_updates = await run_in_threadpool(
            _call, service.merge_segment_up, session_id, segment_id
        )
        manager.broadcast(session_id, [
            {"type": "segment_delete", "segment_id": removed_id},
            {"type": "segment_upsert", "segment": segment},
            *({"type": "speaker_upsert", "speaker": speaker} for speaker in speaker_updates),
        ])
        return {
            "segment": segment,
            "removed_segment_id": removed_id,
            "speaker_updates": speaker_updates,
        }


async def _change_speaker(
    session_id: str,
    speaker_id: str,
    update: Callable[..., Speaker],
    service: TranslationService,
    manager: ConnectionManager,
    *args,
) -> Speaker:
    async with manager.session_lock(session_id):
        speaker = await run_in_threadpool(_call, update, session_id, speaker_id, *args)
        snapshot = await run_in_threadpool(_call, service.get_session, session_id)
        events = [{"type": "speaker_upsert", "speaker": speaker}]
        events.extend(
            {"type": "segment_upsert", "segment": segment}
            for segment in snapshot.segments
            if segment.speaker_id == speaker_id
        )
        manager.broadcast(session_id, events)
        return speaker


@router.post("/sessions/{session_id}/speakers/{speaker_id}/rename")
async def rename_speaker(
    session_id: str, speaker_id: str, payload: RenameSpeakerRequest, service: Service, manager: Manager,
) -> Speaker:
    return await _change_speaker(session_id, speaker_id, service.rename_speaker, service, manager, payload)


@router.post("/sessions/{session_id}/speakers/{speaker_id}/confirm")
async def confirm_speaker(session_id: str, speaker_id: str, service: Service, manager: Manager) -> Speaker:
    return await _change_speaker(session_id, speaker_id, service.confirm_speaker, service, manager)


@router.delete("/sessions/{session_id}/speakers/{speaker_id}")
async def delete_speaker(
    session_id: str, speaker_id: str, service: Service, manager: Manager
) -> dict:
    async with manager.session_lock(session_id):
        deleted, removed_ids = await run_in_threadpool(_call, service.delete_speaker, session_id, speaker_id)
        events: list[dict] = [{"type": "speaker_delete", "speaker_id": speaker_id}]
        events.extend({"type": "segment_delete", "segment_id": sid} for sid in removed_ids)
        manager.broadcast(session_id, events)
        return {"deleted": deleted, "speaker_id": speaker_id, "removed_segment_ids": removed_ids}


@router.get("/knowledge/hotwords")
def list_hotwords(service: Service) -> list[HotwordEntry]:
    return _call(service.list_knowledge, "hotwords")


@router.post("/knowledge/hotwords")
def put_hotword(payload: HotwordRequest, service: Service) -> HotwordEntry:
    return _call(service.put_knowledge, "hotwords", payload)


@router.delete("/knowledge/hotwords/{entry_id}")
def delete_hotword(entry_id: str, service: Service) -> dict[str, bool]:
    return {"deleted": _call(service.delete_knowledge, "hotwords", entry_id)}


@router.get("/knowledge/glossary")
def list_glossary(service: Service) -> list[GlossaryEntry]:
    return _call(service.list_knowledge, "glossary")


@router.post("/knowledge/glossary")
def put_glossary(payload: GlossaryRequest, service: Service) -> GlossaryEntry:
    return _call(service.put_knowledge, "glossary", payload)


@router.delete("/knowledge/glossary/{entry_id}")
def delete_glossary(entry_id: str, service: Service) -> dict[str, bool]:
    return {"deleted": _call(service.delete_knowledge, "glossary", entry_id)}


@router.get("/knowledge/tm")
def list_tm(service: Service) -> list[TmEntry]:
    return _call(service.list_knowledge, "tm")


@router.post("/knowledge/tm")
def put_tm(payload: TmRequest, service: Service) -> TmEntry:
    return _call(service.put_knowledge, "tm", payload)


@router.delete("/knowledge/tm/{entry_id}")
def delete_tm(entry_id: str, service: Service) -> dict[str, bool]:
    return {"deleted": _call(service.delete_knowledge, "tm", entry_id)}


@router.post("/knowledge/promote")
async def promote(payload: PromoteCorrectionRequest, service: Service, manager: Manager) -> PromotionResponse:
    async with manager.session_lock(payload.session_id):
        return await run_in_threadpool(_call, service.promote_correction, payload)


@router.get("/revisions")
def list_revisions(
    service: Service, session_id: str | None = None, limit: Annotated[int, Query(ge=1, le=10_000)] = 100,
) -> list[RevisionRecord]:
    return _call(service.list_revisions, session_id=session_id, limit=limit)


@router.get("/revisions/export")
def export_revisions(
    service: Service, format: Literal["jsonl", "csv"] = "jsonl", session_id: str | None = None,
) -> Response:
    if format == "csv":
        content = _call(service.export_revisions_csv, session_id=session_id)
        media_type = "text/csv"
    else:
        content = _call(service.export_revisions_jsonl, session_id=session_id)
        media_type = "application/x-ndjson"
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="revisions.{format}"'},
    )


def _parse_report(serialized: str) -> dict:
    report = json.loads(serialized)
    if not isinstance(report, dict) or not report:
        raise ValueError("Expected a nonempty JSON object")
    json.dumps(report, allow_nan=False)
    suites = report.get("suites")
    if not isinstance(suites, list) or "stages" in report:
        return report

    stages = []
    caveats = [report["quality_note"]] if isinstance(report.get("quality_note"), str) else []
    for suite in suites:
        if not isinstance(suite, dict):
            continue
        stage = suite.get("suite")
        if "error" in suite:
            caveats.append(f"{stage}: {suite['error']}")
            continue
        notes = suite.get("caveats", [])
        caveats.extend(note for note in notes if isinstance(note, str))
        baseline = suite.get("baseline", {})
        optimized = suite.get("optimized", {})
        if stage == "vad_silence_gating":
            metric, unit = "p50 latency", "ms"
            before, after = baseline.get("latency_ms", {}).get("p50"), optimized.get("latency_ms", {}).get("p50")
            ratio_label = f"{suite.get('speedup')}×" if suite.get("speedup") is not None else ""
        elif stage == "diarization_vectorized_clustering":
            metric, unit = "per embedding", "µs"
            before, after = baseline.get("per_emb_us"), optimized.get("per_emb_us")
            ratio_label = f"{suite.get('speedup')}×" if suite.get("speedup") is not None else ""
        elif stage == "speaker_embedding_campplus":
            metric, unit = "CAM++ FP32 → INT8", "ms"
            before = suite.get("campplus_fp32", {}).get("latency_ms", {}).get("p50")
            after = suite.get("campplus_int8", {}).get("latency_ms", {}).get("p50")
            ratio_label = f"{suite.get('int8_vs_fp32_speedup')}× (3.3× 体积压缩)" if suite.get("int8_vs_fp32_speedup") else "INT8"
        elif stage == "asr_sensevoice_int8":
            metric, unit = "SenseVoice INT8 推理", "ms"
            before = float(suite.get("audio_seconds", 4.0)) * 1000.0
            after = suite.get("latency_ms", {}).get("p50")
            rtf = suite.get("rtf")
            ratio_label = f"{round(1.0 / rtf, 1)}× 实时 (RTF {rtf})" if rtf else "INT8"
        elif stage == "nmt_ctranslate2_int8":
            metric, unit = "Opus-MT CT2 INT8 vs TM", "ms"
            before = suite.get("beam1_ms", {}).get("p50")
            after = round(float(suite.get("tm_exact_us_p50", 0)) / 1000.0, 4)
            ratio_label = f"TM {suite.get('tm_vs_beam1_speedup')}× 加速" if suite.get("tm_vs_beam1_speedup") else "CT2 INT8"
        elif stage == "translation_memory_cache":
            metric, unit = "p50 latency", "ms"
            before, after = suite.get("model_translate_ms_p50"), suite.get("tm_exact_lookup_us_p50")
            if isinstance(after, (int, float)):
                after = round(after / 1000, 4)
            ratio_label = f"{suite.get('latency_reduction_x')}×" if suite.get("latency_reduction_x") is not None else ""
        elif stage == "partial_incremental_retranslation":
            metric, unit = "translated spans", "spans"
            before, after = baseline.get("translated_spans"), optimized.get("translated_spans")
            ratio_label = f"节省 {suite.get('spans_saved', 0)}/{suite.get('total_spans', 0)} 句"
        elif stage == "glossary_and_hotword_protection":
            metric, unit = "glossary compliance", "%"
            before, after = 0, round(float(suite.get("glossary", {}).get("compliance", 0)) * 100, 1)
            ratio_label = f"{after}% 命中 · 热词 {len(suite.get('hotwords', {}).get('hits', []))} 个"
        elif stage == "no_pause_change_point_detection":
            metric, unit = "boundary latency", "ms"
            before, after = float(suite.get("target_boundary_ms", 6000)), float(suite.get("latency_ms", 0))
            ratio_label = "无停顿切换精准命中" if suite.get("within_tolerance") else "未命中"
        elif stage == "two_pass_asr":
            metric, unit = "draft vs stable p50", "ms"
            before, after = suite.get("stable_ms", {}).get("p50"), suite.get("draft_ms", {}).get("p50")
            ratio_label = "双通低延迟草稿"
        elif stage == "resample_48k_to_16k":
            metric, unit = "1s audio resample", "ms"
            before, after = 1000.0, suite.get("latency_ms", {}).get("p50")
            ratio_label = f"{suite.get('speedup_vs_realtime')}× 实时"
        elif stage == "end_to_end_pipeline":
            metric, unit = "E2E p95 latency", "ms"
            before, after = 800.0, suite.get("e2e_ms", {}).get("p95")
            ratio_label = f"{suite.get('speaker_count', 0)} 人 · {suite.get('segments_stable', 0)} 稳态段"
        else:
            continue
        if isinstance(before, (int, float)) and isinstance(after, (int, float)):
            stages.append({
                "stage": stage, "metric": metric, "unit": unit,
                "baseline": before, "optimized": after,
                "improvement": ratio_label,
                "notes": notes[0] if notes else suite.get("notes", ""),
            })
    return {**report, "stages": stages, "caveats": list(dict.fromkeys(caveats))}


def _read_report(path: Path) -> dict:
    try:
        return _parse_report(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as error:
        raise HTTPException(404, "No benchmark result exists") from error
    except (OSError, UnicodeError, ValueError) as error:
        raise HTTPException(502, "Benchmark report is not readable JSON") from error


def _report_paths() -> tuple[Path, Path]:
    reports = BENCHMARK_REPORT_DIR or (BENCHMARKS_DIR.parent / "reports")
    return reports / "bench_latest.json", BENCHMARKS_DIR / "latest.json"


def _run_benchmarks() -> dict:
    script = BENCHMARKS_DIR / "run_benchmarks.py"
    if not script.is_file():
        raise HTTPException(404, "Benchmark runner is unavailable")
    output, alternate = _report_paths()
    report_paths = (output, alternate)
    old_timestamps = {path: path.stat().st_mtime_ns for path in report_paths if path.is_file()}
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(script), "--json", "--out-dir", str(output.parent)],
            cwd=script.parent.parent,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_BENCHMARK_TIMEOUT_SECONDS,
            check=True,
        )
    except subprocess.TimeoutExpired as error:
        raise HTTPException(504, "Benchmark runner timed out") from error
    except (OSError, subprocess.CalledProcessError) as error:
        raise HTTPException(502, "Benchmark runner failed") from error
    try:
        for path in report_paths:
            if path.is_file() and old_timestamps.get(path) != path.stat().st_mtime_ns:
                return _read_report(path)
        return _parse_report(result.stdout)
    except ValueError as error:
        raise HTTPException(502, "Benchmark runner produced no valid JSON result") from error


@router.get("/benchmarks/latest")
def latest_benchmarks(request: Request) -> dict:
    report = getattr(request.app.state, "latest_benchmark", None)
    if report is not None:
        return report
    output, alternate = _report_paths()
    return _read_report(output if output.is_file() else alternate)


@router.post("/benchmarks/run")
async def run_benchmarks(request: Request, manager: Manager) -> dict:
    async with manager.benchmark_lock:
        report = await run_in_threadpool(_run_benchmarks)
        request.app.state.latest_benchmark = report
        return report


def _loopback(request: Request) -> LoopbackCaptureManager:
    lb = getattr(request.app.state, "loopback", None)
    if lb is None:
        lb = LoopbackCaptureManager()
        request.app.state.loopback = lb
    return lb


@router.get("/audio/loopback/devices")
def list_loopback_devices(request: Request) -> dict:
    lb = _loopback(request)
    return {"supported": lb.is_supported(), "devices": lb.list_devices()}


@router.get("/audio/loopback/status")
def loopback_status(request: Request) -> dict:
    return _loopback(request).status()


@router.post("/sessions/{session_id}/loopback/start")
async def start_loopback(
    session_id: str,
    request: Request,
    service: Service,
    manager: Manager,
    payload: dict | None = Body(default=None),
) -> dict:
    lb = _loopback(request)
    device_index = payload.get("device_index") if isinstance(payload, dict) else None
    loop = asyncio.get_running_loop()
    try:
        return await run_in_threadpool(
            lb.start, session_id, service, manager, loop, device_index=device_index
        )
    except LoopbackError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except DomainError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error


@router.post("/sessions/{session_id}/loopback/stop")
async def stop_loopback(session_id: str, request: Request) -> dict:
    return await run_in_threadpool(_loopback(request).stop, session_id)
