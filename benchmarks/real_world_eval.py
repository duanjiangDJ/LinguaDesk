"""Real-world Bilibili multi-scenario streaming acceptance evaluation.

Evaluates the FULL live stack (TranslationService + PipelineOrchestrator +
Silero VAD + VoiceEndpointer + SenseVoice INT8 + Whisper-large-v3-turbo INT4 GPU
+ CAM++ INT8 + HY-MT1.5-1.8B INT4 GPU) on 3 real-world Bilibili programs:
  1. #10 English Financial Broadcast: BV18Y1CzzERV (Bloomberg Surveillance, 120s)
  2. #11 Bilingual ZH<->EN Interview: BV1smgizpEBJ (CCTV 《面对面》专访黄仁勋, 175s)
  3. Pure Chinese Interview:          BV1iKy7zMEuy (CCTV 《面对面》专访刘靖康, 120s)

Measures:
  - Speech coverage / Chinese BGM recall (no silent dropouts)
  - Zombie draft count (must be 0)
  - Foreign-script / snowball hallucination count (must be 0)
  - Speaker roster sanity & confidence
  - Key domain proper-noun recovery (Bloomberg/NVIDIA/Jensen/大疆/黄仁勋/面对面)
  - End-to-end streaming RTF
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.domain.models import CreateSessionRequest
from app.domain.state_machine import TranslationService
from app.pipeline.orchestrator import PipelineOrchestrator
from app.storage.db import Database

SCRATCH = Path(
    os.environ.get("LINGUADESK_EVAL_AUDIO_DIR", str(ROOT / "benchmarks" / "datasets" / "real_world"))
)

SCENARIOS = [
    {
        "id": "S1_EN_Bloomberg_BV18Y1CzzERV",
        "title": "#10 全英语彭博财经 (BV18Y1CzzERV)",
        "wav": SCRATCH / "bv10_bloomberg_en.wav",
        "start_s": 25,
        "dur_s": 100,
        "expect_terms": ["Bloomberg", "New York", "White House", "Capitol Hill", "Senate", "Morgan Stanley"],
    },
    {
        "id": "S2_BI_MianDuiMian_BV1smgizpEBJ",
        "title": "#11 中英交叉《面对面》黄仁勋 (BV1smgizpEBJ)",
        "wav": SCRATCH / "bv11_mianduimian_jensen.wav",
        "start_s": 50,
        "dur_s": 120,
        "expect_terms": ["面对面", "黄仁勋", "2025", "Chinese", "English", "nervous"],
    },
    {
        "id": "S3_ZH_MianDuiMian_BV1iKy7zMEuy",
        "title": "纯中文《面对面》专访刘靖康 (BV1iKy7zMEuy)",
        "wav": SCRATCH / "bv12_mianduimian_liujingkang.wav",
        "start_s": 0,
        "dur_s": 120,
        "expect_terms": ["竞争", "大疆", "内存", "刘靖康", "全景"],
    },
]


def run_scenario(orch: PipelineOrchestrator, spec: dict) -> dict:
    wav_path: Path = spec["wav"]
    if not wav_path.is_file():
        return {"id": spec["id"], "error": f"missing {wav_path}"}

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        wf.setpos(int(spec["start_s"] * sr))
        raw = wf.readframes(int(spec["dur_s"] * sr))

    db = Database(":memory:")
    svc = TranslationService(db, pipeline=orch)
    sess = svc.create_session(CreateSessionRequest(title=spec["title"]))

    t0 = time.perf_counter()
    chunk_bytes = 2048 * 2  # 128ms Int16 chunks
    for off in range(0, len(raw), chunk_bytes):
        svc.ingest_pcm(sess.id, raw[off : off + chunk_bytes], sample_format="int16", sample_rate=sr, final=False)
    svc.ingest_pcm(sess.id, b"", sample_format="int16", sample_rate=sr, final=True)
    dt = time.perf_counter() - t0

    snap = svc.get_session(sess.id)
    orch.remove_session(sess.id)
    db.close()

    stuck_drafts = sum(1 for s in snap.segments if s.text_state == "draft")
    foreign_leaks = sum(
        1 for s in snap.segments if re.search(r"[\uac00-\ud7af\u3040-\u30ff]", s.translated_text or "")
    )
    snowballs = sum(
        1
        for s in snap.segments
        if " -> " in (s.translated_text or "")
        or " | " in (s.translated_text or "")
        or (s.target_lang == "zh" and len(s.translated_text or "") > max(48, len(s.source_text or "") * 1.65))
    )
    all_src = "\n".join(s.source_text for s in snap.segments)
    hits = [term for term in spec["expect_terms"] if term.lower() in all_src.lower()]
    zh_chars = sum(1 for ch in all_src if "\u4e00" <= ch <= "\u9fff")
    en_words = len(re.findall(r"[A-Za-z]+", all_src))
    max_gap_s = 0.0
    prev_end = None
    for s in snap.segments:
        if prev_end is not None:
            max_gap_s = max(max_gap_s, (s.start_ms - prev_end) / 1000.0)
        prev_end = s.end_ms

    print(f"\n================ {spec['title']} ({spec['dur_s']}s) ================", flush=True)
    print(
        f"  RTF={dt / spec['dur_s']:.3f} ({dt:.1f}s) | segs={len(snap.segments)} | "
        f"speakers={len(snap.speakers)} | stuck_drafts={stuck_drafts} | "
        f"foreign_leaks={foreign_leaks} | snowballs={snowballs} | "
        f"zh_chars={zh_chars} en_words={en_words} | max_gap={max_gap_s:.1f}s",
        flush=True,
    )
    print(f"  Term hits ({len(hits)}/{len(spec['expect_terms'])}): {hits}", flush=True)
    print("  Speakers:", [(sp.id, sp.state, sp.utterance_count, round(sp.avg_confidence, 2)) for sp in snap.speakers], flush=True)
    for seg in snap.segments:
        dur = (seg.end_ms - seg.start_ms) / 1000.0
        print(
            f"    #{seg.seq:02d} [{seg.start_ms/1000:5.1f}-{seg.end_ms/1000:5.1f}s ({dur:4.1f}s)] "
            f"{seg.speaker_id} ({seg.speaker_state}, c={seg.speaker_confidence:.2f}, {seg.text_state}) [{seg.source_lang}->{seg.target_lang}]",
            flush=True,
        )
        print(f"        SRC: {seg.source_text}", flush=True)
        print(f"        TGT: {seg.translated_text}", flush=True)

    return {
        "id": spec["id"],
        "title": spec["title"],
        "audio_s": spec["dur_s"],
        "proc_s": round(dt, 2),
        "rtf": round(dt / spec["dur_s"], 3),
        "segments": len(snap.segments),
        "speakers": len(snap.speakers),
        "speaker_summary": [
            {"id": sp.id, "state": sp.state, "utts": sp.utterance_count, "conf": round(sp.avg_confidence, 3)}
            for sp in snap.speakers
        ],
        "stuck_drafts": stuck_drafts,
        "foreign_leaks": foreign_leaks,
        "snowballs": snowballs,
        "zh_chars": zh_chars,
        "en_words": en_words,
        "max_gap_s": round(max_gap_s, 2),
        "term_hits": hits,
        "term_total": len(spec["expect_terms"]),
    }


def main() -> None:
    orch = PipelineOrchestrator()
    print("Pipeline optimizations:", orch.optimizations, flush=True)
    results = [run_scenario(orch, spec) for spec in SCENARIOS]
    out_path = ROOT / "reports" / "real_world_eval_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
