from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from ..pipeline.contracts import FRAME_N

if TYPE_CHECKING:
    from ..pipeline.orchestrator import PipelineOrchestrator
    from .models import GlossaryEntry, HotwordEntry, Session, TmEntry


@dataclass(slots=True)
class VoiceEvidence:
    speaker_id: str
    embedding: np.ndarray


@dataclass(slots=True)
class AudioTimeline:
    offset_ms: int
    drafts: dict[int, str] = field(default_factory=dict)
    stable_keys: dict[int, str] = field(default_factory=dict)
    finalized: dict[str, VoiceEvidence] = field(default_factory=dict)
    warned: bool = False
    active_count: int = 0


class OrchestratorAdapter:
    def __init__(self, orchestrator: PipelineOrchestrator):
        self.orchestrator = orchestrator
        self._audio: dict[str, AudioTimeline] = {}
        self._memory: list[dict] = []

    def runtime(self, session: Session):
        runtime = self.orchestrator.sessions.get(session.id)
        if runtime is None:
            runtime = self.orchestrator.create_session(
                session.id, max_speakers=session.max_speakers, title=session.title,
            )
            runtime.nmt.update_tm(self._memory)
        return runtime

    def refresh_knowledge(
        self, hotwords: list[HotwordEntry], glossary: list[GlossaryEntry], tm: list[TmEntry],
    ) -> None:
        self.orchestrator.update_hotwords(entry.phrase for entry in hotwords)
        self.orchestrator.update_glossary([
            {
                "src": entry.source_term,
                "tgt": entry.target_term,
                "src_lang": entry.source_lang,
                "case_sensitive": entry.case_sensitive,
            }
            for entry in glossary
        ])
        self._memory = [
            {
                "source_text": entry.source_text,
                "translated_text": entry.target_text,
                "source_lang": entry.source_lang,
                "target_lang": entry.target_lang,
                "origin": entry.origin,
            }
            for entry in tm
        ]
        for runtime in self.orchestrator.sessions.values():
            runtime.nmt.tm.invalidate()
        self.orchestrator.update_tm(self._memory)

    def translate_unit(self, session: Session, text: str, source_lang: str, target_lang: str):
        runtime = self.runtime(session)
        return runtime.nmt.translate(
            text,
            src_lang=source_lang,
            tgt_lang=target_lang,
            use_tm=False,
            use_glossary=False,
            beam_size=runtime.nmt._STABLE_BEAM,
        )

    def process_pcm(
        self, session: Session, pcm: bytes, *, sample_format: str, sample_rate: int,
        final: bool, offset_ms: int,
    ) -> Iterator[dict]:
        runtime = self.runtime(session)
        timeline = self._audio.setdefault(session.id, AudioTimeline(offset_ms))
        samples = np.frombuffer(pcm, dtype="<i2" if sample_format == "int16" else "<f4")
        events = self.orchestrator.push_audio(session.id, samples, sample_rate) if samples.size else []
        if final:
            if runtime.leftover.size:
                padding = np.zeros(FRAME_N - runtime.leftover.size, dtype=np.float32)
                events.extend(self.orchestrator.push_audio(session.id, padding))
            events.extend(self.orchestrator.flush(session.id))
        for output in events:
            event = output.to_dict()
            if output.type == "segment_upsert":
                raw = event["segment"]
                start = int(round(raw["start_ms"]))
                if raw["text_state"] == "stable":
                    key = (
                        timeline.drafts.pop(start, None)
                        or timeline.stable_keys.get(start)
                        or f"seg_{uuid4().hex}"
                    )
                    timeline.stable_keys[start] = key
                    if len(timeline.stable_keys) > 64:
                        oldest = next(iter(timeline.stable_keys))
                        timeline.stable_keys.pop(oldest, None)
                    evidence = self._voice_evidence(runtime, raw)
                    if evidence is not None:
                        timeline.finalized[key] = evidence
                    if raw["speaker_state"] == "overflow":
                        timeline.warned = True
                        timeline.active_count = max(timeline.active_count, session.max_speakers + 1)
                else:
                    key = timeline.drafts.setdefault(start, f"seg_{uuid4().hex}")
                yield {
                    "type": "pipeline_caption",
                    "segment": {
                        **raw,
                        "id": key,
                        "speaker_id": "spk_overflow" if raw["speaker_state"] == "overflow" else raw["speaker_id"],
                        "start_ms": start + timeline.offset_ms,
                        "end_ms": int(round(raw["end_ms"])) + timeline.offset_ms,
                    },
                }
            elif output.type == "segment_merged":
                absorbed = int(round(float(event.get("absorbed_start_ms", -1))))
                absorbed_key = timeline.drafts.pop(absorbed, None)
                if absorbed_key is not None:
                    yield {"type": "segment_delete", "segment_id": absorbed_key}
            elif output.type == "speaker_merged":
                yield {
                    "type": "speaker_merged",
                    "src_id": str(event.get("src_id") or ""),
                    "dst_id": str(event.get("dst_id") or ""),
                }
            elif output.type == "speaker_overflow_warning":
                if not timeline.warned:
                    timeline.warned = True
                    yield {**event, "code": "speaker_limit_exceeded"}
                timeline.active_count = max(timeline.active_count, event["active_count"])
            elif output.type == "metrics_tick":
                yield self._metrics(runtime, timeline, event)
        if samples.size and not final and not events:
            yield self._metrics(runtime, timeline, self.orchestrator.metrics(session.id).to_dict())

    @staticmethod
    def _metrics(runtime, timeline: AudioTimeline, data: dict) -> dict:
        return {
            **data,
            "type": "metrics_tick",
            "vad_active": runtime.endpointer.in_speech,
            "e2e_ms": float(data.get("e2e_ms_p50", 0.0)),
            "active_speakers": max(timeline.active_count, int(data.get("active_speakers", 0))),
        }

    @staticmethod
    def _voice_evidence(runtime, raw: dict) -> VoiceEvidence | None:
        left = round((runtime.audio_ms - raw["start_ms"]) * 16)
        right = round((runtime.audio_ms - raw["end_ms"]) * 16)
        if not (0 <= right < left <= len(runtime.ring)) or left - right < 1600:
            return None
        clip = runtime.ring.snapshot(left)[:left - right]
        return VoiceEvidence(raw["speaker_id"], runtime.embedder.embed(clip))

    def relabel_feedback(self, session_id: str, segment_id: str, speaker_id: str) -> None:
        timeline = self._audio.get(session_id)
        if timeline is None or segment_id not in timeline.finalized:
            return
        evidence = timeline.finalized[segment_id]
        runtime = self.orchestrator.sessions[session_id]
        if evidence.speaker_id != speaker_id:
            runtime.diarizer.relabel_feedback(evidence.embedding, evidence.speaker_id, speaker_id)
            evidence.speaker_id = speaker_id
