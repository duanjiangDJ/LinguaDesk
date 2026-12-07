from __future__ import annotations

import logging
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from time import perf_counter
from typing import Literal
from uuid import uuid4

from ..storage.db import Database, KnowledgeEntry, Repository
from .models import (
    CandidateActionRequest,
    CandidateSource,
    CreateSessionRequest,
    EditSegmentRequest,
    EditSegmentResponse,
    GlossaryEntry,
    GlossaryRequest,
    HotwordEntry,
    HotwordRequest,
    KnowledgeKind,
    Language,
    PendingCandidate,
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
    TranslationSource,
    utc_now,
)
from .pipeline_adapter import OrchestratorAdapter
from .translation import (
    Alignment,
    IncrementalRetranslator,
    Translated,
    Translator,
    align_translation,
    apply_hotwords,
    fallback_translate,
    retranslate_clauses,
    split_clauses,
    translate,
)


logger = logging.getLogger(__name__)
Event = dict[str, object]
_COLORS = ("#2563eb", "#db2777", "#059669", "#ca8a04", "#7c3aed", "#0891b2", "#c2410c", "#4f46e5")
_KNOWLEDGE_PREFIXES = {"hotwords": "hw", "glossary": "gl", "tm": "tm"}


class DomainError(ValueError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _found(item, name: str):
    if item is None:
        raise DomainError(404, f"{name} not found")
    return item


def _segment_event(segment: Segment) -> Event:
    return {"type": "segment_upsert", "segment": segment.model_dump(mode="json")}


def _speaker_event(speaker: Speaker) -> Event:
    return {"type": "speaker_upsert", "speaker": speaker.model_dump(mode="json")}


def _advance(segment: Segment, **changes) -> Segment:
    return segment.model_copy(update={"version": segment.version + 1, "updated_at": utc_now(), **changes})


def _candidate(segment: Segment, text: str, source: CandidateSource) -> PendingCandidate | None:
    if text == segment.translated_text:
        return None
    current = segment.pending_candidate
    if current is not None and (current.translated_text, current.source) == (text, source):
        return current
    return PendingCandidate(id=_new_id("cand"), translated_text=text, source=source)


@dataclass(slots=True)
class Caption:
    key: str
    text: str
    lang: Language
    speaker_id: str
    start_ms: int
    end_ms: int
    stage: Literal["draft", "stable"]
    confidence: float = 0.98
    needs_confirmation: bool = False
    overflow: bool = False
    translated_text: str | None = None
    translation_source: TranslationSource = "model"
    latency_ms: float = 0.0
    glossary_hits: tuple[str, ...] = ()
    hotword_hits: tuple[str, ...] = ()


def _pipeline_caption(raw: dict) -> Caption:
    return Caption(
        key=raw["id"], text=raw["source_text"], lang=raw["source_lang"], speaker_id=raw["speaker_id"],
        start_ms=raw["start_ms"], end_ms=raw["end_ms"], stage=raw["text_state"],
        confidence=raw["speaker_confidence"], needs_confirmation=raw["speaker_state"] == "pending",
        overflow=raw["speaker_state"] == "overflow", translated_text=raw["translated_text"],
        translation_source=raw["translation_source"], latency_ms=raw["latency_ms"],
        glossary_hits=tuple(raw["glossary_hits"]), hotword_hits=tuple(raw["hotword_hits"]),
    )


class TranslationService:
    def __init__(
        self, db: Database, pipeline=None, *, translator: Translator | None = None,
        incremental_retranslator: IncrementalRetranslator = retranslate_clauses,
    ):
        self.db = db
        self.pipeline = pipeline
        self._orchestrator = (
            OrchestratorAdapter(pipeline) if callable(getattr(pipeline, "push_audio", None)) else None
        )
        self._engine = self._orchestrator or pipeline
        self._translator = translator
        self._incremental_retranslator = incremental_retranslator
        self._engine_lock = RLock()
        with self._engine_lock, self.db.transaction() as repo:
            self._refresh_knowledge(repo)

    def create_session(self, request: CreateSessionRequest) -> Session:
        session = Session(id=_new_id("sess"), title=request.title, max_speakers=request.max_speakers)
        with self.db.transaction(write=True) as repo:
            repo.save_session(session)
        return session

    def list_sessions(self) -> list[Session]:
        with self.db.transaction() as repo:
            return repo.list_sessions()

    def get_session(self, session_id: str) -> SessionSnapshot:
        with self.db.transaction() as repo:
            return SessionSnapshot(
                session=_found(repo.get_session(session_id), "Session"),
                speakers=repo.list_speakers(session_id),
                segments=repo.list_segments(session_id),
            )

    def delete_session(self, session_id: str) -> bool:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                _found(repo.get_session(session_id), "Session")
                deleted = repo.delete_session(session_id)
            if self.pipeline is not None and callable(getattr(self.pipeline, "remove_session", None)):
                self.pipeline.remove_session(session_id)
            return deleted

    def _translate(
        self, repo: Repository, session_id: str, text: str, source_lang: Language, target_lang: Language, *,
        previous: Alignment | None = None, refinement: bool = False,
    ) -> Translated:
        pipeline_translator = getattr(self._engine, "translate_text", None)
        refiner = getattr(self._engine, "refine_text", None) if refinement else None
        translator = refiner or self._translator or pipeline_translator
        origin = "model" if translator else "stub"
        if translator is None and self._orchestrator is not None:
            session = _found(repo.get_session(session_id), "Session")
            runtime = self._orchestrator.runtime(session)
            origin = "stub" if runtime.nmt.kind.value == "stub" else "model"

            def translator(unit, src, tgt):
                return self._orchestrator.translate_unit(session, unit, src, tgt).text

        result = translate(
            text, source_lang, target_lang,
            translator or fallback_translate, origin,
            repo.list_knowledge("glossary"), repo.list_knowledge("tm"), previous=previous,
            incremental=self._incremental_retranslator,
        )
        if result.tm_entry is not None:
            repo.count_tm_hit(result.tm_entry)
        return result

    def _save_revision(
        self, repo: Repository, segment: Segment, field: str, old: str, new: str,
        *, promoted_to: str | None = None,
    ) -> RevisionRecord:
        _, original_source, original_translation = repo.segment_provenance(segment)
        record = RevisionRecord(
            id=_new_id("rev"), session_id=segment.session_id, segment_id=segment.id,
            field=field, old_value=old, new_value=new, speaker_id=segment.speaker_id,
            source_lang=segment.source_lang, target_lang=segment.target_lang,
            promoted_to=promoted_to, speaker_confidence=segment.speaker_confidence,
            original_source_text=original_source, original_translated_text=original_translation,
        )
        repo.append_revision(record)
        return record

    def _register_speaker(
        self, repo: Repository, session: Session, caption: Caption, *, new_utterance: bool,
    ) -> tuple[Speaker, list[Event]]:
        speaker = repo.get_speaker(session.id, caption.speaker_id)
        roster = repo.list_speakers(session.id)
        active_count = sum(member.utterance_count > 0 for member in roster)
        active_count += int(new_utterance and (speaker is None or speaker.utterance_count == 0))
        short = caption.end_ms - caption.start_ms < 1_000
        pending = caption.needs_confirmation or (short and caption.confidence < 0.65)
        created = speaker is None
        if created:
            rank = len(roster) + 1
            label = f"Speaker {rank}"
            state = "pending" if pending else "confirmed"
            speaker = Speaker(
                id=caption.speaker_id, session_id=session.id, label=label, display_name=label,
                state=state, utterance_count=0, avg_confidence=0, color=_COLORS[(rank - 1) % len(_COLORS)],
            )
        events = []
        if new_utterance and speaker.utterance_count == 0 and (caption.overflow or active_count > session.max_speakers):
            speaker = speaker.model_copy(update={"state": "overflow"})
        if created and not new_utterance:
            repo.save_speaker(speaker)
            events.append(_speaker_event(speaker))
        if new_utterance:
            count = speaker.utterance_count + 1
            confidence = (speaker.avg_confidence * speaker.utterance_count + caption.confidence) / count
            next_state = speaker.state
            if (
                next_state == "pending"
                and not caption.overflow
                and active_count <= session.max_speakers
                and (not pending or (count >= 2 and confidence >= 0.55))
            ):
                next_state = "confirmed"
            speaker = speaker.model_copy(
                update={"utterance_count": count, "avg_confidence": confidence, "state": next_state}
            )
            repo.save_speaker(speaker)
            events.append(_speaker_event(speaker))
            if speaker.state == "overflow" and repo.mark_warning(speaker):
                events.append({
                    "type": "speaker_overflow_warning", "code": "speaker_limit_exceeded",
                    "active_count": max(active_count, session.max_speakers + 1), "max_speakers": session.max_speakers,
                    "speaker_id": speaker.id,
                    "message": f"Detected more than {session.max_speakers} speakers.",
                })
        return speaker, events

    @staticmethod
    def _recount_speaker(repo: Repository, session_id: str, speaker_id: str) -> Speaker:
        speaker = _found(repo.get_speaker(session_id, speaker_id), "Speaker")
        finalized = [segment for segment in repo.list_segments(session_id, speaker_id) if segment.text_state != "draft"]
        count = len(finalized)
        confidence = sum(segment.speaker_confidence for segment in finalized) / count if count else 0.0
        updated = speaker.model_copy(update={"utterance_count": count, "avg_confidence": confidence})
        repo.save_speaker(updated)
        return updated

    def _ingest_caption(self, repo: Repository, session: Session, caption: Caption) -> list[Event]:
        current = repo.get_segment(session.id, caption.key)
        if current is not None:
            if current.lock_state != "auto":
                if (
                    caption.stage == "stable" and caption.text == current.source_text
                    and caption.translated_text is not None
                ):
                    candidate = _candidate(current, caption.translated_text, "model_refined")
                    if candidate is not None and candidate != current.pending_candidate:
                        updated = _advance(current, pending_candidate=candidate)
                        repo.save_segment(updated)
                        return [_segment_event(updated)]
                return []
            if current.text_state == "edited" or (current.text_state == "stable" and caption.stage == "draft"):
                return []

        new_utterance = caption.stage == "stable" and (current is None or current.text_state == "draft")
        speaker, events = self._register_speaker(repo, session, caption, new_utterance=new_utterance)
        pending = caption.needs_confirmation or (caption.end_ms - caption.start_ms < 1_000 and caption.confidence < 0.65)
        speaker_state = "overflow" if caption.overflow else (
            speaker.state if speaker.state != "confirmed" or not pending else "pending"
        )
        source, detected_hotwords = apply_hotwords(caption.text, caption.lang, repo.list_knowledge("hotwords"))
        target_lang: Language = "en" if caption.lang == "zh" else "zh"
        started = perf_counter()
        previous = current is not None and source == current.source_text and current.source_lang == caption.lang
        supplied = caption.translated_text if source == caption.text else None
        if previous and supplied is None:
            text, alignment, translation_source = current.translated_text, None, current.translation_source
            hits = current.glossary_hits
            latency = current.latency_ms
        elif supplied is not None:
            # Preserve the pipeline's SOTA HY-MT1.5 translation verbatim even when natural
            # EN<->ZH punctuation counts differ from clause count (never discard and fall back to Opus-MT!).
            alignment = align_translation(source, supplied) or [(source, supplied)]
            text, translation_source, hits = supplied, caption.translation_source, list(caption.glossary_hits)
            latency = caption.latency_ms
        else:
            translated = self._translate(repo, session.id, source, caption.lang, target_lang)
            text, alignment, translation_source = translated.text, translated.alignment, translated.source
            hits = translated.glossary_hits
            latency = caption.latency_ms + (perf_counter() - started) * 1000

        values = {
            "start_ms": caption.start_ms, "end_ms": caption.end_ms,
            "speaker_id": speaker.id, "speaker_name": speaker.display_name,
            "speaker_state": speaker_state, "speaker_confidence": caption.confidence,
            "source_lang": caption.lang, "target_lang": target_lang, "source_text": source,
            "translated_text": text, "text_state": caption.stage,
            "translation_source": translation_source, "glossary_hits": hits,
            "hotword_hits": list(dict.fromkeys([*caption.hotword_hits, *detected_hotwords])),
            "latency_ms": latency,
        }
        if current is None:
            segment = Segment(id=caption.key, session_id=session.id, seq=repo.next_seq(session.id), **values)
        elif all(getattr(current, field) == value for field, value in values.items()):
            return events
        else:
            segment = _advance(current, **values)
        repo.save_segment(
            segment, alignment, capture_original=current is not None
            and current.text_state == "draft" and segment.text_state == "stable",
        )
        return [*events, _segment_event(segment)]

    def ingest_caption(self, session_id: str, caption: Caption) -> list[Event]:
        with self._engine_lock, self.db.transaction(write=True) as repo:
            session = _found(repo.get_session(session_id), "Session")
            return self._ingest_caption(repo, session, caption)

    def ingest_text(
        self, session_id: str, text: str, lang: Language, speaker_hint: str | None = None,
    ) -> list[Event]:
        with self._engine_lock, self.db.transaction(write=True) as repo:
            session = _found(repo.get_session(session_id), "Session")
            start = repo.last_end_ms(session_id)
            caption = Caption(
                _new_id("seg"), text, lang, speaker_hint or "spk_1",
                start, start + max(500, len(text) * 65), "draft",
            )
            draft = self._ingest_caption(repo, session, caption)
            caption.stage = "stable"
            return [*draft, *self._ingest_caption(repo, session, caption)]

    def edit_segment(
        self, session_id: str, segment_id: str, request: EditSegmentRequest,
    ) -> EditSegmentResponse:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                original = _found(repo.get_segment(session_id, segment_id), "Segment")
                if request.version is not None and request.version != original.version:
                    raise DomainError(409, "Segment has changed")
                if request.confirm and original.text_state == "draft" and request.translated_text is None:
                    raise DomainError(409, "Wait for a stable segment before confirming")

                updates = {}
                edits = []
                retranslated_spans = []
                alignment, _, _ = repo.segment_provenance(original)
                old_clauses = split_clauses(original.source_text)
                total_spans = len(old_clauses)
                if request.source_text is not None and request.source_text != original.source_text:
                    new_clauses = split_clauses(request.source_text)
                    total_spans = len(new_clauses)
                    unaligned = [clause for clause, _ in alignment] != old_clauses
                    strict_opaque = (
                        original.lock_state == "auto"
                        and original.translation_source in ("tm_exact", "tm_fuzzy")
                    )
                    needs_alignment = (
                        unaligned
                        and strict_opaque
                        and bool(set(old_clauses).intersection(new_clauses))
                        and self._incremental_retranslator is retranslate_clauses
                    )
                    edits.append(("source_text", original.source_text, request.source_text))
                    updates.update(
                        source_text=request.source_text, pending_candidate=None, text_state="edited",
                    )
                    if needs_alignment and old_clauses == new_clauses:
                        alignment = [(request.source_text, original.translated_text)]
                    elif needs_alignment and request.translated_text is None:
                        raise DomainError(409, "Clause alignment is unavailable. Supply the corrected translation with the source edit.")
                    elif request.translated_text is not None:
                        alignment = [(request.source_text, request.translated_text)]
                        updates["glossary_hits"] = []
                    else:
                        result = self._translate(
                            repo, session_id, request.source_text, original.source_lang, original.target_lang,
                            previous=alignment if not unaligned else None,
                        )
                        retranslated_spans = result.changed
                        updates["glossary_hits"] = result.glossary_hits
                        if original.lock_state == "auto":
                            alignment = result.alignment
                            updates.update(
                                translated_text=result.text,
                                translation_source=result.source,
                                lock_state="human_edited",
                            )
                        else:
                            alignment = align_translation(request.source_text, original.translated_text) or result.alignment
                            updates["pending_candidate"] = _candidate(
                                original.model_copy(update={"pending_candidate": None}), result.text, "model_refined",
                            )

                if request.translated_text is not None:
                    alignment = align_translation(
                        updates.get("source_text", original.source_text), request.translated_text,
                    ) or alignment
                    if request.translated_text != original.translated_text or original.lock_state != "human_edited":
                        edits.append(("translated_text", original.translated_text, request.translated_text))
                        updates.update(
                            translated_text=request.translated_text, text_state="edited",
                            lock_state="human_edited", pending_candidate=None,
                        )
                elif request.confirm and original.lock_state == "auto":
                    edits.append(("lock_state", original.lock_state, "human_confirmed"))
                    updates.update(text_state="confirmed", lock_state="human_confirmed")

                reassigned = request.speaker_id is not None and request.speaker_id != original.speaker_id
                if reassigned:
                    speaker = _found(repo.get_speaker(session_id, request.speaker_id), "Speaker")
                    edits.append(("speaker_id", original.speaker_id, speaker.id))
                    updates.update(
                        speaker_id=speaker.id, speaker_name=speaker.display_name, speaker_state=speaker.state,
                    )
                elif request.speaker_id == original.speaker_id and original.speaker_state == "pending":
                    speaker = _found(repo.get_speaker(session_id, request.speaker_id), "Speaker")
                    if speaker.state == "confirmed":
                        edits.append(("speaker_state", original.speaker_state, speaker.state))
                        updates["speaker_state"] = speaker.state
                        reassigned = True

                if not updates:
                    return EditSegmentResponse(segment=original, total_spans=total_spans)
                segment = _advance(original, **updates)
                repo.save_segment(segment, alignment)
                revisions = [self._save_revision(repo, segment, *change) for change in edits]
                finalized_draft = original.text_state == "draft" and segment.text_state != "draft"
                if original.speaker_id != segment.speaker_id or finalized_draft:
                    speaker_updates = [
                        self._recount_speaker(repo, session_id, speaker_id)
                        for speaker_id in dict.fromkeys((original.speaker_id, segment.speaker_id))
                    ]
                else:
                    speaker_updates = []

            if reassigned:
                feedback = getattr(self._engine, "relabel_feedback", None)
                if feedback is not None:
                    try:
                        feedback(session_id, segment_id, segment.speaker_id)
                    except Exception:
                        logger.exception("Diarization feedback failed for segment %s", segment_id)
        return EditSegmentResponse(
            segment=segment, retranslated_spans=retranslated_spans,
            total_spans=total_spans, revision=revisions[0] if revisions else None, speaker_updates=speaker_updates,
        )

    def apply_model_translation(
        self, session_id: str, segment_id: str, text: str, *,
        source: CandidateSource = "model_refined", expected_source: str | None = None,
        alignment: Alignment | None = None, translation_source: TranslationSource = "model",
    ) -> Segment:
        with self.db.transaction(write=True) as repo:
            segment = _found(repo.get_segment(session_id, segment_id), "Segment")
            if expected_source is not None and expected_source != segment.source_text:
                raise DomainError(409, "Source text changed while translating")
            if segment.lock_state != "auto":
                candidate = _candidate(segment, text, source)
                if candidate is None or candidate == segment.pending_candidate:
                    return segment
                updated = _advance(segment, pending_candidate=candidate)
                repo.save_segment(updated)
            elif text != segment.translated_text or segment.translation_source != translation_source:
                updated = _advance(segment, translated_text=text, translation_source=translation_source)
                aligned = alignment if alignment is not None else align_translation(segment.source_text, text)
                repo.save_segment(updated, aligned or [(segment.source_text, text)])
            else:
                updated = segment
            return updated

    def refine_segment(self, session_id: str, segment_id: str) -> Segment:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                segment = _found(repo.get_segment(session_id, segment_id), "Segment")
                result = self._translate(
                    repo, session_id, segment.source_text, segment.source_lang, segment.target_lang, refinement=True,
                )
            return self.apply_model_translation(
                session_id, segment_id, result.text, expected_source=segment.source_text,
                source="tm_fuzzy" if result.source == "tm_fuzzy" else "model_refined",
                alignment=result.alignment, translation_source=result.source,
            )

    def resolve_candidate(
        self, session_id: str, segment_id: str, request: CandidateActionRequest,
    ) -> Segment:
        with self.db.transaction(write=True) as repo:
            segment = _found(repo.get_segment(session_id, segment_id), "Segment")
            candidate = segment.pending_candidate
            if candidate is None or (request.candidate_id is not None and request.candidate_id != candidate.id):
                raise DomainError(409, "Translation candidate is no longer pending")

            updates = {"pending_candidate": None}
            alignment = None
            if request.action == "accept":
                updates.update(
                    translated_text=candidate.translated_text, text_state="confirmed", lock_state="human_confirmed",
                    translation_source="tm_fuzzy" if candidate.source == "tm_fuzzy" else "model",
                )
                field = "translated_text"
                values = (segment.translated_text, candidate.translated_text)
                alignment = align_translation(segment.source_text, candidate.translated_text) or [
                    (segment.source_text, candidate.translated_text),
                ]
            else:
                field = "pending_candidate"
                values = (candidate.translated_text, "")
            updated = _advance(segment, **updates)
            repo.save_segment(updated, alignment)
            self._save_revision(repo, updated, field, *values)
            return updated

    @staticmethod
    def _join_merged_text(first: str, second: str, lang: str) -> str:
        from ..pipeline.vad import is_incomplete_utterance

        a = (first or "").strip()
        b = (second or "").strip()
        if not a:
            return b
        if not b:
            return a
        if lang == "zh":
            if a.endswith("。") and is_incomplete_utterance(a, "zh"):
                a = a[:-1]
            return f"{a}{b}"
        # English: strip spurious trailing period when prev is syntactically incomplete
        # or next clause starts lowercase (e.g. "China operates." + "One of the...")
        if a.endswith(".") and (b[0].islower() or is_incomplete_utterance(a, "en")):
            a = a[:-1].rstrip()
            if len(b) >= 2 and b[0].isupper() and b[1].islower() and not b.startswith("I "):
                b = b[0].lower() + b[1:]
        return f"{a} {b}"

    def delete_segment(self, session_id: str, segment_id: str) -> tuple[bool, list[Speaker]]:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                _found(repo.get_session(session_id), "Session")
                segment = _found(repo.get_segment(session_id, segment_id), "Segment")
                deleted = repo.delete_segment(session_id, segment_id)
                speaker_updates = [self._recount_speaker(repo, session_id, segment.speaker_id)] if deleted else []
            # Clear orchestrator's last_final if it pointed to this segment so future utterances
            # don't attempt to auto-merge into a deleted segment.
            if self.pipeline is not None and hasattr(self.pipeline, "sessions"):
                rt = self.pipeline.sessions.get(session_id)
                if rt is not None and isinstance(getattr(rt, "last_final", None), dict):
                    if rt.last_final.get("seg_id") == segment_id:
                        rt.last_final = None
            return deleted, speaker_updates

    def merge_segment_up(self, session_id: str, segment_id: str) -> tuple[Segment, str, list[Speaker]]:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                _found(repo.get_session(session_id), "Session")
                segments = repo.list_segments(session_id)
                idx = next((i for i, seg in enumerate(segments) if seg.id == segment_id), -1)
                if idx < 0:
                    raise DomainError(404, "Segment not found")
                if idx == 0:
                    raise DomainError(409, "First segment cannot be merged upward")
                prev = segments[idx - 1]
                cur = segments[idx]

                merged_source = self._join_merged_text(prev.source_text, cur.source_text, prev.source_lang)
                both_auto = prev.lock_state == "auto" and cur.lock_state == "auto"
                if both_auto:
                    translated = self._translate(
                        repo, session_id, merged_source, prev.source_lang, prev.target_lang,
                    )
                    merged_translated = translated.text.strip() or self._join_merged_text(
                        prev.translated_text, cur.translated_text, prev.target_lang
                    )
                    alignment = translated.alignment or align_translation(merged_source, merged_translated) or [
                        (merged_source, merged_translated),
                    ]
                    translation_source = translated.source
                    glossary_hits = list(dict.fromkeys([*prev.glossary_hits, *cur.glossary_hits, *translated.glossary_hits]))
                    next_lock = "auto"
                    next_state = "stable" if (prev.text_state == "stable" or cur.text_state == "stable") else prev.text_state
                else:
                    merged_translated = self._join_merged_text(
                        prev.translated_text, cur.translated_text, prev.target_lang
                    )
                    alignment = align_translation(merged_source, merged_translated) or [
                        (merged_source, merged_translated),
                    ]
                    translation_source = prev.translation_source
                    glossary_hits = list(dict.fromkeys([*prev.glossary_hits, *cur.glossary_hits]))
                    next_lock = "human_edited" if (
                        prev.lock_state == "human_edited" or cur.lock_state == "human_edited"
                    ) else "human_confirmed"
                    next_state = "edited" if next_lock == "human_edited" else "confirmed"

                updated = _advance(
                    prev,
                    end_ms=max(prev.end_ms, cur.end_ms),
                    source_text=merged_source,
                    translated_text=merged_translated,
                    text_state=next_state,
                    lock_state=next_lock,
                    pending_candidate=None,
                    translation_source=translation_source,
                    glossary_hits=glossary_hits,
                    hotword_hits=list(dict.fromkeys([*prev.hotword_hits, *cur.hotword_hits])),
                )
                repo.save_segment(updated, alignment)
                repo.delete_segment(session_id, cur.id)
                self._save_revision(repo, updated, "source_text", prev.source_text, merged_source)
                if merged_translated != prev.translated_text:
                    self._save_revision(repo, updated, "translated_text", prev.translated_text, merged_translated)
                speaker_updates = [
                    self._recount_speaker(repo, session_id, spk_id)
                    for spk_id in dict.fromkeys((prev.speaker_id, cur.speaker_id))
                ]
            if self.pipeline is not None and hasattr(self.pipeline, "sessions"):
                rt = self.pipeline.sessions.get(session_id)
                if rt is not None and isinstance(getattr(rt, "last_final", None), dict):
                    if rt.last_final.get("seg_id") in (cur.id, prev.id):
                        rt.last_final = None
            return updated, cur.id, speaker_updates

    def rename_speaker(self, session_id: str, speaker_id: str, request: RenameSpeakerRequest) -> Speaker:
        with self.db.transaction(write=True) as repo:
            speaker = _found(repo.get_speaker(session_id, speaker_id), "Speaker")
            if request.display_name == speaker.display_name:
                return speaker
            updated = speaker.model_copy(update={"display_name": request.display_name})
            repo.save_speaker(updated)
            for segment in repo.list_segments(session_id, speaker_id):
                repo.save_segment(_advance(segment, speaker_name=updated.display_name))
            return updated

    def confirm_speaker(self, session_id: str, speaker_id: str) -> Speaker:
        with self.db.transaction(write=True) as repo:
            speaker = _found(repo.get_speaker(session_id, speaker_id), "Speaker")
            if speaker.state == "overflow":
                raise DomainError(409, "This speaker exceeds the session limit")
            updated = speaker.model_copy(update={"state": "confirmed"})
            repo.save_speaker(updated)
            for segment in repo.list_segments(session_id, speaker_id):
                if segment.speaker_state == "pending":
                    updated_segment = _advance(segment, speaker_state="confirmed")
                    repo.save_segment(updated_segment)
                    self._save_revision(repo, updated_segment, "speaker_state", "pending", "confirmed")
            return updated

    def delete_speaker(self, session_id: str, speaker_id: str) -> tuple[bool, list[str]]:
        with self._engine_lock:
            with self.db.transaction(write=True) as repo:
                _found(repo.get_session(session_id), "Session")
                _found(repo.get_speaker(session_id, speaker_id), "Speaker")
                removed_ids = [seg.id for seg in repo.list_segments(session_id, speaker_id)]
                deleted = repo.delete_speaker(session_id, speaker_id)
            if self.pipeline is not None and hasattr(self.pipeline, "sessions"):
                rt = self.pipeline.sessions.get(session_id)
                if rt is not None:
                    rt.speakers.pop(speaker_id, None)
                    if isinstance(getattr(rt, "last_final", None), dict) and rt.last_final.get("seg_id") in removed_ids:
                        rt.last_final = None
            return deleted, removed_ids

    def _refresh_knowledge(self, repo: Repository) -> None:
        refresh = getattr(self._engine, "refresh_knowledge", None)
        if refresh is not None:
            refresh(repo.list_knowledge("hotwords"), repo.list_knowledge("glossary"), repo.list_knowledge("tm"))

    @contextmanager
    def _knowledge_write(self) -> Iterator[Repository]:
        with self._engine_lock:
            activating = False
            try:
                with self.db.transaction(write=True) as repo:
                    yield repo
                    activating = True
                    self._refresh_knowledge(repo)
            except Exception as error:
                if activating:
                    try:
                        with self.db.transaction() as repo:
                            self._refresh_knowledge(repo)
                    except Exception:
                        logger.exception("Could not restore the previous pipeline knowledge")
                    raise DomainError(503, "Could not activate the updated knowledge") from error
                raise

    def list_knowledge(self, kind: KnowledgeKind) -> list[KnowledgeEntry]:
        with self.db.transaction() as repo:
            return repo.list_knowledge(kind)

    def _put_knowledge(
        self, repo: Repository, kind: KnowledgeKind, request: HotwordRequest | GlossaryRequest | TmRequest,
    ) -> KnowledgeEntry:
        values = request.model_dump()
        entry_id = _new_id(_KNOWLEDGE_PREFIXES[kind])
        if isinstance(request, HotwordRequest):
            entry = HotwordEntry(id=entry_id, **values)
            key = (request.lang, request.phrase.casefold())
        elif isinstance(request, GlossaryRequest):
            entry = GlossaryEntry(id=entry_id, **values)
            term = request.source_term if request.case_sensitive else request.source_term.casefold()
            key = (request.source_lang, request.target_lang, term, request.case_sensitive)
        else:
            entry = TmEntry(id=entry_id, **values)
            key = (request.source_lang, request.target_lang, " ".join(request.source_text.casefold().split()))
        return repo.save_knowledge(kind, key, entry)

    def put_knowledge(
        self, kind: KnowledgeKind, request: HotwordRequest | GlossaryRequest | TmRequest,
    ) -> KnowledgeEntry:
        with self._knowledge_write() as repo:
            return self._put_knowledge(repo, kind, request)

    def delete_knowledge(self, kind: KnowledgeKind, entry_id: str) -> bool:
        with self._knowledge_write() as repo:
            return repo.delete_knowledge(kind, entry_id)

    def promote_correction(self, request: PromoteCorrectionRequest) -> PromotionResponse:
        with self._knowledge_write() as repo:
            segment = _found(repo.get_segment(request.session_id, request.segment_id), "Segment")
            if segment.lock_state == "auto":
                raise DomainError(409, "Confirm the segment before promoting corrections")
            source_lang = request.source_lang or segment.source_lang
            target_lang = request.target_lang or segment.target_lang
            if source_lang == target_lang:
                raise DomainError(422, "Source and target languages must differ")

            requested = []
            if request.hotword is not None:
                requested.append(("hotwords", HotwordRequest(phrase=request.hotword, lang=source_lang)))
            if request.glossary_source is not None:
                requested.append(("glossary", GlossaryRequest(
                    source_term=request.glossary_source, target_term=request.glossary_target,
                    source_lang=source_lang, target_lang=target_lang,
                )))
            if request.add_to_tm:
                requested.append(("tm", TmRequest(
                    source_text=segment.source_text, target_text=segment.translated_text,
                    source_lang=source_lang, target_lang=target_lang,
                )))
            for kind, entry_request in requested:
                entry = self._put_knowledge(repo, kind, entry_request)
                self._save_revision(
                    repo, segment, "promotion", "", entry.model_dump_json(), promoted_to=kind,
                )
            return PromotionResponse(promoted=[kind for kind, _ in requested])

    def list_revisions(self, session_id: str | None = None, limit: int = 100) -> list[RevisionRecord]:
        with self.db.transaction() as repo:
            return repo.list_revisions(session_id, limit)

    def export_revisions_jsonl(self, session_id: str | None = None) -> str:
        return self.db.export_revisions_jsonl(session_id)

    def export_revisions_csv(self, session_id: str | None = None) -> str:
        return self.db.export_revisions_csv(session_id)

    def export_session(self, session_id: str, fmt: Literal["jsonl", "csv", "srt"]) -> tuple[str, str, str]:
        with self.db.transaction() as repo:
            session = _found(repo.get_session(session_id), "Session")
        if fmt == "srt":
            return self.db.export_session_srt(session_id), "application/x-subrip; charset=utf-8", session.title
        if fmt == "csv":
            return self.db.export_session_csv(session_id), "text/csv; charset=utf-8", session.title
        return self.db.export_session_jsonl(session_id), "application/x-ndjson; charset=utf-8", session.title

    def health(self) -> dict:
        engine_health = getattr(self.pipeline, "health", None)
        loading_fn = getattr(self.pipeline, "loading_status", None)
        model_load = loading_fn() if callable(loading_fn) else {
            "ready": True,
            "stage": "ready",
            "progress": 100,
            "current_model": "",
            "elapsed_s": 0.0,
            "error": "",
            "steps": [],
        }
        pipeline_options = list(getattr(self.pipeline, "optimizations", ()))
        tier = "stub"
        if self._orchestrator is not None:
            # Never block /api/health on self._engine_lock while models are loading or translating.
            sessions_snap = list(getattr(self.pipeline, "sessions", {}).values())
            engines = {
                engine.kind.value
                for runtime in sessions_snap
                for engine in (runtime.asr, runtime.nmt)
                if engine is not None
            }
            if "native" in engines:
                tier = "hybrid" if "stub" in engines else "native"
            elif model_load.get("ready") and (
                getattr(self.pipeline, "_whisper_ov", None) is not None
                or getattr(self.pipeline, "_qwen3_asr", None) is not None
            ):
                tier = "native"
            elif not model_load.get("ready"):
                tier = "loading"
            elif not engines:
                tier = "uninitialized"
        return {
            "status": "ok", "hardware": {"system": platform.system(), "machine": platform.machine()},
            "models": getattr(self.pipeline, "manifest", {}),
            "engine_tier": tier,
            "model_load": model_load,
            "optimizations": ["SQLite WAL", "partial retranslation", "translation memory", *pipeline_options],
            **(engine_health() if engine_health is not None else {}),
        }

    def ingest_pcm(
        self, session_id: str, pcm: bytes, *, sample_format: str = "int16", sample_rate: int = 16_000,
        final: bool = False,
    ) -> list[Event]:
        processor = getattr(self._engine, "process_pcm", None)
        if processor is None:
            raise DomainError(503, "Offline audio pipeline is unavailable")
        with self._engine_lock:
            with self.db.transaction() as repo:
                session = _found(repo.get_session(session_id), "Session")
                offset_ms = repo.last_end_ms(session_id)
            if self._orchestrator is None:
                outputs = processor(session_id, pcm, sample_format=sample_format, sample_rate=sample_rate, final=final)
            else:
                outputs = processor(session, pcm, sample_format=sample_format, sample_rate=sample_rate,
                                    final=final, offset_ms=offset_ms)
            with self.db.transaction(write=True) as repo:
                events = []
                for output in outputs:
                    if isinstance(output, Caption):
                        events.extend(self._ingest_caption(repo, session, output))
                    elif output["type"] == "pipeline_caption":
                        events.extend(self._ingest_caption(repo, session, _pipeline_caption(output["segment"])))
                    elif output["type"] == "segment_delete":
                        seg_id = str(output.get("segment_id") or "")
                        seg_cur = repo.get_segment(session.id, seg_id) if seg_id else None
                        if seg_cur is not None and seg_cur.text_state == "draft" and seg_cur.lock_state == "auto":
                            repo.delete_segment(session.id, seg_id)
                            events.append({"type": "segment_delete", "segment_id": seg_id})
                    elif output["type"] == "speaker_merged":
                        src_id = str(output.get("src_id") or "")
                        dst_id = str(output.get("dst_id") or "")
                        if src_id and dst_id and src_id != dst_id:
                            dst_spk = repo.get_speaker(session.id, dst_id)
                            src_spk = repo.get_speaker(session.id, src_id)
                            if dst_spk is not None and src_spk is not None:
                                src_segs = repo.list_segments(session.id, src_id)
                                moved_all = True
                                for seg_cur in src_segs:
                                    if seg_cur.lock_state != "auto":
                                        moved_all = False
                                        continue
                                    moved = _advance(
                                        seg_cur,
                                        speaker_id=dst_id,
                                        speaker_name=dst_spk.display_name,
                                        speaker_state=dst_spk.state,
                                    )
                                    repo.save_segment(moved)
                                    events.append(_segment_event(moved))
                                updated_dst = self._recount_speaker(repo, session.id, dst_id)
                                events.append(_speaker_event(updated_dst))
                                if moved_all and not repo.list_segments(session.id, src_id):
                                    repo.delete_speaker(session.id, src_id)
                                    events.append({"type": "speaker_delete", "speaker_id": src_id})
                    else:
                        events.append(output)
                return events

    def simulate_meeting(self, session_id: str) -> Iterator[list[Event]]:
        utterances = [
            ("spk_1", "zh", "大家好，今天讨论发布计划。", 1_500, 0.97),
            ("spk_2", "en", "Let's confirm the schedule.", 1_300, 0.96),
            ("spk_3", "zh", "好的。", 350, 0.43),
            ("spk_4", "en", "The release is ready.", 1_350, 0.94),
            ("spk_5", "zh", "我们先确认时间表。", 1_600, 0.95),
            ("spk_6", "en", "I will send the notes.", 1_200, 0.96),
            ("spk_7", "zh", "下午会发会议记录。", 1_450, 0.96),
            ("spk_8", "en", "Thank you.", 1_000, 0.91),
            ("spk_9", "zh", "谢谢。", 1_100, 0.94),
        ]
        with self.db.transaction() as repo:
            _found(repo.get_session(session_id), "Session")
            start = repo.last_end_ms(session_id)
        for speaker_id, lang, text, duration, confidence in utterances:
            caption = Caption(_new_id("seg"), text, lang, speaker_id, start, start + duration, "draft", confidence)
            yield self.ingest_caption(session_id, caption)
            caption.stage = "stable"
            yield self.ingest_caption(session_id, caption)
            start += duration
