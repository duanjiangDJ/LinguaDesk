"""Regression tests for real-world long-keynote bugs (sessions #5 & #7 / BV1zaE56pEen).

Covers:
1. Draft frames must use read-only speaker prediction (never create ghost spk_2..spk_8).
2. Two same-gender speakers (cos ~0.41-0.46) must NOT merge into spk_1 when size==1.
3. Short <850ms snippets must NOT spawn spurious speakers once a speaker exists.
4. HY-MT1.5 prompt must never inject snowballing `Previous context` (`->` / `|`),
   and `_is_hallucinated` catches both length-ratio blowup and char-loop repeats (`早早早早`).
5. `TranslationService._ingest_caption` preserves supplied HY-MT1.5 translations even when
   EN/ZH punctuation/clause counts differ, and promotes `pending` speakers to `confirmed`.
6. `VoiceEndpointer` adapts silence thresholds over duration and cuts cleanly before 15s.
"""
from __future__ import annotations

import json

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import ConnectionManager, api_router
from app.domain.models import CreateSessionRequest, EditSegmentRequest
from app.domain.state_machine import Caption, TranslationService
from app.pipeline.contracts import FRAME_N, AudioFrame, SpeakerState
from app.pipeline.diarization import OnlineSpeakerDiarizer
from app.pipeline.nmt_hymt import HyMtOpenVinoTranslator
from app.pipeline.vad import VoiceEndpointer
from app.storage.db import Database


def _unit(seed: int, dim: int = 192) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def _blend(a: np.ndarray, b: np.ndarray, target_cos: float) -> np.ndarray:
    """Return unit vector with exact dot(v, a) == target_cos (assuming a, b orthogonal-ish)."""
    b_orth = b - float(np.dot(b, a)) * a
    b_orth = b_orth / (np.linalg.norm(b_orth) + 1e-8)
    v = target_cos * a + np.sqrt(max(1.0 - target_cos * target_cos, 0.0)) * b_orth
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def test_diarizer_predict_is_strictly_readonly() -> None:
    d = OnlineSpeakerDiarizer(max_speakers=8)
    v1 = _unit(1)
    v2 = _unit(2)
    # Before any confirmed speaker exists, predict must not create spk_1
    p0 = d.predict(v1, duration_ms=400.0)
    assert p0.speaker_id == "spk_1"
    assert d.size == 0
    assert d.assignments == 0

    # Register spk_1
    a1 = d.assign(v1, duration_ms=3000.0)
    assert a1.speaker_id == "spk_1"
    assert d.size == 1

    # 20 wildly different 360ms draft snippets must NEVER create spk_2..spk_8
    for seed in range(100, 120):
        p = d.predict(_unit(seed), duration_ms=360.0)
        assert p.speaker_id == "spk_1"
    assert d.size == 1
    assert d.new_speakers == 1
    assert not d.overflow


def test_diarizer_separates_same_gender_speaker2_and_blocks_short_ghosts() -> None:
    d = OnlineSpeakerDiarizer(max_speakers=8)
    tim = _unit(10)
    raw_craig = _unit(20)
    # Tim Cook and Craig Federighi real WWDC26 cross-speaker cosine ~ 0.42
    craig = _blend(tim, raw_craig, target_cos=0.42)

    # Tim speaks 10 turns (same-speaker cosine ~0.88)
    for k in range(10):
        turn = _blend(tim, _unit(100 + k), target_cos=0.88)
        a = d.assign(turn, duration_ms=5000.0)
        assert a.speaker_id == "spk_1"
        assert a.state is SpeakerState.CONFIRMED
    assert d.size == 1

    # Craig speaks his first real turn (5.1s, cos~0.42 to Tim) -> MUST become spk_2, NOT spk_1!
    a_craig1 = d.assign(craig, duration_ms=5100.0)
    assert a_craig1.speaker_id == "spk_2"
    assert a_craig1.state is SpeakerState.CONFIRMED
    assert d.size == 2

    # Craig's 0.7s funny voice ("Dude.") must NOT spawn spk_3
    short_funny = _unit(999)
    a_short = d.assign(short_funny, duration_ms=700.0)
    assert a_short.state is SpeakerState.PENDING
    assert d.size == 2

    # Craig's follow-up turns stay cleanly on spk_2
    for k in range(5):
        turn = _blend(craig, _unit(200 + k), target_cos=0.84)
        a = d.assign(turn, duration_ms=4500.0)
        assert a.speaker_id == "spk_2"
    assert d.size == 2


def test_hymt_hallucination_guard_catches_snowball_and_char_loops() -> None:
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Morning.", "早上好早早早早早早早", "en", "zh"
    ) is True
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Dude.", "伙计。-> 我看到他们了 | 去年我们推出了液态玻璃。", "en", "zh"
    ) is True
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Okay.", "好的。" + "这是一段非常长的重复历史译文。" * 6, "en", "zh"
    ) is True
    # Normal fluent translations must pass cleanly
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Morning.", "早上好。", "en", "zh"
    ) is False
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Integration of our hardware and our software unlocks the full potential of each of our products.",
        "将我们的硬件和软件进行整合，就能充分发挥出我们每一种产品的全部潜力。",
        "en",
        "zh",
    ) is False


def test_state_machine_preserves_hymt_on_comma_mismatch_and_promotes_pending_speaker() -> None:
    db = Database(":memory:")
    # Spy translator that would scream if state_machine discarded the supplied HY-MT translation!
    def _should_not_be_called(text, src, tgt):
        raise AssertionError(f"Discarded supplied HY-MT translation and re-translated: {text!r}")

    svc = TranslationService(db, translator=_should_not_be_called)
    try:
        sess = svc.create_session(CreateSessionRequest(title="HY-MT Preservation"))
        # Turn 1: short initial utterance makes spk_1 pending
        c1 = Caption(
            key="seg_1",
            text="Morning.",
            lang="en",
            speaker_id="spk_1",
            start_ms=0,
            end_ms=700,
            stage="stable",
            confidence=0.55,
            needs_confirmation=True,
            translated_text="早上好。",
        )
        svc.ingest_caption(sess.id, c1)

        # Turn 2: 3 English clauses -> 1 fluent Chinese sentence (comma count mismatch!)
        # Must keep supplied HY-MT translation verbatim AND promote spk_1 from pending -> confirmed.
        c2 = Caption(
            key="seg_2",
            text="At Apple, we believe, technology should be easy to use.",
            lang="en",
            speaker_id="spk_1",
            start_ms=1000,
            end_ms=5500,
            stage="stable",
            confidence=0.90,
            needs_confirmation=False,
            translated_text="在苹果公司，我们始终认为技术应该易于使用。",
        )
        svc.ingest_caption(sess.id, c2)

        snap = svc.get_session(sess.id)
        assert snap.segments[1].translated_text == "在苹果公司，我们始终认为技术应该易于使用。"
        assert snap.speakers[0].id == "spk_1"
        assert snap.speakers[0].state == "confirmed"
    finally:
        db.close()


def test_voice_endpointer_adaptive_silence_closes_long_speech_at_brief_breath() -> None:
    ep = VoiceEndpointer(min_silence_ms=560.0, max_utt_ms=15_000.0)
    speech_pcm = np.full(FRAME_N, 0.08, dtype=np.float32)
    quiet_pcm = np.zeros(FRAME_N, dtype=np.float32)

    finalized = []
    t_ms = 0.0
    # 8.5s continuous speech
    for i in range(int(8500 / 32)):
        ups = ep.push(AudioFrame(seq=i + 1, t_ms=t_ms, pcm=speech_pcm), 0.95)
        finalized.extend(u for u in ups if u.action == "final")
        t_ms += 32.0
    assert not finalized

    # Now a brief 256ms breath pause (<560ms default, >=220ms adaptive threshold for >8s!)
    for j in range(9):
        ups = ep.push(AudioFrame(seq=1000 + j, t_ms=t_ms, pcm=quiet_pcm), 0.05)
        finalized.extend(u for u in ups if u.action == "final")
        t_ms += 32.0

    assert len(finalized) == 1
    assert finalized[0].reason in ("silence", "valley")
    assert finalized[0].t_end_ms - finalized[0].t_start_ms < 10_000.0


def test_semantic_completeness_and_endpointer_bridges_mid_sentence_pause() -> None:
    from app.pipeline.vad import is_continuation_start, is_incomplete_utterance

    for frag in [
        "the new Air Force one can go without.",
        "And it was also about four hours short of.",
        "and soon you'll have very.",
        "because the world is not happy about.",
        "The people that.",
        "to help developers build great.",
        "我们正在推进关于",
    ]:
        lang = "zh" if any("\u4e00" <= c <= "\u9fff" for c in frag) else "en"
        assert is_incomplete_utterance(frag, lang) is True, f"Should be incomplete: {frag!r}"

    for complete in [
        "It's a record.",
        "What's your problem?",
        "这项工作适用于所有平台。",
    ]:
        lang = "zh" if any("\u4e00" <= c <= "\u9fff" for c in complete) else "en"
        assert is_incomplete_utterance(complete, lang) is False, f"Should be complete: {complete!r}"

    for cont in ["Having to stop for fuel.", "To fully tinted.", "On record.", "and we made great trade deals."]:
        assert is_continuation_start(cont, "en") is True, f"Should be continuation: {cont!r}"

    # Verify VoiceEndpointer bridges an 850ms mid-sentence pause when incomplete_hint=True
    ep = VoiceEndpointer(min_silence_ms=560.0, max_utt_ms=15_000.0)
    speech_pcm = np.full(FRAME_N, 0.08, dtype=np.float32)
    quiet_pcm = np.zeros(FRAME_N, dtype=np.float32)
    t_ms = 0.0
    finalized = []
    # 2.5s of speech
    for i in range(80):
        ups = ep.push(AudioFrame(seq=i + 1, t_ms=t_ms, pcm=speech_pcm), 0.95)
        finalized.extend(u for u in ups if u.action == "final")
        t_ms += 32.0
    # 850ms rhetorical pause while incomplete_hint=True (must NOT split!)
    for j in range(26):
        ups = ep.push(AudioFrame(seq=200 + j, t_ms=t_ms, pcm=quiet_pcm), 0.05, incomplete_hint=True)
        finalized.extend(u for u in ups if u.action == "final")
        t_ms += 32.0
    assert finalized == [], "Mid-sentence pause with incomplete_hint=True must not split prematurely"
    # Speaker resumes speaking -> still the same utterance!
    for k in range(30):
        ep.push(AudioFrame(seq=300 + k, t_ms=t_ms, pcm=speech_pcm), 0.95)
        t_ms += 32.0
    assert ep.in_speech is True


def test_direct_inline_source_edit_marks_edited_without_409_on_unaligned_model_segment() -> None:
    from app.domain.models import EditSegmentRequest

    db = Database(":memory:")
    svc = TranslationService(db, translator=lambda txt, s, t: f"译：{txt}")
    try:
        sess = svc.create_session(CreateSessionRequest(title="Inline Edit"))
        # Model caption with 3 English clauses -> 1 Chinese clause (unaligned!)
        c = Caption(
            key="seg_inline",
            text="At Apple, we believe, Macas is great.",
            lang="en",
            speaker_id="spk_1",
            start_ms=0,
            end_ms=4000,
            stage="stable",
            confidence=0.92,
            translated_text="在苹果我们认为Macas很棒。",
            translation_source="model",
        )
        svc.ingest_caption(sess.id, c)

        # User clicks directly into source textbox and fixes "Macas" -> "macOS" without touching translation
        res = svc.edit_segment(
            sess.id,
            "seg_inline",
            EditSegmentRequest(source_text="At Apple, we believe, macOS is great."),
        )
        assert res.segment.text_state == "edited"
        assert res.segment.lock_state == "human_edited"
        assert "macOS" in res.segment.translated_text
    finally:
        db.close()


def test_hymt_rejects_korean_hangul_and_japanese_kana_leak() -> None:
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "John Lib of Eurasia group as Jensen Wang prepares for a grill.",
        "亚欧集团의 존 리브正在准备应对资本支出放缓。",
        "en",
        "zh",
    ) is True
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "This is a test.",
        "これはテストです。",
        "en",
        "zh",
    ) is True
    assert HyMtOpenVinoTranslator._is_hallucinated(
        "Eurasia Group is preparing for the hearing.",
        "欧亚集团正在为听证会做准备。",
        "en",
        "zh",
    ) is False


def test_whisper_ov_hallucination_guard() -> None:
    from app.pipeline.asr_whisper_ov import OpenVinoWhisperAsrEngine

    assert OpenVinoWhisperAsrEngine._is_hallucination("Thank you for watching.", 2.0) is True
    assert OpenVinoWhisperAsrEngine._is_hallucination("字幕由社区提供", 2.0) is True
    assert OpenVinoWhisperAsrEngine._is_hallucination("yes yes yes yes yes", 2.0) is True
    assert OpenVinoWhisperAsrEngine._is_hallucination(
        "Live from New York City this morning, Bloomberg Surveillance starts right now.", 6.0
    ) is False


def test_overlap_preserving_valley_cut_swallows_zero_audio() -> None:
    """Continuous speech hitting max_utt_ms/valley must carry over overlap + hot-restart
    so zero syllables/words are swallowed at utterance boundaries."""
    ep = VoiceEndpointer(min_silence_ms=560.0, max_utt_ms=8_000.0, soft_cut_min_ms=5_000.0)
    speech_pcm = np.full(FRAME_N, 0.08, dtype=np.float32)
    dip_pcm = np.full(FRAME_N, 0.015, dtype=np.float32)
    t_ms = 0.0
    finals = []
    # Push 8.5s continuous speech with a slight inter-word energy dip around 7.5s
    for i in range(270):
        is_dip = 232 <= i <= 236
        pcm = dip_pcm if is_dip else speech_pcm
        prob = 0.35 if is_dip else 0.95
        ups = ep.push(AudioFrame(seq=i + 1, t_ms=t_ms, pcm=pcm), prob)
        finals.extend(u for u in ups if u.action == "final")
        t_ms += 32.0
    assert len(finals) >= 1
    first = finals[0]
    assert first.reason in ("valley", "max_len")
    # Next utterance must already be active (hot-restarted) with overlapping start_ms <= first.t_end_ms
    assert ep.in_speech is True
    _uid, next_t_start, next_pcm = ep.current()
    assert next_t_start <= first.t_end_ms, "Next utterance must overlap previous cut to prevent swallowed words"
    assert next_pcm.size > 0


def test_dedup_boundary_strips_overlap_words_cleanly() -> None:
    from app.pipeline.orchestrator import PipelineOrchestrator

    assert (
        PipelineOrchestrator._dedup_boundary(
            "Because we're all looking forward to a",
            "forward to a more hopeful tomorrow.",
            "en",
        )
        == "More hopeful tomorrow."
    )
    assert (
        PipelineOrchestrator._dedup_boundary(
            "We redesigned the entire system.",
            "System is now much faster.",
            "en",
        )
        == "Is now much faster."
    )
    assert (
        PipelineOrchestrator._dedup_boundary(
            "我们今天来到北京参加活动。",
            "参加活动的时候看到了很多创新。",
            "zh",
        )
        == "的时候看到了很多创新。"
    )
    # Non-overlapping sentences remain untouched
    assert (
        PipelineOrchestrator._dedup_boundary(
            "Markets are higher this morning.",
            "Investors await the Fed decision.",
            "en",
        )
        == "Investors await the Fed decision."
    )


def test_acoustic_frontend_process_block_matches_shape_and_dtype() -> None:
    from app.pipeline.vad import AcousticFrontend

    fe = AcousticFrontend(highpass_hz=85.0, denoise=True)
    rng = np.random.default_rng(7)
    pcm = (rng.standard_normal(FRAME_N * 64) * 0.05).astype(np.float32)
    out = fe.process_block(pcm, is_speech_hint=False)
    assert out.dtype == np.float32
    assert out.shape == pcm.shape
    assert np.isfinite(out).all()


def test_coarse_to_fine_analyse_speakers_skips_sliding_windows_for_single_speaker() -> None:
    from app.pipeline.contracts import Utterance
    from app.pipeline.orchestrator import PipelineOrchestrator

    orch = PipelineOrchestrator(use_gtcrn=False)
    rt = orch.create_session("sess_c2f")
    call_count = 0
    fixed_vec = np.ones(192, dtype=np.float32)
    fixed_vec /= np.linalg.norm(fixed_vec)

    def counting_embed(_pcm: np.ndarray) -> np.ndarray:
        nonlocal call_count
        call_count += 1
        return fixed_vec.copy()

    rt.embedder.embed = counting_embed  # type: ignore[method-assign]
    utt = Utterance(
        utt_id="utt_long",
        t_start_ms=0.0,
        t_end_ms=9_000.0,
        pcm=np.full(int(9.0 * 16000), 0.05, dtype=np.float32),
    )
    parts = orch._analyse_speakers(rt, utt)
    assert parts == []
    # Coarse Stage-1 uses only 3 probes instead of ~25 sliding windows!
    assert call_count == 3
    assert rt.cached_utt_emb is not None and rt.cached_utt_emb[0] == "utt_long"


def test_hardware_device_map_exposes_three_device_roles() -> None:
    from app.pipeline.heterogeneous import HardwareDeviceMap

    dm = HardwareDeviceMap(probe=False)
    assert "nmt_final" in dm.roles
    assert "asr_en_gpu" in dm.roles
    assert "vad_npu" in dm.roles
    assert dm.roles["nmt_final"]["micro_batch"] == 8


def test_source_edit_succeeds_after_translation_edit_and_after_accepting_candidate() -> None:
    """Reproduces user report: editing translation then editing source (and even after
    accepting a refined candidate) must NEVER 409/revert on unaligned clauses."""
    from app.domain.models import CandidateActionRequest, EditSegmentRequest

    db = Database(":memory:")
    svc = TranslationService(db, translator=lambda txt, s, t: f"译：{txt}")
    try:
        sess = svc.create_session(CreateSessionRequest(title="Edit After Tgt Edit"))
        c = Caption(
            key="seg_1",
            text="At Apple, we believe, technology should be simple.",
            lang="en",
            speaker_id="spk_1",
            start_ms=0,
            end_ms=4000,
            stage="stable",
            confidence=0.95,
            translated_text="在苹果我们认为技术应该很简单。",
            translation_source="model",
        )
        svc.ingest_caption(sess.id, c)

        # 1) User edits translation first -> lock_state becomes human_edited
        r1 = svc.edit_segment(
            sess.id, "seg_1", EditSegmentRequest(translated_text="在苹果，我们坚信技术理应简洁。")
        )
        assert r1.segment.lock_state == "human_edited"

        # 2) User now edits source text -> MUST succeed (no 409!), save source, protect manual translation
        r2 = svc.edit_segment(
            sess.id,
            "seg_1",
            EditSegmentRequest(source_text="At Apple, we believe, macOS should be simple."),
        )
        assert r2.segment.source_text == "At Apple, we believe, macOS should be simple."
        assert r2.segment.translated_text == "在苹果，我们坚信技术理应简洁。"
        assert r2.segment.pending_candidate is not None
        assert "macOS" in r2.segment.pending_candidate.translated_text

        # 3) User accepts refined translation -> lock_state becomes human_confirmed
        r3 = svc.resolve_candidate(sess.id, "seg_1", CandidateActionRequest(action="accept"))
        assert r3.lock_state == "human_confirmed"

        # 4) User edits source text AGAIN -> MUST still succeed!
        r4 = svc.edit_segment(
            sess.id,
            "seg_1",
            EditSegmentRequest(source_text="At Apple, we believe, iOS should be simple."),
        )
        assert r4.segment.source_text == "At Apple, we believe, iOS should be simple."
    finally:
        db.close()


def test_delete_and_merge_up_segments_including_edited_segments_with_revisions() -> None:
    from app.domain.models import EditSegmentRequest
    from app.domain.state_machine import DomainError

    db = Database(":memory:")
    svc = TranslationService(db, translator=lambda txt, s, t: f"译：{txt}")
    try:
        sess = svc.create_session(CreateSessionRequest(title="Delete & MergeUp"))
        svc.ingest_caption(
            sess.id,
            Caption("seg_a", "We are looking forward to a", "en", "spk_1", 0, 2000, "stable", translated_text="我们期待着一个"),
        )
        svc.ingest_caption(
            sess.id,
            Caption("seg_b", "more hopeful tomorrow.", "en", "spk_1", 2000, 4000, "stable", translated_text="更有希望的明天。"),
        )
        svc.ingest_caption(
            sess.id,
            Caption("seg_c", "Noise segment to delete.", "en", "spk_2", 4500, 5500, "stable", translated_text="噪声句子。"),
        )
        # Edit seg_c so it has a revision_ledger FK row before deleting!
        svc.edit_segment(sess.id, "seg_c", EditSegmentRequest(translated_text="人工改过的噪声句子。"))

        # Delete edited seg_c -> must succeed without SQLite FK error & recount spk_2 to 0
        deleted, spk_updates = svc.delete_segment(sess.id, "seg_c")
        assert deleted is True
        assert spk_updates[0].id == "spk_2" and spk_updates[0].utterance_count == 0
        assert [s.id for s in svc.get_session(sess.id).segments] == ["seg_a", "seg_b"]

        # First segment cannot merge up -> 409
        try:
            svc.merge_segment_up(sess.id, "seg_a")
            assert False, "Expected 409 on first segment merge-up"
        except DomainError as exc:
            assert exc.status_code == 409

        # Merge seg_b up into seg_a -> single fluent merged segment & seg_b removed
        merged, removed_id, spk_up2 = svc.merge_segment_up(sess.id, "seg_b")
        assert removed_id == "seg_b"
        assert merged.id == "seg_a"
        assert merged.source_text == "We are looking forward to a more hopeful tomorrow."
        assert merged.end_ms == 4000
        assert "more hopeful tomorrow" in merged.translated_text
        assert spk_up2[0].utterance_count == 1
        snap = svc.get_session(sess.id)
        assert [s.id for s in snap.segments] == ["seg_a"]
    finally:
        db.close()


def test_incremental_prefix_draft_does_not_truncate_long_utterance() -> None:
    """Draft text for >4s utterances must retain earlier words instead of rolling off."""
    from app.pipeline.contracts import AsrHypothesis, EngineKind
    from app.pipeline.orchestrator import PipelineOrchestrator

    orch = PipelineOrchestrator(use_gtcrn=False)
    rt = orch.create_session("sess_long_draft")
    chunks_seen = []

    def fake_draft(pcm: np.ndarray, utt_id: str, t_start_ms: float = 0.0, t_end_ms: float = 0.0) -> AsrHypothesis:
        idx = len(chunks_seen)
        chunks_seen.append(pcm.size)
        txt = ["First part of the sentence", "second part keeps going", "third part still visible"][min(idx, 2)]
        return AsrHypothesis(utt_id=utt_id, text=txt, lang="en", is_stable=False, engine="fake", kind=EngineKind.STUB)

    rt.asr.draft = fake_draft  # type: ignore[method-assign]
    # Simulate 6.5s utterance in endpointer buffer
    long_pcm = np.full(int(6.5 * 16000), 0.05, dtype=np.float32)
    rt.endpointer.current = lambda: ("utt_long_1", 0.0, long_pcm)  # type: ignore[method-assign]
    evs = orch._on_draft(rt, None)
    assert len(evs) == 1
    draft_src = evs[0].payload["segment"]["source_text"]
    assert "First part of the sentence" in draft_src
    assert "second part keeps going" in draft_src


def test_en_large_number_conversion_hints_prevent_10x_translation_slips() -> None:
    from app.pipeline.nmt_hymt import _extract_en_number_hints, _format_zh_large_number

    assert _format_zh_large_number("23", "million") == "2300万"
    assert _format_zh_large_number("1.5", "billion") == "15亿"
    assert _format_zh_large_number("2.5", "million") == "250万"
    assert _format_zh_large_number("100", "thousand") == "10万"
    assert _format_zh_large_number("3", "trillion") == "3万亿"
    hints = _extract_en_number_hints(
        "The conference will be available to 23 million developers and 1.5 billion users."
    )
    assert hints == ["23 million=2300万", "1.5 billion=15亿"]


def test_smart_merge_up_strips_spurious_period_after_transitive_verb() -> None:
    from app.domain.state_machine import TranslationService

    assert (
        TranslationService._join_merged_text(
            "China operates.", "One of the world's largest supply chains.", "en"
        )
        == "China operates one of the world's largest supply chains."
    )
    assert (
        TranslationService._join_merged_text("并用中文。", "开场演讲。", "zh")
        == "并用中文开场演讲。"
    )


def test_qwen3_asr_zh_itn_normalizes_dates_and_quantities_while_preserving_idioms() -> None:
    from app.pipeline.asr_qwen3 import apply_zh_itn

    assert apply_zh_itn("二零二五年七月十六日，七十五个国家和地区的六百五十一家企业齐聚一堂。") == (
        "2025年7月16日，75个国家和地区的651家企业齐聚一堂。"
    )
    assert apply_zh_itn("来自太空的三百六十度全景影像，十二年前我们从直播做起。") == (
        "来自太空的360度全景影像，12年前我们从直播做起。"
    )
    # Single-char idioms must NOT be corrupted
    assert apply_zh_itn("这是一个重要的第一步，大家一起努力。") == "这是一个重要的第一步，大家一起努力。"


def test_sentence_boundary_rebalance_shifts_dangling_clause_across_cards() -> None:
    from app.pipeline.orchestrator import PipelineOrchestrator

    # Exact real failure from #19 #26/#27
    rebal = PipelineOrchestrator._rebalance_sentence_boundary(
        "Well, I think what's priced in is very strong earnings. And the way you're going to get those earnings.",
        "Is through two paths. One, continued AI CapEx.",
        "en",
    )
    assert rebal is not None
    new_prev, new_cur = rebal
    assert new_prev == "Well, I think what's priced in is very strong earnings."
    assert new_cur == "And the way you're going to get those earnings is through two paths. One, continued AI CapEx."

    # Exact real failure from #20 #02
    rebal_zh = PipelineOrchestrator._rebalance_sentence_boundary(
        "如约启幕，75个国家和地区的651家企业和机构齐聚一堂。首次参会的美国英伟达公司创始人。",
        "兼首席执行官黄仁勋在开幕式上发表了演讲。",
        "zh",
    )
    assert rebal_zh is not None
    assert rebal_zh[0] == "如约启幕，75个国家和地区的651家企业和机构齐聚一堂。"
    assert rebal_zh[1] == "首次参会的美国英伟达公司创始人兼首席执行官黄仁勋在开幕式上发表了演讲。"


def test_incomplete_single_word_subject_and_bare_verb_continuation() -> None:
    from app.pipeline.vad import is_continuation_start, is_incomplete_utterance

    assert is_incomplete_utterance("China.", "en") is True
    assert is_incomplete_utterance("Okay.", "en") is False
    assert is_incomplete_utterance("Thanks.", "en") is False
    assert is_continuation_start("Operates one of the world's largest supply chains.", "en") is True
    assert is_continuation_start("兼首席执行官黄仁勋在开幕式上发表了演讲。", "zh") is True


def test_cross_acoustic_speaker_margin_bridges_same_speaker_without_splitting() -> None:
    from app.pipeline.diarization import OnlineSpeakerDiarizer

    d = OnlineSpeakerDiarizer(max_speakers=8)
    rng = np.random.default_rng(123)
    # 3 orthogonal speakers: Narrator (e0), Huang (e1), Reporter (e2)
    e0 = np.zeros(192, dtype=np.float32); e0[0] = 1.0
    e1 = np.zeros(192, dtype=np.float32); e1[1] = 1.0
    e2 = np.zeros(192, dtype=np.float32); e2[2] = 1.0
    d.assign(e0, duration_ms=4000.0, t_ms=1000.0)
    d.assign(e1, duration_ms=4000.0, t_ms=6000.0)
    d.assign(e2, duration_ms=4000.0, t_ms=11000.0)
    assert d.size == 3

    # Huang switches from stage mic to studio mic: cosine=0.45 with e1, 0.0 with e0/e2 (margin=0.45!)
    e1_studio = np.zeros(192, dtype=np.float32)
    e1_studio[1] = 0.45
    e1_studio[10] = float(np.sqrt(1.0 - 0.45**2))
    asg = d.assign(e1_studio, duration_ms=4500.0, t_ms=16000.0)
    assert asg.speaker_id == "spk_2", "Cross-mic shift with huge margin must stay spk_2, not spawn spk_4"
    assert d.size == 3
    # Subsequent studio turn should now score high via admitted cross-condition exemplar!
    asg2 = d.assign(e1_studio, duration_ms=4000.0, t_ms=22000.0)
    assert asg2.speaker_id == "spk_2"
    assert asg2.confidence >= 0.60


def test_short_phrase_around_pause_is_not_swallowed_by_vad() -> None:
    """A 320ms 2-word spoken phrase (e.g. '参加') flanked by 320ms pre-roll and a 640ms pause
    must NOT be discarded by speech_ratio, and trailing pre-roll must survive the silence cut."""
    ep = VoiceEndpointer()
    sil = np.zeros(FRAME_N, dtype=np.float32)
    speech = np.full(FRAME_N, 0.06, dtype=np.float32)
    t_ms = 0.0
    events = []
    # 12 silent frames (384ms) -> fills 320ms pre-roll
    for i in range(12):
        events.extend(ep.push(AudioFrame(seq=i + 1, t_ms=t_ms, pcm=sil), 0.02))
        t_ms += 32.0
    # 10 speech frames (320ms) -> short 2-char phrase
    for i in range(10):
        events.extend(ep.push(AudioFrame(seq=13 + i, t_ms=t_ms, pcm=speech), 0.88))
        t_ms += 32.0
    # 25 silent frames (800ms) -> triggers silence finalize
    for i in range(25):
        events.extend(ep.push(AudioFrame(seq=23 + i, t_ms=t_ms, pcm=sil), 0.02))
        t_ms += 32.0

    finals = [e for e in events if e.action == "final"]
    discards = [e for e in events if e.action == "discard"]
    assert len(finals) == 1, f"Short 320ms phrase was swallowed! discards={len(discards)}"
    assert len(discards) == 0
    # Pre-roll buffer must remain populated after silence cut so next onset never clips
    assert len(ep._pre) >= 6


def test_quiet_wasapi_speech_at_low_volume_is_not_swallowed() -> None:
    """Quiet system playback (~-50 dBFS) should still trigger VAD without dropping words."""
    ep = VoiceEndpointer()
    quiet_speech = np.full(FRAME_N, 0.0032, dtype=np.float32)  # ~ -49.9 dB
    sil = np.zeros(FRAME_N, dtype=np.float32)
    t_ms = 0.0
    finals = []
    for i in range(15):
        finals.extend(u for u in ep.push(AudioFrame(seq=i + 1, t_ms=t_ms, pcm=quiet_speech), 0.80) if u.action == "final")
        t_ms += 32.0
    for i in range(24):
        finals.extend(u for u in ep.push(AudioFrame(seq=16 + i, t_ms=t_ms, pcm=sil), 0.02) if u.action == "final")
        t_ms += 32.0
    assert len(finals) == 1


def test_deferred_orchestrator_loading_status_is_nonblocking() -> None:
    import time
    from app.pipeline.orchestrator import PipelineOrchestrator

    t0 = time.perf_counter()
    orch = PipelineOrchestrator(defer_heavy_models=True)
    init_s = time.perf_counter() - t0
    assert init_s < 1.0, f"Deferred init should be instant, took {init_s:.2f}s"

    st = orch.loading_status()
    assert st["ready"] is False
    assert st["stage"] == "starting"
    assert st["progress"] == 0
    assert len(st["steps"]) == 6

    db = Database(":memory:")
    try:
        svc = TranslationService(db, pipeline=orch)
        h = svc.health()
        assert h["status"] == "ok"
        assert h["engine_tier"] == "loading"
        assert h["model_load"]["ready"] is False
        assert len(h["model_load"]["steps"]) == 6
    finally:
        db.close()


def test_delete_session_and_speaker_work_even_after_revisions() -> None:
    db = Database(":memory:")
    svc = TranslationService(db, translator=lambda txt, s, t: f"译:{txt}")
    try:
        sess = svc.create_session(CreateSessionRequest(title="产品评审会"))
        svc.ingest_caption(
            sess.id,
            Caption(
                key="seg_1", text="Hello team.", lang="en", speaker_id="spk_1",
                start_ms=0, end_ms=1500, stage="stable", confidence=0.95,
                translated_text="大家好。", translation_source="model",
            ),
        )
        svc.ingest_caption(
            sess.id,
            Caption(
                key="seg_2", text="我们开始吧。", lang="zh", speaker_id="spk_2",
                start_ms=1800, end_ms=3400, stage="stable", confidence=0.92,
                translated_text="Let's begin.", translation_source="model",
            ),
        )
        # Create immutable revision rows on both segments
        svc.edit_segment(sess.id, "seg_1", EditSegmentRequest(translated_text="各位同事好。"))
        svc.edit_segment(sess.id, "seg_2", EditSegmentRequest(translated_text="Let's get started."))

        # Export focused session in SRT (bilingual), CSV, and JSONL
        srt_text, _, title = svc.export_session(sess.id, "srt")
        assert title == "产品评审会"
        assert "00:00:00,000 --> 00:00:01,500" in srt_text
        assert "Hello team." in srt_text and "各位同事好。" in srt_text
        assert "我们开始吧。" in srt_text and "Let's get started." in srt_text

        csv_text, _, _ = svc.export_session(sess.id, "csv")
        assert csv_text.startswith("\ufeff")
        assert "source_text,translated_text" in csv_text
        assert "各位同事好。" in csv_text

        jsonl_text, _, _ = svc.export_session(sess.id, "jsonl")
        lines = [json.loads(line) for line in jsonl_text.strip().splitlines()]
        assert len(lines) == 2
        assert lines[0]["translated_text"] == "各位同事好。"

        # Delete spk_2 even though seg_2 has an immutable revision ledger entry
        deleted_spk, removed_ids = svc.delete_speaker(sess.id, "spk_2")
        assert deleted_spk is True
        assert removed_ids == ["seg_2"]
        snap = svc.get_session(sess.id)
        assert [s.id for s in snap.speakers] == ["spk_1"]
        assert [g.id for g in snap.segments] == ["seg_1"]

        # Delete session even though revision_ledger rows reference its segments
        assert svc.delete_session(sess.id) is True
        assert svc.list_sessions() == []
    finally:
        db.close()


def test_unified_pipeline_config_supports_custom_paths_and_modular_flags(tmp_path) -> None:
    from app.pipeline.config import PipelineConfig

    cfg_path = tmp_path / "models.config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "models_dir": str(tmp_path / "mroot"),
                "paths": {"nmt_quality": str(tmp_path / "custom_qwen3")},
                "modules": {"enable_qwen3_nmt": False, "enable_whisper_ov": False},
                "hardware": {"device_nmt": "CPU", "qwen3_asr_threads": 4},
            }
        ),
        encoding="utf-8",
    )
    cfg = PipelineConfig.load(cfg_path)
    assert cfg.models_dir == tmp_path / "mroot"
    assert cfg.paths.nmt_quality == tmp_path / "custom_qwen3"
    assert cfg.modules.enable_qwen3_nmt is False
    assert cfg.modules.enable_whisper_ov is False
    assert cfg.hardware.device_preference(cfg.hardware.device_nmt) == ("CPU",)
    assert cfg.hardware.qwen3_asr_threads == 4
