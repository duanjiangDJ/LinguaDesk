import json
import math
import sys
from importlib import import_module
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks import streaming_eval_v2 as ev


NOISE_SCENARIOS = {
    "quiet_room_hiss",
    "laptop_fan_ac_hum",
    "keyboard_typing",
    "desk_thumps",
    "hvac_pink_noise",
    "combined_laptop_noise",
    "distant_babble",
    "background_music",
    "cough_impulse",
    "mouse_and_door_slam",
}


@pytest.mark.parametrize(
    ("reference", "hypothesis", "strict", "normalized"),
    [
        ("早上九点，下午五点。", "早上9点 下午5点", 0.25, 0.0),
        ("共有一万二千零四项。", "共有12004项。", 2 / 3, 0.0),
        ("开会了。", "开会", 1 / 3, 1 / 3),
        ("你好", "你号吧", 1.0, 1.0),
        ("你好", "", 1.0, 1.0),
        ("", "你好", 2.0, 2.0),
    ],
)
def test_strict_zh_cer_and_normalized_itn_are_reported_separately(reference, hypothesis, strict, normalized):
    assert ev.cer(reference, hypothesis) == pytest.approx(strict)
    assert ev.cer_itn_normalized(reference, hypothesis) == pytest.approx(normalized)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("We'll meet, tomorrow!", "we'll meet tomorrow", 0.0),
        ("we can do this", "we will do this today", 0.5),
        ("look here", "", 1.0),
        ("", "look here", 2.0),
    ],
)
def test_en_wer_counts_word_edits(reference, hypothesis, expected):
    assert ev.wer(reference, hypothesis) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("现在 deploy model。", "现在DEPLOY model!", 0.0),
        ("现在 deploy model。", "现 deploy service", 0.5),
        ("我们 ship", "我们 ship it", 1 / 3),
        ("", "汉字 test", 3.0),
    ],
)
def test_mixed_error_rate_tokenizes_each_han_character_and_each_english_word(reference, hypothesis, expected):
    assert ev.mixed_error_rate(reference, hypothesis) == pytest.approx(expected)


def test_chrf2_combines_all_six_character_orders_and_clips_counts():
    assert ev.chrf2("a b c d e f", "abcdef") == pytest.approx(100.0)
    assert ev.chrf2("abcdez", "abcdef") == pytest.approx(355 / 6)
    assert ev.chrf2("ab", "aa") == pytest.approx(25.0)
    assert ev.chrf2("Hello", "HELLO") < ev.chrf2("Hello", "Hello")
    assert ev.chrf2("你好", "") == 0.0


def test_chrf2_beta_two_penalizes_missing_reference_content_more_than_extra_text():
    assert ev.chrf2("abcdef", "abc") == pytest.approx(100 * 115 / 263)
    assert ev.chrf2("abc", "abcdef") == pytest.approx(100 * 115 / 152)


def test_bleu4_uses_clipped_counts_exponential_smoothing_and_brevity_penalty():
    assert ev.bleu4("a b c d", "a b c d") == pytest.approx(100.0)
    assert ev.bleu4("a b c d", "a a a a") == pytest.approx(100 * (1 / 1536) ** 0.25)
    assert ev.bleu4("a b c d", "a b") == pytest.approx(100 * math.exp(-1))
    assert ev.bleu4("a b c d", "w x y z") == 0.0
    assert ev.bleu4("Hello", "hello") == 0.0
    assert ev.bleu4("你好", "你好") == pytest.approx(100.0)
    assert ev.bleu4("hello!", "hello") == pytest.approx(100 * math.exp(-1))


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("现在 deploy model。", "现在 deploy?!", 0.75),
        ("立即执行。", "立即", 0.5),
        ("one two", "one two three", 1.0),
        ("Hello, world!", "(…) ", 0.0),
        ("", "", 1.0),
    ],
)
def test_completeness_ratio_exposes_truncation(reference, hypothesis, expected):
    assert ev.completeness_ratio(reference, hypothesis) == pytest.approx(expected)


def test_glossary_compliance_uses_expected_terms_and_latin_boundaries():
    terms = {"开票服务": "invoice service", "库存系统": "Inventory", "未提及": "absent"}
    reference = "调用开票服务，再更新库存系统。"
    assert ev.glossary_compliance(reference, "Use invoice service and Inventory.", terms) == 1.0
    assert ev.glossary_compliance(reference, "Use invoice services and Inventory.", terms) == 0.5
    assert ev.glossary_compliance(reference, "", terms) == 0.0
    assert ev.glossary_compliance("请稍等。", "Inventory", terms) is None


def test_glossary_compliance_counts_each_occurrence_up_to_the_reference_count():
    terms = {"库存系统": "Inventory"}
    assert ev.glossary_compliance("库存系统、库存系统", "inventory", terms) == 0.5
    assert ev.glossary_compliance("库存系统", "Inventory and Inventory", terms) == 1.0


def test_all_ten_noise_scenarios_are_finite_four_second_signals_with_nonzero_energy():
    noises = ev.generate_noise_scenarios()
    assert set(noises) == NOISE_SCENARIOS
    for scenario, pcm in noises.items():
        assert pcm.shape == (64_000,), scenario
        assert pcm.dtype == np.float32, scenario
        assert np.isfinite(pcm).all(), scenario
        assert np.max(np.abs(pcm)) < 1.0, scenario
        assert 0.001 <= np.sqrt(np.mean(np.square(pcm))) < 0.2, scenario


def test_noise_generation_is_reproducible_and_scenarios_are_distinct():
    noises = ev.generate_noise_scenarios(seed=89)
    replay = ev.generate_noise_scenarios(seed=89)
    varied = ev.generate_noise_scenarios(seed=90)
    for name in NOISE_SCENARIOS:
        np.testing.assert_array_equal(noises[name], replay[name], err_msg=name)
    assert not np.array_equal(noises["quiet_room_hiss"], varied["quiet_room_hiss"])
    for first, second in combinations(noises, 2):
        assert not np.array_equal(noises[first], noises[second]), (first, second)


def test_noise_generation_respects_alternate_sample_rate_and_short_duration():
    noises = ev.generate_noise_scenarios(sr=8_000, duration_s=0.25)
    assert set(noises) == NOISE_SCENARIOS
    for scenario, pcm in noises.items():
        assert pcm.shape == (2_000,), scenario
        assert np.isfinite(pcm).all() and np.any(pcm != 0.0), scenario


@pytest.mark.parametrize("snr_db", [15, 8, 3])
def test_snr_mix_matches_requested_power_ratio_without_clipping(snr_db):
    speech = np.array([0.06, 0.08, -0.06, -0.08], dtype=np.float32)
    noise = np.array([0.4, -0.4], dtype=np.float32)
    mixed = ev.mix_at_snr(speech, noise, snr_db)
    assert mixed.shape == speech.shape
    added_noise = mixed - speech
    achieved = 10 * np.log10(np.sum(speech**2) / np.sum(added_noise**2))
    assert achieved == pytest.approx(snr_db, abs=1e-5)


def test_snr_mixer_preserves_signal_and_noise_ratio_when_peak_needs_attenuation():
    speech = np.array([0.9, 0.6, 0.0, 0.0], dtype=np.float32)
    noise = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    mixed = ev.mix_at_snr(speech, noise, 3)
    assert 0.0 < np.max(np.abs(mixed)) <= 1.0
    scaled_speech = speech * (mixed[1] / speech[1])
    added_noise = mixed - scaled_speech
    assert added_noise[0] == pytest.approx(added_noise[-1], abs=1e-6)
    achieved = 10 * np.log10(np.sum(scaled_speech**2) / np.sum(added_noise**2))
    assert achieved == pytest.approx(3.0, abs=1e-5)


def _noise_result(rejection=100.0, false_triggers=0.0, hallucinated_chars=0.0):
    return {
        "noise_rejection_rate_pct": rejection,
        "false_triggers_per_min": false_triggers,
        "hallucinated_chars_per_min": hallucinated_chars,
    }


def _speech_result(detection=100.0, content=100.0):
    return {"speech_recall_pct": detection, "content_recall_pct": content, "clip_count": 20}


def test_antioverfit_gate_rejects_perfect_noise_suppression_with_collapsed_speech_recall():
    summaries = {"clean": _speech_result(), "snr_3db": _speech_result(detection=5.0, content=10.0)}
    result = ev.quality_gates(summaries, _noise_result())
    assert result["status"] == "fail"


def test_antioverfit_gate_rejects_excessive_recall_drop_even_above_absolute_floor():
    summaries = {"clean": _speech_result(), "snr_3db": _speech_result(detection=78.0, content=50.0)}
    assert ev.quality_gates(summaries, _noise_result())["status"] == "fail"


def test_antioverfit_gate_checks_noise_and_recognized_content_independently():
    summaries = {"clean": _speech_result(95.0, 60.0), "snr_3db": _speech_result(75.0, 40.0)}
    assert ev.quality_gates(summaries, _noise_result(80.0, 3.0))["status"] == "pass"
    assert ev.quality_gates(summaries, _noise_result(hallucinated_chars=1.0))["status"] == "fail"
    summaries["snr_3db"] = _speech_result(95.0, 10.0)
    assert ev.quality_gates(summaries, _noise_result())["status"] == "fail"


def test_antioverfit_gate_cannot_pass_without_native_models_and_paired_inputs():
    summaries = {"clean": _speech_result(), "snr_3db": _speech_result()}
    assert ev.quality_gates(summaries, _noise_result(), native_asr=False)["status"] == "not_evaluated"
    assert ev.quality_gates(summaries, _noise_result(), dataset_complete=False)["status"] == "not_evaluated"
    assert ev.quality_gates({"clean": _speech_result()}, _noise_result())["status"] == "not_evaluated"


def test_paired_gate_catches_lost_clean_clips_even_when_aggregate_recall_stays_flat():
    extreme = {**_speech_result(95.0, 70.0), "clean_detected_lost_pct": 25.0}
    summaries = {"clean": _speech_result(95.0, 80.0), "snr_3db": extreme}
    report = ev.quality_gates(summaries, _noise_result())
    assert report["status"] == "fail"
    assert report["checks"]["paired_clean_detections_lost_pct"]["value"] == 25.0


def test_noise_rates_count_vad_starts_without_asr_output():
    samples = np.ones(4 * ev.SR, dtype=np.float32) * 0.01
    silent = ev.StreamResult([], [], [], [], 0.5, 5.1, 500, 3.0)
    triggered = ev.StreamResult([], [], [(4_410, 4_550)], [], 0.5, 5.1, 500, 3.0)
    caption = ev.StreamResult([{"source_text": "假的!"}], [], [(800, 900)], [(800, 1300)], 0.5, 5.1, 500, None)
    report = ev._noise_summary([
        ev._noise_case("quiet_room_hiss", samples, silent),
        ev._noise_case("cough_impulse", samples, triggered),
        ev._noise_case("distant_babble", samples, caption),
    ])
    assert report["noise_rejection_rate_pct"] == pytest.approx(100 / 3)
    assert report["false_triggers_per_min"] == 10.0
    assert report["hallucinated_chars_per_min"] == 10.0
    assert report["scenarios"][1]["finalized_endpoints"] == 0


def test_manifest_accepts_legacy_windows_paths_and_mixed_bilingual_annotations(monkeypatch):
    manifest = ev.MANIFEST_PATH
    entries = {"clips": [
        {"id": "old", "dataset": "Public corpus", "lang": "en", "path": r"Z:\old\librispeech_0.wav", "ref": "One."},
        {"id": "mixed", "domain": "meeting", "lang": "mixed", "path": "librispeech_1.wav", "ref": "检查 status",
         "ref_translation": {"en": "Check status."}, "glossary": {"检查": "Check"}},
    ]}
    original_read = Path.read_text

    def read_text(path, *args, **kwargs):
        return json.dumps(entries) if path == manifest else original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    legacy, mixed = ev.load_manifest(manifest)
    assert legacy.path == manifest.parent / "librispeech_0.wav"
    assert (legacy.domain, legacy.translation) == ("Public corpus", None)
    assert (mixed.path, mixed.language, mixed.target_language, mixed.translation) == (
        manifest.parent / "librispeech_1.wav", "mixed", "en", "Check status.",
    )
    assert mixed.glossary == {"检查": "Check"}


@pytest.fixture
def operators():
    name = "app.pipeline.operators"
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        pytest.skip("pipeline operators module is absent")


def test_circular_ring_matches_the_legacy_buffer_sample_for_sample(operators):
    from app.pipeline.orchestrator import AudioRingBuffer

    baseline = AudioRingBuffer(max_samples=7)
    circular = operators.CircularAudioRingBuffer(capacity_samples=7)
    chunks = [
        np.array([0.125, 0.5, -0.25], dtype=np.float64),
        np.array([0.75, 0.375, 1.0, -0.5, -0.875], dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.linspace(-0.75, 0.75, 11, dtype=np.float32),
        np.array([[-0.25, -0.5], [0.25, 0.5]], dtype=np.float32),
    ]
    seen = np.empty(0, dtype=np.float32)
    for chunk in chunks:
        baseline.push(chunk)
        circular.push(chunk)
        seen = np.concatenate((seen, chunk.astype(np.float32).ravel()))
        for limit in (None, 1, 3, 7, 20):
            expected = seen[-7:] if limit is None else seen[-min(limit, 7):]
            actual = circular.snapshot(limit)
            assert actual.dtype == np.float32
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual, baseline.snapshot(limit))
        assert len(circular) == min(7, seen.size)
        assert circular.total_samples == baseline.total_samples == seen.size

    snapshot = circular.snapshot()
    snapshot[-1] = -99.0
    assert circular.snapshot(1).tolist() == [0.5]
    circular.clear()
    assert circular.snapshot().shape == (0,)
    assert len(circular) == circular.total_samples == 0
    circular.push(np.array([0.125], dtype=np.float32))
    assert circular.snapshot().tolist() == [0.125]


def test_aho_corasick_selects_the_longest_match_per_start_without_overlap(operators):
    matcher = operators.AhoCorasickMatcher({"纽约": 1, "纽约时报": 2, "时报": 3})
    text = "纽约时报和时报在纽约"
    matches = matcher.find_longest_non_overlapping(text)
    assert [(match.start, match.end, match.pattern, match.payload) for match in matches] == [
        (0, 4, "纽约时报", 2),
        (5, 7, "时报", 3),
        (8, 10, "纽约", 1),
    ]
    assert [text[match.start:match.end] for match in matches] == ["纽约时报", "时报", "纽约"]


def test_aho_corasick_reports_suffix_matches_and_handles_case_sensitivity(operators):
    patterns = ["he", "she", "hers", "his"]
    matcher = operators.AhoCorasickMatcher(patterns)
    text = "uSHERS he"
    all_matches = {(match.start, match.end, match.pattern) for match in matcher.find_all(text)}
    assert all_matches == {(1, 4, "she"), (2, 4, "he"), (2, 6, "hers"), (7, 9, "he")}
    assert [match.span() for match in matcher.find_longest_non_overlapping(text)] == [(1, 4), (7, 9)]

    case_sensitive = operators.AhoCorasickMatcher(patterns, case_sensitive=True)
    assert [match.span() for match in case_sensitive.find_longest_non_overlapping(text)] == [(7, 9)]
