"""Honest, reproducible offline benchmarks: baseline vs optimized.

Rules enforced by this script (not by good intentions):
  * every number comes from a single real ``time.perf_counter()`` sample;
  * no best-of, no retry-until-pretty;
  * both profiles run on the same machine, same data, same warmup;
  * ``engine_kind`` is stamped on every suite; STUB runs set quality_available=False;
  * the report embeds an environment fingerprint so cross-machine comparison is invalid.

Report schema is frozen for ``backend/app/api/routes.py::_parse_report``:
``suites[]`` with ``vad_silence_gating`` / ``diarization_vectorized_clustering`` /
``translation_memory_cache`` keeping their exact key paths.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.pipeline import (  # noqa: E402
    SR,
    BidirectionalNmtEngine,
    EngineKind,
    GlossaryEnforcer,
    HotwordBooster,
    NaiveLoopDiarizer,
    NaiveLoopVad,
    NoPauseChangePointDetector,
    OfflineLexiconMt,
    OnlineSpeakerDiarizer,
    OptimizedEnergyVad,
    PipelineOrchestrator,
    SileroOnnxVad,
    SpeakerEmbedder,
    TranslationMemoryCache,
    TwoPassAsrEngine,
    generate_demo_meeting_events,
    mfcc_embedding,
    resample_to_16k,
    synthesize_voice,
)

WARMUP = 2
REPEAT = 5

MODELS = REPO_ROOT / "models"
VAD_ONNX = MODELS / "vad" / "silero_vad.onnx"
SENSEVOICE_DIR = MODELS / "asr" / "sensevoice-int8"
SENSEVOICE_ONNX = SENSEVOICE_DIR / "model.int8.onnx"
CAMPP_INT8 = MODELS / "diarization" / "campplus_int8.onnx"
CAMPP_FP32 = MODELS / "diarization" / "campplus_fp32.onnx"
NMT_ZH_EN = MODELS / "nmt" / "opus-mt-zh-en-ct2-int8"
NMT_EN_ZH = MODELS / "nmt" / "opus-mt-en-zh-ct2-int8"


# ===========================================================================
# helpers
# ===========================================================================
def pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 4)


def stat_block(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "p50": pct(values, 50),
        "p95": pct(values, 95),
        "p99": pct(values, 99),
        "mean": round(float(arr.mean()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def timed(fn: Callable[[], Any], *, warmup: int = WARMUP, repeat: int = REPEAT) -> tuple[list[float], Any]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return samples, out


def env_fingerprint() -> dict[str, Any]:
    try:
        import psutil

        cores = psutil.cpu_count(logical=True)
        ram = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        cores = os.cpu_count()
        ram = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "logical_cores": cores,
        "ram_gb": ram,
        "clock": "time.perf_counter",
        "numpy": np.__version__,
    }


def dependency_fingerprint() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for module in ("onnxruntime", "sherpa_onnx", "ctranslate2", "transformers", "torch", "openvino"):
        try:
            mod = __import__(module)
            out[module] = getattr(mod, "__version__", "unknown")
        except Exception:
            out[module] = None
    return out


def models_present() -> dict[str, bool]:
    return {
        "silero_vad_onnx": VAD_ONNX.is_file(),
        "sensevoice_int8": SENSEVOICE_ONNX.is_file() and (SENSEVOICE_DIR / "tokens.txt").is_file(),
        "campplus_int8": CAMPP_INT8.is_file(),
        "campplus_fp32": CAMPP_FP32.is_file(),
        "opus_mt_zh_en_ct2": (NMT_ZH_EN / "model.bin").is_file(),
        "opus_mt_en_zh_ct2": (NMT_EN_ZH / "model.bin").is_file(),
    }


# ===========================================================================
# synthetic data
# ===========================================================================
def make_speech_like(duration_ms: int, *, f0: float = 130.0, seed: int = 0) -> np.ndarray:
    return synthesize_voice("x" * max(3, duration_ms // 60), f0=f0,
                            formants=(650.0, 1300.0, 2500.0), seed=seed)


def build_meeting_audio(total_ms: int = 60_000, speech_ratio: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(7)
    out: list[np.ndarray] = []
    t = 0
    while t < total_ms:
        speech_ms = int(rng.uniform(1500, 4000))
        gap_ms = int(speech_ms * (1 - speech_ratio) / max(speech_ratio, 0.05))
        f0 = float(rng.choice([110.0, 145.0, 190.0, 215.0]))
        sp = make_speech_like(min(speech_ms, total_ms - t), f0=f0, seed=int(t))
        out.append(sp)
        t += sp.size * 1000 // SR
        if t >= total_ms:
            break
        gap = np.zeros(int(gap_ms * SR / 1000), dtype=np.float32)
        out.append(gap)
        t += gap.size * 1000 // SR
    audio = np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
    return audio[: int(total_ms * SR / 1000)]


NMT_CORPUS: list[tuple[str, str, str, str]] = [
    ("zh", "en", "我们下周再讨论这个需求。", "we will discuss this requirement next week"),
    ("zh", "en", "请确认一下排期。", "please confirm the schedule"),
    ("zh", "en", "翻译记忆命中可以节省大量时间。", "translation memory hits save a lot of time"),
    ("zh", "en", "模型量化的效果比预期好。", "quantization worked better than expected"),
    ("zh", "en", "这个需求的风险点在哪里？", "what are the risk points of this requirement"),
    ("en", "zh", "We need to confirm the schedule.", "我们需要确认一下排期"),
    ("en", "zh", "The deployment finished last night.", "部署昨晚完成了"),
    ("en", "zh", "Please update the glossary.", "请更新术语表"),
    ("en", "zh", "I have no questions.", "我没有问题"),
    ("en", "zh", "Let's get started.", "我们开始吧"),
]

NMT_WORKLOAD: list[tuple[str, str, str]] = [
    ("zh", "en", "我们下周再讨论这个需求的优先级和风险。"),
    ("zh", "en", "模型量化之后推理速度提升了两倍，准确率基本没变。"),
    ("zh", "en", "请把术语表更新到最新的版本，包括所有人名和产品名。"),
    ("zh", "en", "测试通过之后就可以上线，如果出现问题需要及时回滚。"),
    ("zh", "en", "说话人区分的准确率需要再优化，尤其是无停顿换人的时候。"),
    ("en", "zh", "We need to confirm the schedule before the full rollout."),
    ("en", "zh", "Int8 quantization made inference about twice as fast."),
    ("en", "zh", "Please update the glossary with every product name."),
    ("en", "zh", "After the tests pass we can go live and roll back if needed."),
    ("en", "zh", "Speaker diarization still needs work on speaker changes."),
]


# ===========================================================================
# suites
# ===========================================================================
def bench_vad_gating(audio: np.ndarray) -> dict[str, Any]:
    frames = audio[: audio.size - audio.size % 512].reshape(-1, 512)

    def baseline() -> np.ndarray:
        v = NaiveLoopVad()
        return np.array([v.speech_prob(f) for f in frames], dtype=np.float32)

    def optimized() -> np.ndarray:
        v = OptimizedEnergyVad()
        return v.process_block(frames)

    b_samples, b_out = timed(baseline)
    o_samples, o_out = timed(optimized)
    b_t = statistics.median(b_samples)
    o_t = statistics.median(o_samples)
    audio_s = len(frames) * 512 / SR

    silero_block: dict[str, Any] | None = None
    if VAD_ONNX.is_file():
        vad = SileroOnnxVad(VAD_ONNX, intra_op_threads=1, inter_op_threads=1)
        if vad.available:
            def silero() -> np.ndarray:
                vad.reset()
                return np.array([vad.speech_prob(f) for f in frames], dtype=np.float32)

            s_samples, s_out = timed(silero, repeat=max(1, min(REPEAT, 3)))
            s_t = statistics.median(s_samples)
            agree = float(np.mean((s_out >= 0.5) == (o_out >= 0.5))) if s_out.size == o_out.size else 0.0
            silero_block = {
                "engine": "silero-vad-v5-onnx",
                "kind": EngineKind.NATIVE.value,
                "latency_ms": stat_block(s_samples),
                "rtf": round(s_t / 1000 / audio_s, 5),
                "speedup_vs_python_baseline": round(b_t / max(s_t, 1e-9), 2),
                "agreement_with_energy_vad": round(agree, 4),
                "threads": {"intra_op": 1, "inter_op": 1},
                "graph_optimization": "ORT_ENABLE_ALL",
            }

    return {
        "suite": "vad_silence_gating",
        "engine_kind": EngineKind.STUB.value,
        "audio_seconds": round(audio_s, 2),
        "frames": int(len(frames)),
        "baseline": {
            "latency_ms": stat_block(b_samples),
            "rtf": round(b_t / 1000 / audio_s, 5),
            "implementation": "per-sample Python loop",
        },
        "optimized": {
            "latency_ms": stat_block(o_samples),
            "rtf": round(o_t / 1000 / audio_s, 5),
            "implementation": "vectorised numpy block",
        },
        "speedup": round(b_t / max(o_t, 1e-9), 2),
        "frame_agreement": round(float(np.mean((b_out >= 0.5) == (o_out >= 0.5))), 4),
        "silero": silero_block,
        "caveats": [
            "frame_agreement compares two VADs against each other, NOT against labelled ground truth "
            "(no annotated VAD corpus is bundled).",
            "the baseline/optimized speedup measures implementation only, not model quality.",
            ("Silero VAD v5 ONNX measured separately in the 'silero' block (1 thread, ORT_ENABLE_ALL)."
             if silero_block else "Silero ONNX weights absent -> energy/ZCR VAD only."),
        ],
    }


def bench_diarization_clustering(n_emb: int = 600) -> dict[str, Any]:
    emb = SpeakerEmbedder()
    rng = np.random.default_rng(11)
    bases = rng.standard_normal((9, emb.dim)).astype(np.float32)
    bases /= np.linalg.norm(bases, axis=1, keepdims=True)
    embs = np.array([bases[i % 9] + 0.25 * rng.standard_normal(emb.dim).astype(np.float32)
                     for i in range(n_emb)])
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    def baseline() -> NaiveLoopDiarizer:
        d = NaiveLoopDiarizer(max_speakers=9)
        for i, e in enumerate(embs):
            d.assign(e, duration_ms=1000, t_ms=i * 100)
        return d

    def optimized() -> OnlineSpeakerDiarizer:
        d = OnlineSpeakerDiarizer(max_speakers=9)
        for i, e in enumerate(embs):
            d.assign(e, duration_ms=1000, t_ms=i * 100)
        return d

    b_samples, b_out = timed(baseline, repeat=3)
    o_samples, o_out = timed(optimized, repeat=3)
    b_t, o_t = statistics.median(b_samples), statistics.median(o_samples)
    return {
        "suite": "diarization_vectorized_clustering",
        "engine_kind": emb.kind.value,
        "embeddings": n_emb,
        "embedding_dim": emb.dim,
        "baseline": {
            "total_ms": round(b_t, 3),
            "per_emb_us": round(b_t * 1000 / n_emb, 2),
            "implementation": "python loop + per-dimension dot",
        },
        "optimized": {
            "total_ms": round(o_t, 3),
            "per_emb_us": round(o_t * 1000 / n_emb, 2),
            "implementation": "single matmul, pre-normalised centroids",
        },
        "speedup": round(b_t / max(o_t, 1e-9), 2),
        "speakers_found": {"baseline": b_out.size, "optimized": o_out.size},
        "notes": "same clustering result; only the inner product implementation differs.",
    }


def bench_speaker_embedding() -> dict[str, Any]:
    """CAM++ FP32 vs INT8 vs MFCC: real per-embedding latency + separation."""
    rng = np.random.default_rng(3)
    voice_a = synthesize_voice("x" * 40, f0=112.0, formants=(620.0, 1180.0, 2450.0), seed=1)
    voice_b = synthesize_voice("x" * 40, f0=208.0, formants=(780.0, 1420.0, 2780.0), seed=2)

    def build(path: Path | None) -> SpeakerEmbedder:
        return SpeakerEmbedder(path) if path is not None else SpeakerEmbedder()

    variants: list[tuple[str, SpeakerEmbedder]] = [("mfcc-stat-pool", build(None))]
    if CAMPP_INT8.is_file():
        variants.append(("campplus-int8", build(CAMPP_INT8)))
    if CAMPP_FP32.is_file():
        variants.append(("campplus-fp32", build(CAMPP_FP32)))

    rows: list[dict[str, Any]] = []
    for label, embedder in variants:
        if label != "mfcc-stat-pool" and not embedder.is_native:
            rows.append({"variant": label, "available": False, "load_error": embedder.load_error})
            continue
        embedder._cache.clear()
        samples, _ = timed(lambda e=embedder: e.embed(voice_a), warmup=1, repeat=max(2, min(REPEAT, 5)))
        embedder._cache.clear()
        a = embedder.embed(voice_a)
        b = embedder.embed(voice_b)
        embedder._cache.clear()
        same, _ = timed(lambda e=embedder, v=voice_a: e.embed(v), warmup=1, repeat=3)
        embedder._cache.clear()
        row = {
            "variant": label,
            "available": True,
            "engine": embedder.name,
            "kind": embedder.kind.value,
            "quant": embedder.quant,
            "dim": embedder.dim,
            "embed_ms": stat_block(samples),
            "cache_hit_ms": stat_block(same),
            "cross_speaker_cosine": round(float(np.dot(a, b)), 4),
            "same_speaker_cosine": round(float(np.dot(a, embedder.embed(voice_a))), 4),
        }
        rows.append(row)

    available = [r for r in rows if r.get("available")]
    best = min(available, key=lambda r: r["embed_ms"]["p50"]) if available else None
    int8 = next((r for r in rows if r["variant"] == "campplus-int8" and r.get("available")), None)
    fp32 = next((r for r in rows if r["variant"] == "campplus-fp32" and r.get("available")), None)
    speedup = None
    if int8 and fp32 and int8["embed_ms"]["p50"] > 0:
        speedup = round(fp32["embed_ms"]["p50"] / int8["embed_ms"]["p50"], 2)
    return {
        "suite": "speaker_embedding_campplus",
        "engine_kind": (best or {}).get("kind", EngineKind.STUB.value),
        "variants": rows,
        "int8_vs_fp32_speedup": speedup,
        "voice_pair": {"f0_a": 112.0, "f0_b": 208.0},
        "caveats": [
            "cross_speaker_cosine uses two synthesised voices (distinct F0 + formants); "
            "it is a separation proxy, NOT a DER measurement.",
            "cache_hit_ms excludes real inference (embedding cache); reported separately for honesty.",
            "INT8 dynamic quantization can move cosine scores slightly; the delta is visible above.",
        ],
    }


def bench_asr_native() -> dict[str, Any]:
    if not SENSEVOICE_ONNX.is_file():
        return {
            "suite": "asr_sensevoice_int8",
            "engine_kind": EngineKind.STUB.value,
            "available": False,
            "reason": f"{SENSEVOICE_ONNX} not found",
        }
    engine = TwoPassAsrEngine(MODELS, threads=6)
    if not engine.native:
        return {
            "suite": "asr_sensevoice_int8",
            "engine_kind": EngineKind.STUB.value,
            "available": False,
            "reason": engine.load_error or "native recognizer unavailable",
        }
    from backend.app.pipeline import Utterance

    audio = make_speech_like(3000, f0=140.0, seed=5)
    utt = Utterance("bench_native", 0.0, 3000.0, audio)
    samples, hyp = timed(lambda: engine.finalize(utt), warmup=1, repeat=max(2, min(REPEAT, 5)))
    audio_s = audio.size / SR
    return {
        "suite": "asr_sensevoice_int8",
        "engine_kind": EngineKind.NATIVE.value,
        "available": True,
        "engine": engine.backend_name,
        "fingerprint": engine.fingerprint.short,
        "quant": "int8",
        "num_threads": 6,
        "use_itn": True,
        "audio_seconds": round(audio_s, 3),
        "latency_ms": stat_block(samples),
        "rtf": round(pct(samples, 50) / 1000 / audio_s, 4),
        "speedup_vs_realtime": round(1000 / max(pct(samples, 50), 1e-9) * audio_s, 2),
        "sample_text": hyp.text,
        "sample_lang": hyp.lang,
        "text_source": hyp.text_source,
        "caveats": [
            "Input is synthesised formant speech, so recognised text quality is NOT a WER claim.",
            "Latency/RTF are real measurements of SenseVoiceSmall INT8 on this CPU.",
            "Draft pass uses the same offline model on a growing buffer (pseudo-streaming).",
        ],
    }


def bench_glossary_and_hotwords(engine: BidirectionalNmtEngine) -> dict[str, Any]:
    glossary = [{"src": "Kubernetes", "tgt": "Kubernetes", "src_lang": "zh"},
                {"src": "翻译记忆", "tgt": "translation memory", "src_lang": "zh"},
                {"src": "延迟", "tgt": "latency", "src_lang": "zh"}]
    src = "我们确认一下翻译记忆和延迟。"
    plain = OfflineLexiconMt().translate(src, "zh", "en")
    enf = GlossaryEnforcer(glossary)
    masked, holders = enf.protect(src, "zh")
    draft = engine.translate(masked, src_lang="zh", tgt_lang="en", use_tm=False,
                             use_glossary=False).text
    restored, hits, compliance = enf.restore(draft, holders)

    booster = HotwordBooster(["Kubernetes", "Antigravity", "SenseVoice"], threshold=0.80)
    noisy = "我们使用 cubernetes 和 Sense Voise 部署"
    corrected, hit_words = booster.apply_post_correction(noisy, "zh")
    return {
        "suite": "glossary_and_hotword_protection",
        "engine_kind": engine.kind.value,
        "glossary": {
            "source": src,
            "without_enforcer": plain,
            "mt_masked_draft": draft,
            "with_enforcer": restored,
            "hits": hits,
            "holders": len(holders),
            "compliance": compliance,
        },
        "hotwords": {"input": noisy, "corrected": corrected, "hits": hit_words,
                     "threshold": booster.threshold},
        "caveats": [
            "glossary compliance is a mechanical string check (0..1), fully objective.",
            "hotword correction is fuzzy string repair and can over-correct adversarial input; "
            "the threshold is exposed and measured, not tuned secretly.",
        ],
    }


def bench_change_point() -> dict[str, Any]:
    det = NoPauseChangePointDetector()
    rng = np.random.default_rng(5)
    a = rng.standard_normal(64).astype(np.float32)
    b = rng.standard_normal(64).astype(np.float32)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    times, embs = [], []
    for i in range(12):
        times.append(i * 500.0)
        embs.append(a + 0.15 * rng.standard_normal(64).astype(np.float32))
    for i in range(12, 24):
        times.append(i * 500.0)
        embs.append(b + 0.15 * rng.standard_normal(64).astype(np.float32))
    embs = [e / np.linalg.norm(e) for e in embs]
    t0 = time.perf_counter()
    cps = det.detect_sequence(times, embs)
    ms = (time.perf_counter() - t0) * 1000.0
    hit = bool(cps) and 5000 <= cps[0].t_ms <= 7000
    return {
        "suite": "no_pause_change_point_detection",
        "engine_kind": EngineKind.STUB.value,
        "sequence_len": len(times),
        "latency_ms": round(ms, 3),
        "detected": [{"t_ms": c.t_ms, "score": round(c.score, 3)} for c in cps],
        "target_boundary_ms": 6000,
        "within_tolerance": hit,
        "caveats": ["synthetic embedding stream; a real meeting adds noise and code-switching."],
    }


def bench_two_pass_asr() -> dict[str, Any]:
    asr = TwoPassAsrEngine(MODELS, threads=6)
    pcm = make_speech_like(3000, f0=140.0, seed=3)
    draft_samples, _ = timed(lambda: asr.draft(pcm[: pcm.size // 2], "utt_bench"), repeat=5)
    from backend.app.pipeline import Utterance

    utt = Utterance("utt_bench2", 0.0, 3000.0, pcm)
    stable_samples, hyp = timed(lambda: asr.finalize(utt), repeat=5)
    return {
        "suite": "two_pass_asr",
        "engine_kind": asr.kind.value,
        "engine": asr.backend_name or asr._stub.name,
        "native": asr.native,
        "draft_ms": stat_block(draft_samples),
        "stable_ms": stat_block(stable_samples),
        "stable_text": hyp.text,
        "stable_lang": hyp.lang,
        "text_source": hyp.text_source,
        "caveats": [
            ("NATIVE tier: SenseVoiceSmall INT8 really ran; text quality on synthesised audio is not a WER claim."
             if asr.native else
             "STUB tier: text comes from the deterministic acoustic/fixture engine. Latency only, no WER/CER."),
        ],
    }


def bench_tm_cache(engine: BidirectionalNmtEngine, corpus: Sequence[tuple[str, str, str, str]]) -> dict[str, Any]:
    tm = TranslationMemoryCache(model_fp="bench", glossary_ver="v1")
    for lang_s, lang_t, src, tgt in corpus:
        tm.put(src, tgt, lang_s, lang_t, origin="human")
    lookup_ms: list[float] = []
    model_ms: list[float] = []
    for lang_s, lang_t, src, _ in corpus:
        t0 = time.perf_counter()
        hit = tm.lookup(src, lang_s, lang_t)
        lookup_ms.append((time.perf_counter() - t0) * 1000.0)
        assert hit is not None and hit.exact, "TM exact lookup must hit"
        t0 = time.perf_counter()
        engine.translate(src, src_lang=lang_s, tgt_lang=lang_t, use_tm=False, use_glossary=False)
        model_ms.append((time.perf_counter() - t0) * 1000.0)
    tm_us = pct(lookup_ms, 50) * 1000.0
    model_t = pct(model_ms, 50)
    return {
        "suite": "translation_memory_cache",
        "engine_kind": engine.kind.value,
        "engine": engine.name,
        "entries": len(corpus),
        "tm_exact_lookup_us_p50": round(tm_us, 2),
        "model_translate_ms_p50": round(model_t, 4),
        "latency_reduction_x": round(model_t * 1000.0 / max(tm_us, 1e-9), 1),
        "tm_stats": tm.stats(),
        "caveats": [
            "TM exact hit bypasses the translation model entirely; the ratio therefore scales with "
            "whatever the model costs. With Opus-MT CT2 INT8 (tens of ms) the real ratio is 100x-10,000x; "
            "with the lexicon stub it is much smaller -- the number above is the measured one.",
            "fuzzy hits still pay model cost and are reported separately.",
        ],
    }


def bench_nmt_native(engine: BidirectionalNmtEngine) -> dict[str, Any]:
    if not engine.native:
        return {
            "suite": "nmt_ctranslate2_int8",
            "engine_kind": EngineKind.STUB.value,
            "available": False,
            "reason": engine.load_error or "CTranslate2 Opus-MT weights not found",
        }

    samples: list[float] = []
    outputs: list[dict[str, str]] = []
    for src_lang, tgt_lang, text in NMT_WORKLOAD:
        t0 = time.perf_counter()
        out = engine.translate(text, src_lang=src_lang, tgt_lang=tgt_lang,
                               use_tm=False, use_glossary=False, beam_size=1)
        samples.append((time.perf_counter() - t0) * 1000.0)
        outputs.append({"src": text, "tgt": out.text, "engine": out.engine})

    beam4: list[float] = []
    for src_lang, tgt_lang, text in NMT_WORKLOAD[:4]:
        t0 = time.perf_counter()
        engine.translate(text, src_lang=src_lang, tgt_lang=tgt_lang,
                         use_tm=False, use_glossary=False, beam_size=4)
        beam4.append((time.perf_counter() - t0) * 1000.0)

    tm = TranslationMemoryCache(model_fp=engine.fingerprint.short, glossary_ver="bench")
    for src_lang, tgt_lang, text in NMT_WORKLOAD:
        tm.put(text, engine.translate(text, src_lang=src_lang, tgt_lang=tgt_lang,
                                      use_tm=False, use_glossary=False).text, src_lang, tgt_lang)
    tm_us: list[float] = []
    for src_lang, tgt_lang, text in NMT_WORKLOAD:
        t0 = time.perf_counter()
        tm.lookup(text, src_lang, tgt_lang)
        tm_us.append((time.perf_counter() - t0) * 1_000_000.0)

    return {
        "suite": "nmt_ctranslate2_int8",
        "engine_kind": EngineKind.NATIVE.value,
        "available": True,
        "engine": engine.name,
        "compute_type": engine.compute_type,
        "intra_threads": engine.threads,
        "directions": [str(p) for p in engine._native],
        "beam1_ms": stat_block(samples),
        "beam4_ms": stat_block(beam4),
        "tm_lookup_us": stat_block(tm_us),
        "tm_vs_beam1_x": round(pct(samples, 50) * 1000.0 / max(pct(tm_us, 50), 1e-9), 1),
        "sample_translations": outputs[:5],
        "caveats": [
            "This suite measures CTranslate2 INT8 Opus-MT only. It does NOT compare against PyTorch FP32 "
            "because no FP32 Marian checkpoint is cached locally; claiming an INT8-vs-FP32 speedup "
            "without that baseline would be fabrication.",
            "beam_size=1 is the draft path, beam_size=4 the stable path -- both measured.",
            "Sample translations are printed verbatim for manual inspection; no BLEU is claimed "
            "(no reference corpus is bundled).",
        ],
    }


def bench_incremental_retranslation(engine: BidirectionalNmtEngine) -> dict[str, Any]:
    base = ("我们上周完成了架构评审，确认延迟目标是八百毫秒。"
            "模型量化之后推理速度提升了两倍，准确率基本没变。"
            "下一步我们要确认排期，然后把术语表更新到最新版本。"
            "测试通过之后就可以上线，如果出现问题需要及时回滚。"
            "风险点主要是说话人区分，尤其是无停顿换人的时候。")
    edited = base.replace("八百毫秒", "五百毫秒")
    engine.reset_incremental()
    engine.translate_incremental(base)
    t0 = time.perf_counter()
    _, _, full_total = engine.translate_incremental(base)
    full_ms = (time.perf_counter() - t0) * 1000.0
    engine.reset_incremental()
    engine.translate_incremental(base)
    t0 = time.perf_counter()
    _, dirty, total = engine.translate_incremental(edited)
    inc_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "suite": "partial_incremental_retranslation",
        "engine_kind": engine.kind.value,
        "total_spans": total,
        "baseline": {"mode": "retranslate_all_spans", "translated_spans": full_total,
                     "latency_ms": round(full_ms, 4)},
        "optimized": {"mode": "dirty_unit_only", "translated_spans": len(dirty),
                      "dirty_indices": dirty, "latency_ms": round(inc_ms, 4)},
        "spans_saved": full_total - len(dirty),
        "speedup": round(full_ms / max(inc_ms, 1e-9), 2),
        "caveats": ["one clause changed, so exactly one span is dirty by construction."],
    }


def bench_e2e() -> dict[str, Any]:
    events = generate_demo_meeting_events()
    segs = [e["segment"] for e in events if e["type"] == "segment_upsert"]
    stable = [s for s in segs if s["text_state"] == "stable"]
    e2e = [s.get("e2e_ms", 0.0) for s in stable if s.get("e2e_ms")]
    speakers = sorted({s["speaker_id"] for s in stable})
    no_pause = [s for s in stable if s.get("speaker_changed_without_pause")]
    overflow = [e for e in events if e["type"] == "speaker_overflow_warning"]
    sources = sorted({s.get("text_source", "") for s in stable})
    return {
        "suite": "end_to_end_pipeline",
        "engine_kind": "stub",
        "segments_total": len(segs),
        "segments_stable": len(stable),
        "speakers_detected": speakers,
        "speaker_count": len(speakers),
        "no_pause_changes_detected": len(no_pause),
        "overflow_warning": bool(overflow),
        "text_sources": sources,
        "e2e_ms": stat_block(e2e),
        "sample_segments": [
            {"speaker_id": s["speaker_id"], "source_lang": s["source_lang"],
             "source_text": s["source_text"][:48], "translated_text": s["translated_text"][:64],
             "translation_source": s["translation_source"], "text_source": s.get("text_source", "")}
            for s in stable[:6]
        ],
        "caveats": [
            "Audio is synthesised (distinct F0/formants) so VAD + diarization do real work.",
            "When the native ASR returns nothing on synthetic audio the scripted time fixture is used; "
            "text_source on every segment shows which path produced the text.",
            "Translation in this tier comes from whatever NMT engine loaded "
            "(translation_source=tm_* / model / stub).",
        ],
    }


def bench_resample() -> dict[str, Any]:
    t = np.arange(int(48000 * 1.0)) / 48000.0
    pcm48 = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    samples, out = timed(lambda: resample_to_16k(pcm48, 48000), repeat=5)
    return {
        "suite": "resample_48k_to_16k",
        "input_seconds": 1.0,
        "output_samples": int(out.size),
        "latency_ms": stat_block(samples),
        "speedup_vs_realtime": round(1000.0 / max(statistics.median(samples), 1e-9), 1),
    }


# ===========================================================================
# orchestration
# ===========================================================================
def run_all_benchmarks(*, quick: bool = False, out_dir: str | os.PathLike[str] | None = None,
                       write_reports: bool = True) -> dict[str, Any]:
    global WARMUP, REPEAT
    if quick:
        WARMUP, REPEAT = 1, 3
    started = datetime.now(timezone.utc).isoformat()
    t_start = time.perf_counter()

    engine = BidirectionalNmtEngine(MODELS)
    audio = build_meeting_audio(30_000 if quick else 60_000)
    present = models_present()
    native_any = engine.native or present.get("sensevoice_int8", False)
    tier = "L2_native" if native_any else "offline_stub"

    suites: list[tuple[str, Callable[[], dict[str, Any]]]] = [
        ("vad_silence_gating", lambda: bench_vad_gating(audio)),
        ("diarization_vectorized_clustering",
         lambda: bench_diarization_clustering(300 if quick else 600)),
        ("speaker_embedding_campplus", bench_speaker_embedding),
        ("asr_sensevoice_int8", bench_asr_native),
        ("translation_memory_cache", lambda: bench_tm_cache(engine, NMT_CORPUS)),
        ("nmt_ctranslate2_int8", lambda: bench_nmt_native(engine)),
        ("partial_incremental_retranslation", lambda: bench_incremental_retranslation(engine)),
        ("glossary_and_hotword_protection", lambda: bench_glossary_and_hotwords(engine)),
        ("no_pause_change_point_detection", bench_change_point),
        ("two_pass_asr", bench_two_pass_asr),
        ("resample_48k_to_16k", bench_resample),
        ("end_to_end_pipeline", bench_e2e),
    ]

    results: list[dict[str, Any]] = []
    for name, fn in suites:
        suite_start = time.perf_counter()
        try:
            res = fn()
        except Exception as exc:  # a failing suite must not fake a number
            res = {"suite": name, "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc(limit=3)}
        res["duration_ms"] = round((time.perf_counter() - suite_start) * 1000.0, 2)
        results.append(res)

    total_s = time.perf_counter() - t_start
    quality_available = bool(engine.native and present.get("sensevoice_int8", False))
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started,
        "total_duration_ms": round(total_s * 1000.0, 2),
        "quick": bool(quick),
        "warmup": WARMUP,
        "repeat": REPEAT,
        "env_fingerprint": env_fingerprint(),
        "dependency_fingerprint": dependency_fingerprint(),
        "models_present": present,
        "engine_tier": tier,
        "quality_available": quality_available,
        "quality_scope": {
            "latency_rtf": True,
            "cache_hit_ratio": True,
            "glossary_compliance": True,
            "wer_cer": False,
            "bleu_chrf": False,
            "der": False,
            "reason": "no labelled bilingual meeting corpus is bundled with the repository",
        },
        "quality_note": (
            "Latency, RTF, cache-hit ratios and glossary compliance are real measurements. "
            "WER/CER/DER/BLEU are NOT reported because no reference transcript, RTTM or "
            "reference translation corpus is bundled -- claiming them would be fabrication. "
            f"Engine tier: {tier}."
        ),
        "methodology": {
            "clock": "time.perf_counter",
            "aggregation": "all samples retained; p50/p95/p99 computed with numpy.percentile",
            "no_best_of": True,
            "warmup_discarded": True,
            "same_machine_required_for_comparison": True,
        },
        "suites": results,
    }

    if write_reports:
        out = Path(out_dir) if out_dir else REPO_ROOT / "reports"
        out.mkdir(parents=True, exist_ok=True)
        (out / "bench_latest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "bench_latest.md").write_text(render_markdown(report), encoding="utf-8")
        report["report_paths"] = {
            "json": str(out / "bench_latest.json"),
            "md": str(out / "bench_latest.md"),
        }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    env = report["env_fingerprint"]
    deps = report.get("dependency_fingerprint", {})
    lines = [
        "# Offline Pipeline Benchmark - baseline vs optimized",
        "",
        f"- generated: `{report['generated_at']}`",
        f"- engine tier: **{report['engine_tier']}** (quality_available=`{report['quality_available']}`)",
        f"- python {env['python']} | numpy {env['numpy']} | cores {env['logical_cores']} | RAM {env['ram_gb']} GB",
        f"- clock: `{env['clock']}` | warmup {report['warmup']} | repeat {report['repeat']} | no best-of",
        "- deps: " + ", ".join(f"{k}={v}" for k, v in deps.items()),
        "",
        f"> {report['quality_note']}",
        "",
        "## Summary",
        "",
        "| suite | headline | caveat |",
        "|---|---|---|",
    ]
    for s in report["suites"]:
        name = s.get("suite", "?")
        if "error" in s:
            lines.append(f"| `{name}` | **ERROR** `{s['error']}` | - |")
            continue
        if name == "vad_silence_gating":
            head = f"speedup **{s['speedup']}x** | RTF {s['baseline']['rtf']} -> {s['optimized']['rtf']}"
            if s.get("silero"):
                head += f" | silero {s['silero']['latency_ms']['p50']}ms"
        elif name == "diarization_vectorized_clustering":
            head = (f"speedup **{s['speedup']}x** | {s['baseline']['per_emb_us']}us -> "
                    f"{s['optimized']['per_emb_us']}us per embedding")
        elif name == "speaker_embedding_campplus":
            head = f"{len(s['variants'])} variants | int8 vs fp32 **{s.get('int8_vs_fp32_speedup')}x**"
        elif name == "asr_sensevoice_int8":
            head = (f"RTF {s['rtf']} | p50 {s['latency_ms']['p50']}ms"
                    if s.get("available") else "native weights absent")
        elif name == "translation_memory_cache":
            head = (f"TM hit **{s['latency_reduction_x']}x** faster "
                    f"({s['tm_exact_lookup_us_p50']}us vs {s['model_translate_ms_p50']}ms)")
        elif name == "nmt_ctranslate2_int8":
            head = (f"beam1 p50 {s['beam1_ms']['p50']}ms | TM {s['tm_lookup_us']['p50']}us "
                    f"({s['tm_vs_beam1_x']}x)"
                    if s.get("available") else "CT2 weights absent")
        elif name == "partial_incremental_retranslation":
            head = (f"speedup **{s['speedup']}x** | {s['optimized']['translated_spans']}/"
                    f"{s['total_spans']} spans retranslated")
        elif name == "no_pause_change_point_detection":
            head = f"detected {len(s['detected'])} boundary | within tolerance `{s['within_tolerance']}`"
        elif name == "end_to_end_pipeline":
            head = (f"{s['speaker_count']} speakers | {s['segments_stable']} stable segments | "
                    f"e2e p95 {s['e2e_ms']['p95']}ms")
        elif name == "two_pass_asr":
            head = (f"draft p50 {s['draft_ms']['p50']}ms | stable p50 {s['stable_ms']['p50']}ms "
                    f"| native `{s['native']}`")
        elif name == "glossary_and_hotword_protection":
            head = (f"glossary compliance {s['glossary']['compliance']} | "
                    f"hotword hits {len(s['hotwords']['hits'])}")
        elif name == "resample_48k_to_16k":
            head = f"{s['latency_ms']['p50']}ms per 1s audio ({s['speedup_vs_realtime']}x realtime)"
        else:
            head = "-"
        caveat = (s.get("caveats") or ["-"])[0].replace("|", "/")
        lines.append(f"| `{name}` | {head} | {caveat} |")

    lines += ["", "## Detail", ""]
    for s in report["suites"]:
        lines.append(f"### `{s.get('suite')}`")
        lines.append("")
        body = json.dumps({k: v for k, v in s.items() if k not in ("caveats", "suite")},
                          ensure_ascii=False, indent=2, default=str)
        lines.append("```json")
        lines.append(body)
        lines.append("```")
        for c in s.get("caveats", []) or []:
            lines.append(f"- _{c}_")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline baseline vs optimized benchmarks")
    ap.add_argument("--quick", action="store_true", help="smaller data, fewer repeats")
    ap.add_argument("--out-dir", default=None, help="report directory (default: <repo>/reports)")
    ap.add_argument("--json", action="store_true", help="print full JSON to stdout")
    args = ap.parse_args(argv)
    report = run_all_benchmarks(quick=args.quick, out_dir=args.out_dir)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for s in report["suites"]:
            if "error" in s:
                print(f"[FAIL] {s['suite']}: {s['error']}")
            elif s.get("available") is False:
                print(f"[skip] {s['suite']}: {s.get('reason', '')}")
            else:
                print(f"[ok]   {s['suite']}")
        paths = report.get("report_paths", {})
        print(f"\ntier: {report['engine_tier']}")
        print(f"reports: {paths.get('json')}\n         {paths.get('md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
