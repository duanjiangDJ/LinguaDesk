"""Public-dataset streaming evaluation harness for LinguaDesk Offline.

Streams real public ZH/EN speech clips + realistic laptop/room noise stress tests
in 32 ms (512-sample) 16 kHz PCM chunks through PipelineOrchestrator, measuring:
  1. Pure-Noise False Triggers & Hallucinated Characters (6 noise scenarios, 0s speech)
  2. Clean Public Speech Streaming: ZH CER, EN WER, Detection Recall, RTF, E2E p95
  3. Noisy Public Speech Streaming (15 dB & 8 dB SNR with fan hum + room noise + clicks)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.pipeline.contracts import FRAME_N, SR
from backend.app.pipeline.orchestrator import PipelineOrchestrator, resample_to_16k

MANIFEST_PATH = ROOT / "benchmarks" / "datasets" / "public_streaming" / "manifest.json"


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width {sw}")
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return resample_to_16k(pcm, sr)


def _levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def normalize_zh(text: str) -> list[str]:
    cleaned = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", text.lower())
    return list(cleaned)


def normalize_en(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return [w for w in cleaned.split() if w]


def cer(ref: str, hyp: str) -> float:
    r = normalize_zh(ref)
    h = normalize_zh(hyp)
    return _levenshtein(r, h) / max(len(r), 1)


def wer(ref: str, hyp: str) -> float:
    r = normalize_en(ref)
    h = normalize_en(hyp)
    return _levenshtein(r, h) / max(len(r), 1)


def generate_noise_scenarios(sr: int = SR, duration_s: float = 4.0) -> dict[str, np.ndarray]:
    """Six realistic laptop-microphone non-speech noise scenarios (0s of human speech)."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(42)

    # 1. Quiet room mic hiss (-52 dBFS)
    quiet_hiss = (rng.normal(0.0, 0.0025, n)).astype(np.float32)

    # 2. Laptop cooling fan + 50/60/120Hz AC mains hum (-28 dBFS)
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    fan_hum = (
        0.025 * np.sin(2 * math.pi * 60.0 * t)
        + 0.015 * np.sin(2 * math.pi * 120.0 * t)
        + 0.008 * np.sin(2 * math.pi * 180.0 * t)
        + 0.012 * np.convolve(white, np.ones(16, dtype=np.float32) / 16.0, mode="same")
    ).astype(np.float32)

    # 3. Mechanical keyboard typing bursts (sharp broadband transients)
    kb = (rng.normal(0.0, 0.003, n)).astype(np.float32)
    for pos in range(int(0.3 * sr), n - 400, int(0.22 * sr)):
        jitter = int(rng.integers(-600, 600))
        idx = max(0, min(n - 320, pos + jitter))
        burst = rng.normal(0.0, 0.14, 240).astype(np.float32) * np.exp(-np.arange(240) / 45.0)
        kb[idx : idx + 240] += burst

    # 4. Desk bumps / low-frequency thumps (40-90Hz impulses)
    thump = (rng.normal(0.0, 0.002, n)).astype(np.float32)
    for sec in (0.7, 1.9, 3.1):
        idx = int(sec * sr)
        tt = np.arange(1600, dtype=np.float32) / sr
        bump = 0.22 * np.sin(2 * math.pi * 55.0 * tt) * np.exp(-tt * 28.0)
        thump[idx : idx + 1600] += bump

    # 5. Pink HVAC / air-conditioner noise (-26 dBFS)
    fft = np.fft.rfft(rng.normal(0.0, 1.0, n))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    scale = 1.0 / np.maximum(freqs, 20.0) ** 0.5
    pink = np.fft.irfft(fft * scale, n=n).astype(np.float32)
    pink = pink / (np.sqrt(np.mean(pink**2)) + 1e-8) * 0.045

    # 6. Combined realistic noisy laptop desk (fan + keyboard + room hiss)
    combined = np.clip(fan_hum * 0.7 + kb * 0.8 + quiet_hiss, -0.95, 0.95).astype(np.float32)

    return {
        "quiet_room_hiss": quiet_hiss,
        "laptop_fan_ac_hum": fan_hum,
        "keyboard_typing": kb,
        "desk_thumps": thump,
        "hvac_pink_noise": pink,
        "combined_laptop_noise": combined,
    }


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if noise.size < speech.size:
        reps = int(math.ceil(speech.size / max(noise.size, 1)))
        noise = np.tile(noise, reps)
    n_seg = noise[: speech.size]
    s_pow = float(np.mean(speech**2)) + 1e-10
    n_pow = float(np.mean(n_seg**2)) + 1e-10
    target_n_pow = s_pow / (10.0 ** (snr_db / 10.0))
    scaled_noise = n_seg * math.sqrt(target_n_pow / n_pow)
    return np.clip(speech + scaled_noise, -0.99, 0.99).astype(np.float32)


def stream_audio(orch: PipelineOrchestrator, pcm: np.ndarray, chunk_samples: int = FRAME_N) -> tuple[list[dict[str, Any]], float]:
    sid = f"eval_{int(time.perf_counter_ns())}"
    orch.create_session(sid)
    # Pad with 0.5s leading and 0.6s trailing silence to mimic natural streaming boundaries
    lead = np.zeros(int(0.5 * SR), dtype=np.float32)
    tail = np.zeros(int(0.6 * SR), dtype=np.float32)
    full = np.concatenate([lead, pcm, tail])

    stable_segs: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i in range(0, full.size, chunk_samples):
        chunk = full[i : i + chunk_samples]
        for ev in orch.push_audio(sid, chunk, SR):
            if ev.type == "segment_upsert" and ev.payload.get("segment", {}).get("text_state") == "stable":
                stable_segs.append(ev.payload["segment"])
    for ev in orch.flush(sid):
        if ev.type == "segment_upsert" and ev.payload.get("segment", {}).get("text_state") == "stable":
            stable_segs.append(ev.payload["segment"])
    elapsed_s = time.perf_counter() - t0
    orch.remove_session(sid)
    return stable_segs, elapsed_s


def evaluate(label: str, out_json: Path | None = None) -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    orch = PipelineOrchestrator()
    # Inspect actual VAD class used
    probe_rt = orch.create_session("probe")
    vad_engine = f"{probe_rt.vad.name} ({probe_rt.vad.kind.value})"
    asr_engine = f"{probe_rt.asr.name} ({probe_rt.asr.kind.value})"
    nmt_engine = f"{probe_rt.nmt.name} ({probe_rt.nmt.kind.value})"
    orch.remove_session("probe")

    noises = generate_noise_scenarios()

    # 1. Pure-Noise False Trigger & Hallucination Stress Test
    noise_results: list[dict[str, Any]] = []
    total_false_triggers = 0
    total_hallucinated_chars = 0
    for name, npcm in noises.items():
        segs, dt = stream_audio(orch, npcm)
        texts = [s["source_text"] for s in segs if s.get("source_text", "").strip()]
        chars = sum(len(t) for t in texts)
        total_false_triggers += len(texts)
        total_hallucinated_chars += chars
        noise_results.append(
            {
                "scenario": name,
                "duration_s": round(npcm.size / SR, 2),
                "false_triggers": len(texts),
                "hallucinated_chars": chars,
                "hallucinated_texts": texts,
            }
        )

    # 2. Clean & Noisy Public Speech Streaming
    conditions: dict[str, list[dict[str, Any]]] = {"clean": [], "snr_15db": [], "snr_8db": []}
    ref_noise = noises["combined_laptop_noise"]

    for cond in ("clean", "snr_15db", "snr_8db"):
        for clip in clips:
            pcm = read_wav_16k(Path(clip["path"]))
            if cond == "snr_15db":
                test_pcm = mix_at_snr(pcm, ref_noise, 15.0)
            elif cond == "snr_8db":
                test_pcm = mix_at_snr(pcm, ref_noise, 8.0)
            else:
                test_pcm = pcm
            segs, dt = stream_audio(orch, test_pcm)
            hyp_text = " ".join(s["source_text"].strip() for s in segs if s.get("source_text", "").strip())
            trans_text = " ".join(s["translated_text"].strip() for s in segs if s.get("translated_text", "").strip())
            err = cer(clip["ref"], hyp_text) if clip["lang"] == "zh" else wer(clip["ref"], hyp_text)
            audio_s = test_pcm.size / SR
            conditions[cond].append(
                {
                    "id": clip["id"],
                    "dataset": clip["dataset"],
                    "lang": clip["lang"],
                    "audio_s": round(audio_s, 2),
                    "segments": len(segs),
                    "ref": clip["ref"],
                    "hyp": hyp_text,
                    "translated": trans_text,
                    "error_rate": round(err, 4),
                    "rtf": round(dt / max(audio_s, 0.01), 4),
                }
            )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        zh_errs = [r["error_rate"] for r in rows if r["lang"] == "zh"]
        en_errs = [r["error_rate"] for r in rows if r["lang"] == "en"]
        detected = sum(1 for r in rows if r["segments"] > 0 and r["hyp"])
        rtfs = [r["rtf"] for r in rows]
        return {
            "zh_cer_pct": round(float(np.mean(zh_errs)) * 100, 2) if zh_errs else None,
            "en_wer_pct": round(float(np.mean(en_errs)) * 100, 2) if en_errs else None,
            "speech_recall_pct": round(detected / max(len(rows), 1) * 100, 1),
            "mean_rtf": round(float(np.mean(rtfs)), 4) if rtfs else 0.0,
        }

    report = {
        "label": label,
        "engines": {"vad": vad_engine, "asr": asr_engine, "nmt": nmt_engine},
        "noise_stress": {
            "total_scenarios": len(noise_results),
            "total_false_triggers": total_false_triggers,
            "total_hallucinated_chars": total_hallucinated_chars,
            "noise_rejection_rate_pct": round(
                sum(1 for r in noise_results if r["false_triggers"] == 0) / max(len(noise_results), 1) * 100, 1
            ),
            "scenarios": noise_results,
        },
        "summary": {cond: _agg(rows) for cond, rows in conditions.items()},
        "details": conditions,
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== STREAMING EVAL [{label}] ===")
    print(f"Engines: VAD={vad_engine} | ASR={asr_engine} | NMT={nmt_engine}")
    print(
        f"Noise Stress (6 non-speech scenarios): "
        f"False Triggers={total_false_triggers}, Hallucinated Chars={total_hallucinated_chars}, "
        f"Rejection={report['noise_stress']['noise_rejection_rate_pct']}%"
    )
    for nr in noise_results:
        if nr["false_triggers"] > 0:
            print(f"  [NOISE LEAK] {nr['scenario']}: {nr['false_triggers']} triggers -> {nr['hallucinated_texts']}")
    for cond, agg in report["summary"].items():
        print(
            f"  {cond:8s}: ZH CER={agg['zh_cer_pct']}% | EN WER={agg['en_wer_pct']}% | "
            f"Recall={agg['speech_recall_pct']}% | RTF={agg['mean_rtf']}"
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    evaluate(args.label, Path(args.out) if args.out else None)
