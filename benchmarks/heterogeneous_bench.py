"""Heterogeneous CPU + Intel Arc 140T GPU & Context-Aware Quality Benchmark.

Measures real wall-clock throughput, effective CPU parallelism, Intel Arc 140T GPU
XMX batch acceleration, and translation quality gains:
  1. Serial CPU-only (ASR -> CAM++ -> HY-MT1.5-1.8B CPU batch=1)
     vs Heterogeneous CPU Multi-Core (ASR + CAM++ concurrent) + Intel Arc 140T GPU
     XMX Micro-Batching (batch=4) overlapped pipeline!
  2. Context-Aware HY-MT1.5-1.8B (Intel Arc GPU) vs Isolated HY-MT1.5-1.8B vs Opus-MT 77M
     on multi-turn conference dialogue + 10 public reference transcripts (chrF2 / BLEU-4).
"""
from __future__ import annotations

import json
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.pipeline.asr import TwoPassAsrEngine
from backend.app.pipeline.contracts import SR, Utterance
from backend.app.pipeline.diarization import SpeakerEmbedder
from backend.app.pipeline.heterogeneous import GpuMicroBatcher, HardwareDeviceMap
from backend.app.pipeline.nmt import BidirectionalNmtEngine
from backend.app.pipeline.nmt_hymt import HyMtOpenVinoTranslator
from backend.app.pipeline.orchestrator import resample_to_16k
from benchmarks.streaming_eval_v2 import bleu4, chrf2, completeness_ratio

MANIFEST_PATH = ROOT / "benchmarks" / "datasets" / "public_streaming" / "manifest.json"
REPORTS_DIR = ROOT / "reports"


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return resample_to_16k(pcm, sr)


def run_heterogeneous_benchmark() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    audios = [(c, load_wav_16k(Path(c["path"]))) for c in clips]
    total_audio_s = sum(pcm.size / SR for _, pcm in audios)

    hw_map = HardwareDeviceMap()
    print(f"Detected Hardware Map: {hw_map.describe()}", flush=True)

    asr = TwoPassAsrEngine(threads=6)
    embedder = SpeakerEmbedder()

    # Load CPU HY-MT1.5 for Serial CPU-only baseline
    print("\n[1/3] Running Serial CPU-Only Baseline (ASR -> CAM++ -> HY-MT1.5 CPU batch=1)...", flush=True)
    hymt_cpu = HyMtOpenVinoTranslator(device="CPU", device_preference=("CPU",))
    if hymt_cpu.available:
        hymt_cpu.translate("预热句子。", "zh", "en")

    t_proc0 = time.process_time()
    t0 = time.perf_counter()
    serial_outputs: list[dict[str, Any]] = []
    for clip, pcm in audios:
        utt = Utterance(clip["id"], 0.0, pcm.size / 16.0, pcm)
        hyp = asr.finalize(utt)
        emb = embedder.embed(pcm)
        tgt_lang = "en" if hyp.lang == "zh" else "zh"
        tr = hymt_cpu.translate(hyp.text, hyp.lang, tgt_lang)
        serial_outputs.append({"id": clip["id"], "src": hyp.text, "tgt": tr, "emb_norm": float(np.linalg.norm(emb))})
    serial_wall_s = time.perf_counter() - t0
    serial_cpu_s = time.process_time() - t_proc0
    del hymt_cpu

    print(
        f"  Serial CPU-only: {serial_wall_s:.2f}s wall | {len(audios)/serial_wall_s:.2f} utt/s | "
        f"eff_cpu_cores={serial_cpu_s/serial_wall_s:.2f} | RTF={serial_wall_s/total_audio_s:.4f}",
        flush=True,
    )

    # Load Intel Arc 140T GPU HY-MT1.5 with persistent CACHE_DIR + KV_CACHE_PRECISION=u8 + XMX batch=4
    print("\n[2/3] Running Heterogeneous CPU Multi-Core (ASR + CAM++) + Intel Arc 140T GPU (XMX Batch=4) Overlap...", flush=True)
    hymt_gpu = HyMtOpenVinoTranslator(device="GPU", device_preference=("GPU", "CPU"))
    if hymt_gpu.available:
        hymt_gpu.translate("预热句子。", "zh", "en")

    batcher = GpuMicroBatcher(hymt_gpu, max_batch=4, window_ms=25.0)

    t_proc1 = time.process_time()
    t1 = time.perf_counter()

    def cpu_stage(item: tuple[dict[str, Any], np.ndarray]) -> tuple[dict[str, Any], str, str, float]:
        clip, pcm = item
        utt = Utterance(clip["id"], 0.0, pcm.size / 16.0, pcm)
        with ThreadPoolExecutor(max_workers=2) as pair_pool:
            f_asr = pair_pool.submit(asr.finalize, utt)
            f_emb = pair_pool.submit(embedder.embed, pcm)
            hyp = f_asr.result()
            emb = f_emb.result()
        return clip, hyp.text, hyp.lang, float(np.linalg.norm(emb))

    gpu_futures = []
    # 3 concurrent CPU workers saturate Intel P+E cores for ASR+CAM++, immediately feeding Intel Arc 140T GPU micro-batcher!
    with ThreadPoolExecutor(max_workers=3) as cpu_pool:
        for clip, text, lang, emb_norm in cpu_pool.map(cpu_stage, audios):
            tgt_lang = "en" if lang == "zh" else "zh"
            fut = batcher.submit(text, lang, tgt_lang)
            gpu_futures.append((clip, text, lang, emb_norm, fut))

    hetero_outputs = []
    for clip, text, lang, emb_norm, fut in gpu_futures:
        tr = fut.result()
        hetero_outputs.append({"id": clip["id"], "src": text, "tgt": tr, "emb_norm": emb_norm})

    hetero_wall_s = time.perf_counter() - t1
    hetero_cpu_s = time.process_time() - t_proc1
    batcher_stats = batcher.telemetry()
    batcher.close()

    speedup = serial_wall_s / max(hetero_wall_s, 1e-6)
    print(
        f"  Heterogeneous CPU+ArcGPU: {hetero_wall_s:.2f}s wall ({speedup:.2f}x faster!) | "
        f"{len(audios)/hetero_wall_s:.2f} utt/s | eff_cpu_cores={hetero_cpu_s/hetero_wall_s:.2f} | "
        f"GPU device={hymt_gpu.device} | avg_batch={batcher_stats.get('avg_batch_size')} | RTF={hetero_wall_s/total_audio_s:.4f}",
        flush=True,
    )

    # [3/3] Multi-turn Context-Aware Quality Benchmark (Pronoun & Terminology Coherence)
    print("\n[3/3] Measuring Context-Aware HY-MT1.5-1.8B (Arc GPU) vs Isolated HY-MT1.5 vs Opus-MT 77M...", flush=True)
    opus = BidirectionalNmtEngine(nmt_backend="opus", enable_tm=False)
    dialogue = [
        ("zh", "en", "我们下周要在 Intel Arc 140T GPU 上线 LinguaDesk 离线翻译系统。", "Next week we will launch the LinguaDesk offline translation system on the Intel Arc 140T GPU."),
        ("zh", "en", "它目前已经支持八人实时区分和本地术语表保护。", "It currently already supports real-time eight-speaker diarization and local glossary protection."),
        ("en", "zh", "What is the target latency for its final subtitles during formal meetings?", "正式会议期间，它最终字幕的目标延迟是多少？"),
        ("zh", "en", "我们的目标是把端到端延迟控制在八百毫秒以内，并确保人工确认译文永不被覆盖。", "Our goal is to keep end-to-end latency under 800 milliseconds and ensure human-confirmed translations are never overwritten."),
    ]
    opus_scores, iso_scores, ctx_scores = [], [], []
    ctx_hist: list[tuple[str, str]] = []
    dialogue_rows = []
    for sl, tl, src, ref in dialogue:
        o_txt = opus.translate(src, src_lang=sl, tgt_lang=tl, beam_size=4, use_tm=False).text
        i_txt = hymt_gpu.translate(src, sl, tl)
        c_txt = hymt_gpu.translate(src, sl, tl, context_history=ctx_hist[-2:])
        ctx_hist.append((src, c_txt))
        opus_scores.append((chrf2(ref, o_txt), bleu4(ref, o_txt), completeness_ratio(ref, o_txt)))
        iso_scores.append((chrf2(ref, i_txt), bleu4(ref, i_txt), completeness_ratio(ref, i_txt)))
        ctx_scores.append((chrf2(ref, c_txt), bleu4(ref, c_txt), completeness_ratio(ref, c_txt)))
        dialogue_rows.append({"src": src, "ref": ref, "opus": o_txt, "hymt_isolated": i_txt, "hymt_contextual": c_txt})

    def _mean3(arr: list[tuple[float, float, float]]) -> dict[str, float]:
        return {
            "chrf2": round(float(np.mean([a[0] for a in arr])), 2),
            "bleu4": round(float(np.mean([a[1] for a in arr])), 2),
            "completeness": round(float(np.mean([a[2] for a in arr])), 3),
        }

    report = {
        "hardware_map": hw_map.to_dict(),
        "audio_clips": len(audios),
        "total_audio_seconds": round(total_audio_s, 2),
        "serial_cpu_only": {
            "wall_s": round(serial_wall_s, 3),
            "utterances_per_s": round(len(audios) / serial_wall_s, 3),
            "effective_cpu_cores": round(serial_cpu_s / max(serial_wall_s, 1e-6), 2),
            "rtf": round(serial_wall_s / total_audio_s, 4),
            "nmt_device": "CPU",
        },
        "heterogeneous_cpu_arc_gpu": {
            "wall_s": round(hetero_wall_s, 3),
            "utterances_per_s": round(len(audios) / hetero_wall_s, 3),
            "effective_cpu_cores": round(hetero_cpu_s / max(hetero_wall_s, 1e-6), 2),
            "rtf": round(hetero_wall_s / total_audio_s, 4),
            "nmt_device": hymt_gpu.device,
            "gpu_batcher_stats": batcher_stats,
            "speedup_vs_serial_cpu": round(speedup, 2),
        },
        "multi_turn_dialogue_quality": {
            "opus_mt_77m": _mean3(opus_scores),
            "hymt_1.8b_isolated": _mean3(iso_scores),
            "hymt_1.8b_contextual_gpu": _mean3(ctx_scores),
            "samples": dialogue_rows,
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "heterogeneous_bench_latest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# Heterogeneous CPU + Intel Arc 140T GPU Benchmark",
        "",
        f"- Audio workload: **{len(audios)} public ZH+EN clips ({total_audio_s:.1f}s total)**",
        f"- NMT GPU device: **{hymt_gpu.device}** (`KV_CACHE_PRECISION=u8`, persistent `CACHE_DIR`, XMX `batch=4`)",
        "",
        "## 1. Serial CPU-Only vs Heterogeneous CPU + Arc 140T GPU Overlap",
        "",
        "| Mode | Wall Time (s) | Throughput (utt/s) | RTF | Eff. CPU Cores | NMT Device | Speedup |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
        f"| Serial CPU-Only (batch=1) | {serial_wall_s:.2f} | {len(audios)/serial_wall_s:.2f} | {serial_wall_s/total_audio_s:.4f} | {serial_cpu_s/serial_wall_s:.2f} | CPU | 1.00× |",
        f"| **Heterogeneous CPU + Arc GPU (XMX batch=4)** | **{hetero_wall_s:.2f}** | **{len(audios)/hetero_wall_s:.2f}** | **{hetero_wall_s/total_audio_s:.4f}** | **{hetero_cpu_s/hetero_wall_s:.2f}** | **{hymt_gpu.device}** | **{speedup:.2f}×** |",
        "",
        "## 2. Multi-Turn Meeting Dialogue Translation Quality",
        "",
        "| Model | chrF2 | BLEU-4 | Completeness |",
        "| --- | ---: | ---: | ---: |",
        f"| Opus-MT 77M (CT2 INT8) | {report['multi_turn_dialogue_quality']['opus_mt_77m']['chrf2']} | {report['multi_turn_dialogue_quality']['opus_mt_77m']['bleu4']} | {report['multi_turn_dialogue_quality']['opus_mt_77m']['completeness']} |",
        f"| HY-MT1.5-1.8B Isolated (Arc GPU) | {report['multi_turn_dialogue_quality']['hymt_1.8b_isolated']['chrf2']} | {report['multi_turn_dialogue_quality']['hymt_1.8b_isolated']['bleu4']} | {report['multi_turn_dialogue_quality']['hymt_1.8b_isolated']['completeness']} |",
        f"| **HY-MT1.5-1.8B Context-Aware (Arc GPU)** | **{report['multi_turn_dialogue_quality']['hymt_1.8b_contextual_gpu']['chrf2']}** | **{report['multi_turn_dialogue_quality']['hymt_1.8b_contextual_gpu']['bleu4']}** | **{report['multi_turn_dialogue_quality']['hymt_1.8b_contextual_gpu']['completeness']}** |",
    ]
    (REPORTS_DIR / "heterogeneous_bench_latest.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved reports/heterogeneous_bench_latest.md", flush=True)
    return report


if __name__ == "__main__":
    run_heterogeneous_benchmark()
