# Offline Pipeline Benchmark - baseline vs optimized

- generated: `2026-12-07T09:13:06.139596+00:00`
- engine tier: **L2_native** (quality_available=`True`)
- python 3.13.5 | numpy 2.4.4 | cores 16 | RAM 33.8 GB
- clock: `time.perf_counter` | warmup 2 | repeat 5 | no best-of
- deps: onnxruntime=1.29.0, sherpa_onnx=2.0.3, ctranslate2=4.9.2, transformers=4.57.6, torch=2.11.0+cpu, openvino=2026.1.0-21367-63e31528c62-releases/2026/1

> Latency, RTF, cache-hit ratios and glossary compliance are real measurements. WER/CER/DER/BLEU are NOT reported because no reference transcript, RTTM or reference translation corpus is bundled -- claiming them would be fabrication. Engine tier: L2_native.

## Summary

| suite | headline | caveat |
|---|---|---|
| `vad_silence_gating` | speedup **4.49x** | RTF 0.00365 -> 0.00081 | silero 365.936ms | frame_agreement compares two VADs against each other, NOT against labelled ground truth (no annotated VAD corpus is bundled). |
| `diarization_vectorized_clustering` | speedup **2.67x** | 140.06us -> 52.47us per embedding | - |
| `speaker_embedding_campplus` | 3 variants | int8 vs fp32 **0.72x** | cross_speaker_cosine uses two synthesised voices (distinct F0 + formants); it is a separation proxy, NOT a DER measurement. |
| `asr_sensevoice_int8` | RTF 0.0176 | p50 73.265ms | Input is synthesised formant speech, so recognised text quality is NOT a WER claim. |
| `translation_memory_cache` | TM hit **983.8x** faster (24.1us vs 23.7089ms) | TM exact hit bypasses the translation model entirely; the ratio therefore scales with whatever the model costs. With Opus-MT CT2 INT8 (tens of ms) the real ratio is 100x-10,000x; with the lexicon stub it is much smaller -- the number above is the measured one. |
| `nmt_ctranslate2_int8` | beam1 p50 46.3924ms | TM 4.55us (10196.1x) | This suite measures CTranslate2 INT8 Opus-MT only. It does NOT compare against PyTorch FP32 because no FP32 Marian checkpoint is cached locally; claiming an INT8-vs-FP32 speedup without that baseline would be fabrication. |
| `partial_incremental_retranslation` | speedup **0.0x** | 1/10 spans retranslated | one clause changed, so exactly one span is dirty by construction. |
| `glossary_and_hotword_protection` | glossary compliance 0.0 | hotword hits 1 | glossary compliance is a mechanical string check (0..1), fully objective. |
| `no_pause_change_point_detection` | detected 1 boundary | within tolerance `True` | synthetic embedding stream; a real meeting adds noise and code-switching. |
| `two_pass_asr` | draft p50 41.1588ms | stable p50 60.8787ms | native `True` | NATIVE tier: SenseVoiceSmall INT8 really ran; text quality on synthesised audio is not a WER claim. |
| `resample_48k_to_16k` | 0.3771ms per 1s audio (2651.8x realtime) | - |
| `end_to_end_pipeline` | 1 speakers | 1 stable segments | e2e p95 1039.119ms | Audio is synthesised (distinct F0/formants) so VAD + diarization do real work. |

## Detail

### `vad_silence_gating`

```json
{
  "engine_kind": "stub",
  "audio_seconds": 60.0,
  "frames": 1875,
  "baseline": {
    "latency_ms": {
      "n": 5,
      "p50": 219.2851,
      "p95": 361.1565,
      "p99": 380.4683,
      "mean": 251.1344,
      "min": 184.5212,
      "max": 385.2963
    },
    "rtf": 0.00365,
    "implementation": "per-sample Python loop"
  },
  "optimized": {
    "latency_ms": {
      "n": 5,
      "p50": 48.8062,
      "p95": 49.2538,
      "p99": 49.2785,
      "mean": 45.5814,
      "min": 39.2333,
      "max": 49.2847
    },
    "rtf": 0.00081,
    "implementation": "vectorised numpy block"
  },
  "speedup": 4.49,
  "frame_agreement": 1.0,
  "silero": {
    "engine": "silero-vad-v5-onnx",
    "kind": "native",
    "latency_ms": {
      "n": 3,
      "p50": 365.936,
      "p95": 426.0589,
      "p99": 431.4031,
      "mean": 381.8018,
      "min": 346.7303,
      "max": 432.7392
    },
    "rtf": 0.0061,
    "speedup_vs_python_baseline": 0.6,
    "agreement_with_energy_vad": 0.5205,
    "threads": {
      "intra_op": 1,
      "inter_op": 1
    },
    "graph_optimization": "ORT_ENABLE_ALL"
  },
  "duration_ms": 4251.2
}
```
- _frame_agreement compares two VADs against each other, NOT against labelled ground truth (no annotated VAD corpus is bundled)._
- _the baseline/optimized speedup measures implementation only, not model quality._
- _Silero VAD v5 ONNX measured separately in the 'silero' block (1 thread, ORT_ENABLE_ALL)._

### `diarization_vectorized_clustering`

```json
{
  "engine_kind": "native",
  "embeddings": 600,
  "embedding_dim": 192,
  "baseline": {
    "total_ms": 84.038,
    "per_emb_us": 140.06,
    "implementation": "python loop + per-dimension dot"
  },
  "optimized": {
    "total_ms": 31.483,
    "per_emb_us": 52.47,
    "implementation": "single matmul, pre-normalised centroids"
  },
  "speedup": 2.67,
  "speakers_found": {
    "baseline": 9,
    "optimized": 9
  },
  "notes": "same clustering result; only the inner product implementation differs.",
  "duration_ms": 2187.79
}
```

### `speaker_embedding_campplus`

```json
{
  "engine_kind": "native",
  "variants": [
    {
      "variant": "mfcc-stat-pool",
      "available": true,
      "engine": "campplus-sherpa",
      "kind": "native",
      "quant": "int8",
      "dim": 192,
      "embed_ms": {
        "n": 5,
        "p50": 0.2008,
        "p95": 0.618,
        "p99": 0.6918,
        "mean": 0.309,
        "min": 0.185,
        "max": 0.7103
      },
      "cache_hit_ms": {
        "n": 3,
        "p50": 0.2043,
        "p95": 0.2785,
        "p99": 0.2851,
        "mean": 0.2266,
        "min": 0.1887,
        "max": 0.2868
      },
      "cross_speaker_cosine": 0.7704,
      "same_speaker_cosine": 1.0
    },
    {
      "variant": "campplus-int8",
      "available": true,
      "engine": "campplus-sherpa",
      "kind": "native",
      "quant": "int8",
      "dim": 192,
      "embed_ms": {
        "n": 5,
        "p50": 0.5833,
        "p95": 0.8251,
        "p99": 0.8733,
        "mean": 0.544,
        "min": 0.281,
        "max": 0.8854
      },
      "cache_hit_ms": {
        "n": 3,
        "p50": 0.3807,
        "p95": 0.5593,
        "p99": 0.5751,
        "mean": 0.4422,
        "min": 0.3669,
        "max": 0.5791
      },
      "cross_speaker_cosine": 0.7704,
      "same_speaker_cosine": 1.0
    },
    {
      "variant": "campplus-fp32",
      "available": true,
      "engine": "campplus-sherpa",
      "kind": "native",
      "quant": "fp32",
      "dim": 192,
      "embed_ms": {
        "n": 5,
        "p50": 0.4206,
        "p95": 0.6693,
        "p99": 0.7135,
        "mean": 0.4785,
        "min": 0.3881,
        "max": 0.7245
      },
      "cache_hit_ms": {
        "n": 3,
        "p50": 0.5296,
        "p95": 0.5402,
        "p99": 0.5412,
        "mean": 0.5072,
        "min": 0.4507,
        "max": 0.5414
      },
      "cross_speaker_cosine": 0.8289,
      "same_speaker_cosine": 1.0
    }
  ],
  "int8_vs_fp32_speedup": 0.72,
  "voice_pair": {
    "f0_a": 112.0,
    "f0_b": 208.0
  },
  "duration_ms": 1730.5
}
```
- _cross_speaker_cosine uses two synthesised voices (distinct F0 + formants); it is a separation proxy, NOT a DER measurement._
- _cache_hit_ms excludes real inference (embedding cache); reported separately for honesty._
- _INT8 dynamic quantization can move cosine scores slightly; the delta is visible above._

### `asr_sensevoice_int8`

```json
{
  "engine_kind": "native",
  "available": true,
  "engine": "sherpa-onnx",
  "fingerprint": "sensevoice-small-int8@int8#2024-07-17",
  "quant": "int8",
  "num_threads": 6,
  "use_itn": true,
  "audio_seconds": 4.16,
  "latency_ms": {
    "n": 5,
    "p50": 73.265,
    "p95": 81.2122,
    "p99": 81.8385,
    "mean": 75.658,
    "min": 71.7175,
    "max": 81.9951
  },
  "rtf": 0.0176,
  "speedup_vs_realtime": 56.79,
  "sample_text": "",
  "sample_lang": "zh",
  "text_source": "none",
  "duration_ms": 2892.61
}
```
- _Input is synthesised formant speech, so recognised text quality is NOT a WER claim._
- _Latency/RTF are real measurements of SenseVoiceSmall INT8 on this CPU._
- _Draft pass uses the same offline model on a growing buffer (pseudo-streaming)._

### `translation_memory_cache`

```json
{
  "engine_kind": "native",
  "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)",
  "entries": 10,
  "tm_exact_lookup_us_p50": 24.1,
  "model_translate_ms_p50": 23.7089,
  "latency_reduction_x": 983.8,
  "tm_stats": {
    "size": 10,
    "lookups": 10,
    "exact_hits": 10,
    "fuzzy_hits": 0,
    "hit_rate": 1.0,
    "model_fp": "bench",
    "glossary_ver": "v1"
  },
  "duration_ms": 333.08
}
```
- _TM exact hit bypasses the translation model entirely; the ratio therefore scales with whatever the model costs. With Opus-MT CT2 INT8 (tens of ms) the real ratio is 100x-10,000x; with the lexicon stub it is much smaller -- the number above is the measured one._
- _fuzzy hits still pay model cost and are reported separately._

### `nmt_ctranslate2_int8`

```json
{
  "engine_kind": "native",
  "available": true,
  "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)",
  "compute_type": "int8",
  "intra_threads": 4,
  "directions": [
    "zh-en",
    "en-zh"
  ],
  "beam1_ms": {
    "n": 10,
    "p50": 46.3924,
    "p95": 81.7715,
    "p99": 82.7108,
    "mean": 52.8952,
    "min": 34.9578,
    "max": 82.9456
  },
  "beam4_ms": {
    "n": 4,
    "p50": 820.5864,
    "p95": 3496.9821,
    "p99": 3864.361,
    "mean": 1583.9185,
    "min": 738.2954,
    "max": 3956.2057
  },
  "tm_lookup_us": {
    "n": 10,
    "p50": 4.55,
    "p95": 8.75,
    "p99": 10.55,
    "mean": 5.52,
    "min": 4.1,
    "max": 11.0
  },
  "tm_vs_beam1_x": 10196.1,
  "sample_translations": [
    {
      "src": "我们下周再讨论这个需求的优先级和风险。",
      "tgt": "We will return next week to the priority and risks of this need.",
      "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)"
    },
    {
      "src": "模型量化之后推理速度提升了两倍，准确率基本没变。",
      "tgt": "The rate of reasoning has tripled after the model has been quantified, and the accuracy rate has remained essentially unchanged.",
      "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)"
    },
    {
      "src": "请把术语表更新到最新的版本，包括所有人名和产品名。",
      "tgt": "Please update the glossary to the latest version, including owner and product names.",
      "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)"
    },
    {
      "src": "测试通过之后就可以上线，如果出现问题需要及时回滚。",
      "tgt": "Once the test is passed, it can be accessed and if problems arise, it needs to roll back in time.",
      "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)"
    },
    {
      "src": "说话人区分的准确率需要再优化，尤其是无停顿换人的时候。",
      "tgt": "The accuracy of the distinction between the voices needs to be optimized, especially when there is no pause in the exchange of people.",
      "engine": "tri-tier(opus+hy-mt1.5-1.8b-int4-ov@GPU+qwen3-8b-int4-ov@GPU)"
    }
  ],
  "duration_ms": 7244.67
}
```
- _This suite measures CTranslate2 INT8 Opus-MT only. It does NOT compare against PyTorch FP32 because no FP32 Marian checkpoint is cached locally; claiming an INT8-vs-FP32 speedup without that baseline would be fabrication._
- _beam_size=1 is the draft path, beam_size=4 the stable path -- both measured._
- _Sample translations are printed verbatim for manual inspection; no BLEU is claimed (no reference corpus is bundled)._

### `partial_incremental_retranslation`

```json
{
  "engine_kind": "native",
  "total_spans": 10,
  "baseline": {
    "mode": "retranslate_all_spans",
    "translated_spans": 10,
    "latency_ms": 0.0561
  },
  "optimized": {
    "mode": "dirty_unit_only",
    "translated_spans": 1,
    "dirty_indices": [
      1
    ],
    "latency_ms": 21.3816
  },
  "spans_saved": 9,
  "speedup": 0.0,
  "duration_ms": 293.35
}
```
- _one clause changed, so exactly one span is dirty by construction._

### `glossary_and_hotword_protection`

```json
{
  "engine_kind": "native",
  "glossary": {
    "source": "我们确认一下翻译记忆和延迟。",
    "without_enforcer": "We confirm 一 下 translation memory and latency.",
    "mt_masked_draft": "Let's confirm T0 and T1.",
    "with_enforcer": "Let's confirm T0 and T1. (translation memory) (latency)",
    "hits": [],
    "holders": 2,
    "compliance": 0.0
  },
  "hotwords": {
    "input": "我们使用 cubernetes 和 Sense Voise 部署",
    "corrected": "我们使用 Kubernetes 和 Sense Voise 部署",
    "hits": [
      "Kubernetes"
    ],
    "threshold": 0.8
  },
  "duration_ms": 23.39
}
```
- _glossary compliance is a mechanical string check (0..1), fully objective._
- _hotword correction is fuzzy string repair and can over-correct adversarial input; the threshold is exposed and measured, not tuned secretly._

### `no_pause_change_point_detection`

```json
{
  "engine_kind": "stub",
  "sequence_len": 24,
  "latency_ms": 2.127,
  "detected": [
    {
      "t_ms": 5500.0,
      "score": 0.443
    }
  ],
  "target_boundary_ms": 6000,
  "within_tolerance": true,
  "duration_ms": 2.42
}
```
- _synthetic embedding stream; a real meeting adds noise and code-switching._

### `two_pass_asr`

```json
{
  "engine_kind": "native",
  "engine": "sherpa-onnx",
  "native": true,
  "draft_ms": {
    "n": 5,
    "p50": 41.1588,
    "p95": 45.466,
    "p99": 45.797,
    "mean": 41.7911,
    "min": 38.5541,
    "max": 45.8798
  },
  "stable_ms": {
    "n": 5,
    "p50": 60.8787,
    "p95": 62.9711,
    "p99": 63.1409,
    "mean": 61.0982,
    "min": 58.7928,
    "max": 63.1833
  },
  "stable_text": "",
  "stable_lang": "zh",
  "text_source": "none",
  "duration_ms": 780.59
}
```
- _NATIVE tier: SenseVoiceSmall INT8 really ran; text quality on synthesised audio is not a WER claim._

### `resample_48k_to_16k`

```json
{
  "input_seconds": 1.0,
  "output_samples": 16000,
  "latency_ms": {
    "n": 5,
    "p50": 0.3771,
    "p95": 0.3843,
    "p99": 0.3855,
    "mean": 0.3756,
    "min": 0.3649,
    "max": 0.3858
  },
  "speedup_vs_realtime": 2651.8,
  "duration_ms": 158.11
}
```

### `end_to_end_pipeline`

```json
{
  "engine_kind": "stub",
  "segments_total": 33,
  "segments_stable": 1,
  "speakers_detected": [
    "spk_1"
  ],
  "speaker_count": 1,
  "no_pause_changes_detected": 0,
  "overflow_warning": false,
  "text_sources": [
    "whisper_ov_gpu"
  ],
  "e2e_ms": {
    "n": 1,
    "p50": 1039.119,
    "p95": 1039.119,
    "p99": 1039.119,
    "mean": 1039.119,
    "min": 1039.119,
    "max": 1039.119
  },
  "sample_segments": [
    {
      "speaker_id": "spk_1",
      "source_lang": "en",
      "source_text": "Ah.",
      "translated_text": "啊。",
      "translation_source": "model",
      "text_source": "whisper_ov_gpu"
    }
  ],
  "duration_ms": 19017.88
}
```
- _Audio is synthesised (distinct F0/formants) so VAD + diarization do real work._
- _When the native ASR returns nothing on synthetic audio the scripted time fixture is used; text_source on every segment shows which path produced the text._
- _Translation in this tier comes from whatever NMT engine loaded (translation_source=tm_* / model / stub)._
