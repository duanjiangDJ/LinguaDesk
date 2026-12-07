# LinguaDesk Technical Report: An Offline Bidirectional Chinese–English Real-Time Speech Translation System for Consumer Laptops

**[English](technical_report.md) | [简体中文](technical_report.zh-CN.md)**

**Version**: v1.0  
**Reference Test Hardware**: Intel Core Ultra 7 255H (16 cores: 6P + 8E + 2LPE, 32 GB LPDDR5x unified memory) + Intel Arc 140T iGPU (16 GB shared GPU memory), Windows 11, Python 3.13  
**License**: Apache License 2.0 (third-party model weights remain under their respective licenses)

---

## Abstract

Real-time bilingual meeting transcription and translation has historically relied on cloud inference services, making it unusable in confidential meetings, air-gapped environments, or bandwidth-constrained settings. Deploying a full multi-stage speech and LLM pipeline locally on a consumer laptop, however, exposes four tightly coupled engineering bottlenecks: tight latency budgets, unified-memory capacity constraints, dropped words at continuous speech boundaries, and speaker-embedding drift across languages and microphones.

This report presents the system architecture, model selection, measured runtime resource profile, operator and heterogeneous scheduling optimizations, and empirical evaluation of **LinguaDesk**. The system is organized as a modular six-stage pipeline governed by a unified configuration layer that assembles up to **10 local open-source models**, scaling elastically from a **464 MB CPU-only core preset (~1.01 GB RAM)** to a **7.89 GB full heterogeneous stack (~8.67 GB unified RAM)**.

Key measured results on the reference hardware:
- **Throughput & Heterogeneous Scheduling**: On a 10-clip bilingual streaming benchmark (89.7 s total audio), overlapping CPU ASR with Intel Arc GPU XMX batched NMT (`batch=4`) reduces wall time from 15.60 s to 7.43 s (**2.10× speedup**, RTF 0.1738 → 0.0827) while cutting effective CPU core usage by 58.7% (5.72 → 2.36 cores). Live streaming drafts (`SenseVoiceSmall + Opus-MT`) respond in **115–130 ms**.
- **Recognition & Noise Robustness**: Across Clean, 15 dB, 8 dB, and 3 dB SNR evaluations, speech recall remains **100.0%** with **1.00%** Clean Chinese ITN CER. Across five pure-noise profiles, Noise Rejection Rate (NRR) reaches **100.00%** with **0.00** false triggers/min and **0.00** hallucinated characters/min.
- **Translation Quality**: On bilingual reference transcripts, upgrading from lightweight `Opus-MT 77M` to `HY-MT1.5-1.8B INT4` increases chrF2 from 27.19 to **48.38** (+21.19) and BLEU-4 from 15.81 to **34.66** (+18.85). On multi-turn meeting dialogues, context-aware `HY-MT1.5-1.8B` reaches **66.87 chrF2** / **46.30 BLEU-4**. Routing long, complex EN→ZH turns to `Qwen3-8B INT4` further improves fluency while preserving `HY-MT1.5`'s ZH→EN proper-noun fidelity.
- **Cross-Lingual Speaker Diarization**: Parallel dual-backbone speaker embedding (`0.45×CAM++ FP32 + 0.55×ERes2Net-EN`), calibrated two-stage change-point detection, and online minor-cluster consolidation achieve **95.8% (8/9 scenarios at 100.0%)** across an 18-speaker multi-corpus benchmark and **8/8 (100.0%)** zero-pause switch detection. On a 150 s real bilingual broadcast interview with studio/stage mic shifts and EN↔ZH switching, embedding separation reaches **ROC-AUC 0.99970** (1 inversion in 3,375 pairs) and converges to the exact **3/3** ground-truth speaker count.

We also document four negative experimental findings (neural denoising degrading speaker embeddings, dynamic INT8 quantization inflating cross-speaker cosine, monolingual Chinese `ERes2NetV2` degrading English separation, and hybrid P/E-core thread oversubscription) alongside current limitations.

---

## 1. Introduction & Problem Formulation

Building a daily-driver offline real-time bilingual speech translation system on a consumer laptop requires solving four competing constraints under fixed local memory bandwidth and compute:

1. **Interactive Latency vs. Final Accuracy**: Users expect live captions within one second of speaking, yet autoregressive high-accuracy ASR (`Whisper-large-v3-turbo`, `Qwen3-ASR`) and billion-parameter translation models (`HY-MT1.5-1.8B`, `Qwen3-8B`) require complete clauses and hundreds of milliseconds to ~1.3 s per turn. A single-pass design cannot satisfy both.
2. **Natural Segmentation vs. Zero Dropped Syllables**: Fixed silence thresholds either shatter thoughtful pauses and discard 1–3 word phrases around pauses, or hold buffers until hard timeouts that clip mid-word during continuous speech. Meanwhile, if the audio capture queue is shorter than peak inference latency, real-time PCM callbacks silently drop audio frames.
3. **Cross-Channel & Cross-Lingual Speaker Drift**: In real bilingual interviews and hybrid meetings, the same speaker frequently switches between English and Chinese or between studio lapel mics and reverberant stage mics. Single-backbone embeddings often drop to ~0.30 cosine under such shifts—spawning ghost speakers—while naively lowering thresholds merges distinct same-gender voices.
4. **Unified-Memory Contention & Hybrid-Core Scheduling**: Running VAD, denoiser, speaker embedders, multiple ASR models, and multiple NMT LLMs concurrently on one laptop risks severe thread-synchronization stalls on hybrid P/E-core CPUs, memory thrashing, and long silent startup hangs.

LinguaDesk addresses these bottlenecks through a **two-pass streaming architecture (fast draft + asynchronous refinement)**, **zero-copy overlap-preserving endpointing**, **parallel dual-backbone speaker embeddings with online cluster consolidation**, **three-tier specialist NMT routing**, and **unified modular configuration**.

---

## 2. System Architecture & Modularity

### 2.1 End-to-End Data & Control Flow

The application splits into a browser UI (React 18 + TypeScript + Vite) and a local inference/state server (FastAPI + WebSocket + SQLite WAL). Audio enters at 16 kHz mono from Windows WASAPI loopback, microphone capture, or `.wav` import, passes through dual streaming tracks, and persists through an atomic state machine.

```mermaid
flowchart TB
    subgraph Ingest["1. Audio Capture & Frontend"]
        A1["Windows WASAPI Loopback<br/>512-chunk ring queue (32.7s)"]
        A2["Microphone / WAV File Input"]
        A3["16kHz Resample + HPF + Block Wiener Filter"]
        A1 --> A3
        A2 --> A3
    end

    subgraph Endpoint["2. VAD & Endpointing"]
        B1["Silero VAD v5 (CPU, 0.31ms/frame)"]
        B2["VoiceEndpointer<br/>Active Speech Ratio + Semantic Patience + Valley Overlap Cut"]
        A3 --> B1 --> B2
    end

    subgraph DraftPath["3A. Live Draft Track (640ms tick)"]
        C1["SenseVoiceSmall INT8<br/>Incremental Prefix Commit (≤4s window)"]
        C2["Read-Only Speaker Predict<br/>(never spawns clusters)"]
        C3["Opus-MT CT2 INT8<br/>(beam=1, ~35ms)"]
        C1 --> C2 --> C3
    end

    subgraph StablePath["3B. Stable Refinement Track (turn final)"]
        D1["Parallel Dual-Backbone Embedder<br/>0.45×CAM++ FP32 + 0.55×ERes2Net-EN"]
        D2["2-Stage Change-Point & Online Clustering<br/>+ Minor-Cluster Consolidation"]
        D3{"ASR Router"}
        D4["Whisper-v3-turbo INT4<br/>(Intel Arc GPU, EN / heavy BGM)"]
        D5["Qwen3-ASR 0.6B INT8<br/>(CPU 5 P-cores, ZH / code-switch + ITN)"]
        D6["GTCRN Denoise Retry<br/>(heavy-BGM early-stop only)"]
        D7["Cross-Turn Merge / Boundary Rebalance / Tail Bleed Shift"]
        D8{"3-Tier NMT Router"}
        D9["HY-MT1.5-1.8B INT4<br/>(Arc GPU, ZH→EN & short EN→ZH)"]
        D10["Qwen3-8B INT4<br/>(Arc GPU, long complex EN→ZH)"]

        D1 --> D2
        D3 -->|EN| D4
        D3 -->|ZH / Mixed| D5
        D4 -.early-stop retry.-> D6 -.-> D4
        D2 --> D7
        D4 --> D7
        D5 --> D7
        D7 --> D8
        D8 --> D9
        D8 --> D10
    end

    subgraph State["4. State Machine, Storage & UI"]
        E1["TranslationService State Machine<br/>(Human Lock Guard / Incremental Retranslate / Soft Delete)"]
        E2["SQLite WAL + Immutable Revision Ledger"]
        E3["WebSocket Sync + ResizeObserver Auto-Scroll + SRT/CSV/JSONL Export"]
        E1 <--> E2
        E1 --> E3
    end

    B2 -->|draft| C1
    B2 -->|final| D1
    B2 -->|final| D3
    C3 --> E1
    D9 --> E1
    D10 --> E1
```

### 2.2 Unified Configuration & Assembly Tiers

All model paths, module toggles, and hardware parameters are centralized in [config.py](../backend/app/pipeline/config.py) (`models.config.json` + `LINGUADESK_*` env overrides) and paired with the unified downloader [download_models.py](../scripts/download_models.py). Every optional module degrades cleanly when disabled or absent:

| Assembly Tier | Active Modules | Disk Weights | Process Working Set (RAM) | Shared GPU Mem | Recommended Hardware |
|---|---|---:|---:|---:|---|
| **Core CPU (`core`)** | Silero VAD + GTCRN + CAM++ FP32 + SenseVoiceSmall + Opus-MT ZH↔EN | **464 MB** | **~1.01 GB** | 0 MB | Any 8 GB laptop (no GPU required) |
| **Balanced Bilingual (`core + qwen3_asr + eres2net_en`)** | Core + ERes2Net-EN dual-backbone + Qwen3-ASR 0.6B INT8 | **1.48 GB** | **~2.06 GB** | 0 MB | 16 GB CPU-only / non-Intel GPU laptops |
| **Full Heterogeneous (`all`)** | All 10 local models (including Whisper-v3-turbo, HY-MT1.5, Qwen3-8B) | **7.89 GB** (+ `.ov_cache`) | **~8.67 GB** (unified) | **~6.20 GB** | Intel Core Ultra + Arc GPU (≥16 GB RAM, 32 GB recommended) |

---

## 3. Model Inventory & Runtime Resource Profile

Every figure below was measured directly on the reference laptop using Windows `GetProcessMemoryInfo` (Working Set) and WDDM `GPU Process Memory` counters (audio probes: `sensevoice_zh.wav` 5.59 s, `sensevoice_en.wav` 7.15 s).

### 3.1 Complete 10-Model Specification & Footprint Matrix

| # | Model | Architecture & Quant | Pipeline Role & Trigger | Disk Size | Warm Load | ΔRAM (WS) | ΔGPU Mem | Inference Latency / RTF | Runtime & Device | License |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| 1 | **Silero VAD v5** | LSTM-CNN · FP32 ONNX | 32 ms frame speech probability for gating & endpointing | 0.64 MB | 234 ms | +28.3 MB | 0 MB | `0.314 ms/frame` (`RTF 0.0098`) | ONNXRuntime · CPU (1T) | MIT |
| 2 | **GTCRN** | Grouped TF-CRN · FP32 ONNX | On-demand denoiser: triggered only at <12 dB SNR or Whisper BGM early-stop | 0.54 MB | 140 ms | +23.6 MB | 0 MB | `340.5 ms / 5.59s` (`RTF 0.0609`) | sherpa-onnx · CPU | MIT |
| 3 | **3D-Speaker CAM++** | Context-Aware Masking TDNN · FP32 ONNX | Primary bilingual ZH/EN speaker encoder (192-d unit vector) | 28.28 MB | 449 ms | +47.6 MB | 0 MB | `47.5 ms / turn` | sherpa-onnx · CPU (2T) | Apache-2.0 |
| 4 | **3D-Speaker ERes2Net-EN** | Multi-Scale Res2Net AFF · FP32 ONNX | Secondary English/cross-channel encoder (parallel fusion → 384-d) | 26.49 MB | 291 ms | +38.4 MB | 0 MB | `110.6 ms / turn` (~111 ms parallel) | sherpa-onnx · CPU (2T) | Apache-2.0 |
| 5 | **SenseVoiceSmall** | Non-Autoregressive SAN-M · INT8 ONNX | Live 640 ms streaming drafts (≤4 s prefix window) & ultra-short fallback | 239.55 MB | 1,848 ms | +280.6 MB | 0 MB | `87.7 ms / 5.59s` (`RTF 0.0157`) | sherpa-onnx · CPU (6T) | Apache-2.0 |
| 6 | **Opus-MT ZH↔EN** (2 models) | Marian Transformer 77M×2 · CT2 INT8 | Live draft bidirectional translation (`beam=1`) & CPU-only fallback | 168.72 MB (84.36×2) | 16,861 ms* | +556.0 MB | 0 MB | `38.2 ms` (ZH→EN) / `27.7 ms` (EN→ZH) | CTranslate2 · CPU (4T) | CC-BY-4.0 |
| 7 | **Qwen3-ASR 0.6B** | Audio Encoder + LLM Decoder · INT8 ONNX | ZH & ZH/EN code-switched refinement ASR with native hotwords & ITN | 987.67 MB | 4,614 ms | +1,017.3 MB | 0 MB | `726.4 ms / 5.59s` (`RTF 0.130`) | sherpa-onnx · CPU (5 P-cores) | Apache-2.0 |
| 8 | **Whisper-large-v3-turbo** | Encoder-Decoder 809M · INT4 OpenVINO | Pure English refinement ASR & heavy-BGM broadcast recovery | 477.52 MB | 2,864 ms | +667.8 MB | +497.4 MB | `326.1 ms / 7.15s` (`RTF 0.046`) | OpenVINO GenAI · Intel Arc GPU | MIT |
| 9 | **HY-MT1.5-1.8B** | Translation LLM 1.8B · INT4 OpenVINO | Primary ZH→EN & short EN→ZH NMT + hallucination fallback | 1,213.83 MB | 7,015 ms | +1,313.9 MB | +1,167.2 MB | `475.0 ms` (ZH→EN) / `492.2 ms` (EN→ZH) | OpenVINO GenAI · Intel Arc GPU | Tencent HY-MT |
| 10 | **Qwen3-8B** | General LLM 8.2B · INT4-CW OpenVINO | Long, complex EN→ZH translation (`/no_think`, compact prompt) | 4,749.40 MB | 11,449 ms | +4,667.3 MB | +4,536.8 MB | `1,272.9 ms` (14-word EN→ZH) | OpenVINO GenAI · Intel Arc GPU | Apache-2.0 |
| **Total** | **All 10 Models Resident** | — | — | **7,892.64 MB** | **~45.7 s** (async) | **8,668.7 MB** (total WS) | **6,201.4 MB** (shared) | — | CPU + Intel Arc GPU | — |

> **Memory Accounting Notes**:
> 1. **Unified Memory (UMA) Non-Double-Counting**: Intel Arc 140T shares physical LPDDR5x with the host CPU. The `6.20 GB` Shared GPU Memory is mapped within the host process's `8.67 GB` Working Set (total commit `11.15 GB`), not added on top of it.
> 2. **`Opus-MT` Load Time**: The `16.86 s` measurement includes one-time `transformers`/PyTorch import overhead for SentencePiece tokenizer initialization; loading the CTranslate2 weights alone takes <1 s.
> 3. **OpenVINO `.ov_cache` Disk Footprint**: Compiled GPU kernel blobs occupy `8.35 GB` in `models/.ov_cache/`, cutting `Qwen3-8B` warm load from >60 s to **11.45 s** and `Whisper-v3-turbo` to **2.86 s**.

### 3.2 Specialist Routing Rationale

- **ASR Routing**: `SenseVoiceSmall INT8` (`RTF 0.016`) powers 640 ms live drafts; `Whisper-large-v3-turbo INT4` (`RTF 0.046` on Arc GPU) provides superior English punctuation and broadcast-noise robustness; `Qwen3-ASR 0.6B INT8` (`RTF 0.130` on 5 P-cores) handles Chinese and code-switched proper nouns via LLM decoding and hotword biasing while naturally interleaving CPU and GPU utilization.
- **NMT Routing**: `Opus-MT 77M` (~33 ms) supplies live draft translations. Empirically, channel-wise INT4 `Qwen3-8B` excels at restructuring complex English clauses into idiomatic Chinese, but occasionally hallucinates proper nouns in ZH→EN. `HY-MT1.5-1.8B INT4` is translation-specialized, 2.5× faster (~475 ms), and faithful on ZH→EN entities. Routing ZH→EN and short EN→ZH to `HY-MT1.5` and complex EN→ZH to `Qwen3-8B` achieves both accuracy and speed.

---

## 4. Core Algorithms & Subsystem Design

### 4.1 Zero-Drop Capture & Zero-Swallow Endpointing

Four safeguards across [loopback.py](../backend/app/api/loopback.py) and [vad.py](../backend/app/pipeline/vad.py) prevent dropped words:

1. **32.7 s Ring Capture Buffer with Batch Draining**: Expanding WASAPI `pcm_queue` from `maxsize=64` (4.1 s) to `maxsize=512` (32.7 s, ~3 MB RAM) prevents silent chunk drops during multi-second GPU turns. Up to 4 queued 64 ms chunks (256 ms) are batch-drained per `ingest_pcm` call.
2. **Active-Region Speech-Ratio Gating**: Earlier versions computed `speech_ratio` over all buffered frames including leading `pre_roll` and trailing 640 ms silence, discarding genuine 2–3 word phrases around pauses (e.g., 320 ms speech yielding `10/38 = 0.26 < 0.30`). We explicitly subtract leading pre-roll frames $N_{\text{pre}}$ and trailing silence frames $N_{\text{trail}}$:
   $$\text{speech\_ratio}_{\text{active}} = \min\!\left(1.0,\; \frac{N_{\text{speech}}}{\max(1,\; N_{\text{total}} - N_{\text{pre}} - N_{\text{trail}})}\right)$$
   Paired with `pre_roll_ms = 320`, `tail_ms = 240`, `min_utt_ms = 220`, `min_rms_db = -54 dBFS`, and carrying the last 7 frames (224 ms) into `pre_roll` across silence cuts, short phrases and soft initial plosives are preserved intact.
3. **Semantic Patience & Energy-Valley Overlap Cuts**: Silence thresholds adapt over utterance duration (`640 ms` < 4.2 s → `420 ms` < 7.5 s → `220 ms` ≥ 7.5 s) and extend to `1,150–1,250 ms` when the latest draft ends on an incomplete syntactic cue (`is_incomplete_utterance`). Beyond the 7 s soft floor, the endpointer locates the minimum composite energy/VAD valley $s_i = p_i + 0.025(\text{RMS}_i - \overline{\text{RMS}})$ in the trailing 800 ms and carries 128 ms overlap forward, deduplicating 1–3 boundary tokens at the text layer.
4. **Cross-Segment Boundary Rebalancing**: Shifts dangling trailing clauses across adjacent same-speaker cards (`_rebalance_sentence_boundary`) and moves tiny 1–4 word English tails accidentally attached to Chinese turns forward onto the next English card.

### 4.2 Dual-Backbone Speaker Diarization & Online Clustering

In [diarization.py](../backend/app/pipeline/diarization.py):

1. **Parallel Dual-Backbone Embedding (384-d)**: Extracts voiced frames (within 18 dB of peak speech energy) without neural denoising, runs `CAM++ FP32` and `ERes2Net-EN` concurrently across 2 CPU threads, and L2-normalizes their weighted concatenation:
   $$\mathbf{e} = \frac{\left[\sqrt{0.45}\,\mathbf{e}_{\text{CAM++}},\;\; \sqrt{0.55}\,\mathbf{e}_{\text{ERes2Net}}\right]}{\left\|\,\cdot\,\right\|_2} \in \mathbb{R}^{384}$$
2. **Coarse-to-Fine No-Pause Change-Point Detection**: Stage 1 extracts 2–3 parallel 1.6 s probes; if all pairwise cosines ≥ `0.45` (dual-backbone; `0.54` single-backbone), the turn is certified single-speaker and ~25 sliding windows are skipped (~8× speedup). Stage 2 runs symmetric dual-window cosine valley detection and requires adjacent segment cosine < `0.36` before splitting.
3. **Multi-Prototype Online Clustering & Consolidation**: Drafts use strictly read-only `predict()`. With ≥ 4 registered speakers, damped cohort centering removes $0.25\,\bar{\boldsymbol{\mu}}$ shared room bias. Each speaker maintains a centroid plus up to 10 diverse exemplars ($0.62\,s_{\text{centroid}} + 0.38\,\max_k s_{\text{exemplar},k}$), admitting cross-channel/cross-lingual exemplars when margin ≥ `0.15` and duration ≥ `2.4 s`. Streaming turns < `1.45 s` never spawn new clusters, and `consolidate_minor_clusters()` retroactively merges early 1–2 turn noise clusters back into mature speakers without overriding human-edited labels.

### 4.3 Incremental Prefix Drafts, Zero-Redundancy ASR & State Machine

- **O(1) Prefix-Committed Drafts**: Commits 3.5 s chunks every 4.0 s (step 3.2 s, 0.3 s overlap) so SenseVoiceSmall decodes ≤ 4.0 s per tick (~45–88 ms) without truncating long drafts.
- **Zero-Redundancy Language Dispatch**: Confirmed English or Chinese drafts bypass duplicate CPU SenseVoice finalization and route straight to GPU `Whisper-v3-turbo` or CPU `Qwen3-ASR 0.6B` (with $O(N)$ Chinese spoken-numeral ITN).
- **Non-Blocking Preloading & Resilient UI**: `PipelineOrchestrator(defer_heavy_models=True)` opens port `8000` in <1 s and warms all 6 stages in a background thread while `/api/health` streams live progress lock-free. `SQLite WAL` enforces an immutable `revision_ledger` with FK-safe soft delete (`deleted=1`), and the UI tracks burst captions via `ResizeObserver` combined with explicit upward-scroll intent detection.

---

## 5. Operator, Memory & Heterogeneous Scheduling Optimizations

### 5.1 Quantified Optimization Matrix

| Optimization | Layer | Baseline | Optimized | Measured Gain | Portability Scope |
|---|---|---|---|---|---|
| Block-vectorized acoustic frontend (`process_block`) | Frontend | Frame-by-frame Python + scalar FFT | Contiguous `sosfilt` + batched `rfft` | Combined with VAD: **4.49×** | **Universal (CPU)** |
| VAD silence gating (vectorized energy / Silero ONNX) | Endpointing | 60 s audio `219.3 ms` (RTF 0.00365) | `48.8 ms` (RTF 0.00081); Silero `0.314 ms/frame` | **4.49×** (operator) / 100% NRR | **Universal (CPU)** |
| 48 kHz → 16 kHz polyphase resampling | Ingest | — | `0.377 ms / 1s audio` | **2,651.8× real-time** | **Universal (CPU)** |
| Pre-allocated contiguous endpointer + BLAS dot EMA | Endpointing | $O(N^2)$ `np.concatenate` + $O(N\log N)$ median | Zero-copy float32 ring + `np.dot` | Eliminates buffer reallocation jitter | **Universal (CPU)** |
| Vectorized centroid clustering (BLAS `gemv`) | Diarization | Python loop `140.06 µs / vec` | Pre-normalized matmul `52.47 µs / vec` | **2.67×** | **Universal (CPU)** |
| Coarse-to-fine change-point gating | Diarization | ~25 sliding windows / turn | 3 parallel probes on single-speaker turns | **~8× fewer embeddings** | **Universal (CPU)** |
| Parallel dual-backbone embedding | Diarization | Serial `158.1 ms` (`47.5 + 110.6`) | 2-thread parallel `~111 ms` (overlapped w/ ASR) | Hides primary latency; AUC **0.99970** | **Universal (multi-core CPU)** |
| Translation Memory exact cache | NMT | Opus-MT `23.7–46.4 ms` / LLM `475–1273 ms` | Hash hit `4.55–24.1 µs` | **984× – 10,196×** vs Opus-MT | **Universal (CPU)** |
| Span-level incremental re-translation | Editing | Full-sentence re-translation (10/10 spans) | Dirty-clause diff (1/10 spans) | Saves **50%–90%** edit re-translation cost | **Universal (CPU)** |
| Aho-Corasick glossary sentinel protection | NMT | Sequential regex passes | Single-pass automaton | $O(L)$ deterministic overhead | **Universal (CPU)** |
| **CPU + Intel Arc GPU overlap & XMX `batch=4`** | Scheduling | Serial CPU `15.60 s` (RTF 0.1738, 5.72 cores) | Heterogeneous `7.43 s` (RTF 0.0827, 2.36 cores) | **2.10× throughput**, **-58.7%** CPU cores | **Hardware-specific (Intel Arc GPU)** |
| **OpenVINO `KV_CACHE_PRECISION=u8` + `.ov_cache`** | GPU NMT | Cold graph compile >60 s per restart | Warm cached load `2.9–11.4 s` | **5×–10×** faster startup | **Hardware-specific (Intel Arc + OpenVINO)** |
| **`Qwen3-ASR 0.6B` pinned to 5 P-cores** | Threading | 10 threads spilling to E-cores (RTF 0.740) | 5 P-core threads (RTF 0.130–0.216) | **3.4× speedup** | **Hardware-specific (hybrid P/E CPUs)** |
| **Windows WASAPI native loopback** | Capture | Browser share dialog / acoustic echo | Direct digital loopback | Zero acoustic echo / room noise | **OS-specific (Windows)** |

### 5.2 Key Hardware Tuning Findings

1. **Hybrid-Core Thread Oversubscription**: On Intel Core Ultra 7 255H (6P + 8E), assigning 10 threads to `Qwen3-ASR 0.6B` forces ONNXRuntime barriers to stall on slower E-cores, degrading streaming RTF from **0.216 to 0.740**. Pinning to 5 P-cores (leaving 1 P-core for audio/web/diarization) delivers a **3.4×** speedup. Homogeneous desktop CPUs can raise `hardware.qwen3_asr_threads` via `models.config.json`.
2. **OpenVINO KV-Cache Constraint**: On OpenVINO 2026.1 with Intel Arc 140T drivers, `KV_CACHE_PRECISION="u4"` fails inside PagedAttention (`Expected 24, got 20`). Fixing `KV_CACHE_PRECISION="u8"` runs stably across all three GPU models.

---

## 6. Evaluation & Ablation Studies

### 6.1 Public Bilingual Streaming Benchmark Across SNRs

Evaluated on 10 public bilingual clips (LibriSpeech, AISHELL-1/2, THCHS-30, SenseVoice/Paraformer test sets across literary, news, technical meeting, ITN numbers, and 8 kHz narrowband domains, mixed with background music, HVAC pink noise, laptop fan/typing, and distant babble):

| Condition | Stack | ZH Strict CER ↓ | ZH ITN CER ↓ | EN WER ↓ | Speech Recall ↑ | chrF2 ↑ | BLEU-4 ↑ | Completeness ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Clean (10 clips) | SenseVoice + Opus-MT | 2.49% | 1.00% | 7.69% | 100.0% | 36.32 | 25.63 | 0.91 |
| Clean (10 clips) | SenseVoice + GTCRN + HY-MT1.5 | 2.49% | 1.00% | 8.79% | 100.0% | **42.46** | 25.36 | **0.95** |
| SNR 15 dB | SenseVoice + GTCRN + HY-MT1.5 | 9.45% | 7.96% | 7.69% | 100.0% | **40.83** | 24.85 | **0.98** |
| SNR 8 dB | SenseVoice + GTCRN + HY-MT1.5 | 9.45% | 8.46% | 10.99% | 100.0% | **43.03** | 24.71 | **1.00** |
| SNR 3 dB | SenseVoice + GTCRN + HY-MT1.5 | 11.44% | 10.45% | 16.48% | 100.0% | **40.42** | 22.64 | **0.97** |
| **Reference NMT** | Opus-MT 77M (CT2 INT8) | — | — | — | — | 27.19 | 15.81 | 0.74 |
| **Reference NMT** | **HY-MT1.5-1.8B (INT4 OV)** | — | — | — | — | **48.38** (+21.19) | **34.66** (+18.85) | **0.97** (+0.23) |

**Pure Noise Rejection (5 profiles × 4 s)**: Quiet room hiss, laptop fan/AC hum, keyboard typing, desk thumps, and HVAC pink noise all achieved **100.00% NRR**, **0.00 false triggers/min**, and **0.00 hallucinated chars/min**.

### 6.2 Multi-Turn Meeting Translation Quality

| Model & Mode | chrF2 ↑ | BLEU-4 ↑ | Completeness ↑ |
|---|---:|---:|---:|
| Opus-MT 77M (CT2 INT8, CPU) | 49.56 | 29.67 | 1.000 |
| HY-MT1.5-1.8B (Isolated, Arc GPU) | 60.50 | 39.20 | 1.000 |
| **HY-MT1.5-1.8B (Context-Aware, Arc GPU)** | **66.87** | **46.30** | **0.987** |

### 6.3 Multi-Corpus Speaker Diarization Benchmark (18 Speakers · 9 Scenarios + 3 Diagnostics)

Results on [diarization_eval.py](../benchmarks/diarization_eval.py) (3D-Speaker, CN-Celeb, VoxCeleb, multilingual clips):

| Scenario | Accuracy | Clusters | 9th+10th Overflow |
|---|---:|---:|---:|
| 1. Pool A: 8-Speaker Multi-Turn (24 turns) | **100.0% (16/16)** | 8/8 | 2/2 |
| 2. Pool B: Disjoint 8-Speaker Pool (24 turns) | 75.0% (12/16) | 8/8 | 1/2 |
| 3. Imbalanced (6 active + 2 rare) | **100.0% (14/14)** | 8/8 | 2/2 |
| 4. Short Turns (1.0 s) | **100.0% (8/8)** | 8/8 | 2/2 |
| 5. Ultra-Short Interjections (0.75 s) | **100.0% (8/8)** | 8/8 | 2/2 |
| 6. Noisy 15 dB Meeting | **100.0% (16/16)** | 8/8 | 2/2 |
| 7. Noisy 8 dB Meeting | **100.0% (8/8)** | 8/8 | 2/2 |
| 8. Extreme 3 dB Noisy Meeting | **100.0% (8/8)** | 8/8 | 2/2 |
| 9. Cross-Recording Same-Speaker (4 corpora) | **100.0% (4/4)** | — | — |
| **Overall (9 scenarios)** | **95.8% (92/96)** | **8/9 at 100%** | **15/16 (93.8%)** |
| 10a. Zero-Pause Switch (8 pairs) | **100.0% hit (8/8)** | 6/8 exact single | — |
| 10b. 3-Speaker Zero-Pause Chain | **Exact 2 boundaries** | 3.3s / 6.0s (gt 3.0s / 6.0s) | — |
| 10c. Human Relabel Feedback Recovery | **Pass (`follow=True`)** | Reassigned to `spk_2` | — |

### 6.4 Real-World Long-Form Streaming Acceptance

| Real-World Program | Duration | Primary Challenges | Stuck Drafts / Foreign Leaks / Snowballs | Term Recall | Speaker Convergence | Warm E2E RTF |
|---|---:|---|---|---|---|---:|
| **#10 Bloomberg Surveillance (EN)** | 100 s | Rapid financial speech, heavy studio music bed, dense entities | 0 / 0 / 0 | **6/6** (Bloomberg, New York, White House, Capitol Hill, Senate, Morgan Stanley) | **3/3** hosts/guests | **0.857** |
| **#11 CCTV *Face to Face* — Jensen Huang (ZH↔EN)** | 150 s | 4-condition speaker shift (studio EN / stage ZH / stage EN / studio ZH), applause & reverb | 0 / 0 / 0 | **6/6** + short paused word *"参加"* recovered | 5 (2 ghosts) → **Exact 3/3** (Jensen / Narrator / Reporter) | **0.870–1.013** |
| **#12 CCTV *Face to Face* — Liu Jingkang (ZH)** | 120 s | Pure Mandarin interview, hardware/brand terms, expressive prosody | 0 / 0 / 0 | **5/5** (竞争, 大疆, 内存, 刘靖康, 全景) | **3/3** | **0.768** |

### 6.5 Ablations & Negative Results

Four intuitive ideas were tested empirically and explicitly rejected:

1. **GTCRN Denoising Before Speaker Embedding (Negative)**: On the 16-clip bilingual interview probe, denoising inputs before `CAM++ FP32` lowered same-speaker cosine (`0.564 → 0.528`) and raised cross-speaker cosine (`0.147 → 0.188`), shrinking the separation gap from **0.417 to 0.340**. Neural speech enhancers distort high-frequency vocal-tract harmonics needed for speaker verification; GTCRN is therefore restricted strictly to heavy-BGM ASR recovery.
2. **Dynamic INT8 Quantization on `CAM++` (Negative)**: Post-training INT8 shrank the file from 28.3 MB to 8.6 MB but inflated cross-speaker cosine mean from `0.147` to `0.202` (gap `0.417 → 0.375`). Because FP32 runs in 47.5 ms and uses only 47.6 MB RAM, FP32 is now the default primary backbone.
3. **Monolingual Chinese `ERes2NetV2-ZH` on Bilingual Interviews (Negative)**: Despite strong Mandarin cohesion (0.627 same-speaker mean), `ERes2NetV2-ZH` (71.4 MB, 180 ms) inflated English cross-speaker similarity to 0.256 mean / 0.480 max (ROC-AUC 0.96148, 130 inversions). Pairing `CAM++ FP32` with `ERes2Net-EN` (54.8 MB combined, ~111 ms parallel) achieves **ROC-AUC 0.99970 (1 inversion / 3,375 pairs)**.
4. **Using `Qwen3-8B INT4` for All Translation Directions (Negative)**: Channel-wise INT4 `Qwen3-8B` occasionally hallucinates Chinese proper nouns in ZH→EN while adding ~1.27 s latency. Restricting `Qwen3-8B` to long complex EN→ZH and routing ZH→EN to `HY-MT1.5-1.8B` improves both entity fidelity and streaming throughput.

### 6.6 Automated Regression Suite

All **99 backend unit & integration tests** pass (`pytest backend/tests -q`, 40.50 s), verifying zero-swallow endpointing, unified configuration, diarization overflow & cross-channel bridging, human edit locks, incremental re-translation, FK-safe soft deletion, bilingual `SRT`/`CSV`/`JSONL` export, and non-blocking preload telemetry.

---

## 7. Known Limitations & Future Work

1. **Simultaneous Overlapped Speech**: The pipeline assigns a single speaker label per time span. Simultaneous greetings or cross-talk cannot currently be separated into parallel text tracks without adding a dedicated multi-speaker separation stage.
2. **Sub-600 ms Zero-Pause Interjections**: Brief 2–3 word interjections embedded directly at the onset of another speaker's continuous turn without pause fall below the minimum acoustic window required for reliable change-point localization.
3. **Non-Intel GPU Acceleration**: GPU acceleration currently targets Intel Arc via OpenVINO GenAI. Thanks to the modular configuration layer ([config.py](../backend/app/pipeline/config.py)), adding `llama.cpp` (CUDA / Metal) and `faster-whisper` adapters is isolated to the engine modules without touching orchestration or UI code.
4. **OpenVINO Cache Housekeeping**: `models/.ov_cache/` grows to ~8.35 GB when all three GPU models are enabled; automatic stale-driver cache pruning is planned for a future release.
