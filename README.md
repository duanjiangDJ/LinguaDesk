# LinguaDesk

**[English](README.md) | [简体中文](README.zh-CN.md)**

Offline bidirectional Chinese↔English real-time speech transcription, speaker diarization, and neural translation desktop web app. All speech recognition, speaker embedding, and translation run locally with zero external cloud API dependencies.

> Read the full [Technical Report](docs/technical_report.md) for the complete 10-model inventory, measured RAM/VRAM footprints, operator benchmarks, and ablation studies. See the [API & Architecture Contract](docs/contract.md) and watch the [Functional Demo Video](demo/linguadesk_demo.mp4).

## Key Features

- **Real-Time Bilingual Transcription & Translation**: Supports native system loopback capture (Windows WASAPI & macOS 14.2+ CoreAudio Process Tap / BlackHole), microphone input, and `.wav` file import with automatic ZH/EN & code-switched detection and bidirectional translation.
- **Online Speaker Diarization**: Dual-backbone parallel speaker embeddings (`3D-Speaker CAM++ FP32` + `ERes2Net-EN`) with two-stage no-pause change-point detection, online minor-cluster consolidation, speaker renaming, filtering, and deletion.
- **Inline Editing & Incremental Re-Translation**: Click directly into any source or translated text to edit; supports upward segment merging, deletion, and an immutable revision ledger.
- **Keyword Recognition & Keyword Translation**: Configure custom proper nouns / names for ASR biasing and fixed term translations protected via Aho-Corasick sentinels.
- **Focused-Session Bilingual Export**: Export the currently active meeting directly to **bilingual SRT subtitles**, **CSV (UTF-8 BOM)**, or **JSONL**.
- **Non-Blocking Background Model Preloading**: The web UI opens immediately on startup while displaying live per-model loading progress.

---

## Modular Architecture & Custom Assembly

Each pipeline stage is decoupled behind a unified configuration layer ([`backend/app/pipeline/config.py`](backend/app/pipeline/config.py)). Copy [`models.config.example.json`](models.config.example.json) to `models.config.json` (or use `LINGUADESK_*` environment variables) to enable, disable, or repoint any model without editing code:

| Pipeline Stage | Module | Default Model | Config Toggle / Path Key | Optional? |
|---|---|---|---|---|
| Audio Frontend & Endpointing | `backend/app/pipeline/vad.py` | Silero VAD v5 ONNX | `modules.enable_vad_gating` / `paths.vad` | Falls back to energy VAD |
| On-Demand Neural Denoiser | `backend/app/pipeline/operators.py` | GTCRN ONNX | `modules.enable_gtcrn` / `paths.denoiser` | Yes |
| Speaker Diarization (Primary + Secondary) | `backend/app/pipeline/diarization.py` | 3D-Speaker CAM++ FP32 + ERes2Net-EN | `modules.enable_diarization`, `enable_dual_speaker_ensemble` / `paths.diarizer`, `paths.diarizer_secondary` | Yes (graceful single-backbone fallback) |
| Streaming Draft ASR | `backend/app/pipeline/asr.py` | SenseVoiceSmall INT8 | `paths.asr_draft` | Required (CPU lightweight tier) |
| High-Accuracy English ASR | `asr_whisper_ov.py` / `asr_whisper_mlx.py` | Whisper-large-v3-turbo (OpenVINO INT4 / Apple MLX Metal) | `modules.enable_whisper_ov` / `paths.asr_en` | Yes (falls back to SenseVoice) |
| High-Accuracy ZH / Code-Switched ASR | `backend/app/pipeline/asr_qwen3.py` | Qwen3-ASR 0.6B INT8 | `modules.enable_qwen3_asr` / `paths.asr_zh` | Yes (falls back to SenseVoice) |
| Streaming Draft NMT | `backend/app/pipeline/nmt.py` | Opus-MT ZH↔EN CT2 INT8 | `paths.nmt_draft_zh_en`, `paths.nmt_draft_en_zh` | Required (CPU lightweight tier) |
| Fast Neural NMT (ZH→EN & short EN→ZH) | `nmt_hymt.py` / `nmt_mlx.py` | HY-MT1.5-1.8B (OpenVINO INT4 / Apple MLX 4-bit) | `modules.enable_hymt` / `paths.nmt_fast` | Yes (falls back to Opus-MT) |
| Long Complex EN→ZH NMT | `nmt_hymt.py` / `nmt_mlx.py` | Qwen3-8B (OpenVINO INT4 / Apple MLX 4-bit) | `modules.enable_qwen3_nmt` / `paths.nmt_quality` | Yes (falls back to HY-MT / Opus-MT) |

### Recommended Assembly Presets

- **Lightweight Universal CPU (`--preset core`, ~464 MB disk / ~1.01 GB RAM)**: Runs on any 8 GB laptop with no GPU required. Disable `enable_whisper_ov`, `enable_qwen3_asr`, `enable_hymt`, and `enable_qwen3_nmt` in `models.config.json`.
- **Balanced Bilingual CPU (`--preset core` + `--model qwen3_asr eres2net_en`, ~1.48 GB disk / ~2.06 GB RAM)**: Strong Chinese/English recognition and dual-backbone speaker diarization on CPU-only machines.
- **Full Intel Heterogeneous Stack (`--preset all`, ~7.89 GB disk / ~8.67 GB unified RAM)**: Designed for Windows / Linux with Intel Core Ultra + Intel Arc GPU (≥ 16 GB RAM, 32 GB recommended).
- **Full Apple Silicon Metal Stack (`--preset macos` for ≥ 16 GB Mac, or `--preset macos_lite` for 8 GB Mac)**: Native MLX Metal GPU acceleration on M1/M2/M3/M4 Macs (`Whisper-large-v3-turbo`, `HY-MT1.5-1.8B-4bit`, `Qwen3-8B-4bit`) plus native macOS 14.2+ CoreAudio system audio loopback.

---

## Optimization Portability: Universal vs. Hardware-Specific

### 1. Universal Optimizations (Cross-Platform, Any Multi-Core CPU)
- **Zero-Copy Contiguous Endpointer & Energy-Valley Overlap Cuts** (`vad.py`): Eliminates $O(N^2)$ PCM copies, excludes pre-roll and trailing silence from active speech-ratio gating to prevent dropping short words around pauses, and carries 128 ms overlap across continuous cuts.
- **Block-Vectorized Acoustic Frontend** (`vad.py` `process_block`): Batches IIR high-pass filtering and FFT Wiener denoising across contiguous frame blocks.
- **Coarse-to-Fine Speaker Change-Point Detection & Parallel Dual-Backbone Embeddings** (`orchestrator.py`, `diarization.py`): Uses 3 parallel probes to skip ~25 sliding windows on single-speaker turns (~8× fewer embeddings) and runs `CAM++ FP32` + `ERes2Net-EN` concurrently on 2 CPU threads.
- **Aho-Corasick Keyword Translation Protection & Span-Level Incremental Re-Translation** (`nmt.py`): Linear-time term protection and dirty-clause re-translation when editing source text.
- **SQLite WAL + Immutable Revision Ledger with FK-Safe Soft Delete** (`db.py`).

### 2. Hardware / OS-Specific Optimizations (With Automatic Fallbacks)
| Optimization | Target Environment | Fallback & Tuning Notes |
|---|---|---|
| **Native System Audio Loopback** | Windows (`pyaudiowpatch` WASAPI) & macOS 14.2+ (CoreAudio Process Tap, zero virtual drivers) | On macOS 13 or custom setups, automatically detects BlackHole / Loopback / Soundflower via `sounddevice`. Hidden on Linux; microphone and `.wav` import always work. |
| **Apple Silicon MLX Metal GPU (`mlx-whisper` + `mlx-lm`)** | macOS arm64 (M1 / M2 / M3 / M4) | Automatically runs `Whisper-large-v3-turbo`, `HY-MT1.5-1.8B-4bit`, and `Qwen3-8B-4bit` on Metal GPU unified memory. Use `--preset macos_lite` on 8 GB Macs to skip the 8B LLM. |
| **OpenVINO GPU INT4 + `KV_CACHE_PRECISION=u8` + `.ov_cache`** | Windows / Linux with Intel Arc iGPU/dGPU + OpenVINO GenAI | Automatically falls back to CPU if no Intel GPU is present. On CPU-only hosts, disable `enable_qwen3_nmt` (and optionally `enable_hymt` / `enable_whisper_ov`) and set `hardware.device_nmt` to `"CPU"`. |
| **`Qwen3-ASR 0.6B` P-Core Thread Pinning (`qwen3_asr_threads = 5`)** | Intel Core Ultra hybrid P/E-core CPUs | Prevents synchronization stalls on slower E-cores (3.4× faster than 10 threads on Ultra 7 255H). On Apple Silicon Macs, `--write-config` auto-detects performance cores (`4` on base M2, `6`–`8` on M2 Pro/Max). |
| **Compiled Graph Cache (`models/.ov_cache/`)** | Bound to local Intel GPU driver & OpenVINO version | Delete `.ov_cache/` after driver upgrades or machine migration to rebuild automatically. |

---

## Quick Start

### macOS (Apple Silicon M1 / M2 / M3 / M4) — One-Command Setup

Requires macOS 14.2+ (for zero-driver system audio loopback), Python 3.10+, Node.js 18+, and Xcode Command Line Tools (`xcode-select --install`).

```bash
# 1. Install dependencies, compile native CoreAudio Tap helper, build UI, and download MLX models
#    (auto-selects --preset macos for >=16 GB RAM, or --preset macos_lite for 8 GB RAM)
bash scripts/setup_macos.sh

# 2. Launch LinguaDesk (serves UI at http://127.0.0.1:8000)
bash scripts/start_app.sh
```

> On first click of **System Audio Loopback**, grant permission in **System Settings → Privacy & Security → Screen & System Audio Recording** for your terminal app / `LinguaDesk Audio Tap`. On macOS 13, install [BlackHole 2ch](https://existential.audio/blackhole/) and it will be detected automatically.

### Windows / Linux Manual Setup

### 1. Install Backend Dependencies (Python 3.10+)

```bash
pip install -r backend/requirements.txt
```

### 2. Download Models (Unified Downloader)

List all available models with sizes, hardware requirements, and licenses:

```bash
python scripts/download_models.py --list
```

Download the lightweight universal CPU preset (~464 MB):

```bash
python scripts/download_models.py --preset core
```

Download the full stack (including Whisper-v3-turbo, Qwen3-ASR, ERes2Net-EN, HY-MT1.5, Qwen3-8B):

```bash
python scripts/download_models.py --preset all
```

Download to a custom root directory and automatically generate `models.config.json`:

```bash
python scripts/download_models.py --preset all --models-dir D:\linguadesk-models --write-config
```

Download a single model to a custom path and register it in `models.config.json`:

```bash
python scripts/download_models.py --model qwen3_8b --dest D:\llm\qwen3-8b-int4-ov --write-config
```

> You can also copy `models.config.example.json` to `models.config.json` or override any path via `LINGUADESK_CONFIG`, `LINGUADESK_MODELS_DIR`, or `LINGUADESK_MODEL_<KEY>`.

### 3. Build Frontend (Node.js 18+)

```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Start the Server

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Or on Windows PowerShell / macOS & Linux bash:

```powershell
# Windows
.\scripts\start_app.ps1
```

```bash
# macOS / Linux
bash scripts/start_app.sh
```

Open `http://127.0.0.1:8000` in your browser.

### 5. Run Tests

```bash
pytest backend/tests -q
```

---

## Documentation

- [Technical Report (English)](docs/technical_report.md) | [技术报告（简体中文）](docs/technical_report.zh-CN.md)
- [API & Architecture Contract (English)](docs/contract.md) | [接口与架构契约（简体中文）](docs/contract.zh-CN.md)
- [Agent & Contributor Guide (`AGENTS.md`)](AGENTS.md)
- [Functional Demo Video](demo/linguadesk_demo.mp4)

---

## License & Third-Party Models

- Source code in this repository is licensed under the **[Apache License 2.0](LICENSE)**.
- Model weights are not bundled in this repository. Downloaded third-party open-source models remain subject to their respective licenses:
  - Silero VAD / GTCRN / Whisper-large-v3-turbo: MIT License
  - 3D-Speaker CAM++ / ERes2Net-EN / SenseVoiceSmall / Qwen3-ASR / Qwen3-8B: Apache License 2.0
  - Helsinki-NLP Opus-MT: CC-BY-4.0
  - Tencent HY-MT1.5: Tencent HY-MT Community License
