# AGENTS.md — Repository Guide for Coding Agents & Contributors

This repository implements **LinguaDesk**, an offline bidirectional Chinese↔English real-time speech transcription, speaker diarization, and neural translation desktop web application.

---

## 1. Repository Layout

- `backend/app/main.py`: FastAPI entrypoint (`create_app`), static SPA serving (`frontend/dist/`), and non-blocking background model preloading (`defer_heavy_models=True`).
- `backend/app/pipeline/`: Modular offline ML pipeline:
  - `config.py`: Unified model path resolution (`models.config.json` + `LINGUADESK_*` env vars), module toggles, and hardware settings.
  - `vad.py`: Silero VAD v5 ONNX, block-vectorized `AcousticFrontend`, zero-copy `VoiceEndpointer` with active speech-ratio gating and energy-valley overlap cuts.
  - `operators.py`: `GtcrnNeuralDenoiser` and `CircularAudioRingBuffer`.
  - `diarization.py`: Dual-backbone parallel `SpeakerEmbedder` (`CAM++ FP32` + `ERes2Net-EN`), `NoPauseChangePointDetector`, and `OnlineSpeakerDiarizer`.
  - `asr.py`, `asr_whisper_ov.py`, `asr_qwen3.py`: Streaming draft ASR (`SenseVoiceSmall`) and language-routed refinement ASR (`Whisper-large-v3-turbo` GPU, `Qwen3-ASR 0.6B` CPU).
  - `nmt.py`, `nmt_hymt.py`: Three-tier NMT router (`Opus-MT` draft, `HY-MT1.5-1.8B` primary, `Qwen3-8B` complex EN→ZH), Aho-Corasick glossary protection, TM cache, and span-level incremental re-translation.
  - `orchestrator.py`: Multi-session orchestration, background model preloader (`warmup_models_async`, `loading_status`), and cross-segment boundary rebalancing.
- `backend/app/domain/`: Pydantic models (`models.py`), transactional `TranslationService` state machine (`state_machine.py`), and `OrchestratorAdapter` (`pipeline_adapter.py`).
- `backend/app/storage/db.py`: SQLite WAL persistence, immutable `revision_ledger`, FK-safe soft deletion, and bilingual `SRT`/`CSV`/`JSONL` exporters.
- `backend/app/api/`: REST routes (`routes.py`), WebSocket session channel (`ws.py`), and Windows WASAPI loopback manager (`loopback.py`).
- `backend/tests/`: Pytest regression suite (`99` tests).
- `frontend/`: Vite + React 18 + TypeScript single-page UI (`src/App.tsx`, `src/components/`, `src/lib/`).
- `scripts/download_models.py`: Unified model downloader supporting presets (`core`, `sota`, `all`), single-model custom `--dest`, and `--write-config`.
- `benchmarks/`: Diarization, streaming, operator, and real-world evaluation harnesses.
- `docs/`: Bilingual technical report (`technical_report.md` / `.zh-CN.md`) and API contract (`contract.md` / `.zh-CN.md`).

---

## 2. Standard Commands

```bash
# Backend tests (must stay 100% green before committing)
pytest backend/tests -q -p no:cacheprovider

# Frontend type-check & production bundle
cd frontend && npm run build

# Run local server (serves bundled UI at http://127.0.0.1:8000)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Inspect / download models
python scripts/download_models.py --list
python scripts/download_models.py --preset core

# Run speaker diarization benchmark (requires downloaded diarization models + eval audio)
python benchmarks/diarization_eval.py
```

---

## 3. Architectural Invariants (Do Not Break)

1. **Never pass GTCRN-denoised PCM into `SpeakerEmbedder`**: Empirically degrades speaker separation gap (`0.417 → 0.340`). Keep GTCRN strictly on heavy-BGM ASR recovery paths; speaker embeddings must use voiced frames from the raw/HPF signal.
2. **Prefer `CAM++ FP32` over dynamic `INT8` for speaker embeddings**: Dynamic INT8 quantization inflates cross-speaker cosine (`0.147 → 0.202`). When `eres2net_en.onnx` is present, keep dual-backbone parallel fusion enabled by default (`0.45×CAM++ + 0.55×ERes2Net-EN`).
3. **Keep `KV_CACHE_PRECISION="u8"` on OpenVINO GPU**: `"u4"` triggers PagedAttention stride crashes on Intel Arc drivers.
4. **Keep `Qwen3-ASR 0.6B` default threads at 5 (`qwen3_asr_threads=5`)**: Prevents hybrid P/E-core oversubscription stalls on Intel Core Ultra CPUs; users on homogeneous CPUs can override via `models.config.json`.
5. **Never block `GET /api/health` on `_engine_lock`**: Health polling drives the live model-loading UI banner and must respond immediately even while OpenVINO models are loading or translating.
6. **Respect `revision_ledger` immutability**: `revision_ledger` has SQLite `BEFORE UPDATE` and `BEFORE DELETE` abort triggers. Always use the soft-delete (`deleted=1`) path in `db.py` when deleting sessions, speakers, or segments referenced by revisions.
7. **Protect human edits (`lock_state != "auto"`)**: Background model refinements and online `speaker_merged` consolidation must never overwrite human-edited or human-confirmed text/speaker labels; model suggestions go into `pending_candidate`.
8. **Preserve zero-swallow VAD & loopback invariants**:
   - Compute `speech_ratio` strictly over active frames (excluding leading `pre_roll` and trailing silence).
   - Keep `loopback.py` `pcm_queue` large (`maxsize=512`) so live WASAPI callbacks never drop audio during multi-second GPU turns.
9. **Keep UI copy concise and human**: Avoid verbose technical-jargon copy or in-app test/demo buttons in the production web UI.

---

## 4. Git & Hygiene Rules

- **Never commit** model weights (`models/`), OpenVINO caches (`models/.ov_cache/`), local config overrides (`models.config.json`), local SQLite databases (`data/*.db*`), benchmark audio (`benchmarks/datasets/`), build artifacts (`frontend/dist/`, `frontend/node_modules/`), or local notes (`需求.md`).
- **Never hardcode** local drive paths, usernames, or Python interpreter paths in tracked files; resolve paths relative to `REPO_ROOT` or via `PipelineConfig` / environment variables.
- **Keep docs bilingual**: Default documents (`README.md`, `docs/technical_report.md`, `docs/contract.md`) are in English with matching `.zh-CN.md` companions and top-of-file language switchers.
- **License**: All new source files are contributed under **Apache License 2.0**.
