# LinguaDesk — Architecture & API Contract

**[English](contract.md) | [简体中文](contract.zh-CN.md)**

## 1. System Overview

LinguaDesk is an offline real-time bidirectional Chinese↔English speech transcription, speaker diarization, and translation desktop web application.

- **Backend (`backend/`)**: FastAPI + WebSocket, Python 3.10+, SQLite WAL persistence (`data/translate_system.db`), unified configuration (`backend/app/pipeline/config.py`), and a modular offline ML pipeline (`backend/app/pipeline/`) supporting ONNXRuntime, `sherpa-onnx`, CTranslate2, and OpenVINO GenAI with deterministic CPU fallbacks.
- **Frontend (`frontend/`)**: Vite + React + TypeScript single-page app featuring live bilingual captions, non-blocking model-loading progress banner, Windows WASAPI loopback / microphone capture, `.wav` upload, inline source/translation editing, upward segment merge, session/speaker/segment deletion, keyword recognition & keyword translation lexicon, immutable revision history, sticky auto-scroll (`ResizeObserver`), and focused-session export (`SRT`, `CSV`, `JSONL`).

---

## 2. Module Boundaries

- **Pipeline (`backend/app/pipeline/`)**:
  - `config.py`: Unified model path resolution, module feature flags, and hardware thread/device configuration (`models.config.json` + `LINGUADESK_*` env vars).
  - `contracts.py`: Shared dataclasses, enums, and engine contracts.
  - `vad.py`: Silero VAD v5 ONNX + block-vectorized `AcousticFrontend` + zero-copy `VoiceEndpointer` with active speech-ratio gating, semantic patience, and overlap-preserving valley cuts.
  - `operators.py`: `GtcrnNeuralDenoiser` and `CircularAudioRingBuffer`.
  - `diarization.py`: Dual-backbone parallel `SpeakerEmbedder` (`CAM++ FP32` + `ERes2Net-EN`), `NoPauseChangePointDetector`, and `OnlineSpeakerDiarizer` with multi-prototype exemplars, overflow detection, human relabel feedback, and online minor-cluster consolidation.
  - `asr.py`, `asr_whisper_ov.py`, `asr_qwen3.py`: Streaming draft ASR (`SenseVoiceSmall INT8`) and language-routed refinement ASR (`Whisper-large-v3-turbo INT4` GPU, `Qwen3-ASR 0.6B INT8` CPU with Chinese numeral ITN).
  - `nmt.py`, `nmt_hymt.py`: Three-tier bidirectional NMT router (`Opus-MT CT2 INT8` draft, `HY-MT1.5-1.8B INT4` primary, `Qwen3-8B INT4` complex EN→ZH) with Aho-Corasick sentinel glossary protection, TM cache, and span-level incremental re-translation.
  - `orchestrator.py`: Multi-session streaming orchestration, background non-blocking model preloading (`warmup_models_async`, `loading_status`), and cross-segment boundary rebalancing.
- **Domain & Storage (`backend/app/domain/`, `backend/app/storage/`)**:
  - `models.py`: Pydantic v2 request/response and entity schemas.
  - `db.py`: SQLite WAL repository, immutable `revision_ledger` triggers, FK-safe soft deletion (`deleted=1`) for revision-referenced sessions/speakers/segments, and session transcript exporters (`SRT` bilingual, `CSV` UTF-8 BOM, `JSONL`).
  - `state_machine.py`: `TranslationService` enforcing segment lifecycle (`draft` → `stable` → `confirmed`/`edited`), human-edit lock protection (`pending_candidate` adjudication), partial re-translation, and speaker merge/relabel propagation.
  - `pipeline_adapter.py`: Bridges `PipelineOrchestrator` events to `TranslationService`.
- **API (`backend/app/api/`)**:
  - `routes.py`: REST endpoints (`/api/*`).
  - `ws.py`: Session WebSocket handler (`/ws/sessions/{session_id}`).
  - `loopback.py`: Windows WASAPI loopback capture manager (`512`-chunk ring queue, batch draining).

---

## 3. REST API Contract (`/api`)

### Health & Model Preloading
- `GET /api/health` → `{ status, hardware, models, engine_tier, model_load, optimizations }`
  - Never blocks on `_engine_lock`.
  - `model_load`: `{ ready, stage, progress, current_model, elapsed_s, error, steps: [{ id, label, device, status, ms }] }`.

### Sessions & Export
- `POST /api/sessions` → `{ title?: str, max_speakers?: int (default 8) }` → `Session`
- `GET /api/sessions` → `list[Session]`
- `GET /api/sessions/{session_id}` → `{ session, speakers, segments }`
- `DELETE /api/sessions/{session_id}` → `{ deleted: bool, session_id: str }` (stops active loopback; soft-deletes if immutable revision rows exist)
- `GET /api/sessions/{session_id}/export?format=srt|csv|jsonl` → Downloadable bilingual transcript of the specified session (`application/x-subrip`, `text/csv`, or `application/x-ndjson`)
- `POST /api/sessions/{session_id}/audio-file` → Multipart `.wav` upload processed through the offline pipeline

### Segments
- `PATCH /api/sessions/{session_id}/segments/{segment_id}` → Edit `source_text`, `translated_text`, `speaker_id`, or `confirm: bool` → `{ segment, retranslated_spans, total_spans, revision }`
- `POST /api/sessions/{session_id}/segments/{segment_id}/candidate` → `{ action: "accept" | "reject" }` → `Segment`
- `POST /api/sessions/{session_id}/segments/{segment_id}/merge-up` → Merge segment into previous segment → `{ segment, removed_segment_id, speaker_updates }`
- `DELETE /api/sessions/{session_id}/segments/{segment_id}` → `{ deleted: bool, segment_id: str, speaker_updates }`

### Speakers
- `POST /api/sessions/{session_id}/speakers/{speaker_id}/rename` → `{ display_name: str }` → `Speaker`
- `POST /api/sessions/{session_id}/speakers/{speaker_id}/confirm` → `Speaker`
- `DELETE /api/sessions/{session_id}/speakers/{speaker_id}` → `{ deleted: bool, speaker_id: str, removed_segment_ids: list[str] }`

### Lexicon & Revisions
- `GET / POST /api/knowledge/hotwords`, `DELETE /api/knowledge/hotwords/{entry_id}` (Keyword Recognition)
- `GET / POST /api/knowledge/glossary`, `DELETE /api/knowledge/glossary/{entry_id}` (Keyword Translation)
- `GET / POST /api/knowledge/tm`, `DELETE /api/knowledge/tm/{entry_id}` (Internal TM API)
- `GET /api/revisions?session_id=...&limit=100` → `list[RevisionRecord]`
- `GET /api/revisions/export?format=jsonl|csv&session_id=...` → Download revision audit log

### Windows WASAPI System Loopback
- `GET /api/audio/loopback/devices` → `{ supported: bool, devices: [...] }`
- `GET /api/audio/loopback/status` → `{ supported, active, session_id, device_name, rms, error }`
- `POST /api/sessions/{session_id}/loopback/start` → `{ device_index?: int }` → `{ active, device_name }`
- `POST /api/sessions/{session_id}/loopback/stop` → `{ active }`

---

## 4. WebSocket Contract (`/ws/sessions/{session_id}`)

- **Client → Server**:
  - Binary frames: Int16 or Float32 16 kHz mono PCM audio chunks
  - JSON messages: `{ "type": "ping" }`, `{ "type": "flush" }`
- **Server → Client**:
  - `{ "type": "session_state", "session": ..., "speakers": [...], "segments": [...] }`
  - `{ "type": "segment_upsert", "segment": ... }`
  - `{ "type": "segment_delete", "segment_id": "..." }`
  - `{ "type": "speaker_upsert", "speaker": ... }`
  - `{ "type": "speaker_delete", "speaker_id": "..." }`
  - `{ "type": "speaker_overflow_warning", "active_count": 9, "max_speakers": 8, "message": "..." }`
  - `{ "type": "metrics_tick", "vad_active": bool, "rtf": float, "e2e_ms": float, "tm_hit_rate": float, "active_speakers": int }`

---

## 5. Core Segment Schema

```json
{
  "id": "seg_...",
  "session_id": "sess_...",
  "seq": 1,
  "start_ms": 0,
  "end_ms": 2400,
  "speaker_id": "spk_1",
  "speaker_name": "Speaker 1",
  "speaker_state": "confirmed | pending | overflow",
  "speaker_confidence": 0.91,
  "source_lang": "zh",
  "target_lang": "en",
  "source_text": "...",
  "translated_text": "...",
  "text_state": "draft | stable | confirmed | edited",
  "lock_state": "auto | human_confirmed | human_edited",
  "pending_candidate": null,
  "translation_source": "tm_exact | tm_fuzzy | model | stub",
  "latency_ms": 18.4,
  "glossary_hits": ["CISCE"],
  "hotword_hits": ["链博会"],
  "version": 1,
  "updated_at": "2026-12-07T00:00:00Z"
}
```
