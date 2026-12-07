# LinguaDesk — 架构与接口契约

**[English](contract.md) | [简体中文](contract.zh-CN.md)**

## 1. 系统概述

LinguaDesk 是一款本地离线中英双向实时语音转写、说话人区分与翻译桌面 Web 应用。

- **后端（`backend/`）**：基于 FastAPI + WebSocket、Python 3.10+、SQLite WAL 持久化（`data/translate_system.db`）、统一配置层（`backend/app/pipeline/config.py`）与模块化离线推理管线（`backend/app/pipeline/`），支持 ONNXRuntime、`sherpa-onnx`、CTranslate2 与 OpenVINO GenAI，并在缺少高阶模型时自动平滑降级。
- **前端（`frontend/`）**：基于 Vite + React + TypeScript 的单页应用，提供双语实时字幕流、非阻塞模型预热进度横幅、Windows WASAPI 内录与麦克风收音、`.wav` 音频导入、原文/译文即点即改、向上合并、会议/发言人/单句删除、关键词识别与关键词翻译词库、不可变修订记录、防突发丢锁滚动跟踪（`ResizeObserver`）以及聚焦会议导出（`SRT`、`CSV`、`JSONL`）。

---

## 2. 模块职责边界

- **推理管线（`backend/app/pipeline/`）**：
  - `config.py`：统一模型路径解析、模块功能开关与硬件设备/线程配置（支持 `models.config.json` 与 `LINGUADESK_*` 环境变量）。
  - `contracts.py`：共享数据结构、枚举与引擎协议定义。
  - `vad.py`：Silero VAD v5 ONNX、块级向量化声学前端 `AcousticFrontend` 与零拷贝端点检测器 `VoiceEndpointer`（剔除静默有效语音占比、语义耐心、能量谷重叠切分）。
  - `operators.py`：`GtcrnNeuralDenoiser` 按需神经降噪与 `CircularAudioRingBuffer`。
  - `diarization.py`：双核并行声纹编码器 `SpeakerEmbedder`（`CAM++ FP32` + `ERes2Net-EN`）、无停顿变点检测器 `NoPauseChangePointDetector` 与在线聚类器 `OnlineSpeakerDiarizer`（多原型库、超限溢出检测、人工改标反馈、在线小簇回顾合并）。
  - `asr.py`、`asr_whisper_ov.py`、`asr_qwen3.py`：实时草稿识别（`SenseVoiceSmall INT8`）与按语种分流的精修识别（GPU `Whisper-large-v3-turbo INT4`、CPU `Qwen3-ASR 0.6B INT8` 含中文数字 ITN）。
  - `nmt.py`、`nmt_hymt.py`：三层双向翻译路由（`Opus-MT CT2 INT8` 草稿、`HY-MT1.5-1.8B INT4` 主力、`Qwen3-8B INT4` 复杂英译中），内置 Aho-Corasick 关键词翻译哨兵保护、翻译记忆缓存与子句级局部增量重译。
  - `orchestrator.py`：多会话流式编排、后台非阻塞模型预热（`warmup_models_async`、`loading_status`）与跨句边界重平衡。
- **领域状态机与存储（`backend/app/domain/`、`backend/app/storage/`）**：
  - `models.py`：Pydantic v2 请求/响应与实体模型。
  - `db.py`：SQLite WAL 仓储、不可变修订账本 `revision_ledger` 触发器、兼容修订外键的软删除（`deleted=1`），以及聚焦会议导出器（双语 `SRT`、UTF-8 BOM `CSV`、`JSONL`）。
  - `state_machine.py`：`TranslationService` 状态机，维护句段生命周期（`draft` → `stable` → `confirmed`/`edited`）、人工编辑锁保护（`pending_candidate` 候选译文机制）、局部增量重译及发言人合并/改标联动。
  - `pipeline_adapter.py`：衔接 `PipelineOrchestrator` 事件流与 `TranslationService`。
- **接口层（`backend/app/api/`）**：
  - `routes.py`：REST 接口（`/api/*`）。
  - `ws.py`：会话 WebSocket 实时通道（`/ws/sessions/{session_id}`）。
  - `loopback.py`：Windows WASAPI 本机内录管理器（512 块环形缓冲与批量消费）。

---

## 3. REST 接口契约（前缀 `/api`）

### 健康检查与模型预热进度
- `GET /api/health` → `{ status, hardware, models, engine_tier, model_load, optimizations }`
  - 不阻塞在 `_engine_lock` 推理锁上。
  - `model_load`：`{ ready, stage, progress, current_model, elapsed_s, error, steps: [{ id, label, device, status, ms }] }`。

### 会议与导出
- `POST /api/sessions` → `{ title?: str, max_speakers?: int (默认 8) }` → `Session`
- `GET /api/sessions` → `list[Session]`
- `GET /api/sessions/{session_id}` → `{ session, speakers, segments }`
- `DELETE /api/sessions/{session_id}` → `{ deleted: bool, session_id: str }`（自动停止该会话内录；若存在不可变修订记录则执行软删除）
- `GET /api/sessions/{session_id}/export?format=srt|csv|jsonl` → 导出当前指定会议的双语转写结果
- `POST /api/sessions/{session_id}/audio-file` → 上传 `.wav` 音频并通过离线管线转译

### 句段操作
- `PATCH /api/sessions/{session_id}/segments/{segment_id}` → 修改 `source_text`、`translated_text`、`speaker_id` 或 `confirm: bool` → `{ segment, retranslated_spans, total_spans, revision }`
- `POST /api/sessions/{session_id}/segments/{segment_id}/candidate` → `{ action: "accept" | "reject" }` → `Segment`
- `POST /api/sessions/{session_id}/segments/{segment_id}/merge-up` → 将本句向上合并至上一句 → `{ segment, removed_segment_id, speaker_updates }`
- `DELETE /api/sessions/{session_id}/segments/{segment_id}` → `{ deleted: bool, segment_id: str, speaker_updates }`

### 发言人管理
- `POST /api/sessions/{session_id}/speakers/{speaker_id}/rename` → `{ display_name: str }` → `Speaker`
- `POST /api/sessions/{session_id}/speakers/{speaker_id}/confirm` → `Speaker`
- `DELETE /api/sessions/{session_id}/speakers/{speaker_id}` → `{ deleted: bool, speaker_id: str, removed_segment_ids: list[str] }`

### 词库与修订记录
- `GET / POST /api/knowledge/hotwords`、`DELETE /api/knowledge/hotwords/{entry_id}`（关键词识别）
- `GET / POST /api/knowledge/glossary`、`DELETE /api/knowledge/glossary/{entry_id}`（关键词翻译）
- `GET / POST /api/knowledge/tm`、`DELETE /api/knowledge/tm/{entry_id}`（内部翻译记忆接口）
- `GET /api/revisions?session_id=...&limit=100` → `list[RevisionRecord]`
- `GET /api/revisions/export?format=jsonl|csv&session_id=...` → 导出修订审计账本

### Windows WASAPI 本机内录
- `GET /api/audio/loopback/devices` → `{ supported: bool, devices: [...] }`
- `GET /api/audio/loopback/status` → `{ supported, active, session_id, device_name, rms, error }`
- `POST /api/sessions/{session_id}/loopback/start` → `{ device_index?: int }` → `{ active, device_name }`
- `POST /api/sessions/{session_id}/loopback/stop` → `{ active }`

---

## 4. WebSocket 契约（`/ws/sessions/{session_id}`）

- **客户端 → 服务端**：
  - 二进制帧：Int16 或 Float32 格式 16 kHz 单声道 PCM 音频块
  - JSON 控制消息：`{ "type": "ping" }`、`{ "type": "flush" }`
- **服务端 → 客户端**：
  - `{ "type": "session_state", "session": ..., "speakers": [...], "segments": [...] }`
  - `{ "type": "segment_upsert", "segment": ... }`
  - `{ "type": "segment_delete", "segment_id": "..." }`
  - `{ "type": "speaker_upsert", "speaker": ... }`
  - `{ "type": "speaker_delete", "speaker_id": "..." }`
  - `{ "type": "speaker_overflow_warning", "active_count": 9, "max_speakers": 8, "message": "..." }`
  - `{ "type": "metrics_tick", "vad_active": bool, "rtf": float, "e2e_ms": float, "tm_hit_rate": float, "active_speakers": int }`

---

## 5. 核心句段结构（Segment Schema）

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
