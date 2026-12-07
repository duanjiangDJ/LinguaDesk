# LinguaDesk

**[English](README.md) | [简体中文](README.zh-CN.md)**

离线中英双向实时语音转写、说话人区分与双语翻译桌面 Web 应用。全部识别、声纹聚类与神经翻译均在本地完成，不依赖外部云端 API。

> 完整的 10 模型资源画像、算子加速实测与消融分析见 [技术报告](docs/technical_report.zh-CN.md)，接口契约见 [架构与接口契约](docs/contract.zh-CN.md)，端到端界面录屏见 [功能演示视频](demo/linguadesk_demo.mp4)。

## 核心功能

- **实时双语转写与翻译**：支持本机系统内录（Windows WASAPI）、麦克风实时收音与 `.wav` 音频导入，自动识别中/英及中英混说并实时双向互译。
- **在线说话人区分**：基于 `3D-Speaker CAM++ FP32` + `ERes2Net-EN` 双核并行声纹融合、两阶段无停顿变点检测与在线小簇回顾合并，支持重命名、按人筛选与删除发言人。
- **即点即改与局部重译**：原文、译文均支持直接点击编辑，支持向上合并、删除单句，修订历史自动落盘。
- **关键词识别与关键词翻译**：支持自定义人名/专有名词识别偏置与固定译法。
- **聚焦会议双语导出**：支持将当前会议直接导出为 **SRT 双语字幕**、**CSV 表格（UTF-8 BOM）** 或 **JSONL**。
- **非阻塞模型预热**：启动后立即可打开界面并查看每个模型的实时加载进度。

---

## 模块化架构与按需拼装

系统按职责拆分为独立模块，均可通过根目录的 `models.config.json`（参考 [models.config.example.json](models.config.example.json)）或环境变量 `LINGUADESK_*` 开关与重定向路径，无需修改代码即可按机器算力自由组合：

| 流水线阶段 | 模块 | 默认模型 | 配置开关 / 路径键 | 可否独立关闭 |
|---|---|---|---|---|
| 音频前端与端点检测 | `backend/app/pipeline/vad.py` | Silero VAD v5 ONNX | `modules.enable_vad_gating` / `paths.vad` | 可降级为纯能量 VAD |
| 语音降噪（强背景音乐恢复） | `backend/app/pipeline/operators.py` | GTCRN ONNX | `modules.enable_gtcrn` / `paths.denoiser` | 是 |
| 说话人声纹区分（双核并行） | `backend/app/pipeline/diarization.py` | 3D-Speaker CAM++ FP32 + ERes2Net-EN | `modules.enable_diarization`, `enable_dual_speaker_ensemble` / `paths.diarizer`, `paths.diarizer_secondary` | 是（单核平滑回退） |
| 实时草稿识别 | `backend/app/pipeline/asr.py` | SenseVoiceSmall INT8 | `paths.asr_draft` | 必备（CPU 轻量层） |
| 高精度英文识别 | `backend/app/pipeline/asr_whisper_ov.py` | Whisper-large-v3-turbo INT4 (OpenVINO) | `modules.enable_whisper_ov` / `paths.asr_en` | 是（回退到 SenseVoice） |
| 高精度中文/混说识别 | `backend/app/pipeline/asr_qwen3.py` | Qwen3-ASR 0.6B INT8 | `modules.enable_qwen3_asr` / `paths.asr_zh` | 是（回退到 SenseVoice） |
| 实时草稿翻译 | `backend/app/pipeline/nmt.py` | Opus-MT ZH↔EN CT2 INT8 | `paths.nmt_draft_zh_en` / `paths.nmt_draft_en_zh` | 必备（CPU 轻量层） |
| 快速神经翻译 | `backend/app/pipeline/nmt_hymt.py` | HY-MT1.5-1.8B INT4 (OpenVINO) | `modules.enable_hymt` / `paths.nmt_fast` | 是（回退到 Opus-MT） |
| 高质量长句翻译 | `backend/app/pipeline/nmt_hymt.py` | Qwen3-8B INT4 (OpenVINO) | `modules.enable_qwen3_nmt` / `paths.nmt_quality` | 是（回退到 HY-MT / Opus-MT） |

### 典型拼装方案

- **轻量通用 CPU 方案**（任意 8 GB 笔记本、无需 GPU，磁盘 ~464 MB / 内存 ~1.01 GB）：仅下载 `--preset core`，并在 `models.config.json` 中关闭 `enable_whisper_ov`、`enable_qwen3_asr`、`enable_hymt`、`enable_qwen3_nmt`。
- **均衡双语方案**（纯 CPU + 16 GB 内存，磁盘 ~1.48 GB / 内存 ~2.06 GB）：`--preset core` + `--model qwen3_asr eres2net_en`。
- **完整高精度方案**（Intel Core Ultra + Arc GPU，推荐 32 GB 内存，磁盘 ~7.89 GB / 统一内存 ~8.67 GB）：`--preset all`，启用全部模块。

---

## 泛用性与硬件受限优化说明

### 1. 通用优化（跨平台、任意多核 CPU 均生效）
- **零拷贝连续缓冲端点检测 & 能量谷切分**（`vad.py`）：避免 $O(N^2)$ 拼接拷贝，剔除静默帧计算有效语音占比防吞字，长连读切分保留 128 ms 重叠。
- **块级 SIMD 滤波与频谱降噪**（`vad.py` `process_block`）：将逐帧 FFT 合并为整块向量化计算。
- **粗到细两阶段说话人变点 & 双核并行声纹**（`orchestrator.py`、`diarization.py`）：单人发言时仅做 3 探针校验跳过 ~25 次滑窗，`CAM++ FP32` 与 `ERes2Net-EN` 双线程并行推理。
- **Aho-Corasick 关键词翻译保护 + 局部增量重译**（`nmt.py`）：修改局部原文时仅重译变更子句。
- **SQLite WAL 事务存储与兼容不可变修订账本的软删除**（`db.py`）。

### 2. 硬件/系统受限优化（特定平台生效，其他平台自动降级）
| 优化项 | 适用条件 | 非目标环境表现与建议 |
|---|---|---|
| **Windows WASAPI 本机系统内录** | 仅 Windows（依赖 `pyaudiowpatch`） | macOS / Linux 下自动隐藏“本机内录”，仅保留“麦克风”与“导入音频”。 |
| **OpenVINO GPU INT4 推理 + `KV_CACHE_PRECISION=u8` + `.ov_cache`** | Intel Arc 核显/独显 + OpenVINO GenAI | 无 Intel GPU 时 OpenVINO 自动回退 CPU，但 8B 模型在纯 CPU 上较慢；建议在 `models.config.json` 中关闭 `enable_qwen3_nmt`（及按需关闭 `enable_hymt` / `enable_whisper_ov`），并将 `hardware.device_nmt` 设为 `"CPU"`。 |
| **`Qwen3-ASR 0.6B` 锁定 `qwen3_asr_threads = 5`** | 针对 Intel Core Ultra 大小核（6 P-core + 8 E-core）防止溢出到慢速 E 核 | 在纯大核桌面 CPU（如 AMD Ryzen / 全大核 Xeon / Apple Silicon）上可按物理核数适当调大 `hardware.qwen3_asr_threads`（例如 `6` 或 `8`）。 |
| **OpenVINO 编译缓存 `models/.ov_cache/`** | 绑定本机 GPU 驱动与 OpenVINO 版本 | 升级显卡驱动或迁移机器后请删除 `.ov_cache/` 让其重新生成。 |

---

## 快速开始

### 1. 安装后端依赖（Python 3.10+）

```bash
pip install -r backend/requirements.txt
```

### 2. 下载模型（统一脚本，支持全量或单模型自定义路径）

```bash
# 查看全部模型、大小、硬件要求与协议
python scripts/download_models.py --list

# 下载轻量通用 CPU 套装（约 464 MB）
python scripts/download_models.py --preset core

# 下载完整高精度套装
python scripts/download_models.py --preset all

# 统一指定根目录并自动生成 models.config.json
python scripts/download_models.py --preset all --models-dir D:\linguadesk-models --write-config

# 单独下载某一个模型到自定义路径并写入配置
python scripts/download_models.py --model qwen3_8b --dest D:\llm\qwen3-8b-int4-ov --write-config
```

> 也可直接复制 `models.config.example.json` 为 `models.config.json` 手动配置路径与开关，或通过环境变量 `LINGUADESK_CONFIG`、`LINGUADESK_MODELS_DIR`、`LINGUADESK_MODEL_<KEY>` 覆盖。

### 3. 构建前端（Node.js 18+）

```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. 启动服务

```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell 也可直接运行：

```powershell
.\scripts\start_app.ps1
```

打开浏览器访问 `http://127.0.0.1:8000`。

### 5. 运行测试

```bash
pytest backend/tests -q
```

---

## 文档索引

- [技术报告（简体中文）](docs/technical_report.zh-CN.md) | [Technical Report (English)](docs/technical_report.md)
- [架构与接口契约（简体中文）](docs/contract.zh-CN.md) | [API & Architecture Contract (English)](docs/contract.md)
- [仓库协作与 Agent 指南 (`AGENTS.md`)](AGENTS.md)
- [功能演示视频](demo/linguadesk_demo.mp4)

---

## 开源协议与第三方模型声明

- 本项目源代码采用 **[Apache License 2.0](LICENSE)** 开源协议。
- 本仓库不包含模型权重文件。通过下载脚本获取的第三方开源模型各自遵循其原始许可证：
  - Silero VAD / GTCRN / Whisper-large-v3-turbo：MIT License
  - 3D-Speaker CAM++ / ERes2Net-EN / SenseVoiceSmall / Qwen3-ASR / Qwen3-8B：Apache License 2.0
  - Helsinki-NLP Opus-MT：CC-BY-4.0
  - Tencent HY-MT1.5：Tencent HY-MT Community License
