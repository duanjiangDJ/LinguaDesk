"""End-to-end streaming orchestration: audio -> VAD -> diarization -> ASR -> NMT."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .asr import TimeFixture, TwoPassAsrEngine
from .config import PipelineConfig, is_apple_silicon
from .contracts import (
    FRAME_MS,
    FRAME_N,
    SR,
    AudioFrame,
    AsrHypothesis,
    EngineKind,
    LockState,
    ModelFingerprint,
    MtOutput,
    PipelineMetrics,
    SpeakerAssignment,
    SpeakerState,
    TextState,
    TranslationSource,
    Utterance,
    detect_lang,
    ms_to_samples,
    new_id,
    samples_to_ms,
    stable_hash,
    utc_now_iso,
)
from .diarization import NoPauseChangePointDetector, OnlineSpeakerDiarizer, SpeakerEmbedder
from .nmt import BidirectionalNmtEngine
from .operators import CircularAudioRingBuffer, GtcrnNeuralDenoiser
from .vad import (
    AcousticFrontend,
    OptimizedEnergyVad,
    SileroOnnxVad,
    VoiceEndpointer,
    is_continuation_start,
    is_incomplete_utterance,
)

__all__ = [
    "AudioRingBuffer", "resample_to_16k", "PipelineEvent", "PipelineOrchestrator",
    "generate_demo_meeting_events", "build_demo_script", "synthesize_voice", "load_model_manifest",
]

REPO_ROOT = Path(__file__).resolve().parents[3]


# ===========================================================================
# Model manifest
# ===========================================================================
def load_model_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    p = Path(path) if path else REPO_ROOT / "models" / "manifest.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"models": [], "cache_root": str(REPO_ROOT / "models"), "version": "0"}


# ===========================================================================
# Audio helpers
# ===========================================================================
class AudioRingBuffer:
    """Bounded ring buffer of float32 mono PCM (session-level rolling window)."""

    def __init__(self, max_samples: int = SR * 120) -> None:
        self.max_samples = int(max_samples)
        self._buf = np.zeros(0, dtype=np.float32)
        self.total_samples = 0

    def push(self, pcm: np.ndarray) -> None:
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self.total_samples += x.size
        self._buf = np.concatenate([self._buf, x])
        if self._buf.size > self.max_samples:
            self._buf = self._buf[-self.max_samples:]

    def snapshot(self, n: int | None = None) -> np.ndarray:
        if n is None or n >= self._buf.size:
            return self._buf.copy()
        return self._buf[-n:].copy()

    def clear(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self.total_samples = 0

    def __len__(self) -> int:
        return int(self._buf.size)


def resample_to_16k(pcm: np.ndarray, sample_rate: int = SR) -> np.ndarray:
    """Robust 48k/44.1k -> 16k. scipy polyphase when available, else FIR+interp."""
    x = np.asarray(pcm)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype != np.float32:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x = x.reshape(-1)
    if sample_rate == SR or x.size == 0:
        return x
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(SR), int(sample_rate))
        return np.asarray(resample_poly(x, SR // g, int(sample_rate) // g), dtype=np.float32)
    except Exception:
        pass
    n_out = int(round(x.size * SR / float(sample_rate)))
    if n_out <= 0:
        return np.zeros(0, np.float32)
    if sample_rate > SR:
        cutoff = 0.45 * SR / float(sample_rate)
        taps = 63
        m = np.arange(taps) - (taps - 1) / 2.0
        h = np.sinc(2 * cutoff * m) * np.hamming(taps)
        h = (h / h.sum()).astype(np.float32)
        x = np.convolve(x, h, mode="same")
    idx = np.arange(n_out) * (sample_rate / float(SR))
    return np.interp(idx, np.arange(x.size), x).astype(np.float32)


@dataclass(slots=True)
class PipelineEvent:
    type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.payload}


# ===========================================================================
# Session runtime
# ===========================================================================
@dataclass
class SessionRuntime:
    session_id: str
    max_speakers: int = 8
    title: str = ""
    vad: Any = None
    frontend: AcousticFrontend | None = None
    denoiser: GtcrnNeuralDenoiser | None = None
    endpointer: VoiceEndpointer | None = None
    asr: TwoPassAsrEngine | None = None
    whisper_asr: Any = None
    embedder: SpeakerEmbedder | None = None
    diarizer: OnlineSpeakerDiarizer | None = None
    change_point: NoPauseChangePointDetector | None = None
    nmt: BidirectionalNmtEngine | None = None
    ring: CircularAudioRingBuffer | None = None
    seq: int = 0
    t_ms: float = 0.0
    leftover: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    segments: list[dict[str, Any]] = field(default_factory=list)
    speakers: dict[str, dict[str, Any]] = field(default_factory=dict)
    e2e_ms: list[float] = field(default_factory=list)
    draft_ms: list[float] = field(default_factory=list)
    stable_ms: list[float] = field(default_factory=list)
    nmt_ms: list[float] = field(default_factory=list)
    audio_ms: float = 0.0
    proc_sec: float = 0.0
    overflow_warned: bool = False
    text_source: str = "model"
    seq_segment: int = 0
    context_history: list[tuple[str, str]] = field(default_factory=list)
    last_draft_utt_id: str = ""
    last_draft_t_start_ms: float = -1.0
    last_draft_text: str = ""
    last_draft_lang: str = "en"
    draft_prefix_utt_id: str = ""
    draft_prefix_samples: int = 0
    draft_prefix_text: str = ""
    draft_prefix_lang: str = "en"
    last_draft_asg_utt: str = ""
    last_draft_asg: SpeakerAssignment | None = None
    last_draft_mt_utt: str = ""
    last_draft_mt_src: str = ""
    last_draft_mt: MtOutput | None = None
    cached_utt_emb: tuple[str, np.ndarray] | None = None
    last_final: dict[str, Any] | None = None

    def speaker_row(self, sid: str) -> dict[str, Any]:
        row = self.speakers.get(sid)
        if row is None:
            row = {
                "speaker_id": sid,
                "display_name": sid.replace("spk_", "Speaker "),
                "state": SpeakerState.CONFIRMED.value,
                "confidence": 0.0,
                "segments": 0,
            }
            self.speakers[sid] = row
        return row


# ===========================================================================
# Orchestrator
# ===========================================================================
class PipelineOrchestrator:
    """Multi-session offline pipeline. Thread-quota aware, deterministic."""

    def __init__(
        self,
        *,
        model_dir: str | os.PathLike[str] | None = None,
        config: PipelineConfig | None = None,
        max_speakers: int = 8,
        enable_vad_gating: bool | None = None,
        enable_tm: bool | None = None,
        enable_glossary: bool | None = None,
        enable_incremental: bool | None = None,
        threads: dict[str, int] | None = None,
        vad_model: str | os.PathLike[str] | None = None,
        embedder_model: str | os.PathLike[str] | None = None,
        use_gtcrn: bool | None = None,
        asr_backend: str = "sensevoice",
        nmt_backend: str = "auto",
        defer_heavy_models: bool = False,
    ) -> None:
        self.config = config or PipelineConfig.load(models_dir=model_dir)
        self.model_dir = Path(model_dir) if model_dir else self.config.models_dir
        self.max_speakers = int(max_speakers)
        self.enable_vad_gating = bool(
            self.config.modules.enable_vad_gating if enable_vad_gating is None else enable_vad_gating
        )
        self.use_gtcrn = bool(self.config.modules.enable_gtcrn if use_gtcrn is None else use_gtcrn)
        self.asr_backend = (asr_backend or "sensevoice").lower()
        self.nmt_backend = (nmt_backend or "auto").lower()
        self.defer_heavy_models = bool(defer_heavy_models)
        self.threads = {
            "asr": self.config.hardware.asr_threads,
            "nmt": self.config.hardware.nmt_threads,
            "embed": self.config.hardware.embed_threads,
            "vad": self.config.hardware.vad_threads,
            **(threads or {}),
        }
        self._cpu_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="linguadesk-cpu")
        self.manifest = load_model_manifest()
        self.sessions: dict[str, SessionRuntime] = {}
        self._vad_model = vad_model or (self.config.paths.vad if self.config.paths.vad.is_file() else None)
        self._embedder_model = embedder_model or (
            self.config.paths.diarizer if self.config.paths.diarizer.is_file() else None
        )
        self._gtcrn: GtcrnNeuralDenoiser | None = None
        self._whisper_asr: Any = None
        self._whisper_ov: Any = None
        self._qwen3_asr: Any = None

        self._load_lock = threading.Lock()
        self._load_thread: threading.Thread | None = None
        self._load_started_at: float | None = None
        self._load_finished_at: float | None = None
        self._load_stage: str = "starting" if self.defer_heavy_models else "ready"
        self._load_current: str = "准备加载模型…" if self.defer_heavy_models else ""
        self._load_error: str = ""
        gpu_label = "Metal" if is_apple_silicon() else "GPU"
        self._load_steps: list[dict[str, Any]] = [
            {"id": "frontend", "label": "语音检测与声纹", "device": "CPU", "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 8},
            {"id": "draft", "label": "实时草稿引擎", "device": "CPU", "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 12},
            {"id": "whisper_ov", "label": "Whisper 英文识别", "device": gpu_label, "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 18},
            {"id": "qwen3_asr", "label": "Qwen3 语音识别", "device": "CPU", "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 17},
            {"id": "hymt", "label": "HY-MT 翻译模型", "device": gpu_label, "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 15},
            {"id": "qwen3_nmt", "label": "Qwen3 翻译模型", "device": gpu_label, "status": "pending" if self.defer_heavy_models else "done", "ms": 0.0, "weight": 30},
        ]

        if not self.defer_heavy_models:
            self._init_eager_models()
        self._enable_tm = bool(self.config.modules.enable_tm if enable_tm is None else enable_tm)
        self._enable_glossary = bool(
            self.config.modules.enable_glossary if enable_glossary is None else enable_glossary
        )
        self._enable_incremental = bool(
            self.config.modules.enable_incremental if enable_incremental is None else enable_incremental
        )
        self._hotwords: list[str] = []
        self._glossary: list[dict] = []
        self._rebuild_optimizations()

    def _load_whisper_refiner(self) -> Any:
        ov_dir = self.config.paths.asr_en
        try:
            from .asr_whisper_ov import get_openvino_whisper

            if ov_dir.is_dir():
                eng = get_openvino_whisper(ov_dir)
                if eng is not None:
                    return eng
        except Exception:
            pass
        try:
            from .asr_whisper_mlx import get_mlx_whisper

            for cand in (
                ov_dir,
                self.model_dir / "asr" / "whisper-large-v3-turbo-mlx",
                self.model_dir / "asr" / "whisper-large-v3-turbo-mlx-4bit",
            ):
                if cand.is_dir():
                    eng = get_mlx_whisper(cand)
                    if eng is not None:
                        return eng
        except Exception:
            pass
        return None

    def _init_eager_models(self) -> None:
        if self.use_gtcrn:
            gtcrn_path = self.config.paths.denoiser
            if gtcrn_path.is_file():
                cand = GtcrnNeuralDenoiser(model_path=gtcrn_path)
                if cand.available:
                    self._gtcrn = cand
        if self.asr_backend == "whisper_turbo":
            try:
                from .asr_whisper import WhisperTurboAsrEngine

                w_dir = self.model_dir / "asr" / "whisper-large-v3-turbo"
                if w_dir.is_dir():
                    cand_w = WhisperTurboAsrEngine(model_dir=w_dir, threads=self.threads["asr"])
                    if cand_w.available:
                        self._whisper_asr = cand_w
            except Exception:
                self._whisper_asr = None
        if self.asr_backend in ("sensevoice", "auto", "hybrid"):
            if self.config.modules.enable_whisper_ov:
                self._whisper_ov = self._load_whisper_refiner()
            if self.config.modules.enable_qwen3_asr:
                try:
                    from .asr_qwen3 import get_qwen3_asr

                    q3_dir = self.config.paths.asr_zh
                    if q3_dir.is_dir():
                        self._qwen3_asr = get_qwen3_asr(
                            q3_dir, threads=min(self.config.hardware.qwen3_asr_threads, self.threads["asr"])
                        )
                except Exception:
                    self._qwen3_asr = None

    def _rebuild_optimizations(self) -> None:
        whisper_opt = None
        if self._whisper_ov is not None:
            whisper_opt = (
                "whisper_v3_turbo_mlx_metal"
                if getattr(self._whisper_ov, "device", "") == "Metal"
                else "whisper_v3_turbo_openvino_gpu"
            )
        llm_opt = None
        if self.nmt_backend in ("auto", "hymt"):
            llm_opt = "qwen3_8b_or_hymt_mlx_metal" if is_apple_silicon() else "qwen3_8b_or_hymt_openvino_int4"
        opts = [
            "vad_silence_gating" if self.enable_vad_gating else None,
            "fused_simd_block_frontend",
            "zero_copy_overlap_endpointer",
            "gtcrn_neural_denoiser" if self._gtcrn is not None else None,
            "circular_o1_ring_buffer",
            "aho_corasick_glossary",
            "coarse_to_fine_diarization",
            "bounded_cached_draft_pass",
            "vectorized_embedding",
            "vectorized_clustering",
            "tm_exact_fuzzy_cache" if self._enable_tm else None,
            "incremental_retranslation" if self._enable_incremental else None,
            "glossary_sentinel_protection" if self._enable_glossary else None,
            "hotword_post_correction",
            "two_pass_asr",
            "qwen3_asr_0.6b_zh_en" if self._qwen3_asr is not None else None,
            whisper_opt,
            llm_opt,
            "thread_quota",
        ]
        self.optimizations = [o for o in opts if o]

    # -- background model preloading & live progress ----------------------
    def _set_step(self, step_id: str, status: str, *, ms: float | None = None, current: str | None = None) -> None:
        with self._load_lock:
            for s in self._load_steps:
                if s["id"] == step_id:
                    s["status"] = status
                    if ms is not None:
                        s["ms"] = float(ms)
                    break
            if current is not None:
                self._load_current = current

    def loading_status(self) -> dict[str, Any]:
        """Lock-free/fast snapshot of offline model preloading progress for `/api/health`."""
        with self._load_lock:
            total_w = sum(int(s["weight"]) for s in self._load_steps) or 100
            done_w = 0.0
            for s in self._load_steps:
                st = s["status"]
                if st in ("done", "skipped"):
                    done_w += float(s["weight"])
                elif st == "loading":
                    done_w += float(s["weight"]) * 0.25
            if self._load_stage == "ready":
                pct = 100
            else:
                pct = min(99, max(0, int(round(done_w * 100.0 / total_w))))
            now = time.perf_counter()
            if self._load_started_at is None:
                elapsed = 0.0
            elif self._load_finished_at is not None:
                elapsed = self._load_finished_at - self._load_started_at
            else:
                elapsed = now - self._load_started_at
            return {
                "ready": self._load_stage == "ready",
                "stage": self._load_stage,
                "progress": pct,
                "current_model": self._load_current,
                "elapsed_s": round(max(0.0, elapsed), 1),
                "error": self._load_error,
                "steps": [
                    {
                        "id": s["id"],
                        "label": s["label"],
                        "device": s["device"],
                        "status": s["status"],
                        "ms": round(float(s["ms"]), 1),
                    }
                    for s in self._load_steps
                ],
            }

    def warmup_models_async(self) -> None:
        """Warm up all local ASR/NMT/VAD/CAM++ models in a background thread so HTTP stays responsive."""
        with self._load_lock:
            if self._load_thread is not None and self._load_thread.is_alive():
                return
            if self._load_stage == "ready":
                return
            self._load_stage = "loading"
            self._load_started_at = time.perf_counter()
            self._load_finished_at = None
            self._load_error = ""
            t = threading.Thread(target=self._warmup_worker, name="linguadesk-model-loader", daemon=True)
            self._load_thread = t
            t.start()

    def _warmup_worker(self) -> None:
        errors: list[str] = []
        try:
            # 1. Frontend: Silero VAD + GTCRN + CAM++
            self._set_step("frontend", "loading", current="正在加载语音检测与声纹模型…")
            t0 = time.perf_counter()
            try:
                _ = self._make_vad()
                if self.use_gtcrn:
                    gtcrn_path = self.config.paths.denoiser
                    if gtcrn_path.is_file():
                        cand = GtcrnNeuralDenoiser(model_path=gtcrn_path)
                        if cand.available:
                            self._gtcrn = cand
                            for rt in list(self.sessions.values()):
                                if rt.denoiser is None:
                                    rt.denoiser = cand
                _ = SpeakerEmbedder(self._embedder_model)
                self._set_step("frontend", "done", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"frontend: {exc}")
                self._set_step("frontend", "error", ms=(time.perf_counter() - t0) * 1000.0)

            # 2. Draft engines: SenseVoiceSmall + Opus-MT
            self._set_step("draft", "loading", current="正在加载实时草稿引擎…")
            t0 = time.perf_counter()
            try:
                _ = TwoPassAsrEngine(self.model_dir, hotwords=self._hotwords, threads=self.threads["asr"])
                from .nmt import _get_ct2

                for cand_dir in (self.config.paths.nmt_draft_zh_en, self.config.paths.nmt_draft_en_zh):
                    if (cand_dir / "model.bin").is_file():
                        _get_ct2(cand_dir, compute_type="int8", threads=self.threads["nmt"])
                self._set_step("draft", "done", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"draft: {exc}")
                self._set_step("draft", "error", ms=(time.perf_counter() - t0) * 1000.0)

            # 3. Whisper-large-v3-turbo (OpenVINO GPU or Apple Silicon MLX Metal)
            self._set_step("whisper_ov", "loading", current="正在加载 Whisper 英文识别模型…")
            t0 = time.perf_counter()
            try:
                if self.config.modules.enable_whisper_ov and self.asr_backend in ("sensevoice", "auto", "hybrid"):
                    self._whisper_ov = self._load_whisper_refiner()
                    self._set_step(
                        "whisper_ov",
                        "done" if self._whisper_ov is not None else "skipped",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                else:
                    self._set_step("whisper_ov", "skipped", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"whisper_ov: {exc}")
                self._set_step("whisper_ov", "error", ms=(time.perf_counter() - t0) * 1000.0)

            # 4. Qwen3-ASR 0.6B INT8
            self._set_step("qwen3_asr", "loading", current="正在加载 Qwen3 语音识别模型…")
            t0 = time.perf_counter()
            try:
                q3_dir = self.config.paths.asr_zh
                if self.config.modules.enable_qwen3_asr and self.asr_backend in ("sensevoice", "auto", "hybrid") and q3_dir.is_dir():
                    from .asr_qwen3 import get_qwen3_asr

                    self._qwen3_asr = get_qwen3_asr(
                        q3_dir, threads=min(self.config.hardware.qwen3_asr_threads, self.threads["asr"])
                    )
                    self._set_step(
                        "qwen3_asr",
                        "done" if self._qwen3_asr is not None else "skipped",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                else:
                    self._set_step("qwen3_asr", "skipped", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"qwen3_asr: {exc}")
                self._set_step("qwen3_asr", "error", ms=(time.perf_counter() - t0) * 1000.0)

            # 5. HY-MT1.5-1.8B INT4
            self._set_step("hymt", "loading", current="正在加载 HY-MT 翻译模型…")
            t0 = time.perf_counter()
            try:
                if self.config.modules.enable_hymt and self.nmt_backend in ("auto", "hymt"):
                    from .nmt import _get_hymt

                    hymt_eng = _get_hymt(
                        self.model_dir,
                        explicit_path=self.config.paths.nmt_fast,
                        device_preference=self.config.hardware.device_preference(self.config.hardware.device_nmt),
                    )
                    self._set_step(
                        "hymt",
                        "done" if hymt_eng is not None else "skipped",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                else:
                    self._set_step("hymt", "skipped", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"hymt: {exc}")
                self._set_step("hymt", "error", ms=(time.perf_counter() - t0) * 1000.0)

            # 6. Qwen3-8B INT4
            self._set_step("qwen3_nmt", "loading", current="正在加载 Qwen3 翻译模型…")
            t0 = time.perf_counter()
            try:
                if self.config.modules.enable_qwen3_nmt and self.nmt_backend in ("auto", "hymt"):
                    from .nmt import _get_qwen3_nmt

                    q3_nmt = _get_qwen3_nmt(
                        self.model_dir,
                        explicit_path=self.config.paths.nmt_quality,
                        device_preference=self.config.hardware.device_preference(self.config.hardware.device_nmt),
                    )
                    self._set_step(
                        "qwen3_nmt",
                        "done" if q3_nmt is not None else "skipped",
                        ms=(time.perf_counter() - t0) * 1000.0,
                    )
                else:
                    self._set_step("qwen3_nmt", "skipped", ms=(time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors.append(f"qwen3_nmt: {exc}")
                self._set_step("qwen3_nmt", "error", ms=(time.perf_counter() - t0) * 1000.0)

            self._rebuild_optimizations()
        finally:
            with self._load_lock:
                self._load_finished_at = time.perf_counter()
                self._load_stage = "ready"
                self._load_current = "模型已就绪"
                if errors:
                    self._load_error = "; ".join(errors)

    # -- session ----------------------------------------------------------
    def create_session(self, session_id: str | None = None, *, max_speakers: int | None = None,
                       title: str = "") -> SessionRuntime:
        sid = session_id or new_id("sess")
        vad = self._make_vad()
        rt = SessionRuntime(
            session_id=sid,
            max_speakers=int(max_speakers or self.max_speakers),
            title=title or f"Session {sid[-4:]}",
            vad=vad,
            frontend=AcousticFrontend(highpass_hz=85.0, denoise=True),
            denoiser=self._gtcrn,
            endpointer=VoiceEndpointer(),
            asr=TwoPassAsrEngine(self.model_dir, hotwords=self._hotwords, threads=self.threads["asr"]),
            whisper_asr=self._whisper_asr,
            embedder=SpeakerEmbedder(
                self._embedder_model,
                threads=self.threads["embed"],
                secondary_model_path=(
                    self.config.paths.diarizer_secondary
                    if self.config.paths.diarizer_secondary.is_file()
                    else None
                ),
                enable_secondary=self.config.modules.enable_dual_speaker_ensemble,
            ),
            diarizer=OnlineSpeakerDiarizer(max_speakers=int(max_speakers or self.max_speakers)),
            change_point=NoPauseChangePointDetector(),
            nmt=BidirectionalNmtEngine(
                self.model_dir, threads=self.threads["nmt"], enable_tm=self._enable_tm,
                enable_glossary=self._enable_glossary, enable_incremental=self._enable_incremental,
                glossary=self._glossary, nmt_backend=self.nmt_backend,
                enable_hymt=self.config.modules.enable_hymt,
                enable_qwen3_nmt=self.config.modules.enable_qwen3_nmt,
                hymt_path=self.config.paths.nmt_fast,
                qwen3_nmt_path=self.config.paths.nmt_quality,
                device_preference=self.config.hardware.device_preference(self.config.hardware.device_nmt),
            ),
            ring=CircularAudioRingBuffer(),
        )
        self.sessions[sid] = rt
        return rt

    def _make_vad(self) -> Any:
        vad_path = Path(self._vad_model) if self._vad_model else (self.model_dir / "vad" / "silero_vad.onnx")
        if vad_path.is_file():
            v = SileroOnnxVad(vad_path)
            if v.available:
                return v
        return OptimizedEnergyVad()

    def get_session(self, session_id: str) -> SessionRuntime:
        rt = self.sessions.get(session_id)
        if rt is None:
            rt = self.create_session(session_id)
        return rt

    def remove_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # -- knowledge hot-update --------------------------------------------
    def update_hotwords(self, words: Iterable[str], session_id: str | None = None) -> int:
        self._hotwords = [str(w).strip() for w in words if str(w).strip()]
        targets = [self.sessions[session_id]] if session_id and session_id in self.sessions else list(self.sessions.values())
        for rt in targets:
            if rt.asr:
                rt.asr.set_hotwords(self._hotwords)
        return len(self._hotwords)

    def update_glossary(self, entries: Iterable[dict], session_id: str | None = None) -> str:
        self._glossary = list(entries)
        ver = ""
        targets = [self.sessions[session_id]] if session_id and session_id in self.sessions else list(self.sessions.values())
        for rt in targets:
            if rt.nmt:
                ver = rt.nmt.update_glossary(self._glossary)
        return ver

    def update_tm(self, entries: Iterable[dict], session_id: str | None = None) -> int:
        n = 0
        targets = [self.sessions[session_id]] if session_id and session_id in self.sessions else list(self.sessions.values())
        for rt in targets:
            if rt.nmt:
                n = rt.nmt.update_tm(entries)
        return n

    # -- audio ------------------------------------------------------------
    def push_audio(self, session_id: str, pcm: np.ndarray, sample_rate: int = SR) -> list[PipelineEvent]:
        rt = self.get_session(session_id)
        t_start = time.perf_counter()
        x = resample_to_16k(pcm, sample_rate)
        if x.size == 0:
            return []
        rt.audio_ms += samples_to_ms(x.size)
        rt.ring.push(x)
        buf = np.concatenate([rt.leftover, x]) if rt.leftover.size else x
        n_frames = buf.size // FRAME_N
        events: list[PipelineEvent] = []
        if n_frames > 0:
            usable = buf[: n_frames * FRAME_N]
            if rt.frontend is not None:
                clean_blk = rt.frontend.process_block(usable, is_speech_hint=rt.endpointer.in_speech)
            else:
                clean_blk = usable
            for i in range(n_frames):
                chunk = clean_blk[i * FRAME_N : (i + 1) * FRAME_N]
                events.extend(self._process_frame(rt, chunk, precleaned=True))
        rt.leftover = buf[n_frames * FRAME_N :].copy()
        rt.proc_sec += time.perf_counter() - t_start
        return events

    def _process_frame(
        self, rt: SessionRuntime, chunk: np.ndarray, *, precleaned: bool = False
    ) -> list[PipelineEvent]:
        events: list[PipelineEvent] = []
        rt.seq += 1
        clean_chunk = (
            chunk
            if (precleaned or rt.frontend is None)
            else rt.frontend.process(chunk, is_speech_hint=rt.endpointer.in_speech)
        )
        frame = AudioFrame(seq=rt.seq, t_ms=rt.t_ms, pcm=clean_chunk)
        rt.t_ms += FRAME_MS

        prob = rt.vad.speech_prob(clean_chunk)
        if prob < 0:
            prob = 0.0
        if not self.enable_vad_gating:
            prob = max(prob, 0.99)  # baseline mode: no gating, everything reaches ASR

        # Semantic patience: before VoiceEndpointer cuts on a brief mid-sentence pause,
        # check the latest draft text to see if the clause is syntactically incomplete.
        incomplete_hint = False
        ep = rt.endpointer
        if ep is not None and ep.in_speech and ep._silence_ms >= 350.0:
            utt_id_cur, _t0_cur, pcm_cur = ep.current()
            if utt_id_cur == rt.last_draft_utt_id and rt.last_draft_text:
                incomplete_hint = is_incomplete_utterance(rt.last_draft_text, rt.last_draft_lang)
            elif pcm_cur.size >= 3200 and rt.asr is not None and rt.asr.native:
                tail_pcm = pcm_cur[-min(pcm_cur.size, SR * 4) :]
                raw_txt, raw_lang = rt.asr._native.decode(tail_pcm)
                if raw_txt:
                    rt.last_draft_utt_id = utt_id_cur
                    rt.last_draft_t_start_ms = _t0_cur
                    rt.last_draft_text = raw_txt
                    rt.last_draft_lang = raw_lang
                    incomplete_hint = is_incomplete_utterance(raw_txt, raw_lang)

        updates = ep.push(frame, prob, incomplete_hint=incomplete_hint)
        for up in updates:
            if up.action == "draft":
                events.extend(self._on_draft(rt, up))
            elif up.action == "final" and up.pcm is not None:
                events.extend(self._on_final(rt, up))
            elif up.action == "discard":
                events.append(
                    PipelineEvent(
                        "segment_merged",
                        {"absorbed_start_ms": round(up.t_start_ms, 1), "target_start_ms": -1.0},
                    )
                )
        return events

    def flush(self, session_id: str) -> list[PipelineEvent]:
        rt = self.get_session(session_id)
        events: list[PipelineEvent] = []
        for up in rt.endpointer.flush():
            if up.action == "final" and up.pcm is not None:
                events.extend(self._on_final(rt, up))
        return events

    @staticmethod
    def _join_draft_text(prefix: str, tail: str, lang: str) -> str:
        p = (prefix or "").strip()
        t = (tail or "").strip()
        if not p:
            return t
        if not t:
            return p
        deduped = PipelineOrchestrator._dedup_boundary(p, t, lang)
        if not deduped:
            return p
        if lang == "zh":
            return f"{p}{deduped}"
        return f"{p} {deduped}"

    # -- draft ------------------------------------------------------------
    def _on_draft(self, rt: SessionRuntime, up: Any) -> list[PipelineEvent]:
        utt_id, t0, pcm = rt.endpointer.current()
        if pcm.size < 1600:
            return []
        # Incremental prefix-committed O(1) draft:
        # Keeps each SenseVoice decode bounded to <= 4.0s (~45ms) while preserving the
        # COMPLETE growing sentence from the very first word (never clipping to ~2 lines).
        if rt.draft_prefix_utt_id != utt_id:
            rt.draft_prefix_utt_id = utt_id
            rt.draft_prefix_samples = 0
            rt.draft_prefix_text = ""
            rt.draft_prefix_lang = "en"

        commit_trigger = SR * 4
        commit_window = int(SR * 3.5)
        commit_step = int(SR * 3.2)  # 0.3s overlap prevents mid-word boundary loss
        while pcm.size - rt.draft_prefix_samples >= commit_trigger:
            chunk = pcm[rt.draft_prefix_samples : rt.draft_prefix_samples + commit_window]
            chunk_hyp = rt.asr.draft(
                chunk, utt_id, t_start_ms=t0, t_end_ms=t0 + samples_to_ms(rt.draft_prefix_samples + chunk.size)
            )
            rt.draft_ms.append(chunk_hyp.latency_ms)
            if chunk_hyp.text.strip():
                if not rt.draft_prefix_text:
                    rt.draft_prefix_lang = chunk_hyp.lang
                rt.draft_prefix_text = self._join_draft_text(
                    rt.draft_prefix_text, chunk_hyp.text, rt.draft_prefix_lang
                )
            rt.draft_prefix_samples += commit_step

        tail_pcm = pcm[rt.draft_prefix_samples :]
        hyp = rt.asr.draft(tail_pcm, utt_id, t_start_ms=t0, t_end_ms=t0 + samples_to_ms(pcm.size))
        rt.draft_ms.append(hyp.latency_ms)
        full_lang = rt.draft_prefix_lang if rt.draft_prefix_text else hyp.lang
        full_text = self._join_draft_text(rt.draft_prefix_text, hyp.text, full_lang)
        if not full_text.strip() or not any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in full_text):
            return []
        hyp.text = full_text
        hyp.lang = full_lang
        rt.last_draft_utt_id = utt_id
        rt.last_draft_t_start_ms = t0
        rt.last_draft_text = hyp.text
        rt.last_draft_lang = hyp.lang
        # Cache read-only CAM++ speaker prediction once per utterance during drafts
        # (reduces draft CAM++ invocations ~10x while never creating ghost speakers).
        if rt.last_draft_asg_utt == utt_id and rt.last_draft_asg is not None:
            asg = rt.last_draft_asg
        else:
            window = pcm[-min(pcm.size, ms_to_samples(1200)) :]
            emb = rt.embedder.embed(window)
            predict_fn = getattr(rt.diarizer, "predict", rt.diarizer.assign)
            asg = predict_fn(emb, duration_ms=samples_to_ms(pcm.size), t_ms=t0)
            rt.last_draft_asg_utt = utt_id
            rt.last_draft_asg = asg
        # Skip redundant draft Opus-MT when draft text has not changed since previous tick.
        if (
            rt.last_draft_mt_utt == utt_id
            and rt.last_draft_mt_src == hyp.text
            and rt.last_draft_mt is not None
        ):
            mt = rt.last_draft_mt
        else:
            mt = rt.nmt.translate(hyp.text, src_lang=hyp.lang, beam_size=1, cache_result=False)
            rt.nmt_ms.append(mt.latency_ms)
            rt.last_draft_mt_utt = utt_id
            rt.last_draft_mt_src = hyp.text
            rt.last_draft_mt = mt
        seg = self._build_segment(rt, utt_id, t0, t0 + samples_to_ms(pcm.size), hyp, asg, mt,
                                  state=TextState.DRAFT)
        return [PipelineEvent("segment_upsert", {"segment": seg})]

    # -- final ------------------------------------------------------------
    def _on_final(self, rt: SessionRuntime, up: Any) -> list[PipelineEvent]:
        events: list[PipelineEvent] = []
        utt = Utterance(utt_id=up.utt_id, t_start_ms=up.t_start_ms, t_end_ms=up.t_end_ms,
                        pcm=up.pcm, reason=up.reason)
        parts = self._analyse_speakers(rt, utt)
        if len(parts) <= 1:
            stable_ev = self._emit_stable(
                rt, utt.t_start_ms, utt.t_end_ms, utt.pcm,
                (parts[0][2] if parts else None),
                orig_utt_id=utt.utt_id,
            )
            if stable_ev:
                events.extend(stable_ev)
            else:
                # Never leave an abandoned draft frozen in the DB/UI if final ASR was empty.
                events.append(
                    PipelineEvent(
                        "segment_merged",
                        {"absorbed_start_ms": round(utt.t_start_ms, 1), "target_start_ms": -1.0},
                    )
                )
        else:
            emitted_any = False
            first_emitted_start: float | None = None
            for (a, b, asg) in parts:
                sub = self._slice(utt, a, b)
                if sub.size < 1600:
                    continue
                sub_ev = self._emit_stable(rt, a, b, sub, asg, change_point=True)
                if sub_ev:
                    if first_emitted_start is None:
                        first_emitted_start = a
                    emitted_any = True
                    events.extend(sub_ev)
            if not emitted_any or (
                first_emitted_start is not None and abs(first_emitted_start - utt.t_start_ms) > 50.0
            ):
                # Clean up any draft anchored at utt.t_start_ms when split sub-parts start later
                # or all sub-parts were discarded (prevents zombie drafts on shifted splits).
                events.insert(
                    0,
                    PipelineEvent(
                        "segment_merged",
                        {
                            "absorbed_start_ms": round(utt.t_start_ms, 1),
                            "target_start_ms": round(
                                first_emitted_start if first_emitted_start is not None else -1.0, 1
                            ),
                        },
                    ),
                )
        rt.cached_utt_emb = None
        rt.draft_prefix_utt_id = ""
        rt.draft_prefix_samples = 0
        rt.draft_prefix_text = ""
        if rt.diarizer.overflow and not rt.overflow_warned:
            rt.overflow_warned = True
            events.append(PipelineEvent("speaker_overflow_warning", {
                "active_count": rt.diarizer.size + 1,
                "max_speakers": rt.max_speakers,
                "message": f"检测到超过 {rt.max_speakers} 位发言人，请确认说话人归属",
            }))
        events.append(PipelineEvent("metrics_tick", self.metrics(rt.session_id).to_dict()))
        return events

    def _slice(self, utt: Utterance, a: float, b: float, ) -> np.ndarray:
        i0 = max(0, ms_to_samples(a - utt.t_start_ms))
        i1 = min(utt.pcm.size, ms_to_samples(b - utt.t_start_ms))
        return utt.pcm[i0:i1]

    def _analyse_speakers(self, rt: SessionRuntime, utt: Utterance) -> list[tuple[float, float, SpeakerAssignment]]:
        """2-stage coarse-to-fine speaker change-point detector.

        Stage 1 (fast path): 2-3 parallel probe embeddings (head/mid/tail). When all
        probe pairs share cosine >= 0.54, the utterance is single-speaker -> cache the
        combined unit embedding for _emit_stable and skip all ~25 sliding-window CAM++
        invocations (8-12x faster, zero prosody-shift false splits).
        Stage 2 (fine path): only when Stage 1 detects divergence (< 0.54), run parallel
        sliding windows + NoPauseChangePointDetector and require adjacent span cosine < 0.46.
        """
        dur = utt.duration_ms
        if dur < 2200.0:
            return []

        # Stage 1: coarse 2-probe (2.2-4.2s) or 3-probe (>=4.2s) parallel homogeneity gate
        if dur >= 4200.0:
            mid = utt.t_start_ms + dur * 0.5
            probe_slices = [
                self._slice(utt, utt.t_start_ms, min(utt.t_end_ms, utt.t_start_ms + 1600.0)),
                self._slice(utt, max(utt.t_start_ms, mid - 800.0), min(utt.t_end_ms, mid + 800.0)),
                self._slice(utt, max(utt.t_start_ms, utt.t_end_ms - 1600.0), utt.t_end_ms),
            ]
        else:
            mid = utt.t_start_ms + dur * 0.5
            probe_slices = [
                self._slice(utt, utt.t_start_ms, mid),
                self._slice(utt, mid, utt.t_end_ms),
            ]
        probe_slices = [p for p in probe_slices if p.size >= 1600]
        if len(probe_slices) >= 2:
            probe_embs = list(self._cpu_pool.map(rt.embedder.embed, probe_slices))
            min_sim = 1.0
            for i in range(len(probe_embs)):
                for j in range(i + 1, len(probe_embs)):
                    s = float(np.dot(probe_embs[i], probe_embs[j]))
                    if s < min_sim:
                        min_sim = s
            homogeneity_thr = 0.45 if getattr(rt.embedder, "is_ensemble", False) else 0.54
            if min_sim >= homogeneity_thr:
                comb = np.mean(np.stack(probe_embs, axis=0), axis=0).astype(np.float32)
                norm = float(np.linalg.norm(comb))
                if norm > 1e-8:
                    comb = comb / norm
                rt.cached_utt_emb = (utt.utt_id, comb)
                return []

        # Stage 2: fine sliding-window change-point localization (multi-speaker candidate)
        win = 1200.0
        hop = 350.0
        windows: list[tuple[float, np.ndarray]] = []
        t = utt.t_start_ms
        while t + 600.0 <= utt.t_end_ms:
            a = max(utt.t_start_ms, t)
            b = min(utt.t_end_ms, t + win)
            pcm = self._slice(utt, a, b)
            if pcm.size < 1600:
                break
            windows.append((a + (b - a) / 2.0, pcm))
            t += hop
        if len(windows) < 5:
            return []

        times = [w[0] for w in windows]
        embs = list(self._cpu_pool.map(rt.embedder.embed, [w[1] for w in windows]))
        cps = rt.change_point.detect_sequence(times, embs)
        if not cps:
            return []
        bounds = [utt.t_start_ms] + [c.t_ms for c in cps] + [utt.t_end_ms]
        bounds = sorted(set(round(b, 1) for b in bounds))
        # Verify adjacent candidate halves are genuinely distinct speakers (cosine < 0.46)
        # before splitting: prevents EN<->ZH code-switching or prosody shifts by one speaker
        # (typically cosine 0.46-0.67) from falsely splitting their sentence in half.
        split_merge_thr = 0.36 if getattr(rt.embedder, "is_ensemble", False) else 0.46
        raw_spans: list[tuple[float, float, np.ndarray]] = []
        for a, b in zip(bounds, bounds[1:]):
            if b - a < 600:
                continue
            pcm = self._slice(utt, a, b)
            if pcm.size < 1600:
                continue
            emb = rt.embedder.embed(pcm)
            if raw_spans and float(np.dot(raw_spans[-1][2], emb)) >= split_merge_thr:
                prev_a = raw_spans[-1][0]
                merged_pcm = self._slice(utt, prev_a, b)
                merged_emb = rt.embedder.embed(merged_pcm)
                raw_spans[-1] = (prev_a, b, merged_emb)
                continue
            raw_spans.append((a, b, emb))
        if len(raw_spans) <= 1:
            return []

        return [(a, b, None) for (a, b, _emb) in raw_spans]

    @staticmethod
    def _dedup_boundary(prev_text: str, cur_text: str, lang: str) -> str:
        """Strip 1-3 duplicated boundary words caused by overlap-preserving valley cuts."""
        p = (prev_text or "").strip()
        c = (cur_text or "").strip()
        if not p or not c:
            return c
        if lang == "zh":
            p_core = p.rstrip("。！？，、.!? ")
            c_core = c.lstrip("，、 ")
            for k in (4, 3, 2):
                if len(p_core) >= k and len(c_core) > k + 2 and p_core[-k:] == c_core[:k]:
                    return c_core[k:].lstrip("，、 ")
            return c
        p_words = p.split()
        c_words = c.split()
        if not p_words or len(c_words) <= 1:
            return c
        norm = lambda w: w.strip("\"'()[]{}.,;:!?-—").lower()
        p_norm = [norm(w) for w in p_words]
        c_norm = [norm(w) for w in c_words]
        max_k = min(3, len(p_norm), len(c_norm) - 1)
        for k in range(max_k, 0, -1):
            if p_norm[-k:] == c_norm[:k] and all(p_norm[-k:]):
                trimmed = " ".join(c_words[k:]).lstrip(" ,;:-")
                if trimmed:
                    return trimmed[0].upper() + trimmed[1:] if trimmed[0].islower() else trimmed
        return c

    @staticmethod
    def _split_sentences(text: str, lang: str) -> list[str]:
        import re

        t = (text or "").strip()
        if not t:
            return []
        if lang == "zh":
            parts = [p.strip() for p in re.split(r"(?<=[。！？!?])", t) if p.strip()]
            return parts
        # English: split on sentence-ending punctuation followed by whitespace + capital letter
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", t) if p.strip()]
        return parts

    @staticmethod
    def _rebalance_sentence_boundary(
        prev_text: str, cur_text: str, lang: str
    ) -> tuple[str, str] | None:
        """Shift a dangling trailing clause from `prev_text` (when it already contains an
        earlier complete sentence) onto the front of `cur_text` so both cards end and start
        at genuine sentence boundaries without forming giant >15s cards."""
        prev_sents = PipelineOrchestrator._split_sentences(prev_text, lang)
        if len(prev_sents) < 2:
            return None
        tail = prev_sents[-1].strip()
        head = ("".join(prev_sents[:-1]) if lang == "zh" else " ".join(prev_sents[:-1])).strip()
        if not head or not tail:
            return None
        if not (is_incomplete_utterance(tail, lang) or is_continuation_start(cur_text, lang)):
            return None
        # Don't shift a huge tail (>55% of prev_text)
        if len(tail) > int(len(prev_text) * 0.55):
            return None
        cur = (cur_text or "").strip()
        if lang == "zh":
            tail_clean = tail[:-1] if tail.endswith("。") else tail
            new_cur = f"{tail_clean}{cur}"
        else:
            tail_clean = tail[:-1].rstrip() if tail.endswith(".") else tail
            cur_clean = cur
            if len(cur_clean) >= 2 and cur_clean[0].isupper() and cur_clean[1].islower() and not cur_clean.startswith("I "):
                cur_clean = cur_clean[0].lower() + cur_clean[1:]
            new_cur = f"{tail_clean} {cur_clean}"
        return head, new_cur

    @staticmethod
    def _whisper_with_bgm_retry(
        ov_w: Any,
        raw_pcm: np.ndarray,
        clean_pcm: np.ndarray,
        *,
        language: str | None,
        hotwords: Sequence[str],
    ) -> tuple[str, str, float]:
        """Run Arc GPU Whisper on natural spectrum first; if heavy studio BGM causes
        an early-stop (<0.65 words/sec on >=3.0s audio, e.g. 'The' for 8.3s), retry on
        GTCRN-denoised PCM and keep the richer valid transcript."""
        w_text, w_lang, w_ms = ov_w.transcribe(raw_pcm, language=language, hotwords=hotwords)
        dur_s = raw_pcm.size / float(SR)
        too_sparse = (
            dur_s >= 3.0
            and (
                not w_text.strip()
                or (w_lang == "en" and len(w_text.split()) < max(3, int(dur_s * 0.65)))
            )
        )
        if too_sparse and clean_pcm is not raw_pcm and clean_pcm.size == raw_pcm.size:
            c_text, c_lang, c_ms = ov_w.transcribe(clean_pcm, language=language, hotwords=hotwords)
            if c_text.strip() and len(c_text.split()) > len(w_text.split()):
                return c_text, c_lang, w_ms + c_ms
            return w_text, w_lang, w_ms + c_ms
        return w_text, w_lang, w_ms

    def _transcribe_stable(
        self,
        rt: SessionRuntime,
        utt: Utterance,
        raw_pcm: np.ndarray,
        *,
        orig_utt_id: str | None = None,
    ) -> AsrHypothesis:
        """Heterogeneous dual-ASR stable transcription:
        - Chinese (`zh`): SenseVoiceSmall INT8 (CPU, ~110ms) for native Simplified Chinese,
          punctuation, proper nouns, and EN<->ZH code-switching preservation.
        - English (`en`) or heavy-BGM recovery: Whisper-large-v3-turbo INT4 on Intel Arc
          140T GPU (~450ms, 21x real-time) for studio-grade English accuracy.
          When draft already confirmed English on this utterance, dispatch directly to Arc GPU
          without running redundant CPU SenseVoice final decode!
        """
        if rt.whisper_asr is not None and rt.whisper_asr.available:
            w_text, w_lang, w_ms = rt.whisper_asr.transcribe(utt.pcm, hotwords=self._hotwords)
            if not w_text.strip():
                return AsrHypothesis(
                    utt_id=utt.utt_id, text="", lang=w_lang or "en", is_stable=True,
                    engine=rt.whisper_asr.name, kind=EngineKind.NATIVE, latency_ms=w_ms,
                    text_source="whisper_turbo",
                )
            w_text, hw_hits = rt.asr.hotwords.apply_post_correction(w_text, w_lang)
            return AsrHypothesis(
                utt_id=utt.utt_id, text=w_text, lang=w_lang or detect_lang(w_text),
                is_stable=True, engine=rt.whisper_asr.name, kind=EngineKind.NATIVE,
                latency_ms=w_ms, text_source="whisper_turbo", hotword_hits=hw_hits,
            )

        ov_w = self._whisper_ov
        dur_s = raw_pcm.size / float(SR)

        # Zero-redundancy fast path: if draft already classified this utterance as pure
        # English (>= 4 ASCII words, zero CJK chars, >= 1.2s) and Intel Arc GPU Whisper
        # is available, skip CPU SenseVoice finalize and dispatch directly to Arc GPU Whisper!
        draft_txt = rt.last_draft_text.strip()
        draft_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in draft_txt)
        draft_en_words = [w for w in draft_txt.split() if any("a" <= c.lower() <= "z" for c in w)]
        draft_confirmed_en = (
            ov_w is not None
            and ov_w.available
            and rt.asr is not None
            and rt.asr.native
            and dur_s >= 1.2
            and rt.last_draft_lang == "en"
            and not draft_has_cjk
            and len(draft_en_words) >= 4
            and (
                (orig_utt_id is not None and orig_utt_id == rt.last_draft_utt_id)
                or abs(utt.t_start_ms - rt.last_draft_t_start_ms) < 50.0
            )
        )
        if draft_confirmed_en:
            w_text, w_lang, w_ms = self._whisper_with_bgm_retry(
                ov_w, raw_pcm, utt.pcm, language="en", hotwords=self._hotwords
            )
            if w_text.strip() and not any("\u4e00" <= ch <= "\u9fff" for ch in w_text):
                w_text, hw_hits = rt.asr.hotwords.apply_post_correction(w_text, w_lang)
                from .asr import _ensure_sentence_case

                w_text = _ensure_sentence_case(w_text, w_lang)
                return AsrHypothesis(
                    utt_id=utt.utt_id,
                    text=w_text,
                    lang=w_lang,
                    is_stable=True,
                    engine=ov_w.engine,
                    kind=EngineKind.NATIVE,
                    latency_ms=w_ms,
                    text_source="whisper_ov_gpu",
                    hotword_hits=hw_hits,
                )

        # Zero-redundancy Chinese fast path: if draft already classified this utterance as
        # Chinese (>= 4 CJK chars, >= 1.2s) and Qwen3-ASR 0.6B INT8 is available, skip CPU
        # SenseVoice finalize and dispatch directly to Qwen3-ASR!
        q3 = self._qwen3_asr
        draft_cjk_n = sum(1 for ch in draft_txt if "\u4e00" <= ch <= "\u9fff")
        draft_confirmed_zh = (
            q3 is not None
            and q3.available
            and rt.asr is not None
            and rt.asr.native
            and dur_s >= 1.2
            and rt.last_draft_lang == "zh"
            and draft_cjk_n >= 4
            and (
                (orig_utt_id is not None and orig_utt_id == rt.last_draft_utt_id)
                or abs(utt.t_start_ms - rt.last_draft_t_start_ms) < 50.0
            )
        )
        if draft_confirmed_zh:
            q_text, q_lang, q_ms = q3.transcribe(raw_pcm, hotwords=self._hotwords)
            if q_text.strip() and any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in q_text):
                q_text, hw_hits = rt.asr.hotwords.apply_post_correction(q_text, q_lang)
                from .asr import _ensure_sentence_case

                q_text = _ensure_sentence_case(q_text, q_lang)
                return AsrHypothesis(
                    utt_id=utt.utt_id,
                    text=q_text,
                    lang=q_lang,
                    is_stable=True,
                    engine=q3.engine,
                    kind=EngineKind.NATIVE,
                    latency_ms=q_ms,
                    text_source="qwen3_asr",
                    hotword_hits=hw_hits,
                )

        hyp = rt.asr.finalize(utt)

        # Route Chinese & ZH<->EN code-switched stable turns to Qwen3-ASR 0.6B INT8
        # (LLM-decoder ASR with native hotword biasing -> eliminates SenseVoice homophone typos).
        if (
            q3 is not None
            and q3.available
            and rt.asr is not None
            and rt.asr.native
            and dur_s >= 0.8
            and (hyp.lang == "zh" or any("\u4e00" <= ch <= "\u9fff" for ch in hyp.text))
        ):
            q_text, q_lang, q_ms = q3.transcribe(raw_pcm, hotwords=self._hotwords)
            if q_text.strip() and any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in q_text):
                q_text, hw_hits = rt.asr.hotwords.apply_post_correction(q_text, q_lang)
                from .asr import _ensure_sentence_case

                q_text = _ensure_sentence_case(q_text, q_lang)
                return AsrHypothesis(
                    utt_id=utt.utt_id,
                    text=q_text,
                    lang=q_lang,
                    is_stable=True,
                    engine=q3.engine,
                    kind=EngineKind.NATIVE,
                    latency_ms=hyp.latency_ms + q_ms,
                    text_source="qwen3_asr",
                    hotword_hits=hw_hits,
                )

        if ov_w is None or not ov_w.available or not (rt.asr and rt.asr.native):
            return hyp

        alnum_n = sum(1 for ch in hyp.text if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
        rms_db = 10.0 * math.log10(float(np.dot(raw_pcm, raw_pcm)) / max(raw_pcm.size, 1) + 1e-12) if raw_pcm.size else -90.0

        # Route English utterances (or long speech utterances where SenseVoice dropped text
        # under heavy studio music) to Whisper-large-v3-turbo INT4 on Intel Arc 140T GPU.
        want_en_refine = hyp.text.strip() != "" and hyp.lang == "en" and dur_s >= 0.9
        want_bgm_recover = alnum_n <= 3 and dur_s >= 1.8 and rms_db >= -34.0
        if not (want_en_refine or want_bgm_recover):
            return hyp

        # Feed wideband HPF-cleaned audio (raw_pcm) to Whisper with automatic GTCRN retry
        # if heavy studio BGM causes Whisper to early-stop on a long utterance.
        w_lang_hint = "en" if want_en_refine else None
        w_text, w_lang, w_ms = self._whisper_with_bgm_retry(
            ov_w, raw_pcm, utt.pcm, language=w_lang_hint, hotwords=self._hotwords
        )
        if not w_text.strip():
            return hyp
        # Guard against Whisper translating Chinese into English when recovering an unknown clip
        if want_bgm_recover and hyp.text.strip() and hyp.lang == "zh" and w_lang == "en":
            return hyp
        w_text, hw_hits = rt.asr.hotwords.apply_post_correction(w_text, w_lang)
        from .asr import _ensure_sentence_case

        w_text = _ensure_sentence_case(w_text, w_lang)
        return AsrHypothesis(
            utt_id=utt.utt_id,
            text=w_text,
            lang=w_lang,
            is_stable=True,
            engine=ov_w.engine,
            kind=EngineKind.NATIVE,
            latency_ms=hyp.latency_ms + w_ms,
            text_source="whisper_ov_gpu",
            hotword_hits=hw_hits,
        )

    def _emit_stable(self, rt: SessionRuntime, a: float, b: float, pcm: np.ndarray,
                     asg: SpeakerAssignment | None, *, change_point: bool = False,
                     orig_utt_id: str | None = None) -> list[PipelineEvent]:
        t0 = time.perf_counter()
        # Stage-2 SNR-adaptive neural speech enhancement (GTCRN): activate automatically
        # when background noise is significant (estimated SNR < 12 dB) while avoiding
        # neural over-suppression distortion on already-clean high-SNR speech.
        clean_pcm = pcm
        if rt.denoiser is not None and rt.denoiser.available and pcm.size >= 1600:
            frames = pcm[: (pcm.size // FRAME_N) * FRAME_N].reshape(-1, FRAME_N)
            if frames.shape[0] >= 4:
                f_pow = np.mean(frames * frames, axis=1) + 1e-12
                noise_p = float(np.percentile(f_pow, 15))
                sig_p = float(np.percentile(f_pow, 85))
                est_snr_db = 10.0 * math.log10(max(sig_p / noise_p, 1e-6))
                if est_snr_db < 12.0:
                    clean_pcm = rt.denoiser.denoise_utterance(pcm, SR)
        utt = Utterance(utt_id=new_id("utt"), t_start_ms=a, t_end_ms=b, pcm=clean_pcm)
        # Reuse cached Stage-1 probe embedding when available (avoids redundant CAM++ pass);
        # otherwise overlap CPU CAM++ concurrently with ASR!
        cached_emb: np.ndarray | None = None
        if asg is None and orig_utt_id is not None and rt.cached_utt_emb is not None:
            if rt.cached_utt_emb[0] == orig_utt_id:
                cached_emb = rt.cached_utt_emb[1]
        emb_future = (
            self._cpu_pool.submit(rt.embedder.embed, pcm)
            if (asg is None and cached_emb is None)
            else None
        )
        hyp = self._transcribe_stable(rt, utt, pcm, orig_utt_id=orig_utt_id)
        rt.stable_ms.append(hyp.latency_ms)
        rt.text_source = hyp.text_source
        if not hyp.text.strip() or not any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in hyp.text):
            return []
        if asg is None:
            if cached_emb is not None:
                emb = cached_emb
            elif emb_future is not None:
                emb = emb_future.result()
            else:
                emb = rt.embedder.embed(clean_pcm)
            # Prevent 1-2 word English fragments or <=6 CJK-char short interjections
            # padded with silence/laughter (e.g. "With.", "太紧张了。") from spawning bogus speakers.
            if hyp.lang == "zh":
                cjk_chars = sum(1 for ch in hyp.text if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
                is_tiny_text = cjk_chars <= 6
            else:
                is_tiny_text = len(hyp.text.split()) <= 2
            eff_dur = min(b - a, 700.0) if is_tiny_text else (b - a)
            asg = rt.diarizer.assign(emb, duration_ms=eff_dur, t_ms=a)
            # Prevent 1-2 word fragments (e.g. "China.", "不会太久。") immediately following
            # a confirmed speaker from jumping to a different speaker unless cosine >= 0.62.
            if (
                is_tiny_text
                and rt.last_final is not None
                and -350.0 <= (a - float(rt.last_final["t_end_ms"])) <= 1500.0
                and asg.speaker_id != rt.last_final["speaker_id"]
                and asg.confidence < 0.62
            ):
                asg = SpeakerAssignment(
                    rt.last_final["speaker_id"],
                    max(asg.confidence, 0.55),
                    SpeakerState.PENDING,
                )
        asg.change_point = asg.change_point or change_point

        # Post-pause & post-valley same-speaker continuation merge: coalesce split clauses
        # or slow paused short fragments into one clean sentence in-place, and strip any
        # overlap-cut duplicate boundary words when segments remain separate.
        merged_from_prev: dict[str, Any] | None = None
        absorbed_start_ms: float | None = None
        rebalanced_prev_seg: dict[str, Any] | None = None
        prev = rt.last_final
        if prev is not None and (not change_point or prev["speaker_id"] == asg.speaker_id) and rt.asr is not None and rt.asr.native:
            gap_ms = a - float(prev["t_end_ms"])
            combined_ms = b - float(prev["t_start_ms"])
            prev_short_zh = prev["lang"] == "zh" and len(prev["text"].strip("。！？，、 ")) <= 8
            prev_short_en = prev["lang"] == "en" and len(prev["text"].split()) <= 4
            same_spk = (
                (prev["speaker_id"] == asg.speaker_id)
                or ((b - a) < 1_600.0 and is_incomplete_utterance(prev["text"], prev["lang"]))
                or (
                    prev["lang"] == hyp.lang
                    and (prev_short_en or prev_short_zh)
                    and is_incomplete_utterance(prev["text"], prev["lang"])
                    and is_continuation_start(hyp.text, hyp.lang)
                )
            )
            max_gap = 2_400.0 if (prev_short_zh or prev_short_en) else 2_000.0
            max_comb = 14_500.0 if (b - a) < 3_200.0 else 13_500.0
            cur_short_zh = hyp.lang == "zh" and len(hyp.text.strip("。！？，、 ")) <= 6
            if (
                same_spk
                and -350.0 <= gap_ms <= max_gap
                and combined_ms <= max_comb
                and (
                    is_incomplete_utterance(prev["text"], prev["lang"])
                    or is_continuation_start(hyp.text, hyp.lang)
                    or (prev_short_zh and hyp.lang == "zh" and (b - a) < 2_500.0)
                    or (cur_short_zh and prev["lang"] == "zh" and gap_ms <= 1_200.0)
                )
            ):
                if gap_ms >= 0.0:
                    gap_samples = max(0, min(ms_to_samples(gap_ms), SR * 2))
                    merged_pcm = np.concatenate(
                        [prev["pcm"], np.zeros(gap_samples, dtype=np.float32), pcm]
                    ).astype(np.float32)
                else:
                    overlap_samples = min(pcm.size, ms_to_samples(-gap_ms))
                    merged_pcm = np.concatenate(
                        [prev["pcm"], pcm[overlap_samples:]]
                    ).astype(np.float32)
                merged_utt = Utterance(
                    utt_id=prev["utt_id"], t_start_ms=prev["t_start_ms"], t_end_ms=b, pcm=merged_pcm
                )
                merged_hyp = self._transcribe_stable(rt, merged_utt, merged_pcm)
                if merged_hyp.text.strip():
                    merged_from_prev = prev
                    absorbed_start_ms = a
                    a = float(prev["t_start_ms"])
                    pcm = merged_pcm
                    utt = merged_utt
                    hyp = merged_hyp
                    if float(prev["confidence"]) < 0.35 and (b - a) >= 2000.0:
                        merged_emb = rt.embedder.embed(merged_pcm)
                        asg = rt.diarizer.assign(merged_emb, duration_ms=(b - a), t_ms=a)
                    else:
                        asg = SpeakerAssignment(
                            prev["speaker_id"],
                            max(float(prev["confidence"]), float(asg.confidence)),
                            SpeakerState.CONFIRMED,
                        )

        # Deduplicate 1-3 boundary words carried across an overlap-preserving valley cut
        if merged_from_prev is None and prev is not None:
            gap_ms = a - float(prev["t_end_ms"])
            if -350.0 <= gap_ms <= 250.0 and prev["lang"] == hyp.lang:
                deduped = self._dedup_boundary(prev["text"], hyp.text, hyp.lang)
                if deduped and deduped != hyp.text:
                    hyp.text = deduped

            # Cross-lingual tail bleed cleanup: if a Chinese narrator turn ends with a tiny
            # 1-4 word English bleed (e.g. "实现共赢的愿景。How might？") immediately before an
            # English turn ("Supply chain expo..."), shift the leaked English words forward.
            if (
                prev["lang"] == "zh"
                and hyp.lang == "en"
                and -350.0 <= gap_ms <= 800.0
                and rt.segments
                and rt.segments[-1]["id"] == prev["seg_id"]
            ):
                import re as _re

                m_bleed = _re.match(
                    r"^(.+?[。！？])\s*([A-Za-z][A-Za-z' -]{1,28})[？?!.]?\s*$",
                    prev["text"].strip(),
                )
                if m_bleed:
                    clean_prev_zh = m_bleed.group(1).strip()
                    leaked_en = m_bleed.group(2).strip()
                    if len(leaked_en.split()) <= 4 and len(clean_prev_zh) >= 4:
                        cur_txt = hyp.text.strip()
                        if cur_txt and cur_txt[0].isupper():
                            cur_txt = cur_txt[0].lower() + cur_txt[1:]
                        new_en = f"{leaked_en} {cur_txt}".strip()
                        prev_mt = rt.nmt.translate(
                            clean_prev_zh, src_lang="zh", beam_size=4, cache_result=True
                        )
                        rt.nmt_ms.append(prev_mt.latency_ms)
                        updated_prev = dict(rt.segments[-1])
                        updated_prev["source_text"] = clean_prev_zh
                        updated_prev["translated_text"] = prev_mt.text
                        updated_prev["version"] = int(updated_prev.get("version", 1)) + 1
                        rt.segments[-1] = updated_prev
                        rebalanced_prev_seg = updated_prev
                        hyp.text = new_en

            # Text-level sentence-boundary rebalancing (clause carryover): when two adjacent
            # same-speaker utterances were too long to merge into one >15s card, shift a
            # dangling trailing clause off `prev` onto the front of `cur` so BOTH cards
            # end and begin on clean sentence boundaries!
            if (
                rebalanced_prev_seg is None
                and prev["speaker_id"] == asg.speaker_id
                and prev["lang"] == hyp.lang
                and -350.0 <= gap_ms <= 1600.0
                and rt.segments
                and rt.segments[-1]["id"] == prev["seg_id"]
            ):
                rebal = self._rebalance_sentence_boundary(prev["text"], hyp.text, hyp.lang)
                if rebal is not None:
                    new_prev_src, new_cur_src = rebal
                    prev_mt = rt.nmt.translate(
                        new_prev_src, src_lang=prev["lang"], beam_size=4, cache_result=True
                    )
                    rt.nmt_ms.append(prev_mt.latency_ms)
                    updated_prev = dict(rt.segments[-1])
                    updated_prev["source_text"] = new_prev_src
                    updated_prev["translated_text"] = prev_mt.text
                    updated_prev["version"] = int(updated_prev.get("version", 1)) + 1
                    rt.segments[-1] = updated_prev
                    rebalanced_prev_seg = updated_prev
                    hyp.text = new_cur_src

        mt = rt.nmt.translate(
            hyp.text,
            src_lang=hyp.lang,
            beam_size=4,
            cache_result=True,
            context_history=rt.context_history[-1:] if rt.context_history else None,
        )
        rt.nmt_ms.append(mt.latency_ms)
        if hyp.text.strip() and mt.text.strip():
            rt.context_history.append((hyp.text, mt.text))
            if len(rt.context_history) > 4:
                rt.context_history = rt.context_history[-4:]
        seg = self._build_segment(rt, utt.utt_id, a, b, hyp, asg, mt, state=TextState.STABLE)
        e2e = (time.perf_counter() - t0) * 1000.0
        rt.e2e_ms.append(e2e)
        seg["e2e_ms"] = round(e2e, 3)
        if merged_from_prev is not None:
            seg["id"] = merged_from_prev["seg_id"]
            seg["seq"] = merged_from_prev["seq"]
            if rt.segments and rt.segments[-1]["id"] == seg["id"]:
                rt.segments[-1] = seg
            else:
                rt.segments.append(seg)
        else:
            rt.segments.append(seg)
        rt.last_final = {
            "utt_id": utt.utt_id,
            "seg_id": seg["id"],
            "seq": seg["seq"],
            "t_start_ms": a,
            "t_end_ms": b,
            "pcm": pcm.copy(),
            "speaker_id": asg.speaker_id or "spk_unknown",
            "confidence": float(asg.confidence),
            "text": hyp.text,
            "lang": hyp.lang,
        }
        row = rt.speaker_row(asg.speaker_id or "spk_unknown")
        if merged_from_prev is None:
            row["segments"] += 1
        row["confidence"] = round(float(asg.confidence), 4)
        row["state"] = asg.state.value
        out_events: list[PipelineEvent] = []
        if rebalanced_prev_seg is not None:
            out_events.append(PipelineEvent("segment_upsert", {"segment": rebalanced_prev_seg}))
        if absorbed_start_ms is not None:
            out_events.append(
                PipelineEvent(
                    "segment_merged",
                    {"absorbed_start_ms": round(absorbed_start_ms, 1), "target_start_ms": round(a, 1)},
                )
            )
        out_events.extend([
            PipelineEvent("segment_upsert", {"segment": seg}),
            PipelineEvent("speaker_upsert", {"speaker": row}),
        ])
        # Online retrospective cluster consolidation: if an early 1-2 segment noise/overlap
        # cluster is now bridged to an established speaker, merge it cleanly and update history.
        if asg.state is SpeakerState.CONFIRMED and hasattr(rt.diarizer, "consolidate_minor_clusters"):
            merges = rt.diarizer.consolidate_minor_clusters()
            for src_id, dst_id in merges:
                dst_row = rt.speaker_row(dst_id)
                src_row = rt.speakers.pop(src_id, None)
                if src_row is not None:
                    dst_row["segments"] += int(src_row.get("segments", 0))
                for s_item in rt.segments:
                    if s_item.get("speaker_id") == src_id:
                        s_item["speaker_id"] = dst_id
                        s_item["speaker_name"] = dst_row["display_name"]
                if rt.last_final is not None and rt.last_final.get("speaker_id") == src_id:
                    rt.last_final["speaker_id"] = dst_id
                out_events.append(PipelineEvent("speaker_merged", {"src_id": src_id, "dst_id": dst_id}))
                out_events.append(PipelineEvent("speaker_upsert", {"speaker": dst_row}))
        return out_events

    # -- segment ----------------------------------------------------------
    def _build_segment(self, rt: SessionRuntime, utt_id: str, a: float, b: float,
                       hyp: AsrHypothesis, asg: SpeakerAssignment, mt: MtOutput, *,
                       state: TextState) -> dict[str, Any]:
        rt.seq_segment += 1
        sid = asg.speaker_id or "spk_unknown"
        if state is TextState.DRAFT:
            existing = rt.speakers.get(sid)
            speaker_name = existing["display_name"] if existing is not None else sid.replace("spk_", "Speaker ")
        else:
            speaker_name = rt.speaker_row(sid)["display_name"]
        return {
            "id": f"seg_{rt.session_id[-4:]}_{rt.seq_segment:04d}",
            "session_id": rt.session_id,
            "seq": rt.seq_segment,
            "start_ms": round(a, 1),
            "end_ms": round(b, 1),
            "speaker_id": sid,
            "speaker_name": speaker_name,
            "speaker_state": asg.state.value,
            "speaker_confidence": round(float(max(0.0, min(1.0, asg.confidence))), 4),
            "speaker_changed_without_pause": bool(asg.change_point),
            "source_lang": hyp.lang,
            "target_lang": mt.tgt_lang,
            "source_text": hyp.text,
            "translated_text": mt.text,
            "text_state": state.value,
            "lock_state": LockState.AUTO.value,
            "pending_candidate": None,
            "translation_source": mt.source.value,
            "latency_ms": round(hyp.latency_ms + mt.latency_ms, 3),
            "glossary_hits": mt.glossary_hits,
            "hotword_hits": hyp.hotword_hits,
            "version": 1,
            "updated_at": utc_now_iso(),
            "asr_engine": hyp.engine,
            "asr_kind": hyp.kind.value,
            "nmt_kind": mt.kind.value,
            "text_source": hyp.text_source,
        }

    # -- text injection ---------------------------------------------------
    def push_text(self, session_id: str, text: str, *, lang: str | None = None,
                  speaker_hint: str | None = None) -> list[PipelineEvent]:
        rt = self.get_session(session_id)
        lang = lang or detect_lang(text)
        t0 = time.perf_counter()
        mt = rt.nmt.translate(text, src_lang=lang)
        rt.nmt_ms.append(mt.latency_ms)
        sid = speaker_hint
        if sid is None:
            emb = rt.embedder.embed(np.zeros(ms_to_samples(900), np.float32) + np.random.default_rng(
                abs(hash(text)) % 10_000).standard_normal(ms_to_samples(900)).astype(np.float32) * 0.01)
            sid = rt.diarizer.assign(emb, duration_ms=900, t_ms=rt.t_ms).speaker_id
        rt.seq_segment += 1
        seg = {
            "id": f"seg_{rt.session_id[-4:]}_{rt.seq_segment:04d}",
            "session_id": rt.session_id, "seq": rt.seq_segment,
            "start_ms": round(rt.t_ms, 1), "end_ms": round(rt.t_ms + 1200, 1),
            "speaker_id": sid, "speaker_name": rt.speaker_row(sid)["display_name"],
            "speaker_state": SpeakerState.CONFIRMED.value, "speaker_confidence": 0.99,
            "speaker_changed_without_pause": False,
            "source_lang": lang, "target_lang": mt.tgt_lang,
            "source_text": text, "translated_text": mt.text,
            "text_state": TextState.STABLE.value, "lock_state": LockState.AUTO.value,
            "pending_candidate": None, "translation_source": mt.source.value,
            "latency_ms": round(mt.latency_ms, 3), "glossary_hits": mt.glossary_hits,
            "hotword_hits": [], "version": 1, "updated_at": utc_now_iso(),
            "asr_engine": "text_injection", "asr_kind": EngineKind.NATIVE.value,
            "nmt_kind": mt.kind.value, "text_source": "text_input",
        }
        rt.segments.append(seg)
        rt.e2e_ms.append((time.perf_counter() - t0) * 1000.0)
        return [PipelineEvent("segment_upsert", {"segment": seg})]

    # -- human feedback ---------------------------------------------------
    def relabel_speaker(self, session_id: str, segment_id: str, new_speaker_id: str) -> dict[str, Any]:
        rt = self.get_session(session_id)
        seg = next((s for s in rt.segments if s["id"] == segment_id), None)
        if seg is None:
            return {"ok": False, "error": "segment_not_found"}
        old = seg["speaker_id"]
        pcm = rt.ring.snapshot(ms_to_samples(min(seg["end_ms"] - seg["start_ms"], 1500)))
        info: dict[str, Any] = {}
        if pcm.size >= 1600:
            emb = rt.embedder.embed(pcm)
            info = rt.diarizer.relabel_feedback(emb, old, new_speaker_id)
        seg["speaker_id"] = new_speaker_id
        seg["speaker_name"] = rt.speaker_row(new_speaker_id)["display_name"]
        seg["speaker_state"] = SpeakerState.CONFIRMED.value
        seg["version"] += 1
        seg["updated_at"] = utc_now_iso()
        row = rt.speaker_row(new_speaker_id)
        row["segments"] += 1
        return {"ok": True, "segment": seg, "feedback": info}

    def edit_source(self, session_id: str, segment_id: str, new_text: str) -> dict[str, Any]:
        rt = self.get_session(session_id)
        seg = next((s for s in rt.segments if s["id"] == segment_id), None)
        if seg is None:
            return {"ok": False, "error": "segment_not_found"}
        merged, dirty, total = rt.nmt.translate_incremental(new_text, src_lang=seg["source_lang"])
        seg["source_text"] = new_text
        seg["translated_text"] = merged
        seg["text_state"] = TextState.EDITED.value
        seg["lock_state"] = LockState.HUMAN_EDITED.value
        seg["version"] += 1
        seg["updated_at"] = utc_now_iso()
        return {"ok": True, "segment": seg, "retranslated_spans": dirty, "total_spans": total,
                "retranslated": len(dirty)}

    # -- metrics ----------------------------------------------------------
    def metrics(self, session_id: str) -> PipelineMetrics:
        rt = self.get_session(session_id)
        vad_stats = rt.vad.stats() if hasattr(rt.vad, "stats") else {}
        nmt_stats = rt.nmt.tm.stats() if rt.nmt else {}
        audio_s = rt.audio_ms / 1000.0
        return PipelineMetrics(
            session_id=rt.session_id,
            frames_in=rt.seq,
            frames_gated=int(vad_stats.get("frames_active", 0)),
            skipped_frames=int(vad_stats.get("skipped_frames", 0)),
            active_audio_ratio=float(vad_stats.get("active_audio_ratio", 0.0)),
            utterances=len(rt.stable_ms),
            segments=len(rt.segments),
            audio_seconds=round(audio_s, 3),
            processing_seconds=round(rt.proc_sec, 3),
            rtf=round(rt.proc_sec / audio_s, 4) if audio_s > 0 else 0.0,
            e2e_ms_p50=_pct(rt.e2e_ms, 50),
            e2e_ms_p95=_pct(rt.e2e_ms, 95),
            asr_draft_ms_p50=_pct(rt.draft_ms, 50),
            asr_stable_ms_p50=_pct(rt.stable_ms, 50),
            nmt_ms_p50=_pct(rt.nmt_ms, 50),
            tm_lookups=int(nmt_stats.get("lookups", 0)),
            tm_exact_hits=int(nmt_stats.get("exact_hits", 0)),
            tm_fuzzy_hits=int(nmt_stats.get("fuzzy_hits", 0)),
            tm_hit_rate=float(nmt_stats.get("hit_rate", 0.0)),
            active_speakers=rt.diarizer.size,
            pending_speakers=int(rt.diarizer.pending_assignments),
            overflow=bool(rt.diarizer.overflow),
            asr_engine=rt.asr.backend_name or (rt.asr._stub.name if rt.asr else ""),
            asr_kind=rt.asr.kind.value if rt.asr else "",
            nmt_engine=rt.nmt.name if rt.nmt else "",
            nmt_kind=rt.nmt.kind.value if rt.nmt else "",
            vad_engine=getattr(rt.vad, "name", ""),
            embedder=rt.embedder.name if rt.embedder else "",
            text_source=rt.text_source,
            optimizations=list(self.optimizations),
        )

    def session_snapshot(self, session_id: str) -> dict[str, Any]:
        rt = self.get_session(session_id)
        return {
            "session": {"id": rt.session_id, "title": rt.title, "max_speakers": rt.max_speakers},
            "speakers": list(rt.speakers.values()),
            "segments": list(rt.segments),
            "metrics": self.metrics(session_id).to_dict(),
        }


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 3)


# ===========================================================================
# Demo meeting: real multi-speaker audio synthesis + scripted text
# ===========================================================================
@dataclass(slots=True)
class DemoSpeaker:
    speaker_id: str
    f0: float
    formants: tuple[float, float, float]
    name: str


DEMO_SPEAKERS: list[DemoSpeaker] = [
    DemoSpeaker("spk_1", 112.0, (620.0, 1180.0, 2450.0), "Speaker 1"),
    DemoSpeaker("spk_2", 208.0, (780.0, 1420.0, 2780.0), "Speaker 2"),
    DemoSpeaker("spk_3", 138.0, (500.0, 1650.0, 2320.0), "Speaker 3"),
    DemoSpeaker("spk_4", 186.0, (700.0, 1900.0, 2620.0), "Speaker 4"),
    DemoSpeaker("spk_5", 126.0, (560.0, 1300.0, 2500.0), "Speaker 5"),
    DemoSpeaker("spk_6", 224.0, (840.0, 1560.0, 2900.0), "Speaker 6"),
    DemoSpeaker("spk_7", 156.0, (600.0, 1720.0, 2400.0), "Speaker 7"),
    DemoSpeaker("spk_8", 198.0, (740.0, 1480.0, 2700.0), "Speaker 8"),
    DemoSpeaker("spk_9", 104.0, (480.0, 1120.0, 2200.0), "Speaker 9"),
]


def build_demo_script() -> list[dict[str, Any]]:
    """Scripted meeting: normal turns, one NO-PAUSE switch, one short interjection, a 9th speaker."""
    return [
        {"spk": 0, "lang": "zh", "text": "大家好，我们开始今天的会议。", "gap_ms": 450},
        {"spk": 1, "lang": "en", "text": "Good morning everyone, let's get started.", "gap_ms": 420},
        {"spk": 0, "lang": "zh", "text": "上周的部署已经全部完成，线上延迟降低了百分之三十。", "gap_ms": 450},
        {"spk": 2, "lang": "en", "text": "We need to confirm the schedule.", "gap_ms": 0},
        {"spk": 3, "lang": "zh", "text": "这个版本什么时候可以上线？", "gap_ms": 120},
        {"spk": 4, "lang": "en", "text": "Int8 quantization worked better than expected.", "gap_ms": 400},
        {"spk": 5, "lang": "zh", "text": "我建议先做一轮小范围测试。", "gap_ms": 380},
        {"spk": 0, "lang": "zh", "text": "请把术语表更新到最新的版本，包括所有人名和产品名。", "gap_ms": 420},
        {"spk": 6, "lang": "en", "text": "Translation memory hits save a lot of time.", "gap_ms": 400},
        {"spk": 7, "lang": "zh", "text": "说话人区分的准确率需要再优化，尤其是换人的时候。", "gap_ms": 380},
        {"spk": 0, "lang": "zh", "text": "今天的结论是先把延迟压到八百毫秒以内。", "gap_ms": 300},
        {"spk": 8, "lang": "en", "text": "I have no questions.", "gap_ms": 300},
    ]


def synthesize_voice(text: str, *, f0: float, formants: Sequence[float], sr: int = SR,
                     syllables_per_sec: float = 4.4, seed: int = 0) -> np.ndarray:
    """Additive formant synthesis: distinguishable by F0 *and* spectral envelope."""
    rng = np.random.default_rng(seed)
    n_syl = max(1, int(round(len(text) / 3.0)))
    out: list[np.ndarray] = []
    for k in range(n_syl):
        dur = float(rng.uniform(0.19, 0.29))
        n = max(int(dur * sr), 256)
        t = np.arange(n) / sr
        f0k = f0 * float(rng.uniform(0.96, 1.05)) * (1.0 + 0.02 * np.sin(2 * math.pi * 3.2 * t))
        phase = 2 * math.pi * np.cumsum(f0k) / sr
        sig = np.zeros(n, dtype=np.float32)
        for h in range(1, 26):
            fk = f0k * h
            if float(np.mean(fk)) > 7000:
                break
            gain = np.zeros(n, dtype=np.float32)
            for fi, f in enumerate(formants):
                gain += (1.0 / (fi + 1)) * np.exp(-0.5 * ((fk - f) / (110.0 + 90.0 * fi)) ** 2)
            sig += (0.25 + gain) * np.sin(h * phase + 0.13 * h).astype(np.float32)
        env = np.minimum(1.0, np.arange(n) / (0.02 * sr)) * np.minimum(
            1.0, (n - np.arange(n)) / (0.03 * sr)
        )
        out.append((sig * env).astype(np.float32) * 0.10)
    if not out:
        return np.zeros(0, np.float32)
    return np.concatenate(out).astype(np.float32)


def generate_demo_meeting_events(
    orchestrator: PipelineOrchestrator | None = None,
    *,
    session_id: str | None = None,
    include_audio_events: bool = False,
) -> list[dict[str, Any]]:
    """Run a realistic multi-speaker bilingual meeting through the REAL pipeline.

    Audio is genuinely synthesised (per-speaker F0 + formants) so VAD, change-point
    detection and diarization do real work. Text comes from the script via
    time fixtures -- the stub ASR cannot recognise unknown speech, and saying
    otherwise would be dishonest. Every segment carries ``text_source``.
    """
    orch = orchestrator or PipelineOrchestrator()
    rt = orch.create_session(session_id or "sess_demo", title="Demo bilingual meeting")
    script = build_demo_script()
    t_ms = 0.0
    fixtures: list[TimeFixture] = []
    chunks: list[tuple[float, float, np.ndarray]] = []
    for i, turn in enumerate(script):
        spk = DEMO_SPEAKERS[turn["spk"]]
        pcm = synthesize_voice(turn["text"], f0=spk.f0, formants=spk.formants, seed=1000 + i)
        gap = float(turn["gap_ms"])
        if gap > 0:
            silence = np.zeros(int(gap * SR / 1000), dtype=np.float32)
            chunks.append((t_ms, t_ms + gap, silence))
            t_ms += gap
        dur = pcm.size / SR * 1000.0
        fixtures.append(TimeFixture(t_ms, t_ms + dur, turn["text"], turn["lang"]))
        chunks.append((t_ms, t_ms + dur, pcm))
        t_ms += dur
    rt.asr.set_time_fixtures(fixtures)

    events: list[dict[str, Any]] = []
    for a, b, pcm in chunks:
        for ev in orch.push_audio(rt.session_id, pcm, SR):
            events.append(ev.to_dict())
    for ev in orch.flush(rt.session_id):
        events.append(ev.to_dict())

    if not include_audio_events:
        events = [e for e in events if e["type"] in
                  ("segment_upsert", "speaker_upsert", "speaker_overflow_warning")]
    return events
