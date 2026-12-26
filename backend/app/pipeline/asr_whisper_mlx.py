"""Whisper large-v3-turbo Apple Silicon MLX ASR on macOS Metal GPU.

Model: ``models/asr/whisper-large-v3-turbo-mlx/`` executed via ``mlx_whisper``
(``mlx-community/whisper-large-v3-turbo``) on Apple Silicon unified memory.

Drop-in sibling of :mod:`backend.app.pipeline.asr_whisper_ov` so macOS Apple
Silicon machines (M1/M2/M3/M4) get the exact same English stable-turn and
heavy-BGM recovery pipeline as Intel Arc GPU hosts.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .asr_whisper_ov import OpenVinoWhisperAsrEngine
from .contracts import SR, cjk_ratio, detect_lang

__all__ = ["MlxWhisperAsrEngine", "get_mlx_whisper"]

_REPO_ROOT = Path(__file__).resolve().parents[3]


class MlxWhisperAsrEngine:
    """Thread-safe Apple Silicon MLX Whisper-large-v3-turbo engine (Metal GPU)."""

    name = "whisper-large-v3-turbo-mlx"

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = self._resolve_model(model_dir)
        self.device = ""
        self.engine = ""
        self.load_error = ""
        self._mlx_whisper: Any = None
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.total_ms = 0.0
        self.load_ms = 0.0
        if self.model_dir is not None:
            self._build()

    @staticmethod
    def _looks_like_mlx_whisper(path: Path) -> bool:
        if not path.is_dir():
            return False
        # Do not misidentify OpenVINO IR directories as MLX checkpoints.
        if (path / "openvino_encoder_model.xml").is_file():
            return False
        if not (path / "config.json").is_file():
            return False
        if (path / "weights.npz").is_file() or (path / "weights.safetensors").is_file() or (path / "model.safetensors").is_file():
            return True
        try:
            return any(path.glob("*.safetensors")) or any(path.glob("*.npz"))
        except OSError:
            return False

    @classmethod
    def _resolve_model(cls, model_dir: str | Path | None) -> Path | None:
        if model_dir:
            p = Path(model_dir)
            if cls._looks_like_mlx_whisper(p):
                return p
            return None
        root = _REPO_ROOT / "models" / "asr"
        for name in (
            "whisper-large-v3-turbo-mlx",
            "whisper-large-v3-turbo-mlx-4bit",
            "whisper-large-v3-turbo-4bit-mlx",
            "whisper-large-v3-turbo-mlx-q4",
        ):
            cand = root / name
            if cls._looks_like_mlx_whisper(cand):
                return cand
        return None

    def _build(self) -> None:
        t0 = time.perf_counter()
        try:
            import mlx_whisper  # type: ignore
        except Exception as exc:
            self.load_error = f"mlx_whisper unavailable: {exc}"
            return

        # Eagerly warm the MLX ModelHolder cache so startup warmup reflects real load time.
        try:
            import mlx.core as mx  # type: ignore
            from mlx_whisper.transcribe import ModelHolder  # type: ignore

            ModelHolder.get_model(str(self.model_dir), mx.float16)
        except Exception:
            # Non-fatal: mlx_whisper.transcribe will load lazily if ModelHolder API differs.
            pass

        self._mlx_whisper = mlx_whisper
        self.device = "Metal"
        self.engine = f"{self.name}@Metal"
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        self.load_error = ""

    @property
    def available(self) -> bool:
        return self._mlx_whisper is not None and self.model_dir is not None

    def transcribe(
        self,
        pcm: np.ndarray,
        *,
        language: str | None = None,
        hotwords: Sequence[str] = (),
    ) -> tuple[str, str, float]:
        """Return ``(text, lang, latency_ms)``. Never raises."""
        t0 = time.perf_counter()
        if not self.available:
            return "", language or "en", 0.0
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size < int(0.15 * SR):
            return "", language or "en", 0.0
        peak = float(np.max(np.abs(x)))
        if peak <= 1e-6:
            return "", language or "en", 0.0
        if peak > 1.0:
            x = (x / peak).astype(np.float32)

        dur_s = x.size / float(SR)
        kwargs: dict[str, Any] = {
            "path_or_hf_repo": str(self.model_dir),
            "task": "transcribe",
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "verbose": False,
        }
        if language in ("en", "zh"):
            kwargs["language"] = language
        if hotwords:
            hw_str = ", ".join(str(w).strip() for w in hotwords if str(w).strip())[:160]
            if hw_str:
                kwargs["initial_prompt"] = hw_str

        try:
            with self._lock:
                res = self._mlx_whisper.transcribe(x, **kwargs)
            raw = str(res.get("text", "") if isinstance(res, dict) else res).strip()
        except Exception as exc:
            self.failures += 1
            self.load_error = f"mlx_whisper transcribe failed: {exc}"
            return "", language or "en", (time.perf_counter() - t0) * 1000.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.total_ms += dt_ms

        lang = language or detect_lang(raw)
        if cjk_ratio(raw) > 0.35:
            lang = "zh"
        elif lang not in ("zh", "en"):
            lang = detect_lang(raw)
        cleaned = OpenVinoWhisperAsrEngine._clean(raw, lang)
        if OpenVinoWhisperAsrEngine._is_hallucination(cleaned, dur_s):
            return "", lang, dt_ms
        return cleaned, lang, dt_ms


_MLX_WHISPER_CACHE: dict[str, MlxWhisperAsrEngine] = {}
_MLX_WHISPER_LOCK = threading.Lock()


def get_mlx_whisper(model_dir: str | Path | None = None) -> MlxWhisperAsrEngine | None:
    resolved = MlxWhisperAsrEngine._resolve_model(model_dir)
    if resolved is None:
        return None
    key = str(resolved.resolve())
    with _MLX_WHISPER_LOCK:
        cached = _MLX_WHISPER_CACHE.get(key)
        if cached is not None:
            return cached
        engine = MlxWhisperAsrEngine(model_dir=resolved)
        if engine.available:
            _MLX_WHISPER_CACHE[key] = engine
            return engine
        return None
