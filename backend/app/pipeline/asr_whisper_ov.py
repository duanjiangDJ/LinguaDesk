"""Whisper large-v3-turbo OpenVINO INT4 ASR on Intel Arc GPU / CPU.

Model: ``models/asr/whisper-large-v3-turbo-int4-ov/`` executed via
``openvino_genai.WhisperPipeline(model_dir, device, CACHE_DIR=models/.ov_cache)``.

Role in the heterogeneous pipeline:
  * SenseVoiceSmall INT8 (CPU, ~45ms) handles 360ms live drafts and native
    Simplified Chinese stable turns (preserving Chinese punctuation, proper
    nouns, and EN<->ZH code-switching faithfully).
  * Whisper-large-v3-turbo INT4 (Intel Arc 140T GPU, ~450ms, RTF ~0.048)
    handles English stable turns and heavy-BGM broadcast recovery, cutting
    English WER dramatically on fast financial/keynote broadcasts.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contracts import SR, cjk_ratio, detect_lang

__all__ = ["OpenVinoWhisperAsrEngine", "get_openvino_whisper"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WS_RE = re.compile(r"\s{2,}")
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff，。！？；：、])")
_LOOP_RE = re.compile(r"([^\s.,!?。，！？]{2,12})(?:\s*\1){3,}", re.IGNORECASE)

# Classic Whisper silence/music-only hallucinations to reject on low-energy or short clips.
_WHISPER_HALLUCINATIONS = frozenset({
    "thank you", "thank you.", "thanks for watching", "thanks for watching.",
    "thank you for watching", "thank you for watching.", "subscribe",
    "you", "you.", "bye", "bye.", "bye-bye.", "music", "[music]", "(music)",
    "谢谢观看", "感谢收看", "请订阅", "字幕由", "请不吝点赞",
})


class OpenVinoWhisperAsrEngine:
    """Thread-safe OpenVINO GenAI Whisper-large-v3-turbo INT4 engine (GPU -> CPU)."""

    name = "whisper-large-v3-turbo-int4-ov"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        device_preference: Sequence[str] = ("GPU", "CPU"),
    ) -> None:
        self.device_preference = list(device_preference)
        self.model_dir = self._resolve_model(model_dir)
        self.device = ""
        self.engine = ""
        self.load_error = ""
        self._pipe: Any = None
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.total_ms = 0.0
        self.load_ms = 0.0
        if self.model_dir is not None:
            self._build()

    @staticmethod
    def _looks_like_ov_whisper(path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "openvino_encoder_model.xml").is_file()
            and (path / "openvino_decoder_model.xml").is_file()
        )

    @classmethod
    def _resolve_model(cls, model_dir: str | Path | None) -> Path | None:
        if model_dir:
            p = Path(model_dir)
            return p if cls._looks_like_ov_whisper(p) else None
        root = _REPO_ROOT / "models" / "asr"
        for name in (
            "whisper-large-v3-turbo-int4-ov",
            "whisper-large-v3-turbo-int8-ov",
            "whisper-large-v3-turbo-ov",
        ):
            cand = root / name
            if cls._looks_like_ov_whisper(cand):
                return cand
        return None

    def _build(self) -> None:
        try:
            import openvino_genai as ovg  # type: ignore
        except Exception as exc:
            self.load_error = f"openvino_genai unavailable: {exc}"
            return
        cache_dir = _REPO_ROOT / "models" / ".ov_cache"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        errors: list[str] = []
        for dev in self.device_preference:
            t0 = time.perf_counter()
            ov_props: dict[str, Any] = {
                "CACHE_DIR": str(cache_dir),
                "PERFORMANCE_HINT": "LATENCY",
                "INFERENCE_PRECISION_HINT": "f16",
            }
            try:
                pipe = ovg.WhisperPipeline(str(self.model_dir), dev, **ov_props)
            except Exception:
                try:
                    pipe = ovg.WhisperPipeline(str(self.model_dir), dev, CACHE_DIR=str(cache_dir))
                except Exception as exc:
                    errors.append(f"{dev}: {exc}")
                    continue
            self._pipe = pipe
            self.device = dev
            self.engine = f"{self.name}@{dev}"
            self.load_ms = (time.perf_counter() - t0) * 1000.0
            self.load_error = ""
            return
        self.load_error = "; ".join(errors) or "WhisperPipeline init failed"

    @property
    def available(self) -> bool:
        return self._pipe is not None

    @staticmethod
    def _clean(text: str, lang: str) -> str:
        out = re.sub(r"<\|[^|]*\|>", "", (text or "")).strip()
        out = _WS_RE.sub(" ", out)
        if lang == "zh":
            out = _CJK_SPACE_RE.sub("", out)
        return out.strip()

    @staticmethod
    def _is_hallucination(text: str, dur_s: float) -> bool:
        low = text.strip().lower()
        if not low:
            return True
        if low in _WHISPER_HALLUCINATIONS:
            return True
        if any(h in low for h in ("字幕由", "请不吝点赞", "感谢收看", "thanks for watching")):
            return True
        if _LOOP_RE.search(text):
            return True
        # Implausibly long burst for a very short clip (e.g. >35 chars/sec English)
        if dur_s < 1.5 and len(text) > 75:
            return True
        return False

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
        try:
            with self._lock:
                cfg = self._pipe.get_generation_config()
                cfg.task = "transcribe"
                cfg.return_timestamps = False
                if language == "en":
                    cfg.language = "<|en|>"
                elif language == "zh":
                    cfg.language = "<|zh|>"
                if hotwords:
                    hw_str = ", ".join(str(w).strip() for w in hotwords if str(w).strip())[:160]
                    if hw_str:
                        try:
                            cfg.hotwords = hw_str
                        except Exception:
                            pass
                # Tight token cap proportional to audio duration prevents runaway loops
                try:
                    cfg.max_new_tokens = min(224, max(32, int(dur_s * 18) + 24))
                except Exception:
                    pass
                res = self._pipe.generate(x.tolist(), cfg)
            raw = str(res).strip()
        except Exception as exc:
            self.failures += 1
            self.load_error = f"whisper generate failed: {exc}"
            return "", language or "en", (time.perf_counter() - t0) * 1000.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.total_ms += dt_ms

        lang = language or detect_lang(raw)
        if cjk_ratio(raw) > 0.35:
            lang = "zh"
        elif lang not in ("zh", "en"):
            lang = detect_lang(raw)
        cleaned = self._clean(raw, lang)
        if self._is_hallucination(cleaned, dur_s):
            return "", lang, dt_ms
        return cleaned, lang, dt_ms


_OV_WHISPER_CACHE: dict[str, OpenVinoWhisperAsrEngine] = {}
_OV_WHISPER_LOCK = threading.Lock()


def get_openvino_whisper(model_dir: str | Path | None = None) -> OpenVinoWhisperAsrEngine | None:
    resolved = OpenVinoWhisperAsrEngine._resolve_model(model_dir)
    if resolved is None:
        return None
    key = str(resolved.resolve())
    with _OV_WHISPER_LOCK:
        cached = _OV_WHISPER_CACHE.get(key)
        if cached is not None:
            return cached
        engine = OpenVinoWhisperAsrEngine(model_dir=resolved, device_preference=("GPU", "CPU"))
        if engine.available:
            _OV_WHISPER_CACHE[key] = engine
            return engine
        return None
