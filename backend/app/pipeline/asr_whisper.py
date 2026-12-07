"""Whisper large-v3-turbo CTranslate2 INT8 ASR for high-accuracy finalisation.

Model: ``models/asr/whisper-large-v3-turbo/`` (CTranslate2 format, 809 M params)
through ``faster_whisper.WhisperModel(..., device="cpu", compute_type="int8",
cpu_threads=6, num_workers=1, local_files_only=True)``.

Role in the pipeline: the *stable* pass. SenseVoiceSmall stays the low-latency
draft engine; this model re-decodes the finished utterance for accuracy,
punctuation and proper-noun recovery via hotword injection.

Hallucination control (Whisper's classic failure mode on silence):
  * ``temperature=[0.0]`` -- no fallback ladder, fully deterministic;
  * ``condition_on_previous_text=False`` -- no cross-utterance drift;
  * per-segment rejection on ``no_speech_prob`` / ``avg_logprob`` /
    ``compression_ratio``;
  * if every segment is rejected the result is ``""`` and the caller keeps the
    draft, rather than emitting invented prose.

Missing weights or ``faster_whisper`` -> ``available=False``, ``""`` result.
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contracts import SR, cjk_ratio, detect_lang

__all__ = ["WhisperTurboAsrEngine", "WHISPER_LANG_MAP"]

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Whisper emits ISO-639-1 codes; the pipeline only speaks zh/en.
WHISPER_LANG_MAP: dict[str, str] = {
    "zh": "zh", "chinese": "zh", "cmn": "zh", "yue": "zh",
    "en": "en", "english": "en",
    "ja": "en", "ko": "en", "fr": "en", "de": "en", "es": "en",
}

_WS_RE = re.compile(r"\s{2,}")
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def _as_mono_f16k(pcm: Any) -> np.ndarray:
    x = np.asarray(pcm)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x.reshape(-1), dtype=np.float32)


class WhisperTurboAsrEngine:
    """faster-whisper large-v3-turbo INT8 wrapper with honest degradation."""

    name = "whisper-large-v3-turbo-ct2-int8"

    def __init__(
        self,
        model_dir: str | Any | None = None,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 6,
        num_workers: int = 1,
        no_speech_threshold: float = 0.72,
        log_prob_threshold: float = -1.0,
        compression_ratio_threshold: float = 2.4,
        condition_on_previous_text: bool = False,
        vad_filter: bool = False,
        initial_prompt_max_chars: int = 220,
        hotword_char_budget: int = 160,
    ) -> None:
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = int(cpu_threads)
        self.num_workers = int(num_workers)
        self.no_speech_threshold = float(no_speech_threshold)
        self.log_prob_threshold = float(log_prob_threshold)
        self.compression_ratio_threshold = float(compression_ratio_threshold)
        self.condition_on_previous_text = bool(condition_on_previous_text)
        self.vad_filter = bool(vad_filter)
        self.initial_prompt_max_chars = int(initial_prompt_max_chars)
        self.hotword_char_budget = int(hotword_char_budget)

        self.model_dir: Path | None = None
        self.load_error = ""
        self.engine = ""
        self._model: Any = None
        self._lock = threading.Lock()
        self._model_load_ms = 0.0

        self.calls = 0
        self.failures = 0
        self.audio_seconds = 0.0
        self.total_ms = 0.0
        self.segments_kept = 0
        self.segments_rejected = 0
        self.reject_reasons: dict[str, int] = {}

        resolved = self._resolve_model(model_dir)
        if resolved is not None:
            self.model_dir = resolved
            self._build()

    # -- discovery --------------------------------------------------------
    @staticmethod
    def _is_ct2_whisper(path: Path) -> bool:
        return path.is_dir() and (path / "model.bin").is_file()

    @classmethod
    def _resolve_model(cls, model_dir: str | Any | None) -> Path | None:
        if model_dir:
            path = Path(model_dir)
            if cls._is_ct2_whisper(path):
                return path
            if path.is_dir():
                for child in sorted(p for p in path.iterdir() if p.is_dir()):
                    if cls._is_ct2_whisper(child):
                        return child
            return None
        root = _REPO_ROOT / "models" / "asr"
        for name in ("whisper-large-v3-turbo", "whisper-large-v3-turbo-ct2", "whisper-turbo"):
            candidate = root / name
            if cls._is_ct2_whisper(candidate):
                return candidate
        try:
            for candidate in sorted(root.glob("**/whisper*")):
                if cls._is_ct2_whisper(candidate):
                    return candidate
        except OSError:
            pass
        return None

    # -- build ------------------------------------------------------------
    def _build(self) -> None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:
            self.load_error = f"faster_whisper unavailable: {exc}"
            return
        t0 = time.perf_counter()
        try:
            self._model = WhisperModel(
                str(self.model_dir),
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                num_workers=self.num_workers,
                local_files_only=True,
            )
        except TypeError:
            # Older faster-whisper has no local_files_only kwarg.
            try:
                self._model = WhisperModel(
                    str(self.model_dir),
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    num_workers=self.num_workers,
                )
            except Exception as exc:
                self.load_error = f"WhisperModel init failed: {exc}"
                self._model = None
                return
        except Exception as exc:
            self.load_error = f"WhisperModel init failed: {exc}"
            self._model = None
            return
        self._model_load_ms = (time.perf_counter() - t0) * 1000.0
        self.engine = f"{self.name}@{self.device}"

    # -- properties -------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._model is not None

    def model_info(self) -> dict[str, Any]:
        return {
            "engine": self.engine or self.name,
            "available": self.available,
            "model_dir": str(self.model_dir or ""),
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
            "num_workers": self.num_workers,
            "model_load_ms": round(self._model_load_ms, 1),
            "no_speech_threshold": self.no_speech_threshold,
            "log_prob_threshold": self.log_prob_threshold,
            "compression_ratio_threshold": self.compression_ratio_threshold,
            "load_error": self.load_error,
        }

    # -- prompt / language ------------------------------------------------
    def _build_prompt(self, hotwords: Sequence[str], language: str | None) -> tuple[str | None, str | None]:
        words: list[str] = []
        budget = 0
        for word in hotwords or ():
            text = str(word).strip()
            if not text or text in words:
                continue
            if budget + len(text) > self.hotword_char_budget:
                break
            words.append(text)
            budget += len(text) + 2
        prompt = None
        if words:
            # Whisper follows comma-separated glossaries well; a trailing period
            # prevents the prompt from bleeding into the first decoded token.
            joined = "、".join(words) if any(cjk_ratio(w) > 0.5 for w in words) else ", ".join(words)
            prompt = joined[: self.initial_prompt_max_chars] + "."
        hotword_arg = ", ".join(words) if words else None
        return prompt, hotword_arg

    @staticmethod
    def _normalize_lang(raw: str | None, text: str) -> str:
        if raw:
            code = str(raw).strip().lower()
            if code in WHISPER_LANG_MAP:
                mapped = WHISPER_LANG_MAP[code]
                if mapped in ("zh", "en"):
                    return mapped
        return detect_lang(text)

    @staticmethod
    def _tidy(text: str, lang: str) -> str:
        out = (text or "").strip()
        if not out:
            return ""
        out = _WS_RE.sub(" ", out)
        if lang == "zh":
            out = _CJK_SPACE_RE.sub("", out)
        return out.strip()

    # -- inference --------------------------------------------------------
    def transcribe(
        self,
        pcm: Any,
        *,
        hotwords: Sequence[str] = (),
        language: str | None = None,
        beam_size: int = 2,
    ) -> tuple[str, str, float]:
        """Return ``(text, lang, latency_ms)``. Never raises; ``("", lang, ms)`` on failure."""
        t0 = time.perf_counter()
        audio = _as_mono_f16k(pcm)
        fallback_lang = language or "zh"
        if not self.available:
            self.failures += 1
            return "", fallback_lang, (time.perf_counter() - t0) * 1000.0
        if audio.size < int(0.10 * SR):
            return "", fallback_lang, (time.perf_counter() - t0) * 1000.0

        peak = float(np.max(np.abs(audio)))
        if peak <= 1e-6:                                  # digital silence
            return "", fallback_lang, (time.perf_counter() - t0) * 1000.0
        if peak > 1.0:
            audio = (audio / peak).astype(np.float32)

        prompt, hotword_arg = self._build_prompt(hotwords, language)
        self.calls += 1
        self.audio_seconds += audio.size / SR

        try:
            with self._lock:
                segments, info = self._model.transcribe(
                    audio,
                    language=language,
                    task="transcribe",
                    beam_size=int(max(1, beam_size)),
                    temperature=[0.0],
                    condition_on_previous_text=self.condition_on_previous_text,
                    initial_prompt=prompt,
                    hotwords=hotword_arg,
                    suppress_blank=True,
                    without_timestamps=True,
                    vad_filter=self.vad_filter,
                    no_speech_threshold=self.no_speech_threshold,
                    log_prob_threshold=self.log_prob_threshold,
                    compression_ratio_threshold=self.compression_ratio_threshold,
                )
                kept: list[str] = []
                for segment in segments:
                    reason = self._reject_reason(segment)
                    if reason:
                        self.segments_rejected += 1
                        self.reject_reasons[reason] = self.reject_reasons.get(reason, 0) + 1
                        continue
                    text = (getattr(segment, "text", "") or "").strip()
                    if text:
                        kept.append(text)
                        self.segments_kept += 1
        except TypeError:
            # Kwarg drift across faster-whisper releases: retry minimal.
            try:
                with self._lock:
                    segments, info = self._model.transcribe(
                        audio,
                        language=language,
                        beam_size=int(max(1, beam_size)),
                        temperature=[0.0],
                        initial_prompt=prompt,
                    )
                    kept = [
                        (getattr(s, "text", "") or "").strip()
                        for s in segments
                        if not self._reject_reason(s)
                    ]
                    kept = [t for t in kept if t]
            except Exception as exc:
                self.failures += 1
                self.load_error = f"transcribe failed: {exc}"
                return "", fallback_lang, (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self.failures += 1
            self.load_error = f"transcribe failed: {exc}"
            return "", fallback_lang, (time.perf_counter() - t0) * 1000.0

        joined = " ".join(kept).strip()
        lang = self._normalize_lang(getattr(info, "language", None), joined)
        if cjk_ratio(joined) > 0.35:
            lang = "zh"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.total_ms += latency_ms
        return self._tidy(joined, lang), lang, latency_ms

    def _reject_reason(self, segment: Any) -> str:
        """Return a rejection tag, or ``""`` when the segment is trustworthy."""
        try:
            no_speech = float(getattr(segment, "no_speech_prob", 0.0) or 0.0)
        except (TypeError, ValueError):
            no_speech = 0.0
        if no_speech > self.no_speech_threshold:
            return "no_speech"
        try:
            logprob = float(getattr(segment, "avg_logprob", 0.0) or 0.0)
        except (TypeError, ValueError):
            logprob = 0.0
        if logprob < self.log_prob_threshold:
            return "low_logprob"
        try:
            ratio = float(getattr(segment, "compression_ratio", 1.0) or 1.0)
        except (TypeError, ValueError):
            ratio = 1.0
        if ratio > self.compression_ratio_threshold:
            return "compression"
        return ""

    def transcribe_detailed(
        self,
        pcm: Any,
        *,
        hotwords: Sequence[str] = (),
        language: str | None = None,
        beam_size: int = 2,
    ) -> dict[str, Any]:
        """Same call, plus per-segment diagnostics (used by benchmarks)."""
        t0 = time.perf_counter()
        audio = _as_mono_f16k(pcm)
        result: dict[str, Any] = {
            "available": self.available,
            "audio_seconds": round(audio.size / SR, 3),
            "segments": [],
            "text": "",
            "lang": language or "zh",
        }
        if not self.available or audio.size < int(0.10 * SR):
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return result

        prompt, hotword_arg = self._build_prompt(hotwords, language)
        try:
            with self._lock:
                segments, info = self._model.transcribe(
                    audio,
                    language=language,
                    beam_size=int(max(1, beam_size)),
                    temperature=[0.0],
                    condition_on_previous_text=self.condition_on_previous_text,
                    initial_prompt=prompt,
                    hotwords=hotword_arg,
                    suppress_blank=True,
                    without_timestamps=True,
                )
                collected = []
                for segment in segments:
                    collected.append({
                        "start": round(float(getattr(segment, "start", 0.0)), 3),
                        "end": round(float(getattr(segment, "end", 0.0)), 3),
                        "text": (getattr(segment, "text", "") or "").strip(),
                        "avg_logprob": round(float(getattr(segment, "avg_logprob", 0.0) or 0.0), 4),
                        "no_speech_prob": round(float(getattr(segment, "no_speech_prob", 0.0) or 0.0), 4),
                        "compression_ratio": round(float(getattr(segment, "compression_ratio", 1.0) or 1.0), 3),
                        "reject": self._reject_reason(segment),
                    })
        except Exception as exc:
            self.failures += 1
            self.load_error = f"transcribe failed: {exc}"
            result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return result

        kept = [s["text"] for s in collected if not s["reject"] and s["text"]]
        joined = self._tidy(" ".join(kept), language or "zh")
        result.update({
            "segments": collected,
            "text": joined,
            "lang": self._normalize_lang(getattr(info, "language", None), joined),
            "language_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        })
        result["rtf"] = round(result["latency_ms"] / 1000.0 / max(result["audio_seconds"], 1e-6), 4)
        return result

    def stats(self) -> dict[str, Any]:
        audio_seconds = max(self.audio_seconds, 1e-9)
        return {
            "engine": self.engine or self.name,
            "available": self.available,
            "calls": self.calls,
            "failures": self.failures,
            "audio_seconds": round(self.audio_seconds, 2),
            "total_ms": round(self.total_ms, 2),
            "rtf": round(self.total_ms / 1000.0 / audio_seconds, 4) if self.calls else 0.0,
            "segments_kept": self.segments_kept,
            "segments_rejected": self.segments_rejected,
            "reject_reasons": dict(self.reject_reasons),
            "load_error": self.load_error,
        }
