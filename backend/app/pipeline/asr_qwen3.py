"""Qwen3-ASR 0.6B INT8 (sherpa-onnx 2.0.3) bilingual ZH/EN neural ASR engine.

Model directory: ``models/asr/qwen3-asr-0.6b-int8/`` containing:
  - ``conv_frontend.onnx``
  - ``encoder.int8.onnx``
  - ``decoder.int8.onnx``
  - ``tokenizer/``

Role in the heterogeneous pipeline:
  * SenseVoiceSmall INT8 (CPU, ~45ms) handles real-time streaming drafts.
  * Whisper-large-v3-turbo INT4 (Intel Arc 140T GPU, ~450ms) handles pure English
    stable turns and heavy-BGM English recovery.
  * Qwen3-ASR 0.6B INT8 (LLM-decoder ASR with native hotword biasing and native
    Mandarin/English punctuation) handles Chinese & ZH<->EN code-switched stable
    turns, dramatically reducing Chinese homophone errors (e.g. 链博会, 影石, APEC).
"""
from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .contracts import SR, cjk_ratio, detect_lang

__all__ = ["Qwen3AsrEngine", "get_qwen3_asr"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_WS_RE = re.compile(r"\s{2,}")
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff，。！？；：、])")
_LOOP_RE = re.compile(r"([^\s.,!?。，！？]{2,12})(?:\s*\1){3,}", re.IGNORECASE)

_ZH_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_YEAR_RE = re.compile(r"([零〇一二三四五六七八九]{4})年")
_ZH_DATE_MD_RE = re.compile(r"([一二三四五六七八九十]{1,3})(月|日|号)")
_ZH_NUM_UNIT_RE = re.compile(
    r"([零〇一二两三四五六七八九十百千万]{2,})(个|家|位|人|名|次|年|岁|度|米|秒|分|小时|天|周|届|场|款|台|亿|万|倍|%|点)"
)


def _zh_num_to_int(s: str) -> int | None:
    if not s:
        return None
    if all(ch in _ZH_DIGIT for ch in s):
        val = 0
        for ch in s:
            val = val * 10 + _ZH_DIGIT[ch]
        return val
    total = 0
    section = 0
    num = 0
    units = {"十": 10, "百": 100, "千": 1000}
    for ch in s:
        if ch in _ZH_DIGIT:
            num = _ZH_DIGIT[ch]
        elif ch in units:
            u = units[ch]
            if num == 0 and u == 10 and section == 0 and total == 0:
                num = 1
            section += num * u
            num = 0
        elif ch == "万":
            section = (section + num) * 10000
            total += section
            section = 0
            num = 0
        else:
            return None
    return total + section + num


def apply_zh_itn(text: str) -> str:
    """Fast O(N) Chinese spoken-numeral ITN for Qwen3-ASR outputs
    (e.g. '二零二五年七月十六日' -> '2025年7月16日', '六百五十一家' -> '651家', '三百六十度' -> '360度').
    Preserves idioms and single-char phrases like '一堂', '一个', '第一', '一起'.
    """
    if not text:
        return text
    out = _ZH_YEAR_RE.sub(
        lambda m: "".join(str(_ZH_DIGIT[c]) for c in m.group(1)) + "年",
        text,
    )
    def _rep_md(m: re.Match[str]) -> str:
        n = _zh_num_to_int(m.group(1))
        if n is None or n <= 0 or n > 31:
            return m.group(0)
        return f"{n}{m.group(2)}"
    out = _ZH_DATE_MD_RE.sub(_rep_md, out)

    def _rep_unit(m: re.Match[str]) -> str:
        tok, unit = m.group(1), m.group(2)
        if tok in ("一两", "两三", "三四", "四五", "五六", "七八", "八九", "十万"):
            return m.group(0)
        n = _zh_num_to_int(tok)
        if n is None or n <= 0:
            return m.group(0)
        return f"{n}{unit}"
    out = _ZH_NUM_UNIT_RE.sub(_rep_unit, out)
    return out


class Qwen3AsrEngine:
    """Thread-safe sherpa-onnx Qwen3-ASR 0.6B INT8 engine."""

    name = "qwen3-asr-0.6b-int8"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        threads: int = 5,
    ) -> None:
        self.threads = max(1, int(threads))
        self.model_dir = self._resolve_model(model_dir)
        self.engine = ""
        self.load_error = ""
        self._recognizer: Any = None
        self._lock = threading.Lock()
        self.calls = 0
        self.failures = 0
        self.total_ms = 0.0
        self.load_ms = 0.0
        if self.model_dir is not None:
            self._build()

    @staticmethod
    def _looks_like_qwen3_asr(path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "conv_frontend.onnx").is_file()
            and (path / "encoder.int8.onnx").is_file()
            and (path / "decoder.int8.onnx").is_file()
            and (path / "tokenizer").is_dir()
        )

    @classmethod
    def _resolve_model(cls, model_dir: str | Path | None) -> Path | None:
        if model_dir:
            p = Path(model_dir)
            return p if cls._looks_like_qwen3_asr(p) else None
        root = _REPO_ROOT / "models" / "asr"
        for name in (
            "qwen3-asr-0.6b-int8",
            "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
        ):
            cand = root / name
            if cls._looks_like_qwen3_asr(cand):
                return cand
        return None

    def _build(self) -> None:
        assert self.model_dir is not None
        t0 = time.perf_counter()
        try:
            import sherpa_onnx  # type: ignore

            if not hasattr(sherpa_onnx.OfflineRecognizer, "from_qwen3_asr"):
                self.load_error = "sherpa_onnx lacks from_qwen3_asr"
                return
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
                conv_frontend=str(self.model_dir / "conv_frontend.onnx"),
                encoder=str(self.model_dir / "encoder.int8.onnx"),
                decoder=str(self.model_dir / "decoder.int8.onnx"),
                tokenizer=str(self.model_dir / "tokenizer"),
                num_threads=self.threads,
                sample_rate=SR,
                feature_dim=128,
                max_total_len=640,
                max_new_tokens=256,
                temperature=1e-6,
                provider="cpu",
            )
            self.engine = f"{self.name}@CPU"
            self.load_ms = (time.perf_counter() - t0) * 1000.0
            self.load_error = ""
        except Exception as exc:
            self._recognizer = None
            self.load_error = f"Qwen3-ASR init failed: {exc}"

    @property
    def available(self) -> bool:
        return self._recognizer is not None

    @staticmethod
    def _clean(text: str, lang: str) -> str:
        out = re.sub(r"<\|[^|]*\|>", "", (text or "")).strip()
        # Strip any leading "language Chinese<asr_text>" style tags if emitted
        out = re.sub(r"^(?:language\s+[A-Za-z]+\s*)", "", out, flags=re.IGNORECASE).strip()
        out = _WS_RE.sub(" ", out)
        if lang == "zh":
            out = _CJK_SPACE_RE.sub("", out)
        return out.strip()

    def transcribe(
        self,
        pcm: np.ndarray,
        *,
        hotwords: Sequence[str] = (),
    ) -> tuple[str, str, float]:
        """Return ``(text, lang, latency_ms)``. Never raises."""
        t0 = time.perf_counter()
        if not self.available:
            return "", "zh", 0.0
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size < int(0.15 * SR):
            return "", "zh", 0.0
        peak = float(np.max(np.abs(x)))
        if peak <= 1e-6:
            return "", "zh", 0.0
        if peak > 1.0:
            x = (x / peak).astype(np.float32)

        hw_str = ", ".join(str(w).strip() for w in hotwords if str(w).strip())[:240]
        try:
            with self._lock:
                stream = self._recognizer.create_stream()
                if hw_str and hasattr(stream, "set_option"):
                    try:
                        stream.set_option("hotwords", hw_str)
                    except Exception:
                        pass
                stream.accept_waveform(SR, x)
                self._recognizer.decode_stream(stream)
                raw = str(getattr(stream.result, "text", "") or "").strip()
        except Exception as exc:
            self.failures += 1
            self.load_error = f"Qwen3-ASR decode failed: {exc}"
            return "", "zh", (time.perf_counter() - t0) * 1000.0

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        self.total_ms += dt_ms

        lang = "zh" if cjk_ratio(raw) >= 0.15 else detect_lang(raw)
        cleaned = self._clean(raw, lang)
        if lang == "zh" and cleaned:
            cleaned = apply_zh_itn(cleaned)
        if not cleaned or _LOOP_RE.search(cleaned):
            return "", lang, dt_ms
        return cleaned, lang, dt_ms


_QWEN3_ASR_CACHE: dict[str, Qwen3AsrEngine] = {}
_QWEN3_ASR_LOCK = threading.Lock()


def get_qwen3_asr(model_dir: str | Path | None = None, *, threads: int = 5) -> Qwen3AsrEngine | None:
    resolved = Qwen3AsrEngine._resolve_model(model_dir)
    if resolved is None:
        return None
    key = f"{resolved.resolve()}:{threads}"
    with _QWEN3_ASR_LOCK:
        cached = _QWEN3_ASR_CACHE.get(key)
        if cached is not None:
            return cached
        engine = Qwen3AsrEngine(model_dir=resolved, threads=threads)
        if engine.available:
            _QWEN3_ASR_CACHE[key] = engine
            return engine
        return None
