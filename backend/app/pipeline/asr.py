"""Dual-pass ASR: streaming ``draft`` + refined ``stable`` with hotword biasing.

Native tier (real, offline):
  SenseVoiceSmall INT8 via ``sherpa_onnx.OfflineRecognizer.from_sense_voice``
  (``models/asr/sensevoice-int8/model.int8.onnx`` + ``tokens.txt``)

Degraded tier (no weights on disk):
  deterministic offline acoustic/fixture engine, explicitly tagged ``EngineKind.STUB``.

Backwards compatible: ``HotwordBooster``, ``TwoPassAsrEngine``, ``OfflineAcousticAsr``,
``_OfflineAcousticAsr``, ``TimeFixture`` and ``AsrHypothesis`` keep their old contracts.
"""
from __future__ import annotations

import difflib
import hashlib
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .contracts import (
    FRAME_N,
    SR,
    AsrHypothesis,
    EngineKind,
    ModelFingerprint,
    Utterance,
    cjk_ratio,
    detect_lang,
    stable_hash,
    utc_now_iso,
)

__all__ = [
    "HotwordBooster",
    "TwoPassAsrEngine",
    "OfflineAcousticAsr",
    "TimeFixture",
    "normalize_itn",
    "OFFLINE_ASR_CORPUS",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_models_root() -> Path:
    return _REPO_ROOT / "models"


# ===========================================================================
# Inverse text normalisation (STUB tier only -- SenseVoice does its own ITN)
# ===========================================================================
_ZH_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10_000, "亿": 100_000_000}


def _zh_number(seq: str) -> int:
    total, section, digit = 0, 0, 0
    for ch in seq:
        if ch in _ZH_DIGITS:
            digit = _ZH_DIGITS[ch]
        elif ch in _ZH_UNITS:
            unit = _ZH_UNITS[ch]
            if unit >= 10_000:
                section = (section + max(digit, 1)) * unit
                total += section
                section, digit = 0, 0
            else:
                section += max(digit, 1) * unit
                digit = 0
    return total + section + digit


_ITN_ZH_RE = re.compile(r"[零〇一二两三四五六七八九十百千万亿]{2,}")
_ITN_PCT_RE = re.compile(r"百分之\s*([零〇一二两三四五六七八九十百千]+)")
_ITN_EN_NUM = re.compile(r"\b(\d{4,})\b")


def normalize_itn(text: str, lang: str) -> str:
    """Chinese numerals -> Arabic. Only applied on the STUB tier."""
    if not text:
        return text
    if lang == "zh":
        text = _ITN_PCT_RE.sub(lambda m: f"{_zh_number(m.group(1))}%", text)
        text = _ITN_ZH_RE.sub(lambda m: str(_zh_number(m.group(0))), text)
        text = text.replace("百分之", "%")
    return text


_ZH_PUNCT = {"，": ",", "。": ".", "、": ",", "；": ";", "：": ":", "！": "!", "？": "?", "（": "(", "）": ")"}
_EN_PUNCT = {v: k for k, v in _ZH_PUNCT.items()}


def _ensure_sentence_case(text: str, lang: str) -> str:
    if not text:
        return text
    t = text.strip()
    if lang == "en":
        if t and t[0].isalpha():
            t = t[0].upper() + t[1:]
        # Do not force a fake period onto clearly incomplete dangling clauses
        if t and t[-1] not in ".!?,;:—…":
            last_word = t.split()[-1].strip("\"'()[]{}").lower() if t.split() else ""
            if last_word not in {"a", "an", "the", "to", "of", "in", "on", "at", "for", "from", "with", "without", "and", "or", "but", "about", "into", "very", "that", "which", "been"}:
                t += "."
        return t
    if t and t[-1] not in "。！？.!?，、：；…":
        t += "。"
    return t


# ===========================================================================
# Hotwords (unchanged public contract)
# ===========================================================================
class HotwordBooster:
    """Hotword table + streaming bias scoring + post-ASR fuzzy correction."""

    def __init__(self, words: Iterable[str] | None = None, *, threshold: float = 0.82,
                 boost: float = 2.0) -> None:
        self.threshold = float(threshold)
        self.boost = float(boost)
        self._words: dict[str, str] = {}
        for w in words or ():
            self.add(w)
        self.hits_by_word: dict[str, int] = {}

    def add(self, word: str) -> None:
        w = (word or "").strip()
        if w:
            self._words[w.lower()] = w

    def remove(self, word: str) -> None:
        self._words.pop((word or "").strip().lower(), None)

    def set(self, words: Iterable[str]) -> None:
        self._words.clear()
        for w in words:
            self.add(w)

    @property
    def words(self) -> list[str]:
        return list(self._words.values())

    def fingerprint(self) -> str:
        return stable_hash(tuple(sorted(self._words)), size=12)

    def score(self, tokens: Sequence[str]) -> dict[str, float]:
        """Per-token logit boost for streaming decoding (transducer path)."""
        boosted: dict[str, float] = {}
        buf = " ".join(tokens).lower()
        for low, canon in self._words.items():
            if low in buf or (cjk_ratio(canon) and canon in "".join(tokens)):
                boosted[canon] = self.boost
        return boosted

    def apply_bias(self, logits: dict[str, float]) -> dict[str, float]:
        for canon, b in self.score(list(logits)).items():
            if canon in logits:
                logits[canon] += b
            else:
                logits[canon] = b
        return logits

    def apply_post_correction(self, text: str, lang: str | None = None) -> tuple[str, list[str]]:
        """Fuzzy-fix ASR output against the hotword table. Returns (text, hits)."""
        if not text or not self._words:
            return text, []
        lang = lang or detect_lang(text)
        out = text
        hits: list[str] = []
        if lang == "en":
            for low, canon in self._words.items():
                if cjk_ratio(canon):
                    continue
                tokens = list(out.split())
                best_i, best_r = -1, 0.0
                n = len(canon.split())
                for i in range(len(tokens) - n + 1):
                    cand = " ".join(tokens[i: i + n])
                    r = difflib.SequenceMatcher(None, cand.lower(), low).ratio()
                    if r > best_r:
                        best_r, best_i = r, i
                if best_i >= 0 and self.threshold <= best_r < 1.0:
                    tokens[best_i: best_i + n] = canon.split()
                    out = " ".join(tokens)
                    hits.append(canon)
                elif best_i >= 0 and best_r >= 1.0:
                    hits.append(canon)
        else:
            for low, canon in self._words.items():
                if canon in out:
                    hits.append(canon)
                    continue
                if cjk_ratio(canon):
                    for i in range(max(len(out) - len(canon) + 1, 1)):
                        cand = out[i: i + len(canon)]
                        if len(cand) != len(canon):
                            break
                        r = difflib.SequenceMatcher(None, cand, canon).ratio()
                        if r >= self.threshold:
                            out = out[:i] + canon + out[i + len(canon):]
                            hits.append(canon)
                            break
                else:
                    for tok in out.split():
                        r = difflib.SequenceMatcher(None, tok.lower(), low).ratio()
                        if self.threshold <= r < 1.0:
                            out = out.replace(tok, canon, 1)
                            hits.append(canon)
                            break
        for h in hits:
            self.hits_by_word[h] = self.hits_by_word.get(h, 0) + 1
        return out, sorted(set(hits), key=hits.index)


# ===========================================================================
# Deterministic offline corpus (STUB tier)
# ===========================================================================
OFFLINE_ASR_CORPUS: list[tuple[str, list[str]]] = [
    ("zh", ["大家好，我们开始今天的会议", "先同步一下项目进度"]),
    ("zh", ["上周的部署已经全部完成", "线上延迟降低了百分之三十"]),
    ("zh", ["我们需要确认一下排期", "这个版本什么时候可以上线"]),
    ("zh", ["模型量化的效果比预期好", "推理速度提升了大概两倍"]),
    ("zh", ["客户反馈语音识别的准确率还不够稳定", "特别是专有名词"]),
    ("zh", ["我建议先做一轮小范围测试", "再决定是否全量发布"]),
    ("zh", ["这个需求的风险点在哪里"]),
    ("zh", ["我们的架构分成三层", "音频、识别、翻译"]),
    ("zh", ["说话人区分的准确率需要再优化", "尤其是换人的时候"]),
    ("zh", ["翻译记忆命中可以节省大量时间"]),
    ("zh", ["请把术语表更新到最新的版本", "包括所有人名和产品名"]),
    ("zh", ["今天的结论是先把延迟压到八百毫秒以内"]),
    ("en", ["Good morning everyone let's get started", "here is the status update"]),
    ("en", ["The deployment finished last night", "and latency dropped by thirty percent"]),
    ("en", ["We need to confirm the schedule", "for the next release"]),
    ("en", ["Int8 quantization worked better than expected", "inference is roughly twice as fast"]),
    ("en", ["The customer reported unstable accuracy on proper nouns"]),
    ("en", ["I suggest a limited pilot first", "before the full rollout"]),
    ("en", ["What are the main risks for this requirement"]),
    ("en", ["Our architecture has three layers", "audio, recognition and translation"]),
    ("en", ["Speaker diarization needs more work", "especially on speaker changes"]),
    ("en", ["Translation memory hits save a lot of latency"]),
    ("en", ["Please update the glossary to the latest version", "including every product name"]),
    ("en", ["The conclusion today is to keep end to end latency under eight hundred milliseconds"]),
]


@dataclass(slots=True)
class TimeFixture:
    start_ms: float
    end_ms: float
    text: str
    lang: str


class _OfflineAcousticAsr:
    """Deterministic offline acoustic/fixture engine (STUB, no weights required)."""

    name = "offline-acoustic-corpus-v1"
    kind = EngineKind.STUB
    fingerprint = ModelFingerprint(model_id="offline-acoustic-corpus", quant="n/a", license="repo")

    def __init__(self, corpus: list[tuple[str, list[str]]] | None = None) -> None:
        self.corpus = corpus or OFFLINE_ASR_CORPUS
        self._fixtures: dict[str, tuple[str, str]] = {}
        self._time_fixtures: list[TimeFixture] = []

    def register_fixture(self, pcm: np.ndarray, text: str, lang: str) -> str:
        key = self._key(pcm)
        self._fixtures[key] = (text, lang)
        return key

    def set_time_fixtures(self, fixtures: Sequence[TimeFixture]) -> None:
        self._time_fixtures = list(fixtures)

    @staticmethod
    def _key(pcm: np.ndarray) -> str:
        p = np.asarray(pcm, dtype=np.float32)
        return hashlib.blake2b(np.round(p, 4).tobytes(), digest_size=12).hexdigest()

    @staticmethod
    def _features(pcm: np.ndarray) -> dict[str, float]:
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size < 256:
            return {"dur": 0.0, "rms": 0.0, "centroid": 0.0, "f0": 0.0, "syll": 0.0}
        n_fft = 512
        hop = 160
        if x.size < n_fft:
            x = np.pad(x, (0, n_fft - x.size))
        n_frames = 1 + (x.size - n_fft) // hop
        win = np.hamming(n_fft).astype(np.float32)
        idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
        frames = x[idx] * win
        spec = np.abs(np.fft.rfft(frames, n_fft)) + 1e-9
        freqs = np.fft.rfftfreq(n_fft, 1.0 / SR)
        centroid = float(np.mean((spec * freqs).sum(1) / spec.sum(1)))
        env = spec.sum(1)
        env = env - env.mean()
        peaks = 0
        for i in range(1, env.size - 1):
            if env[i] > env[i - 1] and env[i] >= env[i + 1] and env[i] > 0.35 * env.std():
                peaks += 1
        f0 = _estimate_f0(frames)
        return {
            "dur": x.size / SR,
            "rms": float(np.sqrt(np.mean(x * x))),
            "centroid": centroid,
            "f0": f0,
            "syll": peaks / max(x.size / SR, 1e-6),
        }

    def _pick(self, feats: dict[str, float], lang_hint: str | None) -> tuple[str, list[str]]:
        pool = [c for c in self.corpus if lang_hint is None or c[0] == lang_hint] or self.corpus
        dur = feats["dur"]
        want = max(1, int(round(dur / 2.2)))
        scored = [(abs(len(entry[1]) - want), entry) for entry in pool]
        scored.sort(key=lambda t: t[0])
        best_len = scored[0][0]
        band = [e for p, e in scored if p <= best_len + 1] or [e for _, e in scored]
        key = stable_hash(
            round(feats["f0"], 1),
            round(feats["centroid"], -1),
            round(feats["syll"], 1),
            int(dur),
            len(band),
            size=16,
        )
        return band[int(key, 16) % len(band)]

    def transcribe(self, pcm: np.ndarray, *, lang_hint: str | None = None,
                   t_start_ms: float | None = None, t_end_ms: float | None = None,
                   partial_ratio: float = 1.0, fixture_only: bool = False) -> tuple[str, str, str]:
        """Return (text, lang, text_source).

        ``fixture_only`` restricts the engine to scripted fixtures -- used by the
        native tier as an explicit fallback so the demo never fabricates prose.
        """
        key = self._key(pcm)
        text = lang = None
        source = "acoustic_stub"
        if key in self._fixtures:
            text, lang = self._fixtures[key]
            source = "fixture_hash"
        elif self._time_fixtures and t_start_ms is not None and t_end_ms is not None:
            best, overlap = None, 0.0
            for fx in self._time_fixtures:
                ov = max(0.0, min(t_end_ms, fx.end_ms) - max(t_start_ms, fx.start_ms))
                if ov > overlap:
                    overlap, best = ov, fx
            if best is not None and overlap > 0:
                text, lang = best.text, best.lang
                source = "fixture_time"
        if text is None:
            if fixture_only:
                return "", lang_hint or "zh", "none"
            feats = self._features(pcm)
            lang, clauses = self._pick(feats, lang_hint)
            text = "，".join(clauses) if lang == "zh" else ", ".join(clauses)
        if partial_ratio < 0.999:
            text = _clip_to_ratio(text, partial_ratio, lang)
        return text, lang or detect_lang(text), source


# Public alias (older name used by orchestrator/benchmarks in some revisions)
OfflineAcousticAsr = _OfflineAcousticAsr


def _clip_to_ratio(text: str, ratio: float, lang: str) -> str:
    parts = re.split(r"[，、,]", text)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return text
    keep = max(1, min(len(parts), int(math.ceil(len(parts) * max(ratio, 0.0)))))
    joiner = "，" if lang == "zh" else ", "
    return joiner.join(parts[:keep])


def _estimate_f0(frames: np.ndarray) -> float:
    """Vectorised autocorrelation pitch estimate over a (n, N) frame matrix."""
    if frames.size == 0:
        return 0.0
    n = frames.shape[1]
    spec = np.fft.rfft(frames, n * 2, axis=1)
    ac = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, axis=1)[:, :n]
    lo = int(SR / 400)
    hi = min(int(SR / 60), n - 1)
    if hi <= lo + 2:
        return 0.0
    seg = ac[:, lo:hi]
    peak = np.argmax(seg, axis=1) + lo
    voicing = ac[:, 0] + 1e-9
    strength = ac[np.arange(ac.shape[0]), peak] / voicing
    good = strength > 0.30
    if not np.any(good):
        return 0.0
    return float(np.median(SR / peak[good]))


# ===========================================================================
# SenseVoiceSmall INT8 native recognizer (sherpa-onnx)
# ===========================================================================
_LANG_TAG_RE = re.compile(r"<\|([^|]*)\|>")
_SV_LANG_MAP = {
    "zh": "zh", "chinese": "zh", "cmn": "zh", "yue": "zh", "粤": "zh",
    "en": "en", "english": "en",
    "ja": "ja", "japanese": "ja", "ko": "ko", "korean": "ko",
}

_SV_FILLER_TOKENS = frozenset({
    "咩", "呃", "嗯", "啊", "哦", "唉", "呀", "啦", "嘛", "呢", "吧", "额",
    "噢", "喔", "嘿", "哈", "唷", "嗯嗯", "啊啊", "唉呀", "嘿呦",
    "com", "hmm", "uh", "um", "ah", "oh", "a", "i", "o", "e", "uhh", "erm", "hm",
})
_SV_SHORT_OK = frozenset({"ok", "no", "hi", "go", "是", "好", "对", "不", "行", "谢"})
_SV_WEAK_TOKENS = frozenset({"我", "我想", "你", "的", "了", "u"})


def _normalize_sense_voice_lang(raw: str, text: str) -> str:
    # Trust actual script when unambiguous (prevents SenseVoice mistagging "参加." as "en"
    # and routing Chinese chars into an EN->ZH model!).
    if text:
        ratio = cjk_ratio(text)
        if ratio >= 0.35:
            return "zh"
        if ratio == 0.0 and any(ch.isascii() and ch.isalpha() for ch in text):
            return "en"
    token = (raw or "").strip().lower()
    if token:
        token = _LANG_TAG_RE.sub(lambda m: m.group(1), token).strip().lower()
        if token in _SV_LANG_MAP:
            mapped = _SV_LANG_MAP[token]
            return mapped if mapped in ("zh", "en") else detect_lang(text or token)
    return detect_lang(text)


class _SenseVoiceNative:
    """Real offline SenseVoiceSmall INT8 inference through sherpa-onnx."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        tokens_path: str | os.PathLike[str],
        *,
        threads: int = 6,
        use_itn: bool = True,
        language: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.tokens_path = Path(tokens_path)
        self.threads = int(threads)
        self.use_itn = bool(use_itn)
        self.language = language or "auto"
        self.name = "sensevoice-small-int8-sherpa"
        self.backend = ""
        self.load_error = ""
        self._rec: Any = None
        self._lock = threading.Lock()
        self._load()

    # -- loading ----------------------------------------------------------
    def _load(self) -> None:
        try:
            import sherpa_onnx  # type: ignore
        except Exception as exc:                      # pragma: no cover
            self.load_error = f"sherpa_onnx unavailable: {exc}"
            return

        base = dict(model=str(self.model_path), tokens=str(self.tokens_path),
                    num_threads=self.threads, use_itn=self.use_itn)
        attempts = [
            {**base, "debug": False, "provider": "cpu", "language": self.language},
            {**base, "debug": False, "provider": "cpu"},
            {**base, "debug": False},
            dict(base),
        ]
        last: Exception | None = None
        for kwargs in attempts:
            try:
                self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(**kwargs)
                self.backend = "sherpa-onnx"
                self.language = kwargs.get("language", self.language)
                return
            except TypeError as exc:
                last = exc
                continue
            except Exception as exc:                  # pragma: no cover
                last = exc
                break
        self._rec = None
        self.load_error = f"from_sense_voice failed: {last}"

    @property
    def available(self) -> bool:
        return self._rec is not None

    # -- inference --------------------------------------------------------
    def decode(self, pcm: np.ndarray) -> tuple[str, str]:
        if self._rec is None:
            return "", ""
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size < int(0.1 * SR):
            return "", ""
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 1.0:
            x = (x / peak).astype(np.float32)
        try:
            with self._lock:
                stream = self._rec.create_stream()
                stream.accept_waveform(SR, x)
                self._decode_stream(stream)
                result = getattr(stream, "result", None)
                raw_text = (getattr(result, "text", "") or "").strip()
                raw_event = str(getattr(result, "event", "") or "").lower()
                raw_lower = raw_text.lower()
                # Reject pure non-speech unconditionally.
                if "nospeech" in raw_event or "<|nospeech|>" in raw_lower:
                    return "", ""
                text = re.sub(r"<\|[^|]+\|>", "", raw_text).strip()
                # Reject punctuation-only outputs.
                alnum_only = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]", "", text)
                if not alnum_only:
                    return "", ""
                # For BGM / applause / laughter tags, ONLY reject when there are <= 3 chars
                # (pure music/applause artifacts). Real TV/interview/keynote speech with soft
                # background music carries <|BGM|> alongside full transcripts and MUST be kept!
                has_bg_event = any(tag in raw_event for tag in ("bgm", "applause", "laughter")) or any(
                    tag in raw_lower for tag in ("<|bgm|>", "<|applause|>", "<|laughter|>")
                )
                if has_bg_event and len(alnum_only) <= 3:
                    return "", ""
                # Reject common single-token SenseVoice noise hallucinations on very quiet/short clips
                rms_db = 10.0 * math.log10(float(np.mean(x * x)) + 1e-12)
                dur_ms = x.size * 1000.0 / SR
                token = alnum_only.lower()
                if dur_ms < 1800.0 and token in _SV_FILLER_TOKENS:
                    return "", ""
                if dur_ms < 750.0 and len(alnum_only) <= 2:
                    if not (rms_db >= -28.0 and token in _SV_SHORT_OK):
                        return "", ""
                if len(alnum_only) <= 2 and (rms_db < -34.0 or dur_ms < 360.0):
                    if token in _SV_FILLER_TOKENS or token in _SV_WEAK_TOKENS:
                        return "", ""
                lang = _normalize_sense_voice_lang(getattr(result, "lang", "") or "", text)
            return text, lang
        except Exception as exc:                      # pragma: no cover
            self.load_error = f"decode failed: {exc}"
            return "", ""

    def _decode_stream(self, stream: Any) -> None:
        decoder = getattr(self._rec, "decode_stream", None)
        if callable(decoder):
            try:
                decoder(stream)
                return
            except TypeError:
                pass
        decode_many = getattr(self._rec, "decode_streams", None)
        if callable(decode_many):
            decode_many([stream])
            return
        raise RuntimeError("sherpa_onnx recognizer exposes no decode method")


_NATIVE_CACHE: dict[tuple[str, str, int, bool], _SenseVoiceNative] = {}
_NATIVE_LOCK = threading.Lock()


def _get_sensevoice(model: Path, tokens: Path, *, threads: int, use_itn: bool,
                    language: str) -> _SenseVoiceNative:
    key = (str(model), str(tokens), int(threads), bool(use_itn))
    with _NATIVE_LOCK:
        cached = _NATIVE_CACHE.get(key)
        if cached is not None:
            return cached
        engine = _SenseVoiceNative(model, tokens, threads=threads, use_itn=use_itn, language=language)
        _NATIVE_CACHE[key] = engine
        return engine


# ===========================================================================
# Two-pass engine
# ===========================================================================
class TwoPassAsrEngine:
    """Draft (low latency) -> Stable (refined, punctuation, ITN, de-flicker)."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        hotwords: Iterable[str] | None = None,
        allow_stub: bool = True,
        threads: int = 6,
        draft_partial_ratio: float = 0.72,
        use_itn: bool = True,
        language: str = "auto",
        prefer_native: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else _default_models_root()
        self.hotwords = HotwordBooster(hotwords)
        self.allow_stub = bool(allow_stub)
        self.threads = int(threads)
        self.draft_partial_ratio = float(draft_partial_ratio)
        self.use_itn = bool(use_itn)
        self.language = language or "auto"
        self.prefer_native = bool(prefer_native)
        self.name = "two-pass-asr"
        self.kind = EngineKind.STUB
        self.fingerprint = ModelFingerprint(model_id="offline-acoustic-corpus", quant="n/a")
        self.backend_name = ""
        self.load_error = ""
        self._stub = _OfflineAcousticAsr()
        self._native = self._load_native() if self.prefer_native else None
        self._last_stable: dict[str, str] = {}
        self.stats = {
            "draft_calls": 0,
            "stable_calls": 0,
            "fixture_hits": 0,
            "post_corrections": 0,
            "native_empty": 0,
            "native_chars": 0,
        }

    # -- native discovery -------------------------------------------------
    def _candidate_model_paths(self) -> list[Path]:
        root = self.model_dir
        out: list[Path] = []
        if root is None:
            return out
        for rel in (
            "asr/sensevoice-int8/model.int8.onnx",
            "asr/sensevoice-int8/model.onnx",
            "asr/sensevoice/model.int8.onnx",
            "sensevoice-int8/model.int8.onnx",
            "model.int8.onnx",
        ):
            out.append(root / rel)
        if root.is_dir():
            for pattern in (
                "**/sensevoice*/model.int8.onnx",
                "**/sense*voice*/model.onnx",
                "**/model.int8.onnx",
            ):
                try:
                    out.extend(sorted(root.glob(pattern)))
                except OSError:
                    continue
        seen: set[Path] = set()
        unique: list[Path] = []
        for path in out:
            if path in seen:
                continue
            seen.add(path)
            unique.append(path)
        return unique

    @staticmethod
    def _find_tokens(model_path: Path) -> Path | None:
        direct = model_path.parent / "tokens.txt"
        if direct.is_file():
            return direct
        try:
            for candidate in sorted(model_path.parent.glob("*token*.txt")):
                if candidate.is_file():
                    return candidate
        except OSError:
            return None
        return None

    def _load_native(self) -> Any:
        for candidate in self._candidate_model_paths():
            if not candidate.is_file():
                continue
            tokens = self._find_tokens(candidate)
            if tokens is None:
                self.load_error = f"tokens.txt missing next to {candidate.name}"
                continue
            engine = _get_sensevoice(
                candidate, tokens, threads=self.threads, use_itn=self.use_itn, language=self.language,
            )
            if not engine.available:
                self.load_error = engine.load_error
                continue
            self.backend_name = engine.backend
            self.kind = EngineKind.NATIVE
            self.name = "two-pass-asr-sensevoice"
            self.fingerprint = ModelFingerprint(
                model_id="sensevoice-small-int8",
                revision="2024-07-17",
                quant="int8",
                path=str(candidate),
                license="Apache-2.0",
            )
            return engine
        if not self.load_error:
            self.load_error = "no SenseVoice INT8 weights found; using offline stub"
        return None

    # -- configuration ----------------------------------------------------
    def set_hotwords(self, words: Iterable[str]) -> None:
        self.hotwords.set(words)

    def register_fixture(self, pcm: np.ndarray, text: str, lang: str) -> None:
        self._stub.register_fixture(pcm, text, lang)

    def set_time_fixtures(self, fixtures: Sequence[TimeFixture]) -> None:
        self._stub.set_time_fixtures(fixtures)

    def reset_session(self) -> None:
        self._last_stable.clear()

    # -- language ---------------------------------------------------------
    @staticmethod
    def detect_language(text: str) -> str:
        return detect_lang(text)

    # -- draft ------------------------------------------------------------
    def draft(self, pcm: np.ndarray, utt_id: str, *, t_start_ms: float | None = None,
              t_end_ms: float | None = None, lang_hint: str | None = None) -> AsrHypothesis:
        t0 = time.perf_counter()
        self.stats["draft_calls"] += 1
        kind = EngineKind.STUB
        engine = self._stub.name
        source = "draft"

        if self._native is not None:
            text, lang = self._native.decode(pcm)
            if text:
                kind, engine = EngineKind.NATIVE, self.backend_name
                source = "native_draft"
            else:
                self.stats["native_empty"] += 1
                text, lang, source = self._stub.transcribe(
                    pcm, lang_hint=lang_hint, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
                    partial_ratio=self.draft_partial_ratio, fixture_only=True,
                )
                if text:
                    engine = self._stub.name
                else:
                    kind, engine = EngineKind.NATIVE, self.backend_name
        else:
            text, lang, source = self._stub.transcribe(
                pcm, lang_hint=lang_hint, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
                partial_ratio=self.draft_partial_ratio,
            )
            self.stats["fixture_hits"] += int(source != "acoustic_stub")

        text = self._stabilize_draft(utt_id, text)
        latency = (time.perf_counter() - t0) * 1000.0
        return AsrHypothesis(
            utt_id=utt_id, text=text, lang=lang, is_stable=False, engine=engine,
            kind=kind, latency_ms=latency, text_source=source,
        )

    def _stabilize_draft(self, utt_id: str, text: str) -> str:
        prev = self._last_stable.get(utt_id, "")
        if not prev:
            self._last_stable[utt_id] = text
            return text
        if len(text) < len(prev) and difflib.SequenceMatcher(None, prev, text).ratio() > 0.75:
            return prev
        self._last_stable[utt_id] = text
        return text

    # -- stable -----------------------------------------------------------
    def finalize(self, utt: Utterance, *, lang_hint: str | None = None) -> AsrHypothesis:
        t0 = time.perf_counter()
        self.stats["stable_calls"] += 1
        native_used = False
        kind = EngineKind.STUB
        engine = self._stub.name
        source = "acoustic_stub"

        if self._native is not None:
            text, lang = self._native.decode(utt.pcm)
            if text:
                native_used = True
                kind, engine, source = EngineKind.NATIVE, self.backend_name, "model"
                self.stats["native_chars"] += len(text)
            else:
                self.stats["native_empty"] += 1
                text, lang, source = self._stub.transcribe(
                    utt.pcm, lang_hint=lang_hint,
                    t_start_ms=utt.t_start_ms, t_end_ms=utt.t_end_ms, fixture_only=True,
                )
                if text:
                    engine = self._stub.name
                else:
                    kind, engine = EngineKind.NATIVE, self.backend_name
        else:
            text, lang, source = self._stub.transcribe(
                utt.pcm, lang_hint=lang_hint,
                t_start_ms=utt.t_start_ms, t_end_ms=utt.t_end_ms,
            )
            self.stats["fixture_hits"] += int(source != "acoustic_stub")

        if text and not native_used:
            text = normalize_itn(text, lang)
        if text:
            text, hits = self.hotwords.apply_post_correction(text, lang)
            if hits:
                self.stats["post_corrections"] += 1
            text = _ensure_sentence_case(text, lang)
        else:
            hits = []

        latency = (time.perf_counter() - t0) * 1000.0
        self._last_stable.pop(utt.utt_id, None)
        return AsrHypothesis(
            utt_id=utt.utt_id, text=text, lang=lang, is_stable=True, engine=engine,
            kind=kind, latency_ms=latency, text_source=source, hotword_hits=hits,
        )

    # -- introspection ----------------------------------------------------
    @property
    def native(self) -> bool:
        return self._native is not None

    @property
    def engine_tier(self) -> str:
        return "L2_native" if self._native is not None else "L0_offline_stub"

    def metrics(self) -> dict[str, Any]:
        return {
            "engine": self.backend_name or self._stub.name,
            "kind": self.kind.value,
            "fingerprint": self.fingerprint.short,
            "hotwords": len(self.hotwords.words),
            "native": self._native is not None,
            "load_error": self.load_error,
            **self.stats,
        }
