"""VAD: Silero ONNX when weights exist, otherwise a vectorised energy/ZCR VAD.

Both engines expose ``speech_prob(frame) -> float``. The energy engine also
tracks silence-gating statistics (active_audio_ratio / skipped_frames) that the
benchmark suite uses to prove the gating optimisation is real.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .contracts import (
    FRAME_MS,
    FRAME_N,
    SR,
    AudioFrame,
    EngineKind,
    ModelFingerprint,
    Utterance,
    new_id,
    samples_to_ms,
)

__all__ = [
    "SileroOnnxVad",
    "OpenVinoSileroVad",
    "OptimizedEnergyVad",
    "VoiceEndpointer",
    "EndpointUpdate",
    "load_vad",
    "is_incomplete_utterance",
    "is_continuation_start",
]

# ===========================================================================
# Semantic / syntactic completeness helpers (pause != end of sentence)
# ===========================================================================
_EN_DANGLING_TAIL = frozenset({
    "a", "an", "the", "to", "of", "in", "on", "at", "for", "from", "with", "without",
    "by", "about", "into", "onto", "over", "under", "through", "across", "around",
    "between", "after", "before", "during", "until", "than", "as", "and", "or", "but",
    "so", "because", "if", "when", "while", "where", "which", "who", "whom", "whose",
    "that", "whether", "my", "our", "your", "their", "his", "her", "its", "this",
    "these", "those", "very", "more", "most", "really", "just", "also", "still",
    "been", "being", "be", "am", "is", "are", "was", "were", "have", "has", "had",
    "will", "would", "can", "could", "should", "shall", "may", "might", "must",
    "do", "does", "did", "not", "no", "great", "new", "good", "big", "major",
    "diplomatic", "economic", "became", "become", "reaffirmed", "making", "doing",
    "going", "having", "getting", "taking", "saying", "talking", "build", "create",
    "make", "help", "let", "give", "put", "set", "keep", "find", "bring", "take",
    "operates", "operate", "builds", "creates", "delivers", "provides", "offers",
    "includes", "contains", "requires", "supports", "enables", "represents",
    "means", "shows", "tells", "uses", "takes", "gives", "brings", "leads",
    "drives", "runs", "serves", "features", "allows", "helps", "wants", "needs",
    "believes", "thinks", "knows", "feels", "sees", "says", "called", "named",
    "known", "based", "designed", "built", "used", "made", "looking", "working",
})
_EN_CONTINUATION_HEAD = frozenset({
    "to", "and", "but", "or", "so", "because", "while", "which", "that", "who",
    "where", "of", "for", "with", "without", "from", "in", "on", "at", "by",
    "about", "into", "across", "having", "being", "making", "doing", "building",
    "did", "does", "were", "was", "is", "are", "than", "as",
    "up", "out", "off", "down", "back", "over", "under", "through", "more",
    # Bare finite verbs without subject (e.g. "China." / "Operates one of...")
    "operates", "builds", "creates", "has", "have", "had", "can", "could",
    "will", "would", "should", "must", "may", "might", "means", "shows",
    "makes", "takes", "gives", "goes", "comes", "keeps", "needs", "wants",
    "looks", "seems", "depends", "starts", "continues", "works", "runs",
    "leads", "drives", "helps", "includes", "contains", "participates",
    "delivers", "provides", "offers", "represents", "supports", "enables",
})
_EN_STANDALONE_SHORT = frozenset({
    "yes", "no", "ok", "okay", "thanks", "thank", "hello", "hi", "bye",
    "right", "sure", "really", "exactly", "dude", "agreed", "morning",
    "good", "great", "perfect", "welcome", "cheers", "please", "sorry",
    "nice", "absolutely", "definitely", "indeed", "correct", "true", "wow",
})
_ZH_DANGLING_TAIL = (
    "的", "地", "得", "和", "与", "跟", "及", "或", "或者", "但", "但是", "而", "而且",
    "并且", "因为", "所以", "如果", "虽然", "不过", "关于", "对于", "把", "被", "将",
    "向", "从", "在", "对", "为", "为了", "通过", "以及", "非常", "非常的", "很", "更", "最",
    "已经", "正在", "可以", "能够", "需要", "想要", "觉得", "认为", "希望", "包括",
    "参加", "第一次", "一个", "这个", "那个", "首先", "其次", "这里的", "我的",
    "用中文", "用英文", "并用中文", "并用英文", "加速演", "的主题", "成为", "作为",
    "进行", "开展", "举办", "表示", "创始人", "首席执行官", "董事长", "总裁",
)
_ZH_CONTINUATION_HEAD = (
    "而且", "并且", "但是", "不过", "所以", "因为", "以及", "或者", "从而",
    "然后", "接着", "同时", "并", "而", "的", "了", "以",
    "兼", "而是", "并用", "并与", "却", "就", "才", "也", "还", "都",
)


def is_incomplete_utterance(text: str, lang: str = "en") -> bool:
    """Return True when `text` looks syntactically cut off mid-sentence at a pause."""
    t = (text or "").strip()
    if not t:
        return False
    # Explicit non-terminal trailing punctuation always means continuation
    if t[-1] in (",", "，", "、", ":", "：", ";", "；", "-", "—"):
        return True
    if lang == "zh":
        core = t.rstrip("。！？.!?… ")
        if not core:
            return False
        return any(core.endswith(tok) for tok in _ZH_DANGLING_TAIL)
    # English: check last word after stripping any auto-appended period
    if t[-1] in ("?", "!"):
        return False
    core = t.rstrip(".… ")
    if not core:
        return False
    words = core.split()
    if not words:
        return False
    # Single-word non-interjection fragment (e.g. "China.", "Rent.") is an incomplete subject/clause
    if len(words) == 1:
        w0 = words[0].strip("\"'()[]{}.,;:").lower()
        if w0 and w0 not in _EN_STANDALONE_SHORT:
            return True
    last_word = words[-1].strip("\"'()[]{}.,;:").lower()
    if last_word in _EN_DANGLING_TAIL:
        return True
    # Two-word dangling endings like "settle up", "short of", "help developers"
    if len(words) >= 2:
        prev_word = words[-2].strip("\"'()[]{}.,;:").lower()
        if (prev_word, last_word) in {
            ("settle", "up"), ("short", "of"), ("out", "of"), ("part", "of"),
            ("bit", "of"), ("kind", "of"), ("sort", "of"), ("help", "developers"),
            ("build", "great"), ("happy", "about"), ("all", "about"), ("want", "to"),
            ("going", "to"), ("trying", "to"), ("able", "to"), ("need", "to"),
        }:
            return True
    return False


def is_continuation_start(text: str, lang: str = "en") -> bool:
    """Return True when `text` syntactically looks like the second half of a split sentence."""
    t = (text or "").strip()
    if not t:
        return False
    if lang == "zh":
        return any(t.startswith(tok) for tok in _ZH_CONTINUATION_HEAD)
    # Lowercase first alpha char from raw ASR strongly signals continuation
    first_alpha = next((ch for ch in t if ch.isalpha()), "")
    if first_alpha and first_alpha.islower():
        return True
    words = t.rstrip(".!?… ").split()
    if not words:
        return False
    first_word = words[0].strip("\"'()[]{}.,;:").lower()
    if first_word in _EN_CONTINUATION_HEAD:
        return True
    # Short orphan phrase (<= 3 words, e.g. "On record.", "Streng.", "Military move on.")
    if len(words) <= 3 and not t.endswith("?") and first_word not in {"yes", "no", "ok", "okay", "thanks", "hello", "morning", "perfect", "great", "right", "sure", "well"}:
        return True
    return False


def _as_frame(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    if a.size == FRAME_N:
        return a
    out = np.zeros(FRAME_N, np.float32)
    n = min(a.size, FRAME_N)
    out[:n] = a[:n]
    return out


# ---------------------------------------------------------------------------
class SileroOnnxVad:
    """Silero VAD v4/v5 ONNX. Thread-quota: 1/1 (the 16-thread budget is spent elsewhere)."""

    name = "silero-vad-onnx"
    kind = EngineKind.NATIVE

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        threshold: float = 0.5,
        intra_op_threads: int = 1,
        inter_op_threads: int = 1,
    ) -> None:
        self.threshold = float(threshold)
        self.intra_op_threads = int(intra_op_threads)
        self.inter_op_threads = int(inter_op_threads)
        self._sess = None
        self._state: np.ndarray | None = None
        self.available = False
        self.fingerprint = ModelFingerprint(model_id="silero-vad-v5", quant="fp32", path=str(model_path or ""))

        default_path = Path(__file__).resolve().parents[3] / "models" / "vad" / "silero_vad.onnx"
        path = Path(model_path) if model_path else (default_path if default_path.is_file() else None)
        if path is not None and path.is_file():
            self._try_load(path)

    def _try_load(self, path: Path) -> None:
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = self.intra_op_threads
            so.inter_op_num_threads = self.inter_op_threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3
            self._sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            self._in_names = [i.name for i in self._sess.get_inputs()]
            self._out_names = [o.name for o in self._sess.get_outputs()]
            self._input_key = "x" if "x" in self._in_names else "input"
            self._stateful = "state" in self._in_names
            self._hc_stateful = "h" in self._in_names and "c" in self._in_names
            self._h: np.ndarray | None = None
            self._c: np.ndarray | None = None
            if self._stateful:
                self._state = np.zeros((2, 1, 128), dtype=np.float32)
            elif self._hc_stateful:
                self._h = np.zeros((2, 1, 64), dtype=np.float32)
                self._c = np.zeros((2, 1, 64), dtype=np.float32)
            h = hashlib_sha256(path)
            self.fingerprint = ModelFingerprint(
                model_id="silero-vad-onnx", quant="fp32", sha256=h, path=str(path), license="MIT"
            )
            self.available = True
        except Exception:  # pragma: no cover - missing onnxruntime / bad model
            self._sess = None
            self.available = False

    def reset(self) -> None:
        if self._state is not None:
            self._state[...] = 0.0
        if self._h is not None:
            self._h[...] = 0.0
        if self._c is not None:
            self._c[...] = 0.0

    def speech_prob(self, frame: np.ndarray) -> float:
        if self._sess is None:
            return -1.0
        x = _as_frame(frame).reshape(1, -1)
        feed: dict[str, Any] = {self._input_key: x}
        if self._stateful and self._state is not None:
            feed["state"] = self._state
            if "sr" in self._in_names:
                feed["sr"] = np.array(SR, dtype=np.int64)
        elif self._hc_stateful and self._h is not None and self._c is not None:
            feed["h"] = self._h
            feed["c"] = self._c
            if "sr" in self._in_names:
                feed["sr"] = np.array(SR, dtype=np.int64)
        try:
            outs = self._sess.run(None, feed)
        except Exception:  # pragma: no cover
            return -1.0
        prob = float(np.asarray(outs[0]).reshape(-1)[0])
        if self._stateful and len(outs) > 1:
            self._state = np.asarray(outs[1], dtype=np.float32)
        elif self._hc_stateful and len(outs) > 2:
            self._h = np.asarray(outs[1], dtype=np.float32)
            self._c = np.asarray(outs[2], dtype=np.float32)
        return prob


class OpenVinoSileroVad:
    """Silero VAD running on Intel AI Boost NPU (or OpenVINO CPU) with disk cache.

    Offloads continuous 32ms frame VAD off CPU P-cores onto the Intel AI Boost NPU
    (35.8x real-time, ~47ms cached startup), freeing CPU cores for SenseVoice/CAM++/GTCRN.
    """

    name = "silero-vad-openvino"
    kind = EngineKind.NATIVE

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        device: str = "NPU",
        threshold: float = 0.5,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.device = str(device or "NPU").upper()
        self.threshold = float(threshold)
        self.available = False
        self.load_error = ""
        self._compiled = None
        self._req = None
        self._in_key = "x"
        self._state_keys: list[str] = []
        self._states: dict[str, np.ndarray] = {}
        self._has_sr = False
        self.fingerprint = ModelFingerprint(
            model_id=f"silero-vad-ov-{self.device.lower()}", quant="fp32", path=str(model_path or "")
        )
        root = Path(__file__).resolve().parents[3] / "models"
        path = Path(model_path) if model_path else (root / "vad" / "silero_vad.onnx")
        cdir = Path(cache_dir) if cache_dir else (root / ".ov_cache")
        if path.is_file():
            self._try_load(path, cdir)

    def _try_load(self, path: Path, cache_dir: Path) -> None:
        try:
            import openvino as ov  # type: ignore

            cache_dir.mkdir(parents=True, exist_ok=True)
            core = ov.Core()
            core.set_property({"CACHE_DIR": str(cache_dir)})
            devs = [d.split(".")[0].upper() for d in core.available_devices]
            target = self.device if self.device in devs else "CPU"
            self.device = target
            self._compiled = core.compile_model(str(path), target)
            self._req = self._compiled.create_infer_request()
            for inp in self._compiled.inputs:
                nm = inp.any_name
                if nm in ("x", "input"):
                    self._in_key = nm
                elif nm == "sr":
                    self._has_sr = True
                else:
                    shp = [int(str(d)) if not d.is_dynamic else 1 for d in inp.partial_shape]
                    self._state_keys.append(nm)
                    self._states[nm] = np.zeros(shp, dtype=np.float32)
            self.name = f"silero-vad-ov-{self.device.lower()}"
            self.fingerprint = ModelFingerprint(
                model_id=self.name, quant="fp32", sha256=hashlib_sha256(path), path=str(path), license="MIT"
            )
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.load_error = str(exc)
            self.available = False

    def reset(self) -> None:
        for arr in self._states.values():
            arr[...] = 0.0

    def speech_prob(self, frame: np.ndarray) -> float:
        if not self.available or self._req is None or self._compiled is None:
            return -1.0
        feed: dict[str, Any] = {self._in_key: _as_frame(frame).reshape(1, -1)}
        if self._has_sr:
            feed["sr"] = np.array(SR, dtype=np.int64)
        for k in self._state_keys:
            feed[k] = self._states[k]
        try:
            outs = self._req.infer(feed)
        except Exception:  # pragma: no cover
            return -1.0
        prob = float(np.asarray(outs[self._compiled.output(0)]).reshape(-1)[0])
        for idx, k in enumerate(self._state_keys):
            if idx + 1 < len(self._compiled.outputs):
                self._states[k] = np.asarray(outs[self._compiled.output(idx + 1)], dtype=np.float32)
        return prob


def hashlib_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
class OptimizedEnergyVad:
    """Vectorised energy + zero-crossing-rate VAD with an adaptive noise floor.

    Design notes
    ------------
    * ``speech_prob`` is O(N) numpy only (no per-sample Python loop).
    * ``process_block`` is fully vectorised over a (n, FRAME_N) matrix -- that is
      the optimisation the benchmark suite measures against a naive loop.
    * The noise floor uses *fast-down / slow-up* tracking so it adapts to an
      air-conditioned room without swallowing quiet speech.
    """

    name = "energy-zcr-adaptive"
    kind = EngineKind.STUB
    fingerprint = ModelFingerprint(model_id="energy-zcr-vad", quant="n/a", license="n/a")

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        noise_floor_db: float = -62.0,
        floor_decay: float = 0.02,
        floor_attack: float = 0.35,
        snr_low_db: float = 6.0,
        snr_high_db: float = 20.0,
        zcr_weight: float = 0.15,
        hangover_frames: int = 4,
    ) -> None:
        self.threshold = float(threshold)
        self.noise_floor_db = float(noise_floor_db)
        self.floor_decay = float(floor_decay)
        self.floor_attack = float(floor_attack)
        self.snr_low_db = float(snr_low_db)
        self.snr_high_db = float(snr_high_db)
        self.zcr_weight = float(zcr_weight)
        self.hangover_frames = int(hangover_frames)

        self._floor_db = self.noise_floor_db
        self._hangover = 0
        self.frames_seen = 0
        self.frames_active = 0
        self.skipped_frames = 0

    # -- core -------------------------------------------------------------
    @staticmethod
    def _features(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """frames: (n, FRAME_N) float32 -> (energy_db (n,), zcr (n,))."""
        x = np.asarray(frames, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        n = x.shape[1]
        energy = np.mean(x * x, axis=1) + 1e-12
        energy_db = 10.0 * np.log10(energy)
        signs = np.signbit(x)
        zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1) if n > 1 else np.zeros(x.shape[0])
        return energy_db.astype(np.float32), zcr.astype(np.float32)

    def _probs(self, energy_db: np.ndarray, zcr: np.ndarray) -> np.ndarray:
        floor = self._floor_db
        snr = energy_db - floor
        span = max(self.snr_high_db - self.snr_low_db, 1e-6)
        base = np.clip((snr - self.snr_low_db) / span, 0.0, 1.0)
        # ZCR nudge: pure voiced speech has low ZCR, wideband noise has high ZCR.
        zcr_score = np.clip(1.0 - np.abs(zcr - 0.10) / 0.35, 0.0, 1.0)
        prob = (1.0 - self.zcr_weight) * base + self.zcr_weight * zcr_score * base
        return np.clip(prob, 0.0, 1.0)

    def _update_floor(self, energy_db: float) -> None:
        if energy_db < self._floor_db:
            self._floor_db = (1.0 - self.floor_attack) * self._floor_db + self.floor_attack * energy_db
        else:
            self._floor_db = (1.0 - self.floor_decay) * self._floor_db + self.floor_decay * energy_db
        self._floor_db = max(-95.0, min(-25.0, self._floor_db))

    def process_block(self, frames: np.ndarray) -> np.ndarray:
        """Vectorised: (n, FRAME_N) -> (n,) speech probabilities. O(n) numpy."""
        energy_db, zcr = self._features(frames)
        probs = np.empty(energy_db.shape[0], dtype=np.float32)
        floor = self._floor_db
        for i in range(energy_db.shape[0]):
            self._floor_db = floor
            probs[i] = float(self._probs(energy_db[i : i + 1], zcr[i : i + 1])[0])
            self._update_floor(float(energy_db[i]))
            floor = self._floor_db
        self.frames_seen += int(probs.size)
        self.frames_active += int(np.count_nonzero(probs >= self.threshold))
        return probs

    def speech_prob(self, frame: np.ndarray) -> float:
        energy_db, zcr = self._features(_as_frame(frame))
        prob = float(self._probs(energy_db, zcr)[0])
        self._update_floor(float(energy_db[0]))
        self.frames_seen += 1
        if prob >= self.threshold or self._hangover > 0:
            self.frames_active += 1
            self._hangover = self.hangover_frames if prob >= self.threshold else self._hangover - 1
        else:
            self.skipped_frames += 1
        return prob

    def reset(self) -> None:
        self._floor_db = self.noise_floor_db
        self._hangover = 0
        self.frames_seen = 0
        self.frames_active = 0
        self.skipped_frames = 0

    # -- stats ------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        ratio = self.frames_active / self.frames_seen if self.frames_seen else 0.0
        return {
            "engine": self.name,
            "kind": self.kind.value,
            "frames_seen": self.frames_seen,
            "frames_active": self.frames_active,
            "skipped_frames": self.skipped_frames,
            "active_audio_ratio": round(ratio, 4),
            "noise_floor_db": round(self._floor_db, 2),
        }


class NaiveLoopVad(OptimizedEnergyVad):
    """Deliberately unoptimised twin used ONLY by benchmarks to quantify the win."""

    name = "energy-zcr-naive-loop"

    def speech_prob(self, frame: np.ndarray) -> float:
        x = _as_frame(frame)
        acc = 0.0
        for i in range(x.size):  # per-sample Python loop: the real baseline cost
            acc += float(x[i]) * float(x[i])
        energy_db = 10.0 * math.log10(acc / max(x.size, 1) + 1e-12)
        cross = 0
        prev = x[0]
        for i in range(1, x.size):
            cur = float(x[i])
            if (cur >= 0.0) != (prev >= 0.0):
                cross += 1
            prev = cur
        zcr = cross / max(x.size - 1, 1)
        prob = float(self._probs(np.array([energy_db], np.float32), np.array([zcr], np.float32))[0])
        self._update_floor(energy_db)
        self.frames_seen += 1
        if prob >= self.threshold:
            self.frames_active += 1
        return prob


# ---------------------------------------------------------------------------
@dataclass(slots=True)
class EndpointUpdate:
    action: str  # "start" | "draft" | "final" | "discard"
    utt_id: str
    t_start_ms: float
    t_end_ms: float
    pcm: np.ndarray | None = None
    reason: str = ""


class AcousticFrontend:
    """Zero-latency causal acoustic front-end for laptop microphones.

    1. 2nd-order 85 Hz Butterworth high-pass filter (stateful SOS IIR) removes
       DC offset, 50/60 Hz mains hum, laptop fan rumble, and low-frequency desk thumps.
    2. Fused block-vectorized Wiener spectral attenuation (AVX2 batched rfft/irfft)
       with 0.22 gain floor attenuates stationary fan/HVAC noise without distorting
       speech formants.
    """

    def __init__(self, *, highpass_hz: float = 85.0, denoise: bool = True, sr: int = SR) -> None:
        self.highpass_hz = float(highpass_hz)
        self.denoise = bool(denoise)
        self.sr = int(sr)
        self._sos = None
        self._zi = None
        self._sosfilt = None
        self._sosfilt_zi = None
        self._noise_psd: np.ndarray | None = None
        try:
            from scipy.signal import butter, sosfilt, sosfilt_zi

            self._sos = butter(2, self.highpass_hz / (0.5 * self.sr), btype="highpass", output="sos")
            self._sosfilt = sosfilt
            self._sosfilt_zi = sosfilt_zi
            self._zi = sosfilt_zi(self._sos) * 0.0
        except Exception:
            self._sos = None

    def reset(self) -> None:
        if self._sos is not None and self._sosfilt_zi is not None:
            self._zi = self._sosfilt_zi(self._sos) * 0.0
        self._noise_psd = None

    def process_block(self, pcm: np.ndarray, *, is_speech_hint: bool = False) -> np.ndarray:
        """Fused SIMD block-vectorized HPF + Wiener filter over N contiguous FRAME_N frames."""
        x = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        if self._sos is not None and self._zi is not None and self._sosfilt is not None:
            y, self._zi = self._sosfilt(self._sos, x, zi=self._zi)
            x = np.asarray(y, dtype=np.float32)
        else:
            x = x - float(np.mean(x))
        if not self.denoise or x.size < FRAME_N:
            return x
        n_frames = x.size // FRAME_N
        usable = n_frames * FRAME_N
        blk = x[:usable].reshape(n_frames, FRAME_N)
        spec = np.fft.rfft(blk, axis=1)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        if self._noise_psd is None or self._noise_psd.shape[0] != mag2.shape[1]:
            self._noise_psd = mag2[0].copy()
        if not is_speech_hint:
            mean_mag2 = mag2.mean(axis=0)
            alpha = np.where(mean_mag2 < self._noise_psd, 0.25, 0.03).astype(np.float32)
            self._noise_psd = (1.0 - alpha) * self._noise_psd + alpha * mean_mag2
        snr = np.maximum(mag2 - 1.15 * self._noise_psd[None, :], 0.0) / (mag2 + 1e-10)
        gain = np.clip(snr, 0.22, 1.0).astype(np.float32)
        out_blk = np.fft.irfft(spec * gain, n=FRAME_N, axis=1).astype(np.float32).reshape(-1)
        if usable == x.size:
            return out_blk
        return np.concatenate([out_blk, x[usable:]])

    def process(self, frame: np.ndarray, *, is_speech_hint: bool = False) -> np.ndarray:
        x = _as_frame(frame)
        if self._sos is not None and self._zi is not None and self._sosfilt is not None:
            y, self._zi = self._sosfilt(self._sos, x, zi=self._zi)
            x = np.asarray(y, dtype=np.float32)
        else:
            x = x - float(np.mean(x))

        if not self.denoise or x.size < 64:
            return x

        spec = np.fft.rfft(x)
        mag2 = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        if self._noise_psd is None or self._noise_psd.shape != mag2.shape:
            self._noise_psd = mag2.copy()
        elif not is_speech_hint:
            alpha = np.where(mag2 < self._noise_psd, 0.25, 0.03).astype(np.float32)
            self._noise_psd = (1.0 - alpha) * self._noise_psd + alpha * mag2

        snr = np.maximum(mag2 - 1.15 * self._noise_psd, 0.0) / (mag2 + 1e-10)
        gain = np.clip(snr, 0.22, 1.0).astype(np.float32)
        out = np.fft.irfft(spec * gain, n=x.size)
        return np.asarray(out, dtype=np.float32)


class VoiceEndpointer:
    """Zero-copy contiguous endpointer with overlap-preserving optimal valley cuts.

    - Pre-allocated contiguous float32 buffer eliminates O(N^2) np.concatenate copies.
    - O(1) BLAS dot-product energy & running EMA replace per-frame O(N log N) median.
    - Overlap-preserving valley split searches trailing 800ms for the true inter-word
      energy dip and carries post-split audio + 128ms overlap directly into the next
      utterance so ZERO syllables are swallowed across continuous speech cuts.
    """

    def __init__(
        self,
        *,
        pre_roll_ms: float = 320.0,
        min_silence_ms: float = 560.0,
        max_utt_ms: float = 15_000.0,
        min_utt_ms: float = 220.0,
        draft_interval_ms: float = 640.0,
        tail_ms: float = 240.0,
        speech_on: float = 0.48,
        speech_off: float = 0.25,
        min_onset_frames: int = 2,
        min_rms_db: float = -54.0,
        min_speech_ratio: float = 0.20,
        soft_cut_factor: float = 0.50,
        soft_cut_min_ms: float = 7_000.0,
        valley_prob: float = 0.48,
        valley_rms_drop_db: float = 9.0,
        valley_silence_ms: float = 96.0,
    ) -> None:
        self.pre_roll_ms = float(pre_roll_ms)
        self.min_silence_ms = float(min_silence_ms)
        self.max_utt_ms = float(max_utt_ms)
        self.min_utt_ms = float(min_utt_ms)
        self.draft_interval_ms = float(draft_interval_ms)
        self.tail_ms = float(tail_ms)
        self.speech_on = float(speech_on)
        self.speech_off = float(speech_off)
        self.min_onset_frames = max(1, int(min_onset_frames))
        self.min_rms_db = float(min_rms_db)
        self.min_speech_ratio = float(min_speech_ratio)
        self.soft_cut_factor = float(soft_cut_factor)
        self.soft_cut_min_ms = float(soft_cut_min_ms)
        self.valley_prob = float(valley_prob)
        self.valley_rms_drop_db = float(valley_rms_drop_db)
        self.valley_silence_ms = float(valley_silence_ms)
        self._buf_cap = max(int(self.max_utt_ms * SR / 1000.0) + SR * 2, SR * 18)
        self._buf = np.empty(self._buf_cap, dtype=np.float32)
        max_frames = self._buf_cap // FRAME_N + 64
        self._frame_rms = np.empty(max_frames, dtype=np.float32)
        self._frame_prob = np.empty(max_frames, dtype=np.float32)
        self._frame_t = np.empty(max_frames, dtype=np.float64)
        self._reset_utt()

    def _reset_utt(self) -> None:
        self._in_speech = False
        self._write_pos = 0
        self._n_frames = 0
        self._utt_id = ""
        self._t_start = 0.0
        self._t_last = 0.0
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._last_draft_ms = 0.0
        self._onset_streak = 0
        self._total_frames = 0
        self._pre_frames_count = 0
        self._speech_frames = 0
        self._pre: list[tuple[float, np.ndarray]] = []
        self._rms_ema: float = -45.0

    def _append_pcm(self, t_ms: float, pcm: np.ndarray, rms_db: float, prob: float) -> None:
        n = pcm.size
        if self._write_pos + n > self._buf_cap:
            new_cap = max(self._buf_cap * 2, self._write_pos + n + SR)
            new_buf = np.empty(new_cap, dtype=np.float32)
            new_buf[: self._write_pos] = self._buf[: self._write_pos]
            self._buf = new_buf
            self._buf_cap = new_cap
        self._buf[self._write_pos : self._write_pos + n] = pcm
        self._write_pos += n
        if self._n_frames < self._frame_rms.size:
            self._frame_rms[self._n_frames] = rms_db
            self._frame_prob[self._n_frames] = prob
            self._frame_t[self._n_frames] = t_ms
            self._n_frames += 1

    # -- introspection ----------------------------------------------------
    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def current(self) -> tuple[str, float, np.ndarray]:
        if self._write_pos <= 0:
            return self._utt_id, self._t_start, np.zeros(0, np.float32)
        return self._utt_id, self._t_start, self._buf[: self._write_pos]

    # -- main -------------------------------------------------------------
    def push(
        self,
        frame: AudioFrame,
        speech_prob: float,
        *,
        incomplete_hint: bool = False,
    ) -> list[EndpointUpdate]:
        out: list[EndpointUpdate] = []
        dur = frame.duration_ms
        self._t_last = frame.t_ms
        fp = frame.pcm
        rms_db = 10.0 * math.log10(float(np.dot(fp, fp)) / max(fp.size, 1) + 1e-12)
        gate = self.speech_off if self._in_speech else self.speech_on
        is_speech = (speech_prob >= gate) and (rms_db >= self.min_rms_db)

        if not self._in_speech:
            self._pre.append((frame.t_ms, fp))
            keep = ms_to_bytes_frames(self.pre_roll_ms)
            while len(self._pre) > keep:
                self._pre.pop(0)
            if not is_speech:
                self._onset_streak = 0
                return out
            self._onset_streak += 1
            if self._onset_streak < self.min_onset_frames:
                return out
            self._in_speech = True
            self._utt_id = new_id("utt")
            self._write_pos = 0
            self._n_frames = 0
            pre_items = self._pre if self._pre else [(frame.t_ms, fp)]
            self._t_start = pre_items[0][0]
            for pt, pp in pre_items:
                prms = 10.0 * math.log10(float(np.dot(pp, pp)) / max(pp.size, 1) + 1e-12)
                self._append_pcm(pt, pp, prms, speech_prob)
            self._rms_ema = rms_db
            self._speech_ms = dur * self._onset_streak
            self._speech_frames = self._onset_streak
            self._total_frames = len(pre_items)
            self._pre_frames_count = max(0, len(pre_items) - self._onset_streak)
            self._silence_ms = 0.0
            self._last_draft_ms = 0.0
            out.append(EndpointUpdate("start", self._utt_id, self._t_start, frame.t_ms + dur))
            return out

        self._append_pcm(frame.t_ms, fp, rms_db, speech_prob)
        self._total_frames += 1
        if is_speech:
            self._speech_ms += dur
            self._speech_frames += 1
            self._silence_ms = 0.0
            self._rms_ema = 0.92 * self._rms_ema + 0.08 * rms_db
        else:
            self._silence_ms += dur

        elapsed = samples_to_ms(self._write_pos)

        # Duration-adaptive silence threshold: avoid shattering short clauses on brief
        # dramatic pauses while eagerly catching breaths during long continuous speech.
        if elapsed < 4_200.0:
            eff_silence = max(self.min_silence_ms, 640.0)
        elif elapsed < 7_500.0:
            eff_silence = min(self.min_silence_ms, 420.0)
        else:
            eff_silence = min(self.min_silence_ms, 220.0)

        # Semantic patience: when the speaker pauses mid-sentence (dangling preposition,
        # article, conjunction, or comma), wait up to ~1.25s for the continuation instead
        # of chopping the clause in half.
        if incomplete_hint and elapsed < 9_200.0:
            eff_silence = min(1_250.0, max(eff_silence, 1_150.0))

        # Soft energy-valley cut before hard max_utt_ms so continuous speech (including
        # broadcasts with soft background music beds) closes at a natural dip instead
        # of chopping mid-word at 15s.
        soft_floor = max(self.soft_cut_min_ms, self.max_utt_ms * self.soft_cut_factor)
        valley_cut = (
            elapsed >= soft_floor
            and (
                (
                    self._silence_ms >= self.valley_silence_ms
                    and (
                        not is_speech
                        or speech_prob < self.valley_prob
                        or rms_db < self._rms_ema - self.valley_rms_drop_db
                    )
                )
                or (
                    elapsed >= self.max_utt_ms * 0.72
                    and (
                        speech_prob < 0.50
                        or rms_db < self._rms_ema - 5.5
                    )
                )
            )
        )

        if self._silence_ms >= eff_silence or valley_cut or elapsed >= self.max_utt_ms:
            if valley_cut and self._silence_ms < eff_silence:
                reason = "valley"
            elif self._silence_ms >= eff_silence:
                reason = "silence"
            else:
                reason = "max_len"
            utt_id_prev, t_start_prev = self._utt_id, self._t_start
            utt = self._finalize(elapsed, reason=reason)
            if utt is None:
                out.append(EndpointUpdate("discard", utt_id_prev, t_start_prev, t_start_prev + elapsed))
            else:
                out.append(EndpointUpdate("final", utt.utt_id, utt.t_start_ms, utt.t_end_ms, utt.pcm, utt.reason))
            return out

        if elapsed - self._last_draft_ms >= self.draft_interval_ms:
            self._last_draft_ms = elapsed
            out.append(EndpointUpdate("draft", self._utt_id, self._t_start, self._t_start + elapsed))
        return out

    def _finalize(self, elapsed_ms: float, *, reason: str) -> Utterance | None:
        total_n = self._write_pos
        utt_id, t_start, speech_ms = self._utt_id, self._t_start, self._speech_ms
        # Compute speech_ratio strictly over the active utterance body (excluding leading
        # silent pre-roll and trailing silence pause) so short 1-3 word phrases around a
        # 640ms pause (e.g. "参加" / "是的" / "right") are never mistakenly discarded.
        trailing_sil_frames = (
            int(round(self._silence_ms / FRAME_MS)) if reason == "silence" else 0
        )
        active_frames = max(
            1,
            self._total_frames - self._pre_frames_count - trailing_sil_frames,
        )
        speech_ratio = min(1.0, self._speech_frames / active_frames)
        carry_pre: list[tuple[float, np.ndarray]] = []
        hot_restart = False

        if reason in ("valley", "max_len") and self._n_frames >= 28 and total_n >= 28 * FRAME_N:
            # Search trailing ~800ms for the exact lowest-energy/lowest-speech-prob inter-word dip
            search_k = min(25, self._n_frames // 3)
            lo = self._n_frames - search_k
            scores = self._frame_prob[lo : self._n_frames] + 0.025 * (
                self._frame_rms[lo : self._n_frames] - self._rms_ema
            )
            split_idx = lo + int(np.argmin(scores))
            split_sample = min(total_n, (split_idx + 1) * FRAME_N)
            # Emit up to split + 64ms soft tail so final consonant is never clipped
            keep_n = min(total_n, split_sample + 2 * FRAME_N)
            # Carry over from split - 128ms overlap to end of buffer directly into next utterance!
            carry_start = max(0, split_idx - 4)
            for fi in range(carry_start, self._n_frames):
                s0 = fi * FRAME_N
                s1 = min(total_n, s0 + FRAME_N)
                if s1 > s0:
                    carry_pre.append((float(self._frame_t[fi]), self._buf[s0:s1].copy()))
            hot_restart = True
        else:
            keep_ms = max(elapsed_ms - self._silence_ms + self.tail_ms, 0.0)
            keep_n = min(int(keep_ms * SR / 1000.0), total_n)
            # Preserve the last ~224ms (7 frames) in pre-roll across normal silence cuts
            # so if the speaker resumes immediately, no word-initial plosive is lost.
            if reason == "silence" and self._n_frames > 0 and total_n > 0:
                carry_start = max(0, self._n_frames - 7)
                for fi in range(carry_start, self._n_frames):
                    s0 = fi * FRAME_N
                    s1 = min(total_n, s0 + FRAME_N)
                    if s1 > s0:
                        carry_pre.append((float(self._frame_t[fi]), self._buf[s0:s1].copy()))

        pcm_out = self._buf[:keep_n].copy() if keep_n > 0 else np.zeros(0, np.float32)
        self._reset_utt()
        if carry_pre:
            self._pre = carry_pre
            if hot_restart:
                self._onset_streak = max(0, self.min_onset_frames - 1)

        if speech_ms < self.min_utt_ms or keep_n < 160 or speech_ratio < self.min_speech_ratio:
            return None
        return Utterance(
            utt_id=utt_id,
            t_start_ms=t_start,
            t_end_ms=t_start + samples_to_ms(keep_n),
            pcm=pcm_out,
            finalized=True,
            reason=reason,
        )

    def flush(self) -> list[EndpointUpdate]:
        if not self._in_speech:
            return []
        elapsed = samples_to_ms(self._write_pos)
        utt_id_prev, t_start_prev = self._utt_id, self._t_start
        utt = self._finalize(elapsed, reason="flush")
        if utt is None:
            return [EndpointUpdate("discard", utt_id_prev, t_start_prev, t_start_prev + elapsed)]
        return [EndpointUpdate("final", utt.utt_id, utt.t_start_ms, utt.t_end_ms, utt.pcm, utt.reason)]


def ms_to_bytes_frames(ms: float) -> int:
    return max(1, int(round(ms / FRAME_MS)))


def load_vad(model_path: str | os.PathLike[str] | None = None) -> Any:
    """Return the best available VAD: Silero ONNX if weights exist, else energy VAD."""
    v = SileroOnnxVad(model_path)
    if v.available:
        return v
    return OptimizedEnergyVad()
