"""Low-level inference operators for the offline ZH<->EN pipeline.

Five independent, dependency-optional operators:

  CircularAudioRingBuffer   preallocated O(1) ring buffer (no np.concatenate)
  AhoCorasickMatcher        O(N) multi-pattern match (pyahocorasick / pure-python trie)
  ZeroAllocSpectralFrontend preallocated high-pass + Wiener STFT front-end
  GtcrnNeuralDenoiser       GTCRN neural denoiser via sherpa-onnx (pass-through if absent)
  OpenVinoOnnxRunner        ONNX model on Intel CPU (AVX-VNNI) / Arc GPU via OpenVINO

Hard rule: every class is constructible and usable when its weights or its
third-party package are missing. Nothing in this module raises from __init__
or from a hot-path call -- failures degrade to pass-through and are recorded
in ``load_error`` / ``stats()``.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .contracts import FRAME_MS, FRAME_N, SR

__all__ = [
    "CircularAudioRingBuffer",
    "PatternMatch",
    "AhoCorasickMatcher",
    "ZeroAllocSpectralFrontend",
    "GtcrnNeuralDenoiser",
    "OpenVinoOnnxRunner",
]

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_models_root() -> Path:
    return _REPO_ROOT / "models"


def _as_mono_f32(pcm: Any) -> np.ndarray:
    """Accept float32 / float64 / int16 / 2-D and return contiguous mono float32."""
    x = np.asarray(pcm)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return np.ascontiguousarray(x.reshape(-1), dtype=np.float32)


# ===========================================================================
# 1. O(1) circular ring buffer
# ===========================================================================
class CircularAudioRingBuffer:
    """Preallocated circular PCM buffer with O(1) amortised ``push``.

    The legacy implementation in ``orchestrator.AudioRingBuffer`` does
    ``np.concatenate`` on every push, i.e. O(depth) memcpy per chunk and
    O(depth^2) over a session. At a 120 s / 16 kHz depth that is ~1.9 M floats
    (~7.7 MB) copied per 512-sample chunk. This class copies only the incoming
    samples, so cost is independent of buffer depth.

    API is a drop-in superset of the old class: ``push`` / ``snapshot`` /
    ``clear`` / ``__len__`` / ``total_samples`` / ``max_samples``.
    """

    __slots__ = (
        "dtype", "capacity_samples", "max_samples", "_buf", "_write", "_filled",
        "total_samples", "pushes", "dropped_samples",
    )

    def __init__(self, capacity_samples: int = SR * 120, *, dtype: Any = np.float32) -> None:
        self.dtype = np.dtype(dtype)
        self.capacity_samples = int(max(1, capacity_samples))
        self.max_samples = self.capacity_samples          # legacy alias
        self._buf = np.zeros(self.capacity_samples, dtype=self.dtype)
        self._write = 0
        self._filled = 0
        self.total_samples = 0
        self.pushes = 0
        self.dropped_samples = 0

    # -- write ------------------------------------------------------------
    def push(self, pcm: Any) -> int:
        """Append samples. Returns the number of samples accepted."""
        x = np.asarray(pcm)
        if x.dtype != self.dtype:
            x = x.astype(self.dtype, copy=False)
        x = x.reshape(-1)
        n = int(x.size)
        if n == 0:
            return 0

        cap = self.capacity_samples
        self.pushes += 1
        self.total_samples += n

        if n >= cap:
            # Only the newest `cap` samples can survive.
            self._buf[:] = x[n - cap:]
            self.dropped_samples += self._filled + (n - cap)
            self._write = 0
            self._filled = cap
            return n

        first = min(n, cap - self._write)
        self._buf[self._write:self._write + first] = x[:first]
        rest = n - first
        if rest:
            self._buf[:rest] = x[first:]
        self._write = (self._write + n) % cap

        filled = self._filled + n
        if filled > cap:
            self.dropped_samples += filled - cap
            filled = cap
        self._filled = filled
        return n

    # -- read -------------------------------------------------------------
    @property
    def filled(self) -> int:
        return self._filled

    def snapshot(self, n: int | None = None) -> np.ndarray:
        """Newest ``n`` samples (or everything) as a fresh array, oldest first."""
        cap = self.capacity_samples
        take = self._filled if n is None else int(min(max(int(n), 0), self._filled))
        if take <= 0:
            return np.zeros(0, dtype=self.dtype)
        end = self._write
        start = (end - take) % cap
        if start < end:
            return self._buf[start:end].copy()
        out = np.empty(take, dtype=self.dtype)
        head = cap - start
        out[:head] = self._buf[start:]
        out[head:] = self._buf[:end]
        return out

    def peek_tail(self, n: int) -> np.ndarray:
        """Zero-copy view of the newest ``n`` samples when contiguous, else a copy."""
        n = int(max(0, min(int(n), self._filled)))
        if n == 0:
            return np.zeros(0, dtype=self.dtype)
        end = self._write
        start = end - n
        if start >= 0:
            return self._buf[start:end]
        return self.snapshot(n)

    def clear(self) -> None:
        self._write = 0
        self._filled = 0
        self.total_samples = 0
        self.pushes = 0
        self.dropped_samples = 0

    def __len__(self) -> int:
        return int(self._filled)

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (f"CircularAudioRingBuffer(capacity={self.capacity_samples}, "
                f"filled={self._filled}, pushes={self.pushes})")

    def stats(self) -> dict[str, Any]:
        return {
            "capacity_samples": self.capacity_samples,
            "capacity_seconds": round(self.capacity_samples / SR, 2),
            "filled_samples": self._filled,
            "total_samples": self.total_samples,
            "pushes": self.pushes,
            "dropped_samples": self.dropped_samples,
            "allocation_bytes": int(self._buf.nbytes),
        }


# ===========================================================================
# 2. Aho-Corasick multi-pattern matcher
# ===========================================================================
@dataclass(frozen=True, slots=True)
class PatternMatch:
    start: int
    end: int
    pattern: str
    payload: Any = None

    @property
    def length(self) -> int:
        return self.end - self.start

    def span(self) -> tuple[int, int]:
        return (self.start, self.end)


class AhoCorasickMatcher:
    """O(N) multi-pattern search for glossary / hotword / TM term tables.

    ``pyahocorasick`` is used when importable; otherwise a pure-Python
    Aho-Corasick automaton (goto / failure / output) provides the same API.
    Straight-line ``for pattern in patterns: text.find(pattern)`` is O(N*M);
    this is O(N) regardless of table size.
    """

    def __init__(
        self,
        patterns: Iterable[str] | Mapping[str, Any] | None = None,
        *,
        case_sensitive: bool = False,
    ) -> None:
        self.case_sensitive = bool(case_sensitive)
        self.backend = "none"
        self.load_error = ""
        self._lookup: dict[str, tuple[str, Any]] = {}   # match key -> (original, payload)
        self._automaton: Any = None                      # pyahocorasick
        self._children: list[dict[str, int]] | None = None
        self._fail: list[int] | None = None
        self._out: list[list[str]] | None = None
        self.scans = 0
        if patterns:
            self.build(patterns)

    # -- build ------------------------------------------------------------
    def build(self, patterns: Iterable[str] | Mapping[str, Any]) -> "AhoCorasickMatcher":
        """(Re)build the automaton. Mapping values become ``PatternMatch.payload``."""
        self._lookup = {}
        self._automaton = None
        self._children = self._fail = self._out = None
        self.backend = "none"

        items: Iterable[tuple[str, Any]]
        if isinstance(patterns, Mapping):
            items = ((str(k), v) for k, v in patterns.items())
        else:
            items = ((str(p), None) for p in patterns)

        for raw, payload in items:
            if raw is None:
                continue
            text = raw.strip()
            if not text:
                continue
            key = text if self.case_sensitive else text.lower()
            self._lookup.setdefault(key, (text, payload))

        if not self._lookup:
            return self

        if self._build_pyahocorasick():
            return self
        self._build_trie()
        return self

    def _build_pyahocorasick(self) -> bool:
        try:
            import ahocorasick  # type: ignore
        except Exception as exc:
            self.load_error = f"pyahocorasick unavailable: {exc}"
            return False
        try:
            automaton = ahocorasick.Automaton()
            for key, (original, payload) in self._lookup.items():
                automaton.add_word(key, (original, payload))
            automaton.make_automaton()
            self._automaton = automaton
            self.backend = "pyahocorasick"
            return True
        except Exception as exc:
            self.load_error = f"pyahocorasick build failed: {exc}; using python trie"
            self._automaton = None
            return False

    def _build_trie(self) -> None:
        children: list[dict[str, int]] = [{}]
        fail: list[int] = [0]
        out: list[list[str]] = [[]]

        for key in self._lookup:
            node = 0
            for ch in key:
                nxt = children[node].get(ch)
                if nxt is None:
                    children.append({})
                    fail.append(0)
                    out.append([])
                    nxt = len(children) - 1
                    children[node][ch] = nxt
                node = nxt
            out[node].append(key)

        queue: deque[int] = deque()
        for child in children[0].values():
            fail[child] = 0
            queue.append(child)
        while queue:
            node = queue.popleft()
            for ch, nxt in children[node].items():
                queue.append(nxt)
                f = fail[node]
                while f and ch not in children[f]:
                    f = fail[f]
                target = children[f].get(ch, 0)
                fail[nxt] = target if target != nxt else 0
                if out[fail[nxt]]:
                    out[nxt] = out[nxt] + out[fail[nxt]]

        self._children, self._fail, self._out = children, fail, out
        self.backend = "python-trie"

    # -- search -----------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self._lookup)

    def __len__(self) -> int:
        return len(self._lookup)

    def _prepare(self, text: str) -> tuple[str, bool]:
        """Return (haystack, index_space_matches_input)."""
        if self.case_sensitive or not text:
            return text, True
        lowered = text.lower()
        if len(lowered) != len(text):
            # Case folding changed the length (rare Unicode); index space would
            # be wrong, so fall back to exact matching for this call.
            return text, False
        return lowered, True

    def find_all(self, text: str) -> list[PatternMatch]:
        if not text or not self._lookup:
            return []
        self.scans += 1
        hay, aligned = self._prepare(text)
        exact = self.case_sensitive or not aligned
        matches: list[PatternMatch] = []

        if self._automaton is not None:
            for end_index, (original, payload) in self._automaton.iter(hay):
                start = end_index - len(original if exact else original.lower()) + 1
                if start < 0:
                    continue
                matches.append(PatternMatch(start, end_index + 1, original, payload))
            return matches

        if self._children is None:
            return []
        node = 0
        children, fail, out = self._children, self._fail, self._out
        for i, ch in enumerate(hay):
            while node and ch not in children[node]:
                node = fail[node]
            node = children[node].get(ch, 0)
            if out[node]:
                for key in out[node]:
                    original, payload = self._lookup[key]
                    start = i - len(key) + 1
                    if start >= 0:
                        matches.append(PatternMatch(start, i + 1, original, payload))
        return matches

    def find_longest_non_overlapping(self, text: str) -> list[PatternMatch]:
        """Greedy longest-match, ties broken left-to-right, no overlaps."""
        matches = self.find_all(text)
        if not matches:
            return []
        matches.sort(key=lambda m: (m.start, -m.length))
        accepted: list[PatternMatch] = []
        cursor = 0
        for match in matches:
            if match.start >= cursor:
                accepted.append(match)
                cursor = match.end
        return accepted

    def contains(self, text: str) -> bool:
        return bool(self.find_all(text))

    def replace(
        self,
        text: str,
        replacement: str | Mapping[str, str] | Any | None = None,
    ) -> str:
        """Replace longest non-overlapping matches.

        ``replacement`` may be a string, a mapping ``pattern -> string``,
        a callable ``(PatternMatch) -> str``, or ``None`` (delete).
        """
        if not text:
            return text
        matches = self.find_longest_non_overlapping(text)
        if not matches:
            return text
        pieces: list[str] = []
        cursor = 0
        for match in matches:
            pieces.append(text[cursor:match.start])
            if replacement is None:
                pieces.append("")
            elif callable(replacement):
                try:
                    pieces.append(str(replacement(match)))
                except Exception:
                    pieces.append(text[match.start:match.end])
            elif isinstance(replacement, Mapping):
                pieces.append(str(replacement.get(match.pattern, text[match.start:match.end])))
            else:
                pieces.append(str(replacement))
            cursor = match.end
        pieces.append(text[cursor:])
        return "".join(pieces)

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "patterns": len(self._lookup),
            "case_sensitive": self.case_sensitive,
            "scans": self.scans,
            "load_error": self.load_error,
        }


# ===========================================================================
# 3. Preallocated spectral front-end
# ===========================================================================
class ZeroAllocSpectralFrontend:
    """High-pass + Wiener spectral-suppression front-end with preallocated state.

    ``process(frame)``   streaming, hop-agnostic, state carries the noise PSD.
    ``process_block(pcm)`` single-shot: one strided frame view, one batched rFFT,
                         one batched inverse, vectorised overlap-add. Requires
                         ``hop_n == frame_n // 2`` (periodic Hann, COLA == 1).

    Preallocated: window, HP filter state, magnitude/PSD/gain scratch and the
    single-frame output. numpy's own rFFT temporaries cannot be eliminated
    (no ``out=`` parameter exists), so this is "minimal allocation", not
    literally zero -- the win is that nothing scales with call count.
    """

    def __init__(
        self,
        *,
        sr: int = SR,
        frame_n: int = FRAME_N,
        hop_n: int | None = None,
        highpass_hz: float = 85.0,
        denoise: bool = True,
        gain_floor: float = 0.22,
        over_subtraction: float = 1.15,
        noise_alpha_down: float = 0.25,
        noise_alpha_up: float = 0.03,
        block_noise_quantile: float = 0.20,
        warmup: bool = True,
    ) -> None:
        self.sr = int(sr)
        self.frame_n = int(max(16, frame_n))
        self.hop_n = int(hop_n) if hop_n else self.frame_n
        self.block_hop = self.frame_n // 2
        self.highpass_hz = float(highpass_hz)
        self.denoise = bool(denoise)
        self.gain_floor = float(gain_floor)
        self.over_subtraction = float(over_subtraction)
        self.noise_alpha_down = float(noise_alpha_down)
        self.noise_alpha_up = float(noise_alpha_up)
        self.block_noise_quantile = float(block_noise_quantile)

        n = self.frame_n
        idx = np.arange(n, dtype=np.float64)
        # periodic Hann -> exact COLA at 50 % hop, no synthesis-window division
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * idx / n)).astype(np.float32)

        self._n_bins = n // 2 + 1
        self._spec = np.zeros(self._n_bins, dtype=np.complex64)
        self._mag2 = np.zeros(self._n_bins, dtype=np.float32)
        self._gain = np.ones(self._n_bins, dtype=np.float32)
        self._noise_psd = np.zeros(self._n_bins, dtype=np.float32)
        self._noise_ready = False
        self._hp_buf = np.zeros(n, dtype=np.float32)
        self._out = np.zeros(n, dtype=np.float32)

        self._sos: Any = None
        self._zi: Any = None
        self._sosfilt: Any = None
        try:
            from scipy.signal import butter, sosfilt, sosfilt_zi

            self._sos = butter(2, self.highpass_hz / (0.5 * self.sr), btype="highpass", output="sos")
            self._zi = sosfilt_zi(self._sos) * 0.0
            self._sosfilt = sosfilt
        except Exception:
            self._sos = None
            self._zi = None
            self._sosfilt = None

        self.frames_processed = 0
        self.blocks_processed = 0
        self.samples_processed = 0
        self.allocations_saved = 0
        if warmup:
            self._warmup()

    # -- lifecycle --------------------------------------------------------
    def _warmup(self) -> None:
        try:
            self.process(np.zeros(self.frame_n, dtype=np.float32))
        except Exception:
            pass
        self.reset()

    def reset(self) -> None:
        if self._sos is not None:
            try:
                from scipy.signal import sosfilt_zi

                self._zi = sosfilt_zi(self._sos) * 0.0
            except Exception:
                self._zi = None
        self._noise_psd.fill(0.0)
        self._noise_ready = False
        self.frames_processed = 0
        self.blocks_processed = 0
        self.samples_processed = 0

    # -- helpers ----------------------------------------------------------
    def _highpass(self, x: np.ndarray, zi: Any = None) -> tuple[np.ndarray, Any]:
        if self._sos is None or self._sosfilt is None:
            return x - np.float32(np.mean(x) if x.size else 0.0), None
        if zi is None:
            y = self._sosfilt(self._sos, x)
            return np.asarray(y, dtype=np.float32), self._zi
        y, zf = self._sosfilt(self._sos, x, zi=zi)
        return np.asarray(y, dtype=np.float32), zf

    def _update_noise(self, mag2: np.ndarray, *, is_speech: bool) -> None:
        if not self._noise_ready:
            self._noise_psd[...] = mag2
            self._noise_ready = True
            return
        if is_speech:
            return
        alpha = np.where(mag2 < self._noise_psd, self.noise_alpha_down, self.noise_alpha_up)
        self._noise_psd *= (1.0 - alpha)
        self._noise_psd += alpha * mag2

    def _wiener_gain(self, mag2: np.ndarray) -> np.ndarray:
        if not self._noise_ready:
            self._gain.fill(1.0)
            return self._gain
        numerator = np.maximum(mag2 - self.over_subtraction * self._noise_psd, 0.0)
        np.divide(numerator, mag2 + 1e-10, out=self._gain)
        np.clip(self._gain, self.gain_floor, 1.0, out=self._gain)
        return self._gain

    # -- single frame -----------------------------------------------------
    def process_into(
        self,
        frame: Any,
        out: np.ndarray,
        *,
        is_speech: bool = False,
    ) -> np.ndarray:
        """Write the processed frame into ``out`` (>= frame length). No copy."""
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        n = x.size
        if n == 0:
            return out[:0]
        if self._zi is not None:
            y, self._zi = self._sosfilt(self._sos, x, zi=self._zi)
            x = np.asarray(y, dtype=np.float32)
        else:
            x = x - np.float32(np.mean(x))

        if not self.denoise or n < 64:
            out[:n] = x
            self.frames_processed += 1
            self.samples_processed += n
            return out[:n]

        n_fft = 1 << int(math.ceil(math.log2(max(n, 16))))
        spec = np.fft.rfft(x, n=n_fft)
        mag2 = np.asarray(spec.real * spec.real + spec.imag * spec.imag, dtype=np.float32)
        if mag2.size != self._mag2.size:
            self._mag2 = np.zeros(mag2.size, dtype=np.float32)
            self._gain = np.ones(mag2.size, dtype=np.float32)
            self._noise_psd = np.zeros(mag2.size, dtype=np.float32)
            self._noise_ready = False
        self._mag2[...] = mag2
        self._update_noise(self._mag2, is_speech=is_speech)
        gain = self._wiener_gain(self._mag2)
        filtered = np.fft.irfft(spec * gain.astype(spec.real.dtype), n=n_fft)
        out[:n] = np.asarray(filtered[:n], dtype=np.float32)
        self.frames_processed += 1
        self.samples_processed += n
        return out[:n]

    def process(self, frame: Any, *, is_speech: bool = False) -> np.ndarray:
        """Convenience wrapper: returns a fresh array the caller owns."""
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        if self._out.size < x.size:
            self._out = np.zeros(x.size, dtype=np.float32)
        return self.process_into(x, self._out, is_speech=is_speech).copy()

    # -- whole block ------------------------------------------------------
    def process_block(self, pcm: Any, *, out: np.ndarray | None = None) -> np.ndarray:
        """Batched STFT denoise with vectorised overlap-add.

        One strided frame view, one batched rFFT, one batched irFFT, one
        reshape-add for OLA. Requires hop == frame_n // 2 (COLA == 1 for the
        periodic Hann used here).
        """
        x = _as_mono_f32(pcm)
        n_samples = x.size
        if n_samples == 0:
            return x
        if out is None:
            out = np.empty(n_samples, dtype=np.float32)
        if n_samples < self.frame_n:
            out[:n_samples] = x
            self.blocks_processed += 1
            self.samples_processed += n_samples
            return out

        filtered, _ = self._highpass(x)
        hop = self.block_hop
        frames = np.lib.stride_tricks.sliding_window_view(filtered, self.frame_n)[::hop]
        n_frames = frames.shape[0]

        windowed = frames * self.window
        spec = np.fft.rfft(windowed, n=self.frame_n, axis=1)
        mag2 = np.asarray(spec.real * spec.real + spec.imag * spec.imag, dtype=np.float32)

        if self.denoise:
            if not self._noise_ready:
                energy = mag2.sum(axis=1)
                take = max(1, int(math.ceil(energy.size * self.block_noise_quantile)))
                quiet = np.argpartition(energy, take - 1)[:take]
                self._noise_psd = mag2[quiet].mean(axis=0).astype(np.float32)
                self._noise_ready = True
            numerator = np.maximum(mag2 - self.over_subtraction * self._noise_psd, 0.0)
            gains = np.clip(numerator / (mag2 + 1e-10), self.gain_floor, 1.0).astype(np.float32)
            spec = spec * gains
            # keep the streaming tracker roughly in sync with the block estimate
            self._noise_psd = (0.5 * self._noise_psd + 0.5 * mag2.mean(axis=0)).astype(np.float32)

        time_frames = np.fft.irfft(spec, n=self.frame_n, axis=1).astype(np.float32)

        # Vectorised OLA for hop == frame_n // 2:
        #   first  half of frame i lands on block i
        #   second half of frame i lands on block i + 1
        acc = np.zeros((n_frames + 1, hop), dtype=np.float32)
        acc[:n_frames] += time_frames[:, :hop]
        acc[1:] += time_frames[:, hop:]
        stitched = acc.reshape(-1)

        take = min(n_samples, stitched.size)
        out[:take] = stitched[:take]
        if take < n_samples:
            out[take:] = filtered[take:]

        self.blocks_processed += 1
        self.samples_processed += n_samples
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "sr": self.sr,
            "frame_n": self.frame_n,
            "hop_n": self.hop_n,
            "block_hop": self.block_hop,
            "highpass_hz": self.highpass_hz,
            "denoise": self.denoise,
            "scipy_iir": self._sos is not None,
            "frames_processed": self.frames_processed,
            "blocks_processed": self.blocks_processed,
            "samples_processed": self.samples_processed,
        }


# ===========================================================================
# 4. GTCRN neural denoiser (sherpa-onnx)
# ===========================================================================
_GTCRN_RUN_ATTRS = ("run", "Run", "process", "denoise", "denoise_utterance", "accept_waveform")


class GtcrnNeuralDenoiser:
    """GTCRN real-time neural denoiser through sherpa-onnx.

    Weights: ``models/denoiser/gtcrn_simple.onnx`` (0.5 MB).
    When the model or ``sherpa_onnx`` is missing, ``available`` is False and
    ``denoise_utterance`` returns the input untouched -- the caller never
    branches on availability.
    """

    def __init__(
        self,
        model_path: str | Any | None = None,
        *,
        num_threads: int = 2,
        provider: str = "cpu",
        prefer_online: bool = False,
        sample_rate: int = SR,
    ) -> None:
        self.num_threads = int(max(1, num_threads))
        self.provider = str(provider)
        self.prefer_online = bool(prefer_online)
        self.sample_rate = int(sample_rate)
        self.load_error = ""
        self.engine = ""
        self.model_path: Path | None = None
        self._offline: Any = None
        self._online: Any = None
        self._lock = threading.Lock()
        self.utterances = 0
        self.chunks = 0
        self.failures = 0
        self.samples_in = 0
        self.samples_out = 0

        resolved = self._resolve_model(model_path)
        if resolved is not None:
            self._build(resolved)

    # -- discovery --------------------------------------------------------
    @staticmethod
    def _resolve_model(model_path: str | Any | None) -> Path | None:
        if model_path:
            path = Path(model_path)
            if path.is_file():
                return path
            if path.is_dir():
                for name in ("gtcrn_simple.onnx", "gtcrn.onnx", "model.onnx"):
                    candidate = path / name
                    if candidate.is_file():
                        return candidate
                found = sorted(p for p in path.glob("**/*.onnx") if p.is_file())
                if found:
                    return found[0]
            return None
        root = _default_models_root()
        for rel in ("denoiser/gtcrn_simple.onnx", "denoiser/gtcrn.onnx", "denoiser/model.onnx"):
            candidate = root / rel
            if candidate.is_file():
                return candidate
        try:
            found = sorted(p for p in (root / "denoiser").glob("**/*.onnx") if p.is_file())
        except OSError:
            found = []
        return found[0] if found else None

    def _config_attempts(self, sherpa: Any, path: Path) -> list[Any]:
        attempts: list[Any] = []
        for config_name, model_name, gtcrn_name in (
            ("OfflineSpeechDenoiserConfig", "OfflineSpeechDenoiserModelConfig",
             "OfflineSpeechDenoiserGtcrnModelConfig"),
            ("OnlineSpeechDenoiserConfig", "OfflineSpeechDenoiserModelConfig",
             "OfflineSpeechDenoiserGtcrnModelConfig"),
        ):
            config_cls = getattr(sherpa, config_name, None)
            model_cls = getattr(sherpa, model_name, None)
            gtcrn_cls = getattr(sherpa, gtcrn_name, None)
            if config_cls is None or model_cls is None or gtcrn_cls is None:
                continue
            for kwargs in (
                {"gtcrn": gtcrn_cls(model=str(path)), "num_threads": self.num_threads,
                 "debug": False, "provider": self.provider},
                {"gtcrn": gtcrn_cls(model=str(path)), "num_threads": self.num_threads,
                 "provider": self.provider},
                {"gtcrn": gtcrn_cls(model=str(path)), "num_threads": self.num_threads},
                {"gtcrn": gtcrn_cls(model=str(path))},
                {"gtcrn": str(path), "num_threads": self.num_threads, "provider": self.provider},
            ):
                attempts.append((config_name, config_cls, kwargs))
        return attempts

    def _build(self, path: Path) -> None:
        try:
            import sherpa_onnx as sherpa  # type: ignore
        except Exception as exc:
            self.load_error = f"sherpa_onnx unavailable: {exc}"
            return

        order = ("OnlineSpeechDenoiserConfig", "OfflineSpeechDenoiserConfig")
        if not self.prefer_online:
            order = ("OfflineSpeechDenoiserConfig", "OnlineSpeechDenoiserConfig")
        attempts = self._config_attempts(sherpa, path)
        attempts.sort(key=lambda a: order.index(a[0]) if a[0] in order else len(order))

        last: Exception | None = None
        for config_name, config_cls, kwargs in attempts:
            try:
                config = config_cls(model=sherpa.OfflineSpeechDenoiserModelConfig(**kwargs))
            except TypeError:
                try:
                    config = config_cls(model=kwargs)
                except Exception as exc:
                    last = exc
                    continue
            except Exception as exc:
                last = exc
                continue
            target = "OnlineSpeechDenoiser" if config_name.startswith("Online") else "OfflineSpeechDenoiser"
            cls = getattr(sherpa, target, None)
            if cls is None:
                continue
            try:
                instance = cls(config)
            except Exception as exc:
                last = exc
                continue
            if target.startswith("Online"):
                self._online = instance
                self.engine = "sherpa-onnx-gtcrn-online"
            else:
                self._offline = instance
                self.engine = "sherpa-onnx-gtcrn-offline"
            self.model_path = path
            return

        self.load_error = f"GTCRN init failed: {last}"
        self._offline = None
        self._online = None

    # -- properties -------------------------------------------------------
    @property
    def available(self) -> bool:
        return self._offline is not None or self._online is not None

    # -- inference --------------------------------------------------------
    @staticmethod
    def _extract(result: Any) -> np.ndarray | None:
        if result is None:
            return None
        for attr in ("samples", "waveform", "data", "audio", "output"):
            value = getattr(result, attr, None)
            if value is not None:
                try:
                    return np.asarray(value, dtype=np.float32).reshape(-1)
                except Exception:
                    continue
        if isinstance(result, np.ndarray):
            return result.astype(np.float32, copy=False).reshape(-1)
        try:
            return np.asarray(result, dtype=np.float32).reshape(-1)
        except Exception:
            return None

    def _invoke(self, instance: Any, samples: np.ndarray, sr: int) -> np.ndarray | None:
        if instance is None:
            return None
        if callable(instance):
            for args in ((samples, sr), (samples,), (samples, sr, 1)):
                try:
                    out = self._extract(instance(*args))
                    if out is not None:
                        return out
                except TypeError:
                    continue
                except Exception:
                    break
        for name in _GTCRN_RUN_ATTRS:
            fn = getattr(instance, name, None)
            if not callable(fn):
                continue
            for args in ((samples, sr), (samples,)):
                try:
                    out = self._extract(fn(*args))
                    if out is not None:
                        return out
                except TypeError:
                    continue
                except Exception:
                    break
        return None

    @staticmethod
    def _align(processed: np.ndarray, target_len: int) -> np.ndarray:
        if processed.size == target_len:
            return processed
        if processed.size > target_len:
            return processed[:target_len]
        padded = np.zeros(target_len, dtype=np.float32)
        padded[:processed.size] = processed
        return padded

    def denoise_utterance(self, pcm: Any, sr: int = SR) -> np.ndarray:
        """Denoise a complete utterance. Always returns float32 mono of the same length."""
        x = _as_mono_f32(pcm)
        if x.size == 0 or not self.available:
            return x
        if x.size < int(0.10 * max(sr, 1)):
            return x
        peak = float(np.max(np.abs(x)))
        if peak <= 1e-6:
            return x

        with self._lock:
            instance = self._offline or self._online
            out = self._invoke(instance, x, int(sr))
            if out is None or out.size == 0 or not np.all(np.isfinite(out)):
                self.failures += 1
                return x
            out = self._align(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), x.size)
            out_peak = float(np.max(np.abs(out)))
            if out_peak <= 1e-7:
                self.failures += 1
                return x
            if out_peak > 4.0:                      # unnormalised output guard
                out = out / out_peak * min(peak, 1.0)
            self.utterances += 1
            self.samples_in += int(x.size)
            self.samples_out += int(out.size)
            return out.astype(np.float32, copy=False)

    def denoise_chunk(self, chunk: Any, sr: int = SR) -> np.ndarray:
        """Streaming variant; falls back to offline pass-through per chunk."""
        x = _as_mono_f32(chunk)
        if x.size == 0 or not self.available:
            return x
        with self._lock:
            out = self._invoke(self._online, x, int(sr))
            if out is None:
                self.failures += 1
                return x
            self.chunks += 1
            return self._align(np.nan_to_num(out, nan=0.0), x.size)

    def flush(self) -> np.ndarray:
        if self._online is None:
            return np.zeros(0, dtype=np.float32)
        flush_fn = getattr(self._online, "flush", None) or getattr(self._online, "Flush", None)
        if not callable(flush_fn):
            return np.zeros(0, dtype=np.float32)
        try:
            with self._lock:
                out = self._extract(flush_fn())
            return out if out is not None else np.zeros(0, dtype=np.float32)
        except Exception:
            return np.zeros(0, dtype=np.float32)

    def stats(self) -> dict[str, Any]:
        return {
            "engine": self.engine or "gtcrn-pass-through",
            "available": self.available,
            "model": str(self.model_path or ""),
            "num_threads": self.num_threads,
            "provider": self.provider,
            "utterances": self.utterances,
            "chunks": self.chunks,
            "failures": self.failures,
            "samples_in": self.samples_in,
            "samples_out": self.samples_out,
            "load_error": self.load_error,
        }


# ===========================================================================
# 5. OpenVINO ONNX runner
# ===========================================================================
class OpenVinoOnnxRunner:
    """Compile + run an ONNX model on Intel CPU / Arc GPU through OpenVINO.

    ``device`` may be ``"CPU"``, ``"GPU"``, ``"GPU.0"``, ``"AUTO"``; if the
    requested device is unavailable the runner falls back to CPU instead of
    raising, so a missing iGPU degrades speed, never correctness.
    """

    def __init__(
        self,
        model_path: str | Any,
        device: str = "CPU",
        *,
        num_threads: int | None = None,
        cache_dir: str | Any | None = None,
        enable_profiling: bool = False,
        device_fallback: Sequence[str] = ("CPU", "GPU", "AUTO"),
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.requested_device = str(device)
        self.device = ""
        self.load_error = ""
        self.available = False
        self.num_threads = int(num_threads) if num_threads else None
        self.available_devices: list[str] = []
        self.compiled: Any = None
        self._core: Any = None
        self._in_ports: list[Any] = []
        self._out_ports: list[Any] = []
        self._lock = threading.Lock()
        self.calls = 0
        self.errors = 0
        self.total_ms = 0.0

        if self.model_path is None or not self.model_path.is_file():
            self.load_error = f"model not found: {self.model_path}"
            return

        try:
            import openvino  # type: ignore
        except Exception as exc:
            self.load_error = f"openvino unavailable: {exc}"
            return

        try:
            core = openvino.Core()
            self._core = core
            try:
                self.available_devices = list(core.available_devices)
            except Exception:
                self.available_devices = []
            if cache_dir:
                try:
                    core.set_property({"CACHE_DIR": str(cache_dir)})
                except Exception:
                    pass
            if self.num_threads:
                try:
                    core.set_property("CPU", {"INFERENCE_NUM_THREADS": int(self.num_threads)})
                except Exception:
                    pass
            if enable_profiling:
                try:
                    core.set_property({"ENABLE_PROFILING": True})
                except Exception:
                    pass
        except Exception as exc:
            self.load_error = f"Core init failed: {exc}"
            return

        tried: list[str] = []
        for dev in self._device_order(device_fallback):
            if dev in tried:
                continue
            tried.append(dev)
            if self._compile(dev):
                break
        if not self.available and not self.load_error:
            self.load_error = f"compile failed on all of {tried}"

    def _device_order(self, fallback: Sequence[str]) -> list[str]:
        order = [self.requested_device]
        for kind in fallback:
            if kind not in order:
                order.append(kind)
        if "CPU" not in order:
            order.append("CPU")
        return order

    def _compile(self, device: str) -> bool:
        try:
            compiled = self._core.compile_model(str(self.model_path), device)
        except Exception as exc:
            self.load_error = f"{device}: {exc}"
            return False
        try:
            self._in_ports = list(compiled.inputs)
            self._out_ports = list(compiled.outputs)
        except Exception:
            self._in_ports, self._out_ports = [], []
        self.compiled = compiled
        self.device = device
        self.available = True
        self.load_error = ""
        return True

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _port_name(port: Any) -> str:
        try:
            return str(port.get_any_name())
        except Exception:
            try:
                return str(port)
            except Exception:
                return ""

    @staticmethod
    def _port_dtype(port: Any) -> np.dtype:
        try:
            return np.dtype(port.get_element_type().to_dtype())
        except Exception:
            return np.dtype(np.float32)

    def input_names(self) -> list[str]:
        return [self._port_name(p) for p in self._in_ports]

    def output_names(self) -> list[str]:
        return [self._port_name(p) for p in self._out_ports]

    def model_info(self) -> dict[str, Any]:
        return {
            "model": str(self.model_path or ""),
            "requested_device": self.requested_device,
            "device": self.device,
            "available": self.available,
            "available_devices": self.available_devices,
            "inputs": [
                {"name": self._port_name(p), "dtype": str(self._port_dtype(p))}
                for p in self._in_ports
            ],
            "outputs": [
                {"name": self._port_name(p), "dtype": str(self._port_dtype(p))}
                for p in self._out_ports
            ],
            "num_threads": self.num_threads,
            "load_error": self.load_error,
        }

    # -- inference --------------------------------------------------------
    def run(self, feeds: Mapping[str, Any] | np.ndarray) -> dict[str, np.ndarray]:
        """Run inference. Returns ``{output_name: ndarray}``; ``{}`` on failure."""
        if not self.available:
            self.errors += 1
            return {}
        if isinstance(feeds, np.ndarray):
            if len(self._in_ports) != 1:
                self.errors += 1
                return {}
            feeds = {self._port_name(self._in_ports[0]): feeds}

        ordered: list[np.ndarray] = []
        for port in self._in_ports:
            name = self._port_name(port)
            if name not in feeds:
                self.errors += 1
                return {}
            value = feeds[name]
            array = np.asarray(value)
            dtype = self._port_dtype(port)
            if array.dtype != dtype:
                array = array.astype(dtype, copy=False)
            ordered.append(array)

        t0 = time.perf_counter()
        try:
            with self._lock:
                raw = self.compiled(ordered)
            self.calls += 1
            self.total_ms += (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self.errors += 1
            self.load_error = f"infer failed: {exc}"
            return {}

        result: dict[str, np.ndarray] = {}
        for index, port in enumerate(self._out_ports):
            name = self._port_name(port)
            try:
                result[name] = np.asarray(raw[port])
            except Exception:
                try:
                    result[name] = np.asarray(raw[index])
                except Exception:
                    continue
        return result

    def run_single(self, array: np.ndarray) -> np.ndarray | None:
        """Convenience for single-input/single-output models (VAD, CAM++, ...)."""
        out = self.run(array)
        if not out:
            return None
        if self._out_ports:
            return out.get(self._port_name(self._out_ports[0]))
        return next(iter(out.values()), None)

    def warmup(self, iterations: int = 3) -> dict[str, Any]:
        """Compile-time / steady-state self-check. Never raises."""
        info: dict[str, Any] = {"device": self.device, "available": self.available}
        if not self.available:
            info["error"] = self.load_error
            return info
        probe: list[np.ndarray] = []
        for port in self._in_ports:
            dtype = self._port_dtype(port)
            shape = None
            try:
                partial = port.get_partial_shape()
                if partial.is_static:
                    shape = tuple(int(d) for d in partial.get_shape())
            except Exception:
                shape = None
            if shape is None:
                shape = (1, 512)
            if dtype == np.dtype(np.int64):
                probe.append(np.zeros(shape, dtype=np.int64))
            else:
                probe.append(np.zeros(shape, dtype=dtype))
        feeds = {self._port_name(p): v for p, v in zip(self._in_ports, probe)}

        first = time.perf_counter()
        self.run(feeds)
        info["first_call_ms"] = round((time.perf_counter() - first) * 1000.0, 3)
        samples: list[float] = []
        for _ in range(max(1, int(iterations))):
            t0 = time.perf_counter()
            self.run(feeds)
            samples.append((time.perf_counter() - t0) * 1000.0)
        info["steady_ms"] = round(float(np.median(samples)), 3) if samples else 0.0
        info["iterations"] = len(samples)
        info["errors"] = self.errors
        return info

    def stats(self) -> dict[str, Any]:
        return {
            "model": str(self.model_path or ""),
            "device": self.device,
            "available": self.available,
            "calls": self.calls,
            "errors": self.errors,
            "mean_ms": round(self.total_ms / self.calls, 3) if self.calls else 0.0,
            "load_error": self.load_error,
        }
