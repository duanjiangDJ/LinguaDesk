"""Shared contracts: frame math, enums, dataclasses, engine Protocols.

Single source of truth for the whole offline pipeline. No heavy imports here
(no onnxruntime / torch) so every module can import contracts cheaply.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

# ---------------------------------------------------------------- constants
SR: int = 16_000
FRAME_N: int = 512
FRAME_MS: int = 32
BYTES_PER_SAMPLE: int = 2
MAX_SPEAKERS_DEFAULT: int = 8


# ---------------------------------------------------------------- helpers
def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def ms_to_samples(ms: float) -> int:
    return int(round(float(ms) * SR / 1000.0))


def samples_to_ms(n: int) -> float:
    return float(n) * 1000.0 / SR


def utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stable_hash(*parts: Any, size: int = 16) -> str:
    """Deterministic hash used for TM keys / fixture keys / span diffing."""
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(repr(p).encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()[:size]


def cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    letters = sum(1 for ch in text if ch.isalpha())
    return cjk / max(letters, 1)


def detect_lang(text: str) -> str:
    """'zh' | 'en' by CJK density. Mixed text resolves to the dominant script."""
    return "zh" if cjk_ratio(text) >= 0.30 else "en"


# ---------------------------------------------------------------- enums
class TextState(str, Enum):
    DRAFT = "draft"
    STABLE = "stable"
    CONFIRMED = "confirmed"
    EDITED = "edited"


class SpeakerState(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    OVERFLOW = "overflow"
    UNKNOWN = "unknown"


class LockState(str, Enum):
    AUTO = "auto"
    HUMAN_CONFIRMED = "human_confirmed"
    HUMAN_EDITED = "human_edited"


class EngineKind(str, Enum):
    NATIVE = "native"
    STUB = "stub"


class TranslationSource(str, Enum):
    TM_EXACT = "tm_exact"
    TM_FUZZY = "tm_fuzzy"
    MODEL = "model"
    STUB = "stub"


# ---------------------------------------------------------------- dataclasses
@dataclass(slots=True)
class AudioFrame:
    seq: int
    t_ms: float
    pcm: np.ndarray
    sample_rate: int = SR

    def __post_init__(self) -> None:
        if self.pcm.ndim != 1:
            self.pcm = np.asarray(self.pcm, dtype=np.float32).reshape(-1)
        elif self.pcm.dtype != np.float32:
            self.pcm = self.pcm.astype(np.float32, copy=False)

    @property
    def duration_ms(self) -> float:
        return samples_to_ms(self.pcm.size)


@dataclass(slots=True)
class Utterance:
    utt_id: str
    t_start_ms: float
    t_end_ms: float
    pcm: np.ndarray
    finalized: bool = True
    reason: str = "endpoint"
    speaker_id: str | None = None
    speaker_state: SpeakerState = SpeakerState.CONFIRMED
    speaker_confidence: float = 0.0
    change_points: tuple[float, ...] = ()

    @property
    def duration_ms(self) -> float:
        return self.t_end_ms - self.t_start_ms


@dataclass(slots=True)
class AsrHypothesis:
    utt_id: str
    text: str
    lang: str
    is_stable: bool
    tokens: Sequence[str] = ()
    token_conf: Sequence[float] = ()
    engine: str = ""
    kind: EngineKind = EngineKind.NATIVE
    latency_ms: float = 0.0
    text_source: str = "model"
    hotword_hits: list[str] = field(default_factory=list)

    @property
    def char_len(self) -> int:
        return len(self.text.strip())


@dataclass(slots=True)
class SpeakerAssignment:
    speaker_id: str | None
    confidence: float
    state: SpeakerState
    change_point: bool = False
    is_new: bool = False


@dataclass(slots=True)
class MtOutput:
    text: str
    src_lang: str
    tgt_lang: str
    source: TranslationSource = TranslationSource.MODEL
    latency_ms: float = 0.0
    glossary_hits: list[str] = field(default_factory=list)
    hotword_hits: list[str] = field(default_factory=list)
    compliance: float = 1.0
    cached: bool = False
    tm_score: float = 0.0
    engine: str = ""
    kind: EngineKind = EngineKind.NATIVE


@dataclass(slots=True)
class ModelFingerprint:
    model_id: str
    revision: str = ""
    quant: str = "int8"
    sha256: str = ""
    path: str = ""
    license: str = ""

    @property
    def short(self) -> str:
        body = self.sha256[:10] if self.sha256 else (self.revision or "na")
        return f"{self.model_id}@{self.quant}#{body}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["short"] = self.short
        return d


@dataclass(slots=True)
class PipelineMetrics:
    session_id: str = ""
    frames_in: int = 0
    frames_gated: int = 0
    skipped_frames: int = 0
    active_audio_ratio: float = 0.0
    utterances: int = 0
    segments: int = 0
    audio_seconds: float = 0.0
    processing_seconds: float = 0.0
    rtf: float = 0.0
    e2e_ms_p50: float = 0.0
    e2e_ms_p95: float = 0.0
    asr_draft_ms_p50: float = 0.0
    asr_stable_ms_p50: float = 0.0
    nmt_ms_p50: float = 0.0
    tm_lookups: int = 0
    tm_exact_hits: int = 0
    tm_fuzzy_hits: int = 0
    tm_hit_rate: float = 0.0
    active_speakers: int = 0
    pending_speakers: int = 0
    overflow: bool = False
    asr_engine: str = ""
    asr_kind: str = ""
    nmt_engine: str = ""
    nmt_kind: str = ""
    vad_engine: str = ""
    embedder: str = ""
    text_source: str = ""
    optimizations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------- Protocols
@runtime_checkable
class VadEngine(Protocol):
    name: str
    kind: EngineKind

    def reset(self) -> None: ...

    def speech_prob(self, frame: np.ndarray) -> float: ...


@runtime_checkable
class AsrEngine(Protocol):
    name: str
    kind: EngineKind

    def draft(self, pcm: np.ndarray, utt_id: str) -> AsrHypothesis: ...

    def finalize(self, utt: Utterance) -> AsrHypothesis: ...


@runtime_checkable
class SpeakerEmbedderProto(Protocol):
    dim: int
    name: str

    def embed(self, pcm: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Translator(Protocol):
    name: str
    kind: EngineKind

    def translate(
        self,
        src: str,
        *,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
        use_tm: bool = True,
        use_glossary: bool = True,
    ) -> MtOutput: ...
