"""Offline ZH<->EN real-time speech translation pipeline.

Lazy exports keep `import backend.app.pipeline` cheap and free of heavy deps.
"""
from __future__ import annotations

from typing import Any

from .contracts import (
    FRAME_MS,
    FRAME_N,
    SR,
    AsrHypothesis,
    AudioFrame,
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
)

__version__ = "1.0.0"

_LAZY: dict[str, tuple[str, str]] = {
    "SileroOnnxVad": ("vad", "SileroOnnxVad"),
    "OptimizedEnergyVad": ("vad", "OptimizedEnergyVad"),
    "NaiveLoopVad": ("vad", "NaiveLoopVad"),
    "VoiceEndpointer": ("vad", "VoiceEndpointer"),
    "HotwordBooster": ("asr", "HotwordBooster"),
    "TwoPassAsrEngine": ("asr", "TwoPassAsrEngine"),
    "SpeakerEmbedder": ("diarization", "SpeakerEmbedder"),
    "NoPauseChangePointDetector": ("diarization", "NoPauseChangePointDetector"),
    "OnlineSpeakerDiarizer": ("diarization", "OnlineSpeakerDiarizer"),
    "NaiveLoopDiarizer": ("diarization", "NaiveLoopDiarizer"),
    "mfcc_embedding": ("diarization", "mfcc_embedding"),
    "GlossaryEnforcer": ("nmt", "GlossaryEnforcer"),
    "TranslationMemoryCache": ("nmt", "TranslationMemoryCache"),
    "IncrementalRetranslator": ("nmt", "IncrementalRetranslator"),
    "BidirectionalNmtEngine": ("nmt", "BidirectionalNmtEngine"),
    "OfflineLexiconMt": ("nmt", "OfflineLexiconMt"),
    "AudioRingBuffer": ("orchestrator", "AudioRingBuffer"),
    "CircularAudioRingBuffer": ("operators", "CircularAudioRingBuffer"),
    "AhoCorasickMatcher": ("operators", "AhoCorasickMatcher"),
    "ZeroAllocSpectralFrontend": ("operators", "ZeroAllocSpectralFrontend"),
    "GtcrnNeuralDenoiser": ("operators", "GtcrnNeuralDenoiser"),
    "OpenVinoOnnxRunner": ("operators", "OpenVinoOnnxRunner"),
    "HyMtOpenVinoTranslator": ("nmt_hymt", "HyMtOpenVinoTranslator"),
    "WhisperTurboAsrEngine": ("asr_whisper", "WhisperTurboAsrEngine"),
    "HardwareDeviceMap": ("heterogeneous", "HardwareDeviceMap"),
    "GpuMicroBatcher": ("heterogeneous", "GpuMicroBatcher"),
    "HeterogeneousMeetingExecutor": ("heterogeneous", "HeterogeneousMeetingExecutor"),
    "resample_to_16k": ("orchestrator", "resample_to_16k"),
    "PipelineOrchestrator": ("orchestrator", "PipelineOrchestrator"),
    "PipelineEvent": ("orchestrator", "PipelineEvent"),
    "generate_demo_meeting_events": ("orchestrator", "generate_demo_meeting_events"),
    "build_demo_script": ("orchestrator", "build_demo_script"),
    "synthesize_voice": ("orchestrator", "synthesize_voice"),
    "load_model_manifest": ("orchestrator", "load_model_manifest"),
}

__all__ = [
    "SR", "FRAME_N", "FRAME_MS",
    "AudioFrame", "Utterance", "AsrHypothesis", "SpeakerAssignment", "MtOutput",
    "PipelineMetrics", "ModelFingerprint",
    "TextState", "SpeakerState", "LockState", "EngineKind", "TranslationSource",
    "detect_lang", "__version__", *sorted(_LAZY),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(f".{mod_name}", __name__)
        value = getattr(mod, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(list(globals()) + list(_LAZY)))


def build_orchestrator(**kwargs: Any) -> Any:
    """Convenience factory used by the API layer."""
    from .orchestrator import PipelineOrchestrator

    return PipelineOrchestrator(**kwargs)
