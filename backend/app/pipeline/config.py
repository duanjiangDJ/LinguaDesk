"""Unified model path and modular pipeline configuration for LinguaDesk.

Resolution priority (highest first):
  1. Explicit constructor arguments (e.g. ``PipelineConfig(...)``)
  2. Environment variables:
     - ``LINGUADESK_CONFIG``: path to a JSON config file
     - ``LINGUADESK_MODELS_DIR``: root directory containing models
     - ``LINGUADESK_MODEL_<KEY>``: override any single model path
       (e.g. ``LINGUADESK_MODEL_QWEN3_8B=D:\\models\\qwen3-8b``)
  3. ``<repo>/models.config.json`` (if present; git-ignored local override)
  4. Built-in default relative layout under ``<repo>/models/``.

Every pipeline stage (denoiser, diarizer, draft ASR/NMT, Whisper-OV GPU, Qwen3-ASR,
HY-MT1.5 GPU, Qwen3-8B GPU) can be independently enabled, disabled, or repointed to a
custom local directory so the system can be assembled modularly for CPU-only laptops,
Intel Core Ultra + Arc GPU machines, or custom offline deployments.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "models.config.json"


def is_apple_silicon() -> bool:
    """Return True on macOS arm64 (M1/M2/M3/M4 Apple Silicon)."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _resolve_path(raw: str | os.PathLike[str] | None, base_dir: Path, default_rel: str) -> Path:
    if raw:
        p = Path(str(raw)).expanduser()
        return p if p.is_absolute() else (base_dir / p)
    return base_dir / default_rel


@dataclass(slots=True)
class ModelPaths:
    """Resolved local paths for every pluggable model artifact."""

    vad: Path
    denoiser: Path
    diarizer: Path
    diarizer_secondary: Path
    asr_draft: Path
    asr_en: Path
    asr_zh: Path
    nmt_draft_zh_en: Path
    nmt_draft_en_zh: Path
    nmt_fast: Path
    nmt_quality: Path
    ov_cache: Path

    def to_dict(self) -> dict[str, str]:
        return {
            "vad": str(self.vad),
            "denoiser": str(self.denoiser),
            "diarizer": str(self.diarizer),
            "diarizer_secondary": str(self.diarizer_secondary),
            "asr_draft": str(self.asr_draft),
            "asr_en": str(self.asr_en),
            "asr_zh": str(self.asr_zh),
            "nmt_draft_zh_en": str(self.nmt_draft_zh_en),
            "nmt_draft_en_zh": str(self.nmt_draft_en_zh),
            "nmt_fast": str(self.nmt_fast),
            "nmt_quality": str(self.nmt_quality),
            "ov_cache": str(self.ov_cache),
        }


@dataclass(slots=True)
class ModuleFlags:
    """Independent toggles for assembling the pipeline on any hardware tier."""

    enable_vad_gating: bool = True
    enable_gtcrn: bool = True
    enable_diarization: bool = True
    enable_dual_speaker_ensemble: bool = True
    enable_whisper_ov: bool = True
    enable_qwen3_asr: bool = True
    enable_hymt: bool = True
    enable_qwen3_nmt: bool = True
    enable_tm: bool = True
    enable_glossary: bool = True
    enable_incremental: bool = True

    def to_dict(self) -> dict[str, bool]:
        return {
            "enable_vad_gating": self.enable_vad_gating,
            "enable_gtcrn": self.enable_gtcrn,
            "enable_diarization": self.enable_diarization,
            "enable_dual_speaker_ensemble": self.enable_dual_speaker_ensemble,
            "enable_whisper_ov": self.enable_whisper_ov,
            "enable_qwen3_asr": self.enable_qwen3_asr,
            "enable_hymt": self.enable_hymt,
            "enable_qwen3_nmt": self.enable_qwen3_nmt,
            "enable_tm": self.enable_tm,
            "enable_glossary": self.enable_glossary,
            "enable_incremental": self.enable_incremental,
        }


@dataclass(slots=True)
class HardwareConfig:
    """Device and thread-budget settings (with safe universal CPU fallbacks)."""

    device_whisper: str = "AUTO"
    device_nmt: str = "AUTO"
    asr_threads: int = 6
    qwen3_asr_threads: int = 5
    nmt_threads: int = 4
    embed_threads: int = 2
    vad_threads: int = 1

    def device_preference(self, target: str) -> tuple[str, ...]:
        val = (target or "AUTO").strip().upper()
        if val == "CPU":
            return ("CPU",)
        if val == "GPU":
            return ("GPU", "CPU")
        return ("GPU", "CPU")


DEFAULT_REL_PATHS: dict[str, str] = {
    "vad": "vad/silero_vad.onnx",
    "denoiser": "denoiser/gtcrn_simple.onnx",
    "diarizer": "diarization/campplus_fp32.onnx",
    "diarizer_secondary": "diarization/eres2net_en.onnx",
    "asr_draft": "asr/sensevoice-int8",
    "asr_en": "asr/whisper-large-v3-turbo-int4-ov",
    "asr_zh": "asr/qwen3-asr-0.6b-int8",
    "nmt_draft_zh_en": "nmt/opus-mt-zh-en-ct2-int8",
    "nmt_draft_en_zh": "nmt/opus-mt-en-zh-ct2-int8",
    "nmt_fast": "nmt/hy-mt1.5-1.8b-int4-ov",
    "nmt_quality": "nmt/qwen3-8b-int4-ov",
    "ov_cache": ".ov_cache",
}

_ENV_PATH_MAP: dict[str, str] = {
    "vad": "LINGUADESK_MODEL_VAD",
    "denoiser": "LINGUADESK_MODEL_DENOISER",
    "diarizer": "LINGUADESK_MODEL_DIARIZER",
    "diarizer_secondary": "LINGUADESK_MODEL_DIARIZER_SECONDARY",
    "asr_draft": "LINGUADESK_MODEL_SENSEVOICE",
    "asr_en": "LINGUADESK_MODEL_WHISPER_OV",
    "asr_zh": "LINGUADESK_MODEL_QWEN3_ASR",
    "nmt_draft_zh_en": "LINGUADESK_MODEL_OPUS_ZH_EN",
    "nmt_draft_en_zh": "LINGUADESK_MODEL_OPUS_EN_ZH",
    "nmt_fast": "LINGUADESK_MODEL_HYMT",
    "nmt_quality": "LINGUADESK_MODEL_QWEN3_8B",
    "ov_cache": "LINGUADESK_OV_CACHE_DIR",
}


@dataclass(slots=True)
class PipelineConfig:
    models_dir: Path
    paths: ModelPaths
    modules: ModuleFlags = field(default_factory=ModuleFlags)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    config_file: Path | None = None

    @classmethod
    def load(
        cls,
        config_path: str | os.PathLike[str] | None = None,
        *,
        models_dir: str | os.PathLike[str] | None = None,
    ) -> "PipelineConfig":
        raw_cfg_path = config_path or os.environ.get("LINGUADESK_CONFIG")
        cfg_file = Path(raw_cfg_path).expanduser() if raw_cfg_path else DEFAULT_CONFIG_PATH
        data: dict[str, Any] = {}
        loaded_from: Path | None = None
        if cfg_file.is_file():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                loaded_from = cfg_file
            except Exception:
                data = {}

        env_models_dir = os.environ.get("LINGUADESK_MODELS_DIR")
        root_raw = models_dir or env_models_dir or data.get("models_dir")
        if root_raw:
            p = Path(str(root_raw)).expanduser()
            resolved_root = p if p.is_absolute() else (REPO_ROOT / p)
        else:
            resolved_root = REPO_ROOT / "models"

        path_overrides = data.get("paths") if isinstance(data.get("paths"), dict) else {}
        resolved_paths: dict[str, Path] = {}
        for key, default_rel in DEFAULT_REL_PATHS.items():
            env_val = os.environ.get(_ENV_PATH_MAP[key])
            cfg_val = path_overrides.get(key)
            resolved_paths[key] = _resolve_path(env_val or cfg_val, resolved_root, default_rel)

        # Fallback to campplus_int8.onnx if FP32 model is not present
        if not resolved_paths["diarizer"].is_file():
            int8_cand = resolved_root / "diarization" / "campplus_int8.onnx"
            if int8_cand.is_file():
                resolved_paths["diarizer"] = int8_cand

        # Auto-discover Apple Silicon MLX checkpoints when OpenVINO IR dirs are absent
        for key, mlx_rel in (
            ("asr_en", "asr/whisper-large-v3-turbo-mlx"),
            ("nmt_fast", "nmt/hy-mt1.5-1.8b-4bit-mlx"),
            ("nmt_quality", "nmt/qwen3-8b-4bit-mlx"),
        ):
            if not (os.environ.get(_ENV_PATH_MAP[key]) or path_overrides.get(key)):
                if not resolved_paths[key].is_dir():
                    mlx_cand = resolved_root / mlx_rel
                    if mlx_cand.is_dir():
                        resolved_paths[key] = mlx_cand

        mod_raw = data.get("modules") if isinstance(data.get("modules"), dict) else {}
        modules = ModuleFlags(
            enable_vad_gating=bool(mod_raw.get("enable_vad_gating", True)),
            enable_gtcrn=bool(mod_raw.get("enable_gtcrn", True)),
            enable_diarization=bool(mod_raw.get("enable_diarization", True)),
            enable_dual_speaker_ensemble=bool(mod_raw.get("enable_dual_speaker_ensemble", True)),
            enable_whisper_ov=bool(mod_raw.get("enable_whisper_ov", True)),
            enable_qwen3_asr=bool(mod_raw.get("enable_qwen3_asr", True)),
            enable_hymt=bool(mod_raw.get("enable_hymt", True)),
            enable_qwen3_nmt=bool(mod_raw.get("enable_qwen3_nmt", True)),
            enable_tm=bool(mod_raw.get("enable_tm", True)),
            enable_glossary=bool(mod_raw.get("enable_glossary", True)),
            enable_incremental=bool(mod_raw.get("enable_incremental", True)),
        )

        hw_raw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
        hardware = HardwareConfig(
            device_whisper=str(os.environ.get("LINGUADESK_DEVICE_WHISPER") or hw_raw.get("device_whisper", "AUTO")),
            device_nmt=str(os.environ.get("LINGUADESK_DEVICE_NMT") or hw_raw.get("device_nmt", "AUTO")),
            asr_threads=max(1, int(hw_raw.get("asr_threads", 6))),
            qwen3_asr_threads=max(1, int(hw_raw.get("qwen3_asr_threads", 5))),
            nmt_threads=max(1, int(hw_raw.get("nmt_threads", 4))),
            embed_threads=max(1, int(hw_raw.get("embed_threads", 2))),
            vad_threads=max(1, int(hw_raw.get("vad_threads", 1))),
        )

        return cls(
            models_dir=resolved_root,
            paths=ModelPaths(**resolved_paths),
            modules=modules,
            hardware=hardware,
            config_file=loaded_from,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_dir": str(self.models_dir),
            "config_file": str(self.config_file) if self.config_file else None,
            "paths": self.paths.to_dict(),
            "modules": self.modules.to_dict(),
            "hardware": {
                "device_whisper": self.hardware.device_whisper,
                "device_nmt": self.hardware.device_nmt,
                "asr_threads": self.hardware.asr_threads,
                "qwen3_asr_threads": self.hardware.qwen3_asr_threads,
                "nmt_threads": self.hardware.nmt_threads,
                "embed_threads": self.hardware.embed_threads,
                "vad_threads": self.hardware.vad_threads,
            },
        }
