"""Regression tests for macOS / Apple Silicon (MLX Metal GPU + CoreAudio Tap) compatibility."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

from app.api import ConnectionManager
from app.api import loopback as loopback_mod
from app.domain.models import CreateSessionRequest
from app.domain.state_machine import TranslationService
from app.pipeline import nmt as nmt_mod
from app.pipeline.asr_whisper_mlx import MlxWhisperAsrEngine
from app.pipeline.config import PipelineConfig
from app.pipeline.nmt import BidirectionalNmtEngine
from app.pipeline.nmt_mlx import MlxLlmTranslator
from app.pipeline.orchestrator import PipelineOrchestrator
from app.storage.db import Database


def _make_fake_mlx_whisper_dir(root: Path, name: str = "whisper-large-v3-turbo-mlx") -> Path:
    d = root / "asr" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"n_mels": 128}', encoding="utf-8")
    (d / "weights.safetensors").write_bytes(b"fake-mlx-whisper-weights")
    return d


def _make_fake_mlx_lm_dir(root: Path, name: str) -> Path:
    d = root / "nmt" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"fake-mlx-lm-weights")
    return d


def test_mlx_whisper_detection_and_transcribe_with_mocked_runtime(tmp_path: Path, monkeypatch) -> None:
    mlx_dir = _make_fake_mlx_whisper_dir(tmp_path)
    ov_dir = tmp_path / "asr" / "whisper-large-v3-turbo-int4-ov"
    ov_dir.mkdir(parents=True)
    (ov_dir / "config.json").write_text("{}", encoding="utf-8")
    (ov_dir / "weights.safetensors").write_bytes(b"x")
    (ov_dir / "openvino_encoder_model.xml").write_text("<net/>", encoding="utf-8")

    # OpenVINO IR directory must never be misclassified as an MLX checkpoint
    assert MlxWhisperAsrEngine._looks_like_mlx_whisper(mlx_dir) is True
    assert MlxWhisperAsrEngine._looks_like_mlx_whisper(ov_dir) is False

    seen_calls: list[dict[str, Any]] = []
    fake_mod = types.ModuleType("mlx_whisper")

    def _fake_transcribe(audio: np.ndarray, **kwargs: Any) -> dict[str, str]:
        seen_calls.append({"len": int(audio.size), "dtype": str(audio.dtype), **kwargs})
        if kwargs.get("language") == "zh":
            return {"text": "今 天 天 气 很好"}
        return {"text": "  Welcome to Bloomberg Surveillance in New York.  "}

    fake_mod.transcribe = _fake_transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mod)

    eng = MlxWhisperAsrEngine(model_dir=mlx_dir)
    assert eng.available is True
    assert eng.device == "Metal"
    assert eng.engine == "whisper-large-v3-turbo-mlx@Metal"

    t = np.arange(16000, dtype=np.float32) / 16000.0
    pcm = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    text, lang, dt_ms = eng.transcribe(pcm, language="en", hotwords=["Bloomberg", "New York"])
    assert text == "Welcome to Bloomberg Surveillance in New York."
    assert lang == "en"
    assert dt_ms >= 0.0
    assert seen_calls[0]["dtype"] == "float32"
    assert seen_calls[0]["initial_prompt"] == "Bloomberg, New York"
    assert seen_calls[0]["path_or_hf_repo"] == str(mlx_dir)

    # CJK spacing cleanup matches OpenVINO Whisper behavior
    zh_text, zh_lang, _ = eng.transcribe(pcm, language="zh")
    assert zh_lang == "zh"
    assert zh_text == "今天天气很好"


def test_mlx_lm_translator_prompt_routing_and_hallucination_guard(tmp_path: Path, monkeypatch) -> None:
    hymt_dir = _make_fake_mlx_lm_dir(tmp_path, "hy-mt1.5-1.8b-4bit-mlx")
    qwen_dir = _make_fake_mlx_lm_dir(tmp_path, "qwen3-8b-4bit-mlx")

    ov_dir = tmp_path / "ov_only" / "hy-mt1.5-1.8b-int4-ov"
    ov_dir.mkdir(parents=True)
    (ov_dir / "config.json").write_text("{}", encoding="utf-8")
    (ov_dir / "openvino_model.xml").write_text("<net/>", encoding="utf-8")

    assert MlxLlmTranslator._looks_like_mlx_lm(hymt_dir) is True
    assert MlxLlmTranslator._looks_like_mlx_lm(qwen_dir) is True
    assert MlxLlmTranslator._looks_like_mlx_lm(ov_dir) is False

    seen_prompts: list[str] = []
    seen_chat_kwargs: list[dict[str, Any]] = []

    class _FakeTokenizer:
        def apply_chat_template(self, history, **kwargs):
            seen_chat_kwargs.append(dict(kwargs))
            return f"<chat>{history[0]['content']}</chat>"

    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_sample = types.ModuleType("mlx_lm.sample_utils")
    fake_sample.make_sampler = lambda temp=0.0: ("sampler", temp)  # type: ignore[attr-defined]
    fake_sample.make_logits_processors = lambda repetition_penalty=1.0: [("rp", repetition_penalty)]  # type: ignore[attr-defined]
    fake_mlx_lm.load = lambda path: ({"path": path}, _FakeTokenizer())  # type: ignore[attr-defined]

    def _fake_generate(model, tokenizer, *, prompt: str, max_tokens: int, **kwargs: Any) -> str:
        seen_prompts.append(prompt)
        if "23 million" in prompt:
            return "<think>hidden</think>译文：营收达到2300万美元。"
        return "Hello from Apple Silicon Metal."

    fake_mlx_lm.generate = _fake_generate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample)
    monkeypatch.setattr(nmt_mod, "_HYMT_CACHE", {})

    q3 = MlxLlmTranslator(model_dir=qwen_dir)
    assert q3.available is True
    assert q3.is_qwen3 is True
    assert q3.device == "Metal"
    assert q3.engine == "qwen3-8b-4bit-mlx@Metal"

    out = q3.translate("Revenue reached 23 million dollars.", src_lang="en", tgt_lang="zh")
    assert out == "营收达到2300万美元。"
    assert any("23 million=2300万" in p for p in seen_prompts)
    assert any(kw.get("enable_thinking") is False for kw in seen_chat_kwargs)

    # PipelineConfig auto-discovers MLX checkpoints when OpenVINO dirs are absent
    cfg = PipelineConfig.load(models_dir=tmp_path)
    assert cfg.paths.nmt_fast == hymt_dir
    assert cfg.paths.nmt_quality == qwen_dir

    # BidirectionalNmtEngine wires both MLX HY-MT1.5 and MLX Qwen3-8B cleanly
    nmt_engine = BidirectionalNmtEngine(
        tmp_path,
        enable_hymt=True,
        enable_qwen3_nmt=True,
        hymt_path=cfg.paths.nmt_fast,
        qwen3_nmt_path=cfg.paths.nmt_quality,
    )
    assert nmt_engine._hymt is not None
    assert nmt_engine._qwen3_nmt is not None
    res_zh_en = nmt_engine.translate("你好，苹果芯片。", src_lang="zh", tgt_lang="en", beam_size=4)
    assert res_zh_en.text == "Hello from Apple Silicon Metal."
    assert res_zh_en.engine == "hy-mt1.5-1.8b-4bit-mlx@Metal"

    res_en_zh = nmt_engine.translate(
        "If we had invested 23 million dollars earlier, we would have shipped much faster.",
        src_lang="en",
        tgt_lang="zh",
        beam_size=4,
    )
    assert res_en_zh.text == "营收达到2300万美元。"
    assert res_en_zh.engine == "qwen3-8b-4bit-mlx@Metal"


def test_macos_loopback_version_discovery_and_tap_stream(tmp_path: Path, monkeypatch) -> None:
    # 1. macOS version gate (14.2+ required for Core Audio Process Taps)
    monkeypatch.setattr(loopback_mod.sys, "platform", "darwin")
    monkeypatch.setattr(loopback_mod.platform, "mac_ver", lambda: ("14.1.2", ("", "", ""), "arm64"))
    assert loopback_mod._macos_tap_supported_os() is False
    monkeypatch.setattr(loopback_mod.platform, "mac_ver", lambda: ("14.2", ("", "", ""), "arm64"))
    assert loopback_mod._macos_tap_supported_os() is True
    monkeypatch.setattr(loopback_mod.platform, "mac_ver", lambda: ("15.3.1", ("", "", ""), "arm64"))
    assert loopback_mod._macos_tap_supported_os() is True

    # 2. Device listing surfaces both native CoreAudio Tap and BlackHole virtual device
    fake_tap_bin = tmp_path / "LinguaDeskAudioTap"
    fake_tap_bin.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(loopback_mod, "_resolve_macos_tap_binary", lambda auto_build=False: fake_tap_bin)

    fake_sd = types.ModuleType("sounddevice")
    fake_sd.query_devices = lambda: [  # type: ignore[attr-defined]
        {"name": "MacBook Pro Microphone", "max_input_channels": 1, "default_samplerate": 48000.0},
        {"name": "BlackHole 2ch", "max_input_channels": 2, "default_samplerate": 48000.0},
    ]
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    lb = loopback_mod.LoopbackCaptureManager()
    assert lb.is_supported() is True
    devs = lb.list_devices()
    assert len(devs) == 2
    assert devs[0]["backend"] == "macos_tap"
    assert devs[0]["is_default"] is True
    assert devs[1]["backend"] == "sounddevice"
    assert devs[1]["name"] == "BlackHole 2ch"

    # 3. End-to-end macOS CoreAudio Tap subprocess streaming -> resample_to_16k -> ingest_pcm
    t = np.arange(48000 // 2, dtype=np.float32) / 48000.0  # 0.5s @ 48 kHz mono
    pcm48 = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    raw48 = np.clip(pcm48 * 32767.0, -32768, 32767).astype("<i2").tobytes()

    class _FakeTapProc:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self.stdout = io.BytesIO(raw48)
            self.stderr = io.BytesIO(b'{"sample_rate": 48000, "channels": 1, "format": "int16"}\n')
            self._terminated = False

        def poll(self) -> int | None:
            return 0 if self._terminated or self.stdout.tell() >= len(raw48) else None

        def terminate(self) -> None:
            self._terminated = True

        def kill(self) -> None:
            self._terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self._terminated = True
            return 0

    monkeypatch.setattr(loopback_mod.subprocess, "Popen", _FakeTapProc)

    db = Database(":memory:")
    try:
        service = TranslationService(db, pipeline=PipelineOrchestrator(model_dir=tmp_path))
        sess = service.create_session(CreateSessionRequest(title="Mac Loopback QA", max_speakers=4))
        manager = ConnectionManager()
        ingested: list[tuple[int, bool]] = []
        orig_ingest = service.ingest_pcm

        def _spy_ingest(sid: str, pcm: bytes, **kwargs: Any):
            ingested.append((len(pcm), bool(kwargs.get("final", False))))
            return orig_ingest(sid, pcm, **kwargs)

        monkeypatch.setattr(service, "ingest_pcm", _spy_ingest)

        loop = asyncio.new_event_loop()
        try:
            started = lb.start(sess.id, service, manager, loop)
            assert started["active"] is True
            assert started["device_index"] == -1
            assert lb._thread is not None
            lb._thread.join(timeout=3.0)
            lb.stop(sess.id)
        finally:
            loop.close()

        assert any(n > 0 and not fin for n, fin in ingested)
        assert any(fin for _, fin in ingested)
        assert lb.status()["active"] is False
    finally:
        db.close()


def test_download_models_macos_presets_and_config(tmp_path: Path, monkeypatch) -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "download_models.py"
    spec = importlib.util.spec_from_file_location("linguadesk_download_models", script_path)
    assert spec is not None and spec.loader is not None
    dl = importlib.util.module_from_spec(spec)
    sys.modules["linguadesk_download_models"] = dl
    spec.loader.exec_module(dl)

    mac_keys = dl.resolve_preset_keys("macos")
    assert "whisper_mlx" in mac_keys
    assert "hymt_mlx" in mac_keys
    assert "qwen3_8b_mlx" in mac_keys
    assert "whisper_ov" not in mac_keys

    lite_keys = dl.resolve_preset_keys("macos_lite")
    assert "hymt_mlx" in lite_keys
    assert "qwen3_8b_mlx" not in lite_keys

    assert "whisper_mlx" in dl.resolve_preset_keys("all", apple_silicon=True)
    assert "whisper_ov" in dl.resolve_preset_keys("all", apple_silicon=False)

    monkeypatch.setattr(dl, "_detect_macos_p_cores", lambda: 4)
    cfg_path = tmp_path / "models.config.json"
    dl.update_config_file(
        cfg_path,
        tmp_path,
        {"asr_en": tmp_path / "asr" / "whisper-large-v3-turbo-mlx"},
        preset="macos_lite",
    )
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["hardware"]["qwen3_asr_threads"] == 4
    assert saved["modules"]["enable_qwen3_nmt"] is False
    assert saved["paths"]["asr_en"].endswith("whisper-large-v3-turbo-mlx")
