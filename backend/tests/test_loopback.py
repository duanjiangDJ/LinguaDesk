from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import ConnectionManager, api_router
from app.api.loopback import LoopbackCaptureManager
from app.domain.state_machine import TranslationService
from app.pipeline.orchestrator import PipelineOrchestrator
from app.storage.db import Database


class _FakeLoopbackManager(LoopbackCaptureManager):
    """Deterministic loopback manager that feeds synthetic PCM without touching OS audio hardware."""

    def __init__(self) -> None:
        super().__init__()
        self.final_flushes = 0
        self.ingested_chunks = 0

    @staticmethod
    def is_supported() -> bool:
        return True

    def list_devices(self) -> list[dict[str, Any]]:
        return [
            {
                "index": 19,
                "name": "扬声器 (Realtek(R) Audio) [Loopback]",
                "sample_rate": 48000,
                "channels": 2,
                "is_default": True,
            }
        ]

    def _capture_loop(self, session_id, device, service, manager, loop) -> None:
        try:
            t = np.arange(1600, dtype=np.float32) / 16000.0
            mono = (0.15 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype("<i2").tobytes()
            while not self._stop_event.is_set():
                self._rms = 0.15
                self.ingested_chunks += 1
                events = service.ingest_pcm(session_id, pcm16, sample_format="int16", sample_rate=16000, final=False)
                if events and not loop.is_closed():
                    loop.call_soon_threadsafe(manager.broadcast, session_id, events)
                self._stop_event.wait(0.03)
        finally:
            with self._lock:
                self._active = False
                self._rms = 0.0
                if self._session_id == session_id:
                    self._session_id = None
            if manager.release_audio(session_id, self):
                self.final_flushes += 1
                events = service.ingest_pcm(session_id, b"", sample_format="int16", sample_rate=16000, final=True)
                if events and not loop.is_closed():
                    loop.call_soon_threadsafe(manager.broadcast, session_id, events)


def test_loopback_devices_start_stop_and_conflict(tmp_path) -> None:
    db = Database(":memory:")
    app = FastAPI()
    app.state.service = TranslationService(db, pipeline=PipelineOrchestrator(model_dir=tmp_path))
    app.state.manager = ConnectionManager()
    fake_lb = _FakeLoopbackManager()
    app.state.loopback = fake_lb
    app.include_router(api_router)

    try:
        with TestClient(app) as client:
            # 1. Device discovery & initial idle status
            res = client.get("/api/audio/loopback/devices")
            assert res.status_code == 200
            body = res.json()
            assert body["supported"] is True
            assert len(body["devices"]) == 1
            assert body["devices"][0]["index"] == 19

            status = client.get("/api/audio/loopback/status").json()
            assert status["active"] is False

            # 2. Create session
            sid = client.post("/api/sessions", json={"title": "Loopback QA"}).json()["id"]

            # 3. Invalid device index -> 404
            bad = client.post(f"/api/sessions/{sid}/loopback/start", json={"device_index": 999})
            assert bad.status_code == 404

            # 4. Audio source already claimed -> 409
            other_owner = object()
            assert app.state.manager.claim_audio(sid, other_owner) is True
            conflict = client.post(f"/api/sessions/{sid}/loopback/start", json={})
            assert conflict.status_code == 409
            assert app.state.manager.release_audio(sid, other_owner) is True

            # 5. Start loopback cleanly
            started = client.post(f"/api/sessions/{sid}/loopback/start", json={})
            assert started.status_code == 200
            started_json = started.json()
            assert started_json["active"] is True
            assert started_json["session_id"] == sid
            assert started_json["device_index"] == 19

            time.sleep(0.12)
            assert fake_lb.ingested_chunks >= 1

            # 6. Stop loopback flushes final=True exactly once and releases audio lock
            stopped = client.post(f"/api/sessions/{sid}/loopback/stop")
            assert stopped.status_code == 200
            assert stopped.json()["active"] is False
            assert fake_lb.final_flushes == 1
            assert app.state.manager.claim_audio(sid, other_owner) is True
            app.state.manager.release_audio(sid, other_owner)
    finally:
        db.close()
