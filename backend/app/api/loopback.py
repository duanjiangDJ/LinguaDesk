"""Windows WASAPI Loopback internal system-audio capture manager.

Captures digital playback directly from the Windows default output device
(speakers, headphones, virtual audio) via `pyaudiowpatch`, resamples to
16 kHz mono Int16 PCM, and feeds `TranslationService.ingest_pcm` in real time.

Includes a silence-watchdog so that when Windows WASAPI pauses callbacks
during digital silence (e.g. pausing a video or between sentences), trailing
silence frames are injected cleanly to finalize the utterance without hanging.
"""
from __future__ import annotations

import asyncio
import queue
import threading
import time
from typing import Any

import numpy as np

from ..domain.state_machine import TranslationService
from ..pipeline.contracts import SR
from ..pipeline.orchestrator import resample_to_16k
from .ws import ConnectionManager


class LoopbackError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


class LoopbackCaptureManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active = False
        self._session_id: str | None = None
        self._device_index: int | None = None
        self._device_name: str = ""
        self._sample_rate: int = 48000
        self._rms: float = 0.0
        self._last_error: str = ""
        self._service: TranslationService | None = None
        self._manager: ConnectionManager | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @staticmethod
    def is_supported() -> bool:
        try:
            import pyaudiowpatch  # noqa: F401
            return True
        except Exception:
            return False

    def list_devices(self) -> list[dict[str, Any]]:
        try:
            import pyaudiowpatch as pyaudio
        except Exception:
            return []
        devices: list[dict[str, Any]] = []
        try:
            with pyaudio.PyAudio() as pa:
                default_name = ""
                try:
                    wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                    default_out = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
                    default_name = str(default_out.get("name", ""))
                except Exception:
                    pass
                for d in pa.get_loopback_device_info_generator():
                    name = str(d.get("name", ""))
                    is_def = bool(default_name and default_name in name)
                    devices.append(
                        {
                            "index": int(d["index"]),
                            "name": name,
                            "sample_rate": int(d.get("defaultSampleRate", 48000)),
                            "channels": int(d.get("maxInputChannels", 2)),
                            "is_default": is_def,
                        }
                    )
        except Exception:
            return []
        devices.sort(key=lambda x: (not x["is_default"], x["index"]))
        return devices

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "supported": self.is_supported(),
                "active": self._active,
                "session_id": self._session_id,
                "device_index": self._device_index,
                "device_name": self._device_name,
                "sample_rate": self._sample_rate,
                "rms": round(self._rms, 4),
                "error": self._last_error,
            }

    def start(
        self,
        session_id: str,
        service: TranslationService,
        manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
        *,
        device_index: int | None = None,
    ) -> dict[str, Any]:
        if not self.is_supported():
            raise LoopbackError(501, "WASAPI loopback requires pyaudiowpatch on Windows")

        with self._lock:
            if self._active:
                self.stop()

            # Ensure session exists
            service.get_session(session_id)

            devices = self.list_devices()
            if not devices:
                raise LoopbackError(503, "未检测到可用的 Windows WASAPI 内录输出设备")

            chosen = None
            if device_index is not None:
                for d in devices:
                    if d["index"] == int(device_index):
                        chosen = d
                        break
                if chosen is None:
                    raise LoopbackError(404, f"找不到内录设备 index={device_index}")
            else:
                chosen = devices[0]

            if not manager.claim_audio(session_id, self):
                raise LoopbackError(409, "当前会话正在使用其他音频输入，请先停止后再开启内录")

            self._stop_event.clear()
            self._active = True
            self._session_id = session_id
            self._device_index = int(chosen["index"])
            self._device_name = str(chosen["name"])
            self._sample_rate = int(chosen["sample_rate"])
            self._rms = 0.0
            self._last_error = ""
            self._service = service
            self._manager = manager
            self._loop = loop

            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(session_id, chosen, service, manager, loop),
                name=f"wasapi-loopback-{session_id[-6:]}",
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def stop(self, session_id: str | None = None) -> dict[str, Any]:
        thread: threading.Thread | None = None
        active_sid: str | None = None
        service: TranslationService | None = None
        manager: ConnectionManager | None = None
        loop: asyncio.AbstractEventLoop | None = None

        with self._lock:
            if not self._active:
                return self.status()
            if session_id is not None and self._session_id != session_id:
                return self.status()
            self._stop_event.set()
            thread = self._thread
            active_sid = self._session_id
            service = self._service
            manager = self._manager
            loop = self._loop

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        with self._lock:
            self._active = False
            self._rms = 0.0
            self._thread = None
            self._session_id = None

        if active_sid and service and manager:
            if manager.release_audio(active_sid, self):
                try:
                    events = service.ingest_pcm(active_sid, b"", sample_format="int16", sample_rate=SR, final=True)
                    if events and loop and not loop.is_closed():
                        loop.call_soon_threadsafe(manager.broadcast, active_sid, events)
                except Exception:
                    pass
        return self.status()

    def _capture_loop(
        self,
        session_id: str,
        device: dict[str, Any],
        service: TranslationService,
        manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        import pyaudiowpatch as pyaudio

        dev_index = int(device["index"])
        native_sr = int(device["sample_rate"])
        channels = max(1, int(device["channels"]))
        frames_per_buf = max(256, int(native_sr * 0.064))  # ~64ms native callback chunks
        # 512 * 64ms = ~32.7s ring queue (~3 MB RAM) so live audio is NEVER dropped
        # even during multi-second GPU LLM translation bursts or model warmups.
        pcm_queue: queue.Queue[bytes] = queue.Queue(maxsize=512)
        dropped_chunks = 0

        def _callback(in_data: bytes, frame_count: int, time_info: Any, status_flags: int):
            nonlocal dropped_chunks
            if self._stop_event.is_set():
                return (None, pyaudio.paComplete)
            try:
                pcm_queue.put_nowait(in_data)
            except queue.Full:
                dropped_chunks += 1
                try:
                    pcm_queue.get_nowait()
                    pcm_queue.put_nowait(in_data)
                except queue.Empty:
                    pass
            return (None, pyaudio.paContinue)

        pa = None
        stream = None
        last_audio_at = time.monotonic()
        silence_flushed = True
        zero_chunk = np.zeros(int(SR * 0.128), dtype=np.int16).tobytes()

        try:
            pa = pyaudio.PyAudio()
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=native_sr,
                input=True,
                input_device_index=dev_index,
                frames_per_buffer=frames_per_buf,
                stream_callback=_callback,
            )
            stream.start_stream()

            while not self._stop_event.is_set():
                try:
                    raw = pcm_queue.get(timeout=0.12)
                except queue.Empty:
                    # Windows WASAPI loopback pauses callbacks when playback is completely silent.
                    # Feed silence frames so VoiceEndpointer cleanly finalizes the last utterance.
                    self._rms = 0.0
                    if not silence_flushed and pcm_queue.empty() and (time.monotonic() - last_audio_at) >= 0.30:
                        events = service.ingest_pcm(
                            session_id, zero_chunk, sample_format="int16", sample_rate=SR, final=False
                        )
                        if events and not loop.is_closed():
                            loop.call_soon_threadsafe(manager.broadcast, session_id, events)
                        if (time.monotonic() - last_audio_at) >= 1.10:
                            silence_flushed = True
                    continue

                # Batch-drain up to 4 queued 64ms chunks (~256ms) per ingest_pcm call so
                # bursts catch up rapidly without per-chunk Python/lock overhead.
                chunks = [raw]
                for _ in range(3):
                    try:
                        chunks.append(pcm_queue.get_nowait())
                    except queue.Empty:
                        break
                raw_batch = b"".join(chunks) if len(chunks) > 1 else raw

                last_audio_at = time.monotonic()
                silence_flushed = False
                arr = np.frombuffer(raw_batch, dtype="<i2").astype(np.float32) / 32768.0
                if channels > 1 and arr.size >= channels:
                    usable = (arr.size // channels) * channels
                    arr = arr[:usable].reshape(-1, channels).mean(axis=1)
                mono_16k = resample_to_16k(arr, native_sr)
                if mono_16k.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(mono_16k * mono_16k)))
                self._rms = rms
                pcm16_bytes = np.clip(mono_16k * 32767.0, -32768, 32767).astype("<i2").tobytes()
                events = service.ingest_pcm(
                    session_id, pcm16_bytes, sample_format="int16", sample_rate=SR, final=False
                )
                if events and not loop.is_closed():
                    loop.call_soon_threadsafe(manager.broadcast, session_id, events)
        except Exception as exc:
            with self._lock:
                self._last_error = f"WASAPI loopback error: {exc}"
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    manager.broadcast,
                    session_id,
                    [{"type": "error", "message": f"系统内录中断: {exc}"}],
                )
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass
            with self._lock:
                self._active = False
                self._rms = 0.0
                if self._session_id == session_id:
                    self._session_id = None
            if manager.release_audio(session_id, self):
                try:
                    events = service.ingest_pcm(
                        session_id, b"", sample_format="int16", sample_rate=SR, final=True
                    )
                    if events and not loop.is_closed():
                        loop.call_soon_threadsafe(manager.broadcast, session_id, events)
                except Exception:
                    pass
