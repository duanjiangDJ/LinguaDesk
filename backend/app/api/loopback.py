"""Cross-platform native system-audio loopback capture manager.

Supported backends:
  * **Windows (WASAPI loopback)** via ``pyaudiowpatch`` — captures digital
    playback directly from the default output device.
  * **macOS 14.2+ (Core Audio Process Tap)** via the bundled
    ``LinguaDeskAudioTap.app`` helper compiled from
    ``backend/app/api/macos_audio_tap.swift`` — zero third-party virtual audio
    drivers required.
  * **macOS virtual loopback devices** (BlackHole / Loopback / Soundflower /
    VB-Cable / Background Music) via ``sounddevice`` (PortAudio) as a seamless
    fallback for macOS 13 or custom audio routing.

All backends feed 16 kHz mono Int16 PCM into ``TranslationService.ingest_pcm``
through a large ring queue (``maxsize=512``) with a silence watchdog so live
audio is never dropped during multi-second GPU turns and utterances finalize
cleanly during playback pauses.
"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..domain.state_machine import TranslationService
from ..pipeline.contracts import SR
from ..pipeline.orchestrator import resample_to_16k
from .ws import ConnectionManager

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MACOS_TAP_APP = _REPO_ROOT / "data" / "bin" / "LinguaDeskAudioTap.app"
_MACOS_TAP_BIN = _MACOS_TAP_APP / "Contents" / "MacOS" / "LinguaDeskAudioTap"
_MACOS_TAP_BUILD_SCRIPT = _REPO_ROOT / "scripts" / "build_macos_tap.sh"
_MACOS_VIRTUAL_LOOPBACK_KEYWORDS = (
    "blackhole",
    "loopback",
    "soundflower",
    "vb-cable",
    "background music",
    "existential audio",
)


def _macos_version_tuple() -> tuple[int, int]:
    if sys.platform != "darwin":
        return (0, 0)
    raw = platform.mac_ver()[0] or ""
    parts = [p for p in raw.split(".") if p.isdigit()]
    if not parts:
        return (0, 0)
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    return (major, minor)


def _macos_tap_supported_os() -> bool:
    major, minor = _macos_version_tuple()
    return major > 14 or (major == 14 and minor >= 2)


def _resolve_macos_tap_binary(*, auto_build: bool = False) -> Path | None:
    if sys.platform != "darwin" or not _macos_tap_supported_os():
        return None
    if _MACOS_TAP_BIN.is_file() and os.access(_MACOS_TAP_BIN, os.X_OK):
        return _MACOS_TAP_BIN
    if auto_build and _MACOS_TAP_BUILD_SCRIPT.is_file() and shutil.which("swiftc"):
        try:
            res = subprocess.run(
                ["bash", str(_MACOS_TAP_BUILD_SCRIPT)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=45,
                check=False,
            )
            if res.returncode == 0 and _MACOS_TAP_BIN.is_file() and os.access(_MACOS_TAP_BIN, os.X_OK):
                return _MACOS_TAP_BIN
        except Exception:
            pass
    return None


def _list_macos_sounddevice_loopbacks() -> list[dict[str, Any]]:
    if sys.platform != "darwin":
        return []
    try:
        import sounddevice as sd  # type: ignore
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    try:
        for idx, dev in enumerate(sd.query_devices()):
            max_in = int(dev.get("max_input_channels", 0) or 0)
            if max_in <= 0:
                continue
            name = str(dev.get("name", ""))
            low = name.lower()
            if any(kw in low for kw in _MACOS_VIRTUAL_LOOPBACK_KEYWORDS):
                out.append(
                    {
                        "index": int(idx),
                        "name": name,
                        "sample_rate": int(dev.get("default_samplerate", 48000) or 48000),
                        "channels": min(2, max_in),
                        "is_default": False,
                        "backend": "sounddevice",
                    }
                )
    except Exception:
        return []
    return out


class LoopbackError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code


class LoopbackCaptureManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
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
        if sys.platform == "win32":
            try:
                import pyaudiowpatch  # noqa: F401
                return True
            except Exception:
                return False
        if sys.platform == "darwin":
            if _resolve_macos_tap_binary(auto_build=False) is not None:
                return True
            if _macos_tap_supported_os() and shutil.which("swiftc") and _MACOS_TAP_BUILD_SCRIPT.is_file():
                return True
            return bool(_list_macos_sounddevice_loopbacks())
        return False

    def list_devices(self) -> list[dict[str, Any]]:
        if sys.platform == "win32":
            return self._list_wasapi_devices()
        if sys.platform == "darwin":
            return self._list_macos_devices()
        return []

    @staticmethod
    def _list_wasapi_devices() -> list[dict[str, Any]]:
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
                            "backend": "wasapi",
                        }
                    )
        except Exception:
            return []
        devices.sort(key=lambda x: (not x["is_default"], x["index"]))
        return devices

    @staticmethod
    def _list_macos_devices() -> list[dict[str, Any]]:
        devices: list[dict[str, Any]] = []
        tap_bin = _resolve_macos_tap_binary(auto_build=False)
        tap_ready = tap_bin is not None or (
            _macos_tap_supported_os() and shutil.which("swiftc") is not None and _MACOS_TAP_BUILD_SCRIPT.is_file()
        )
        if tap_ready:
            devices.append(
                {
                    "index": -1,
                    "name": "macOS 系统音频 (CoreAudio Tap)",
                    "sample_rate": 48000,
                    "channels": 1,
                    "is_default": True,
                    "backend": "macos_tap",
                }
            )
        virt = _list_macos_sounddevice_loopbacks()
        if virt and not devices:
            virt[0]["is_default"] = True
        devices.extend(virt)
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
            if sys.platform == "darwin":
                raise LoopbackError(
                    501,
                    "macOS 本机内录需要 macOS 14.2+ (CoreAudio Tap) 或安装 BlackHole 虚拟声卡",
                )
            raise LoopbackError(501, "WASAPI loopback requires pyaudiowpatch on Windows")

        with self._lock:
            if self._active:
                self.stop()

            # Ensure session exists
            service.get_session(session_id)

            devices = self.list_devices()
            if not devices:
                raise LoopbackError(503, "未检测到可用的系统内录设备")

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
                name=f"system-loopback-{session_id[-6:]}",
                daemon=True,
            )
            self._thread.start()
            return self.status()

    def stop(self, session_id: str | None = None) -> dict[str, Any]:
        thread: threading.Thread | None = None
        proc: subprocess.Popen[bytes] | None = None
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
            proc = self._proc
            active_sid = self._session_id
            service = self._service
            manager = self._manager
            loop = self._loop

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

        with self._lock:
            self._active = False
            self._rms = 0.0
            self._thread = None
            self._proc = None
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
        backend = str(device.get("backend") or ("wasapi" if sys.platform == "win32" else "macos_tap"))
        if backend == "macos_tap":
            self._capture_loop_macos_tap(session_id, device, service, manager, loop)
        elif backend == "sounddevice":
            self._capture_loop_sounddevice(session_id, device, service, manager, loop)
        else:
            self._capture_loop_wasapi(session_id, device, service, manager, loop)

    def _finish_capture(
        self,
        session_id: str,
        service: TranslationService,
        manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        with self._lock:
            self._active = False
            self._rms = 0.0
            self._proc = None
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

    def _capture_loop_wasapi(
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
            self._finish_capture(session_id, service, manager, loop)

    def _capture_loop_macos_tap(
        self,
        session_id: str,
        device: dict[str, Any],
        service: TranslationService,
        manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        tap_bin = _resolve_macos_tap_binary(auto_build=True)
        if tap_bin is None:
            msg = "无法编译或找到 macOS 系统音频捕获组件，请运行 bash scripts/build_macos_tap.sh"
            with self._lock:
                self._last_error = msg
            if not loop.is_closed():
                loop.call_soon_threadsafe(manager.broadcast, session_id, [{"type": "error", "message": msg}])
            self._finish_capture(session_id, service, manager, loop)
            return

        pcm_queue: queue.Queue[bytes] = queue.Queue(maxsize=512)
        proc: subprocess.Popen[bytes] | None = None
        reader_thread: threading.Thread | None = None
        native_sr = int(device.get("sample_rate", 48000) or 48000)
        channels = 1

        try:
            proc = subprocess.Popen(
                [str(tap_bin)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            with self._lock:
                self._proc = proc

            # Read metadata JSON line from stderr so we resample from the exact CoreAudio rate.
            if proc.stderr is not None:
                header_line = proc.stderr.readline().decode("utf-8", errors="replace").strip()
                if header_line.startswith("ERROR:"):
                    raise RuntimeError(header_line)
                if header_line.startswith("{"):
                    meta = json.loads(header_line)
                    native_sr = int(meta.get("sample_rate", native_sr) or native_sr)
                    channels = max(1, int(meta.get("channels", 1) or 1))
                    with self._lock:
                        self._sample_rate = native_sr

            chunk_bytes = max(512, int(native_sr * 0.064) * 2 * channels)

            def _reader() -> None:
                assert proc is not None and proc.stdout is not None
                leftover = b""
                while not self._stop_event.is_set():
                    data = proc.stdout.read(chunk_bytes)
                    if not data:
                        break
                    buf = leftover + data
                    usable = (len(buf) // (2 * channels)) * (2 * channels)
                    if usable == 0:
                        leftover = buf
                        continue
                    leftover = buf[usable:]
                    chunk = buf[:usable]
                    try:
                        pcm_queue.put_nowait(chunk)
                    except queue.Full:
                        try:
                            pcm_queue.get_nowait()
                            pcm_queue.put_nowait(chunk)
                        except queue.Empty:
                            pass

            reader_thread = threading.Thread(target=_reader, name="macos-tap-reader", daemon=True)
            reader_thread.start()

            last_audio_at = time.monotonic()
            started_at = last_audio_at
            saw_nonzero_audio = False
            warned_silent_tcc = False
            silence_flushed = True
            zero_chunk = np.zeros(int(SR * 0.128), dtype=np.int16).tobytes()

            while not self._stop_event.is_set():
                try:
                    raw = pcm_queue.get(timeout=0.12)
                except queue.Empty:
                    if proc.poll() is not None and pcm_queue.empty():
                        break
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
                if rms > 1e-5:
                    saw_nonzero_audio = True
                elif not saw_nonzero_audio and not warned_silent_tcc and (time.monotonic() - started_at) >= 5.0:
                    warned_silent_tcc = True
                    if not loop.is_closed():
                        loop.call_soon_threadsafe(
                            manager.broadcast,
                            session_id,
                            [
                                {
                                    "type": "error",
                                    "message": "系统内录持续静音：请在「系统设置 → 隐私与安全性 → 录屏与系统录音」中允许终端或 LinguaDesk Audio Tap 录制系统音频。",
                                }
                            ],
                        )
                pcm16_bytes = np.clip(mono_16k * 32767.0, -32768, 32767).astype("<i2").tobytes()
                events = service.ingest_pcm(
                    session_id, pcm16_bytes, sample_format="int16", sample_rate=SR, final=False
                )
                if events and not loop.is_closed():
                    loop.call_soon_threadsafe(manager.broadcast, session_id, events)
        except Exception as exc:
            with self._lock:
                self._last_error = f"macOS CoreAudio Tap error: {exc}"
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    manager.broadcast,
                    session_id,
                    [{"type": "error", "message": f"macOS 系统内录中断: {exc}"}],
                )
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if reader_thread is not None and reader_thread.is_alive():
                reader_thread.join(timeout=1.0)
            self._finish_capture(session_id, service, manager, loop)

    def _capture_loop_sounddevice(
        self,
        session_id: str,
        device: dict[str, Any],
        service: TranslationService,
        manager: ConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        import sounddevice as sd  # type: ignore

        dev_index = int(device["index"])
        native_sr = int(device["sample_rate"])
        channels = max(1, int(device["channels"]))
        frames_per_buf = max(256, int(native_sr * 0.064))
        pcm_queue: queue.Queue[bytes] = queue.Queue(maxsize=512)

        def _callback(indata: Any, frames: int, time_info: Any, status_flags: Any) -> None:
            if self._stop_event.is_set():
                return
            raw = bytes(indata)
            try:
                pcm_queue.put_nowait(raw)
            except queue.Full:
                try:
                    pcm_queue.get_nowait()
                    pcm_queue.put_nowait(raw)
                except queue.Empty:
                    pass

        stream = None
        last_audio_at = time.monotonic()
        silence_flushed = True
        zero_chunk = np.zeros(int(SR * 0.128), dtype=np.int16).tobytes()

        try:
            stream = sd.RawInputStream(
                samplerate=native_sr,
                blocksize=frames_per_buf,
                device=dev_index,
                channels=channels,
                dtype="int16",
                callback=_callback,
            )
            stream.start()

            while not self._stop_event.is_set():
                try:
                    raw = pcm_queue.get(timeout=0.12)
                except queue.Empty:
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
                self._last_error = f"macOS loopback device error: {exc}"
            if not loop.is_closed():
                loop.call_soon_threadsafe(
                    manager.broadcast,
                    session_id,
                    [{"type": "error", "message": f"虚拟声卡内录中断: {exc}"}],
                )
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            self._finish_capture(session_id, service, manager, loop)
