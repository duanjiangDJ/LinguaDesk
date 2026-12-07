from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

PCM_WIDTHS = {"int16": 2, "float32": 4}


class AudioFormatError(ValueError):
    pass


def valid_pcm(pcm: bytes, encoding: str) -> bool:
    if not pcm or len(pcm) % PCM_WIDTHS[encoding]:
        return False
    return encoding == "int16" or bool(np.isfinite(np.frombuffer(pcm, dtype="<f4")).all())


def decode_audio(data: bytes, filename: str, encoding: str, rate: int) -> tuple[bytes, str, int]:
    extension = Path(filename).suffix.lower()
    if data[:4] == b"RIFF" or extension in {".wav", ".wave"}:
        pcm, sample_rate = _decode_wav(data)
        return pcm, "int16", sample_rate
    if extension not in {"", ".pcm", ".raw"}:
        raise AudioFormatError("Upload must be a WAV or raw PCM file")
    if not valid_pcm(data, encoding):
        raise AudioFormatError("Invalid raw PCM samples")
    return data, encoding, rate


def _decode_wav(data: bytes) -> tuple[bytes, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            count, channels, width = wav.getnframes(), wav.getnchannels(), wav.getsampwidth()
            if not count or channels not in (1, 2) or not 8_000 <= wav.getframerate() <= 192_000:
                raise AudioFormatError("WAV must contain mono or stereo PCM at 8–192 kHz")
            chunks = bytearray()
            for start in range(0, count, 65_536):
                frames = min(count - start, 65_536)
                samples = wav.readframes(frames)
                if len(samples) != frames * channels * width:
                    raise AudioFormatError("WAV data is truncated")
                chunks.extend(_mono_int16(samples, width, channels))
            return bytes(chunks), wav.getframerate()
    except (EOFError, wave.Error) as error:
        raise AudioFormatError("Invalid or unsupported WAV file") from error


def _mono_int16(samples: bytes, width: int, channels: int) -> bytes:
    if width == 2 and channels == 1:
        return samples
    if width == 1:
        scaled = (np.frombuffer(samples, dtype=np.uint8).astype(np.int32) - 128) << 8
    elif width == 2:
        scaled = np.frombuffer(samples, dtype="<i2").astype(np.int32)
    elif width == 3:
        octets = np.frombuffer(samples, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        scaled = (octets[:, 2] << 24 | octets[:, 1] << 16 | octets[:, 0] << 8) >> 16
    else:
        scaled = np.frombuffer(samples, dtype="<i4") >> 16
    if channels == 2:
        scaled = scaled.reshape(-1, 2).sum(axis=1) // 2
    return scaled.astype("<i2").tobytes()
