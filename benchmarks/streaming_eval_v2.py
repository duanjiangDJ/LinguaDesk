"""Offline streaming quality and operator measurements for public ZH/EN audio."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
import unicodedata
import wave
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path, PureWindowsPath
from statistics import mean, median
from time import perf_counter
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "datasets" / "public_streaming" / "manifest.json"
SR = 16_000
SNR_LEVELS = {"clean": None, "snr_15db": 15, "snr_8db": 8, "snr_3db": 3}
MIX_PROFILES = ("combined_laptop_noise", "distant_babble", "background_music", "hvac_pink_noise")
LANGUAGES = {"zh", "en", "mixed"}
_ZH_DIGITS = dict(zip("零〇一二两兩三四五六七八九", "0012223456789"))
_ZH_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000, "萬": 10000, "亿": 100000000, "億": 100000000}
_ZH_NUMBER = re.compile(r"[零〇一二两兩三四五六七八九十百千万萬亿億]+")
_EN_WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*", re.IGNORECASE)
_MIX_TOKEN = re.compile(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)*|[^\s]", re.UNICODE)


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'")


def _character_tokens(text: str) -> list[str]:
    return [character for character in _normalized(text).casefold() if character.isalnum()]


def _word_tokens(text: str) -> list[str]:
    return _EN_WORD.findall(_normalized(text).casefold())


def _mixed_tokens(text: str) -> list[str]:
    return [token for token in _MIX_TOKEN.findall(_normalized(text).casefold()) if token[0].isalnum()]


def _distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    previous = list(range(len(hyp) + 1))
    for row, expected in enumerate(ref, 1):
        current = [row]
        for column, actual in enumerate(hyp, 1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def _error_rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    return _distance(ref, hyp) / max(len(ref), 1)


def cer(ref: str, hyp: str) -> float:
    """Character error rate, preserving Arabic versus Chinese numerals."""
    return _error_rate(_character_tokens(ref), _character_tokens(hyp))


def _arabic_number(match: re.Match) -> str:
    numeral = match[0]
    if all(character in _ZH_DIGITS for character in numeral):
        return "".join(_ZH_DIGITS[character] for character in numeral)
    total = section = 0
    digits = ""
    for character in numeral:
        if character in _ZH_DIGITS:
            digits += _ZH_DIGITS[character]
            continue
        unit = _ZH_UNITS[character]
        if unit < 10_000:
            section += (int(digits) if digits else 1) * unit
        else:
            section += int(digits or "0")
            if unit == 10_000:
                total += max(section, 1) * unit
            else:
                total = max(total + section, 1) * unit
            section = 0
        digits = ""
    return str(total + section + int(digits or "0"))


def cer_itn_normalized(ref: str, hyp: str) -> float:
    return cer(_ZH_NUMBER.sub(_arabic_number, _normalized(ref)), _ZH_NUMBER.sub(_arabic_number, _normalized(hyp)))


def wer(ref: str, hyp: str) -> float:
    return _error_rate(_word_tokens(ref), _word_tokens(hyp))


def mixed_error_rate(ref: str, hyp: str) -> float:
    """Error rate with one token per Han character or Latin word."""
    return _error_rate(_mixed_tokens(ref), _mixed_tokens(hyp))


def _ngram_counts(sequence: Sequence[str], order: int) -> Counter:
    return Counter(tuple(sequence[index:index + order]) for index in range(len(sequence) - order + 1))


def chrf2(ref: str, hyp: str) -> float:
    """Case-sensitive chrF2 on character orders 1 through 6, on a 0–100 scale."""
    reference = "".join(ref.split())
    hypothesis = "".join(hyp.split())
    orders = min(6, len(reference), len(hypothesis))
    if not orders:
        return 0.0
    precision = recall = 0.0
    for order in range(1, orders + 1):
        correct = sum((_ngram_counts(reference, order) & _ngram_counts(hypothesis, order)).values())
        precision += correct / (len(hypothesis) - order + 1)
        recall += correct / (len(reference) - order + 1)
    precision /= orders
    recall /= orders
    return 500 * precision * recall / (4 * precision + recall) if precision + recall else 0.0


def bleu4(ref: str, hyp: str) -> float:
    """Sentence BLEU with clipped counts, exponential smoothing and effective order."""
    reference = _MIX_TOKEN.findall(_normalized(ref))
    hypothesis = _MIX_TOKEN.findall(_normalized(hyp))
    if not reference or not hypothesis or not (set(reference) & set(hypothesis)):
        return 0.0
    orders = min(4, len(hypothesis))
    smoothing = 1
    logs = []
    for order in range(1, orders + 1):
        correct = sum((_ngram_counts(reference, order) & _ngram_counts(hypothesis, order)).values())
        possible = len(hypothesis) - order + 1
        if correct:
            logs.append(math.log(correct / possible))
        else:
            smoothing *= 2
            logs.append(math.log(1 / (smoothing * possible)))
    penalty = min(0.0, 1 - len(reference) / len(hypothesis))
    return 100 * math.exp(penalty + mean(logs))


def completeness_ratio(ref: str, hyp: str) -> float:
    """Length-based truncation check, measured in Han characters and Latin words."""
    reference, hypothesis = _mixed_tokens(ref), _mixed_tokens(hyp)
    if not reference:
        return float(not hypothesis)
    return min(len(hypothesis) / len(reference), 1.0)


def _term_count(text: str, term: str) -> int:
    normalized = _normalized(term).strip()
    if not normalized:
        return 0
    pattern = re.escape(normalized)
    for side, character in (("left", normalized[0]), ("right", normalized[-1])):
        if character.isascii() and (character.isalnum() or character == "_"):
            pattern = "(?<![A-Za-z0-9_])" + pattern if side == "left" else pattern + "(?![A-Za-z0-9_])"
    return sum(1 for _ in re.finditer(pattern, _normalized(text), re.IGNORECASE))


def _glossary_counts(ref: str, hyp: str, terms: Mapping[str, str]) -> tuple[int, int]:
    expected = Counter()
    for source, target in terms.items():
        expected[target] += _term_count(ref, source)
    correct = sum(min(count, _term_count(hyp, target)) for target, count in expected.items())
    return correct, sum(expected.values())


def glossary_compliance(ref: str, hyp: str, terms: Mapping[str, str]) -> float | None:
    correct, expected = _glossary_counts(ref, hyp, terms)
    return correct / expected if expected else None


def _rms(pcm: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(pcm, dtype=np.float64)))) if pcm.size else 0.0


def _pink_noise(rng: np.random.Generator, size: int, sr: int) -> np.ndarray:
    values = np.fft.rfft(rng.standard_normal(size))
    frequencies = np.fft.rfftfreq(size, 1 / sr)
    return np.fft.irfft(values / np.sqrt(np.maximum(frequencies, 25)), n=size)


def generate_noise_scenarios(sr: int = SR, duration_s: float = 4.0, *, seed: int = 42) -> dict[str, np.ndarray]:
    size = round(sr * duration_s)
    if sr < 1 or size < 1:
        raise ValueError("Noise requires a positive sample rate and duration")
    rng = np.random.default_rng(seed)
    time = np.arange(size) / sr

    def rms_scaled(values, rms):
        measured = _rms(values)
        if measured == 0:
            values = rng.normal(size=size)
            measured = _rms(values)
        return np.asarray(values * (rms / measured), dtype=np.float32)

    def impulses(positions, length_s, kernel):
        signal = rng.normal(0, 0.001, size)
        for position in positions:
            start = round(position * size)
            length = min(max(1, round(length_s * sr)), size - start)
            if length > 0:
                signal[start:start + length] += kernel(np.arange(length) / sr)
        return signal

    hiss = rms_scaled(rng.standard_normal(size), 0.0025)
    fan = sum(np.sin(2 * np.pi * frequency * time) / harmonic
              for harmonic, frequency in enumerate((60, 120, 180), 1))
    fan = rms_scaled(fan + 0.75 * _pink_noise(rng, size, sr), 0.024)
    keyboard = rms_scaled(impulses(
        np.arange(0.04, 0.97, 0.058) + rng.uniform(-0.018, 0.018, 17),
        0.025,
        lambda t: rng.normal(size=t.size) * np.exp(-190 * t),
    ), 0.014)
    thumps = rms_scaled(impulses(
        (0.14, 0.46, 0.75), 0.28,
        lambda t: np.sin(2 * np.pi * 54 * t) * np.exp(-24 * t),
    ), 0.020)
    hvac = rms_scaled(_pink_noise(rng, size, sr), 0.040)
    combined = rms_scaled(hiss + fan + keyboard + 0.35 * hvac, 0.038)

    babble = np.zeros(size)
    frequencies = np.fft.rfftfreq(size, 1 / sr)
    for index, formants in enumerate(((420, 1250, 2550), (620, 1670, 2810), (710, 1020, 2240), (505, 1430, 3050))):
        response = sum(np.exp(-0.5 * ((frequencies - formant) / width) ** 2)
                       for formant, width in zip(formants, (100, 180, 260)))
        carrier = np.fft.irfft(np.fft.rfft(rng.standard_normal(size)) * response, n=size)
        phase = rng.uniform(0, 2 * np.pi)
        modulation = (0.5 + 0.5 * np.sin(2 * np.pi * (2.2 + index * 0.71) * time + phase)) ** 2
        babble += carrier * modulation * (0.65 + 0.35 * np.sin(2 * np.pi * (0.43 + index / 7) * time) ** 2)
    babble = rms_scaled(babble + 0.003 * rng.standard_normal(size), 0.047)

    step = np.floor(time * 4 / duration_s).astype(int)
    scale = np.array([1, 1.122, 0.841, 0.749])
    music = np.zeros(size)
    for frequency in (130.81, 164.81, 196.00, 261.62):
        phase = 2 * np.pi * np.cumsum(frequency * scale[np.minimum(step, 3)]) / sr
        music += np.sin(phase) + 0.28 * np.sin(2 * phase)
    music = rms_scaled(music * (0.76 + 0.24 * np.cos(2 * np.pi * 1.6 * time)), 0.047)
    cough = rms_scaled(impulses(
        (0.19, 0.23, 0.61), 0.16,
        lambda t: (rng.normal(size=t.size) + np.sin(2 * np.pi * 290 * t))
        * (1 - np.exp(-140 * t)) * np.exp(-33 * t),
    ), 0.025)
    clicks = impulses((0.23, 0.27, 0.59, 0.62), 0.012, lambda t: rng.normal(size=t.size) * np.exp(-390 * t))
    slam = impulses((0.77,), 0.38, lambda t: (
        3 * np.sin(2 * np.pi * 76 * t) + 1.2 * rng.normal(size=t.size)
    ) * np.exp(-20 * t))
    return {
        "quiet_room_hiss": hiss,
        "laptop_fan_ac_hum": fan,
        "keyboard_typing": keyboard,
        "desk_thumps": thumps,
        "hvac_pink_noise": hvac,
        "combined_laptop_noise": combined,
        "distant_babble": babble,
        "background_music": music,
        "cough_impulse": cough,
        "mouse_and_door_slam": rms_scaled(clicks + slam, 0.030),
    }


def _mix_components(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    if speech.ndim != 1 or noise.ndim != 1 or not noise.size:
        raise ValueError("SNR mixing requires mono audio and non-empty noise")
    if not speech.size:
        return speech, speech.copy()
    noise = np.resize(noise, speech.size)
    if not _rms(noise):
        raise ValueError("SNR mixing requires noise with positive energy")
    noise *= _rms(speech) / (_rms(noise) * 10 ** (snr_db / 20))
    scale = max(1.0, float(np.max(np.abs(speech + noise))) / 0.99)
    return speech / scale, noise / scale


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    reference, scaled_noise = _mix_components(speech, noise, snr_db)
    return (reference + scaled_noise).astype(np.float32)


_PIPELINE = "backend.app.pipeline"


def _pipeline(module: str):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return import_module(f"{_PIPELINE}.{module}")


def _optional_pipeline(module: str):
    try:
        return _pipeline(module)
    except ModuleNotFoundError as error:
        if error.name != f"{_PIPELINE}.{module}":
            raise
        return None


@dataclass(frozen=True, slots=True)
class Clip:
    id: str
    path: Path
    language: str
    domain: str
    dataset: str
    reference: str
    translation: str | None
    target_language: str
    glossary: dict[str, str]
    speech_spans_ms: tuple[tuple[float, float], ...]


def _audio_path(root: Path, value: str) -> Path:
    path = Path(value)
    candidates = (
        path if path.is_absolute() else root / path,
        root / PureWindowsPath(value).name,
        ROOT / path,
    )
    return next((item for item in candidates if item.is_file()), candidates[0])


def _glossary_map(value) -> dict[str, str]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {source: target for source, target in value.items()
                if isinstance(source, str) and isinstance(target, str) and source.strip() and target.strip()}
    pairs = ((term.get("source_term", term.get("src")), term.get("target_term", term.get("tgt"))) for term in value)
    return {source: target for source, target in pairs if source and target}


def _dominant_language(text: str) -> str:
    return "zh" if sum(len(token) == 1 and not token.isascii() for token in _mixed_tokens(text)) > len(_word_tokens(text)) else "en"


def load_manifest(path: Path = MANIFEST_PATH) -> list[Clip]:
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = manifest["clips"] if isinstance(manifest, dict) else manifest
    global_glossary = _glossary_map(manifest.get("glossary")) if isinstance(manifest, dict) else {}
    clips = []
    seen = set()
    for row in rows:
        clip_id, lang, ref = row["id"], row["lang"], row["ref"].strip()
        if not clip_id or clip_id in seen or lang not in LANGUAGES or not ref:
            raise ValueError(f"Invalid manifest ID, language, or reference for {clip_id!r}")
        seen.add(clip_id)
        source = lang if lang != "mixed" else _dominant_language(ref)
        target = row.get("target_lang", "en" if source == "zh" else "zh")
        translation = row.get("ref_translation")
        if isinstance(translation, dict):
            if "target_lang" not in row and lang == "mixed":
                annotated = [key for key in ("zh", "en") if translation.get(key)]
                if len(annotated) == 1:
                    target = annotated[0]
            translation = translation.get(target)
        if target not in {"zh", "en"} or (translation is not None and not isinstance(translation, str)):
            raise ValueError(f"Invalid translation annotation for {clip_id!r}")
        dataset = str(row.get("dataset") or "public")
        domain = str(row.get("domain") or dataset)
        glossary = global_glossary | _glossary_map(row.get("glossary", row.get("glossary_terms")))
        spans = tuple((float(start), float(end)) for start, end in row.get("speech_spans_ms", ()))
        if any(not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end) for start, end in spans):
            raise ValueError(f"Invalid speech timestamps for {clip_id!r}")
        clips.append(Clip(
            clip_id, _audio_path(path.parent, row["path"]), lang, domain, dataset, ref,
            translation.strip() or None if translation is not None else None, target, glossary, spans,
        ))
    return clips


def read_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as stream:
        rate, channels, width, frames = (
            stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes(),
        )
        raw = stream.readframes(frames)
    if not frames or len(raw) != frames * channels * width:
        raise ValueError("Empty or truncated WAV")
    if width == 1:
        signal = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif width == 3:
        parts = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integer = (parts[:, 0] << 8 | parts[:, 1] << 16 | parts[:, 2] << 24) >> 8
        signal = integer.astype(np.float32) / 2**23
    else:
        signal = np.frombuffer(raw, dtype=f"<i{width}").astype(np.float32) / 2 ** (8 * width - 1)
    mono = signal.reshape(-1, channels).mean(axis=1) if channels > 1 else signal
    return _pipeline("orchestrator").resample_to_16k(mono, rate) if rate != SR else mono


class _EndpointObserver:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.starts: list[tuple[float, float]] = []
        self.finals: list[tuple[float, float]] = []

    def __getattr__(self, name):
        return getattr(self.endpoint, name)

    def _observe(self, events):
        for event in events:
            if event.action == "start":
                self.starts.append((event.t_start_ms, event.t_end_ms))
            elif event.action == "final":
                self.finals.append((event.t_start_ms, event.t_end_ms))
        return events

    def push(self, frame, probability):
        return self._observe(self.endpoint.push(frame, probability))

    def flush(self):
        return self._observe(self.endpoint.flush())


class _FrontendObserver:
    def __init__(self, frontend, begin: int, end: int):
        self.frontend = frontend
        self.begin = begin
        self.end = end
        self.sample_at = 0
        self.samples = 0
        self.input_power = 0.0
        self.output_power = 0.0

    def __getattr__(self, name):
        return getattr(self.frontend, name)

    def process(self, frame, **kwargs):
        output = self.frontend.process(frame, **kwargs)
        left = max(0, self.begin - self.sample_at)
        right = min(len(frame), self.end - self.sample_at)
        if right > left:
            self.samples += right - left
            self.input_power += float(np.sum(np.square(frame[left:right], dtype=np.float64)))
            self.output_power += float(np.sum(np.square(output[left:right], dtype=np.float64)))
        self.sample_at += len(frame)
        return output

    def attenuation(self) -> float | None:
        if not self.samples or not self.input_power:
            return None
        return 10 * math.log10(self.input_power / max(self.output_power, 1e-20))


class _NmtObserver:
    def __init__(self, engine):
        self.engine = engine
        self.engines: Counter[str] = Counter()

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def translate(self, *args, **kwargs):
        output = self.engine.translate(*args, **kwargs)
        self.engines[output.engine] += 1
        return output


@dataclass(slots=True)
class StreamResult:
    segments: list[dict[str, Any]]
    draft_text: list[str]
    starts: list[tuple[float, float]]
    finals: list[tuple[float, float]]
    elapsed_s: float
    input_duration_s: float
    padding_ms: float
    noise_attenuation_db: float | None
    gtcrn_successes: int | None = None
    gtcrn_failures: int | None = None
    nmt_calls: dict[str, int] | None = None


def _wire(event) -> dict:
    return event if isinstance(event, dict) else {"type": event.type, **event.payload}


def stream_audio(orch, pcm: np.ndarray, *, glossary: list[dict] | None = None,
                 observe_noise: bool = False) -> StreamResult:
    chunk_samples = _pipeline("contracts").FRAME_N
    runtime = orch.create_session()
    session_id = runtime.session_id
    if glossary:
        runtime.nmt.update_glossary(glossary)
    endpoint = _EndpointObserver(runtime.endpointer)
    runtime.endpointer = endpoint
    nmt = _NmtObserver(runtime.nmt)
    runtime.nmt = nmt
    lead = round(0.5 * SR)
    count = lead + pcm.size + round(0.6 * SR)
    full = np.zeros(math.ceil(count / chunk_samples) * chunk_samples, dtype=np.float32)
    full[lead:lead + pcm.size] = pcm
    observer = None
    if observe_noise and runtime.frontend is not None:
        observer = _FrontendObserver(runtime.frontend, lead, lead + pcm.size)
        runtime.frontend = observer
    denoiser = getattr(runtime, "denoiser", None)
    denoiser_before = denoiser.stats() if denoiser is not None else {}
    stable = []
    drafts = []

    def consume(events):
        for message in map(_wire, events):
            if message["type"] != "segment_upsert":
                continue
            segment = message["segment"]
            if segment["text_state"] == "stable":
                stable.append(segment)
            elif segment["text_state"] == "draft" and segment["source_text"].strip():
                drafts.append(segment["source_text"])

    started = perf_counter()
    try:
        for offset in range(0, full.size, chunk_samples):
            consume(orch.push_audio(session_id, full[offset:offset + chunk_samples], SR))
        consume(orch.flush(session_id))
        elapsed = perf_counter() - started
    finally:
        orch.remove_session(session_id)
    denoiser_stats = denoiser.stats() if denoiser is not None else None
    changes = {key: denoiser_stats.get(key, 0) - denoiser_before.get(key, 0)
               for key in ("chunks", "utterances", "failures")} if denoiser_stats is not None else None
    return StreamResult(
        stable, drafts, endpoint.starts, endpoint.finals, elapsed, full.size / SR,
        lead / SR * 1_000, observer.attenuation() if observer is not None else None,
        None if changes is None else changes["chunks"] + changes["utterances"],
        None if changes is None else changes["failures"],
        dict(nmt.engines),
    )


def _kind(engine) -> str:
    kind = getattr(engine, "kind", "unknown")
    return getattr(kind, "value", kind)


def _engine_info(engine) -> dict[str, Any]:
    return {
        "name": getattr(engine, "name", type(engine).__name__),
        "kind": _kind(engine),
        "backend": getattr(engine, "backend_name", None),
        "load_error": getattr(engine, "load_error", None),
    }


def _make_orchestrator(asr_backend: str, nmt_backend: str, use_gtcrn: bool):
    factory = _pipeline("orchestrator").PipelineOrchestrator
    supported = inspect.signature(factory).parameters
    selections = {"asr_backend": asr_backend, "nmt_backend": nmt_backend, "use_gtcrn": use_gtcrn}
    orch = factory(**{name: value for name, value in selections.items() if name in supported})
    if asr_backend == "whisper_turbo" and "asr_backend" in supported and not getattr(orch, "_whisper_asr", None):
        module = _optional_pipeline("asr_whisper")
        if module is not None:
            path = orch.model_dir / "asr" / "whisper-large-v3-turbo"
            whisper = module.WhisperTurboAsrEngine(model_dir=path, cpu_threads=orch.threads["asr"])
            if whisper.available:
                create_session = orch.create_session

                def create_with_whisper(*args, **kwargs):
                    runtime = create_session(*args, **kwargs)
                    runtime.whisper_asr = whisper
                    return runtime

                orch.create_session = create_with_whisper
                orch.eval_backend_note = "The evaluator initializes Whisper for the production stable ASR stage."
            else:
                orch.eval_backend_note = whisper.load_error or "Whisper weights are unavailable."
    return orch


_ENGINE_IDENTIFIERS = {"sensevoice": ("sensevoice", "sense-voice"), "whisper_turbo": ("whisper",),
                       "opus": ("opus",), "hymt": ("hymt", "hy-mt", "hy_mt")}


def _matches_engine(requested: str, identity: str) -> bool:
    return any(alias in identity.casefold() for alias in _ENGINE_IDENTIFIERS[requested])


def _probe_configuration(runtime, asr_backend: str, nmt_backend: str, use_gtcrn: bool) -> dict:
    info = {key: _engine_info(getattr(runtime, key)) for key in ("vad", "asr", "nmt", "frontend")}
    whisper = getattr(runtime, "whisper_asr", None)
    if whisper is not None and whisper.available:
        info["asr_draft"] = info["asr"]
        info["asr"] = {**_engine_info(whisper), "kind": "native"}
    denoiser = getattr(runtime, "denoiser", None)
    actual_gtcrn = denoiser is not None and denoiser.available
    if actual_gtcrn:
        info["gtcrn"] = {"name": denoiser.stats()["engine"], "kind": "native", "load_error": denoiser.load_error}
    info["frontend"]["gtcrn_active"] = actual_gtcrn
    issues = []
    for stage, requested in (("asr", asr_backend), ("nmt", nmt_backend)):
        if requested == "auto":
            continue
        current = info[stage]
        identity = f"{current['name']} {current['backend']}".casefold()
        if current["kind"] != "native" or not _matches_engine(requested, identity):
            issues.append(f"{stage} requested {requested}, active engine is {current['name']} ({current['kind']})")
    if use_gtcrn != actual_gtcrn:
        issues.append(f"GTCRN requested {use_gtcrn}, actual activation is {actual_gtcrn}")
    return {"issues": issues, "active_engines": info}


def _voiced_spans(clip: Clip, pcm: np.ndarray) -> tuple[tuple[float, float], ...]:
    if clip.speech_spans_ms:
        return _merge_spans(clip.speech_spans_ms)
    frame = SR // 50
    power = [_rms(pcm[start:start + frame]) for start in range(0, pcm.size, frame)]
    threshold = max(10 ** (-50 / 20), max(power, default=0) * 10 ** (-32 / 20))
    spans = [(20.0 * index, min(20.0 * (index + 1), pcm.size * 1_000 / SR))
             for index, rms in enumerate(power) if rms >= threshold]
    return _merge_spans(spans)


def _merge_spans(spans: Iterable[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def _speech_coverage(reference, observed, padding_ms: float) -> tuple[float, float]:
    confirmed = _merge_spans((start - padding_ms, end - padding_ms) for start, end in observed)
    detected = sum(max(0, min(end, right) - max(start, left))
                   for start, end in reference for left, right in confirmed)
    duration = sum(end - start for start, end in reference)
    return detected, duration


def _reference_matches(ref: Sequence[str], hyp: Sequence[str]) -> int:
    previous = [(index, 0) for index in range(len(hyp) + 1)]
    for row, expected in enumerate(ref, 1):
        current = [(row, 0)]
        for column, actual in enumerate(hyp, 1):
            same = expected == actual
            substitution, matches = previous[column - 1]
            current.append(min(
                (previous[column][0] + 1, previous[column][1]),
                (current[-1][0] + 1, current[-1][1]),
                (substitution + (not same), matches - same),
            ))
        previous = current
    return -previous[-1][1]


def _source_metrics(lang: str, ref: str, hyp: str) -> dict:
    tokenizer = {"zh": _character_tokens, "en": _word_tokens, "mixed": _mixed_tokens}[lang]
    reference, hypothesis = tokenizer(ref), tokenizer(hyp)
    errors = _distance(reference, hypothesis)
    result = {
        {"zh": "zh_cer", "en": "en_wer", "mixed": "mixed_mer"}[lang]: errors / max(1, len(reference)),
        "asr_ref_tokens": len(reference), "asr_edit_errors": errors,
        "content_recall": _reference_matches(reference, hypothesis) / max(len(reference), 1),
    }
    if lang == "zh":
        itn_ref = tokenizer(_ZH_NUMBER.sub(_arabic_number, _normalized(ref)))
        itn_hyp = tokenizer(_ZH_NUMBER.sub(_arabic_number, _normalized(hyp)))
        itn_errors = _distance(itn_ref, itn_hyp)
        result.update(
            zh_cer_itn=itn_errors / max(len(itn_ref), 1), itn_ref_tokens=len(itn_ref), itn_edit_errors=itn_errors,
        )
    return result


def _engine_glossary(clip: Clip) -> list[dict]:
    source_language = clip.language if clip.language != "mixed" else _dominant_language(clip.reference)
    return [{"src": source, "tgt": target, "src_lang": source_language}
            for source, target in clip.glossary.items()]


def _transcript(rows: list[dict], field: str, lang_field: str) -> str:
    text = ""
    for row in rows:
        piece = row.get(field, "").strip()
        if piece:
            separator = "" if row.get(lang_field) == "zh" else " "
            text = text + (separator if text else "") + piece
    return text


def _translation_metrics(reference: str | None, hypothesis: str) -> dict:
    return {
        "chrf2": chrf2(reference, hypothesis) if reference else None,
        "bleu4": bleu4(reference, hypothesis) if reference else None,
        "completeness_ratio": completeness_ratio(reference, hypothesis) if reference else None,
    }


def _clip_result(clip: Clip, streamed: StreamResult, reference_spans, profile: str | None,
                 measured_snr_db: float | None) -> dict:
    hypothesis = _transcript(streamed.segments, "source_text", "source_lang")
    matching_target = [
        row for row in streamed.segments if row.get("target_lang") in (None, clip.target_language)
    ]
    translated = _transcript(matching_target, "translated_text", "target_lang")
    detected_ms, expected_ms = _speech_coverage(reference_spans, streamed.finals, streamed.padding_ms)
    alignment = _source_metrics(clip.language, clip.reference, hypothesis)
    correct, expected = _glossary_counts(clip.reference, translated, clip.glossary)
    translation_ref = clip.translation
    return {
        "id": clip.id, "domain": clip.domain, "dataset": clip.dataset, "lang": clip.language,
        "target_lang": clip.target_language, "noise_profile": profile, "measured_snr_db": measured_snr_db,
        "ref": clip.reference, "hyp": hypothesis,
        "ref_translation": translation_ref, "translated": translated,
        **alignment,
        "speech_detected": bool(expected_ms and detected_ms >= min(100.0, expected_ms * 0.4)),
        "speech_overlap_ms": detected_ms, "ref_speech_ms": expected_ms,
        "stable_segments": len(streamed.segments),
        "empty_asr_endpoint_count": max(0, len(streamed.finals) - len(streamed.segments)),
        "asr_kinds": sorted({row.get("asr_kind", "unknown") for row in streamed.segments}),
        "asr_text_sources": sorted({row.get("text_source", "unknown") for row in streamed.segments}),
        "nmt_kinds": sorted({row.get("nmt_kind", "unknown") for row in matching_target}),
        "nmt_calls_by_engine": streamed.nmt_calls,
        "rtf": streamed.elapsed_s / streamed.input_duration_s,
        **_translation_metrics(translation_ref, translated),
        "glossary_correct": correct, "glossary_expected": expected,
        "glossary_compliance_rate": correct / expected if expected else None,
        "gtcrn_successes": streamed.gtcrn_successes, "gtcrn_failures": streamed.gtcrn_failures,
    }


def _average(rows: list[dict], field: str) -> float | None:
    values = [row[field] for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def _percent(fraction: float | None) -> float | None:
    return None if fraction is None else fraction * 100


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _aggregate(rows: list[dict]) -> dict:
    stats = {"clip_count": len(rows)}
    for language, key in (("zh", "zh_cer"), ("en", "en_wer"), ("mixed", "mixed_mer")):
        selected = [row for row in rows if row["lang"] == language]
        error_rate = _ratio(sum(row["asr_edit_errors"] for row in selected), sum(row["asr_ref_tokens"] for row in selected))
        stats[key + "_pct"] = _percent(error_rate)
        stats[language + "_clip_count"] = len(selected)
        if language == "zh":
            normalized = _ratio(
                sum(row["itn_edit_errors"] for row in selected), sum(row["itn_ref_tokens"] for row in selected),
            )
            stats["zh_cer_itn_pct"] = _percent(normalized)
    glossary = _ratio(sum(row["glossary_correct"] for row in rows), sum(row["glossary_expected"] for row in rows))
    stats.update(
        speech_recall_pct=_percent(_average(rows, "speech_detected")),
        speech_coverage_pct=_percent(_ratio(sum(row["speech_overlap_ms"] for row in rows), sum(row["ref_speech_ms"] for row in rows))),
        content_recall_pct=_percent(_average(rows, "content_recall")),
        translation_ref_count=sum(row["ref_translation"] is not None for row in rows),
        chrf2=_average(rows, "chrf2"), bleu4=_average(rows, "bleu4"),
        completeness_ratio=_average(rows, "completeness_ratio"),
        glossary_compliance_rate_pct=_percent(glossary), mean_rtf=_average(rows, "rtf"),
    )
    return stats


def _summarize(rows: list[dict]) -> dict:
    report = _aggregate(rows)
    for field, name in (("lang", "by_language"), ("domain", "by_domain"), ("noise_profile", "by_noise_profile")):
        groups: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row[field] is not None:
                groups[row[field]].append(row)
        report[name] = {group: _aggregate(group_rows) for group, group_rows in groups.items()}
    return report


def _noise_case(name: str, pcm: np.ndarray, streamed: StreamResult) -> dict:
    starts, finals = len(streamed.starts), len(streamed.finals)
    stable = [segment["source_text"].strip() for segment in streamed.segments if segment["source_text"].strip()]
    return {
        "scenario": name, "duration_s": pcm.size / SR, "human_speech_s": 0,
        "vad_starts": starts, "finalized_endpoints": finals,
        "false_triggers": max(starts, finals), "stable_hallucinated_chars": sum(len(_character_tokens(text)) for text in stable),
        "hallucinated_texts": stable, "draft_caption_count": len(streamed.draft_text),
        "draft_hallucinated_chars": sum(len(_character_tokens(text)) for text in streamed.draft_text),
        "attenuation_db": streamed.noise_attenuation_db,
        "gtcrn_successes": streamed.gtcrn_successes, "gtcrn_failures": streamed.gtcrn_failures,
        "nmt_calls_by_engine": streamed.nmt_calls,
    }


def _noise_summary(cases: list[dict]) -> dict:
    duration = sum(case["duration_s"] for case in cases)
    triggers = sum(case["false_triggers"] for case in cases)
    characters = sum(case["stable_hallucinated_chars"] for case in cases)
    rejected = sum(not (case["false_triggers"] or case["stable_hallucinated_chars"] or case["draft_caption_count"])
                   for case in cases)
    return {
        "total_scenarios": len(cases), "duration_s": duration,
        "total_false_triggers": triggers, "total_hallucinated_chars": characters,
        "noise_rejection_rate_pct": _percent(_ratio(rejected, len(cases))),
        "false_triggers_per_min": _ratio(triggers * 60, duration),
        "hallucinated_chars_per_min": _ratio(characters * 60, duration),
        "scenarios": cases,
    }


def quality_gates(summaries: Mapping[str, dict], noise: Mapping[str, Any], *,
                  native_asr: bool = True, dataset_complete: bool = True) -> dict:
    checks = {}

    def check(name, value, limit, comparison):
        passed = None if value is None else (value >= limit if comparison == ">=" else value <= limit)
        checks[name] = {
            "value": value, "limit": limit, "comparison": comparison,
            "status": "not_evaluated" if passed is None else ("pass" if passed else "fail"),
        }

    clean = summaries.get("clean", {})
    extreme = summaries.get("snr_3db", {})
    check("native_asr", 1 if native_asr else None, 1, ">=")
    check("dataset_complete", 1 if dataset_complete else None, 1, ">=")
    check("noise_rejection_pct", noise.get("noise_rejection_rate_pct"), 80, ">=")
    check("false_triggers_per_min", noise.get("false_triggers_per_min"), 3, "<=")
    check("hallucinated_chars_per_min", noise.get("hallucinated_chars_per_min"), 0, "<=")
    check("clean_speech_recall_pct", clean.get("speech_recall_pct"), 90, ">=")
    check("clean_content_recall_pct", clean.get("content_recall_pct"), 60, ">=")
    check("snr_3db_speech_recall_pct", extreme.get("speech_recall_pct"), 75, ">=")
    check("snr_3db_content_recall_pct", extreme.get("content_recall_pct"), 40, ">=")
    clean_recall, extreme_recall = clean.get("speech_recall_pct"), extreme.get("speech_recall_pct")
    drop = None if clean_recall is None or extreme_recall is None else clean_recall - extreme_recall
    check("speech_recall_drop_pp", drop, 20, "<=")
    if "clean_detected_lost_pct" in extreme:
        check("paired_clean_detections_lost_pct", extreme["clean_detected_lost_pct"], 20, "<=")
    for group_type in ("by_language", "by_domain"):
        for group, clean_slice in clean.get(group_type, {}).items():
            if clean_slice["clip_count"] < 2:
                continue
            extreme_slice = extreme.get(group_type, {}).get(group, {})
            prefix = f"{group_type}.{group}"
            check(f"{prefix}.clean_recall_pct", clean_slice.get("speech_recall_pct"), 80, ">=")
            check(f"{prefix}.snr_3db_recall_pct", extreme_slice.get("speech_recall_pct"), 65, ">=")
            check(f"{prefix}.snr_3db_content_recall_pct", extreme_slice.get("content_recall_pct"), 35, ">=")
    outcomes = {check["status"] for check in checks.values()}
    if not native_asr or not dataset_complete or "snr_3db" not in summaries:
        status = "not_evaluated"
    else:
        status = "fail" if "fail" in outcomes else ("not_evaluated" if "not_evaluated" in outcomes else "pass")
    return {"status": status, "checks": checks}


def _skipped(reason: str) -> dict:
    return {"status": "skipped", "reason": reason}


def _measure_pair(baseline: Callable, optimized: Callable, verify: Callable, workload: dict,
                  *, repeats: int = 5) -> dict:
    verify(baseline(), optimized())
    timings = {"baseline": [], "optimized": []}
    functions = (("baseline", baseline), ("optimized", optimized))
    for trial in range(repeats):
        outputs = {}
        for key, function in (functions if trial % 2 == 0 else functions[::-1]):
            start = perf_counter()
            output = function()
            timings[key].append((perf_counter() - start) * 1_000)
            outputs[key] = output
        verify(outputs["baseline"], outputs["optimized"])
    medians = {key: median(series) for key, series in timings.items()}
    return {
        "status": "ok", "output_equivalent": True, "workload": workload, "repeats": repeats,
        "baseline_ms": medians["baseline"], "optimized_ms": medians["optimized"],
        "baseline_ms_range": [min(timings["baseline"]), max(timings["baseline"])],
        "optimized_ms_range": [min(timings["optimized"]), max(timings["optimized"])],
        "speedup": medians["baseline"] / medians["optimized"],
    }


def _equals(baseline, optimized):
    if baseline != optimized:
        raise AssertionError("Baseline and optimized operator outputs differ")


def _bench_ring(circular, rng: np.random.Generator) -> dict:
    frames = rng.standard_normal((2_000, 512)).astype(np.float32)
    capacity = 480_000
    ring = circular(capacity_samples=capacity)

    def concatenate():
        buffer = np.array([], dtype=np.float32)
        for frame in frames:
            buffer = np.concatenate((buffer, frame))[-capacity:]
        return buffer.copy(), frames.size

    def push_ring():
        ring.clear()
        for frame in frames:
            ring.push(frame)
        return ring.snapshot(), ring.total_samples

    def verify(baseline, optimized):
        np.testing.assert_array_equal(baseline[0], optimized[0])
        _equals(baseline[1], optimized[1])

    return _measure_pair(concatenate, push_ring, verify, {
        "frames": len(frames), "frame_samples": len(frames[0]), "capacity_samples": capacity,
        "includes_final_snapshot": True,
    })


def _linear_match(terms: Sequence[str], text: str) -> list[tuple[int, int, str]]:
    matches = []
    for term in terms:
        start = text.find(term)
        while start != -1:
            matches.append((start, start + len(term), term))
            start = text.find(term, start + 1)
    accepted = []
    cursor = 0
    for start, end, term in sorted(matches, key=lambda match: (match[0], match[0] - match[1])):
        if start >= cursor:
            accepted.append((start, end, term))
            cursor = end
    return accepted


def _bench_match(matcher_type) -> dict:
    terms = [f"cluster-{number:04d}" for number in range(980)]
    terms += [f"cluster-{number:04d}-production" for number in range(20)]
    texts = [f"Update cluster-{index:04d}-production, then query cluster-{index * 6:04d}. "
             f"负责人复核 cluster-{index:04d} and publish the minutes." for index in range(120)]
    matcher = matcher_type(terms, case_sensitive=True)

    def scan_linear():
        return [_linear_match(terms, text) for text in texts]

    def scan_aho():
        return [[(match.start, match.end, match.pattern) for match in matcher.find_longest_non_overlapping(text)]
                for text in texts]

    return _measure_pair(scan_linear, scan_aho, _equals, {
        "terms": len(terms), "texts": len(texts), "backend": matcher.backend, "includes_dictionary_build": False,
    })


def _bench_clustering(rng: np.random.Generator) -> dict:
    centroids = rng.standard_normal((8, 192)).astype(np.float32)
    samples = rng.standard_normal((180, 192)).astype(np.float32)
    for matrix in (centroids, samples):
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    python_centroids, python_samples = centroids.tolist(), samples.tolist()

    def score_loop():
        return np.array([[sum(x * y for x, y in zip(sample, center)) for center in python_centroids]
                         for sample in python_samples])

    def score_vectorized():
        return np.array([centroids @ sample for sample in samples])

    def verify(before, after):
        np.testing.assert_allclose(before, after, rtol=1e-4, atol=1e-6)
        np.testing.assert_array_equal(np.argmax(before, axis=1), np.argmax(after, axis=1))

    return _measure_pair(score_loop, score_vectorized, verify, {
        "embeddings": len(samples), "centroids": len(centroids), "dimensions": len(samples[0]),
        "scope": "Fixed-centroid cosine scores and nearest-cluster decisions",
    })


def _bench_dsp(frontend_type, rng: np.random.Generator) -> dict:
    frames = rng.normal(0, 0.04, (60, 512)).astype(np.float32)
    output = np.empty_like(frames)
    frontend = frontend_type(frame_n=512)
    sections = [] if frontend._sos is None else frontend._sos.tolist()

    def dsp_loop():
        states = [[0.0, 0.0] for _ in sections]
        noise = None
        for index, frame in enumerate(frames):
            if sections:
                values = []
                for sample in frame:
                    value = float(sample)
                    for section, (b0, b1, b2, _, a1, a2) in enumerate(sections):
                        first, second = states[section]
                        filtered = b0 * value + first
                        states[section] = [b1 * value - a1 * filtered + second, b2 * value - a2 * filtered]
                        value = filtered
                    values.append(value)
            else:
                offset = float(np.mean(frame))
                values = [float(sample) - offset for sample in frame]
            spectral = np.fft.rfft(np.asarray(values, dtype=np.float32))
            power = [float(value) for value in spectral.real * spectral.real + spectral.imag * spectral.imag]
            if noise is None:
                noise = power.copy()
            elif index % 3 == 2:
                for k, (previous, current) in enumerate(zip(noise, power)):
                    alpha = frontend.noise_alpha_down if current < previous else frontend.noise_alpha_up
                    noise[k] = (1 - alpha) * previous + alpha * current
            masked = [
                value * min(1.0, max(frontend.gain_floor,
                                      max(0.0, current - frontend.over_subtraction * floor) / (current + 1e-10)))
                for value, current, floor in zip(spectral, power, noise)
            ]
            output[index] = np.fft.irfft(masked, n=512)
        return output.copy()

    def dsp_into():
        frontend.reset()
        for index, frame in enumerate(frames):
            frontend.process_into(frame, output[index], is_speech=index % 3 != 2)
        return output.copy()

    def verify(before, after):
        np.testing.assert_allclose(before, after, rtol=5e-4, atol=1e-5)

    return _measure_pair(dsp_loop, dsp_into, verify, {
        "frames": len(frames), "frame_samples": len(frames[0]),
        "scope": "Same high-pass, FFT and per-bin Wiener math. Both return an owned output.",
        "high_pass": "stateful second-order Butterworth" if sections else "mean subtraction",
        "allocation_scope": "Caller output is preallocated. FFT and filter temporaries may still allocate.",
    })


def _enum_value(value):
    return getattr(value, "value", value)


def _bench_tm(engine) -> dict:
    phrases = (("Please review the schedule before the meeting.", "en", "zh"),
               ("请在下周之前确认设备清单。", "zh", "en"))
    cache = _pipeline("nmt").TranslationMemoryCache()
    available = []
    for text, source, target in phrases:
        result = engine.translate(text, src_lang=source, tgt_lang=target, use_tm=False,
                                  use_glossary=False, beam_size=1, cache_result=False)
        if _enum_value(result.kind) == "native" and _enum_value(result.source) == "model" and result.text.strip():
            available.append((text, source, target))
            cache.put(text, result.text, source, target, origin="human")
    if not available:
        return _skipped("No verified nonempty native NMT direction was available")

    def infer():
        results = [
            engine.translate(text, src_lang=source, tgt_lang=target, use_tm=False,
                             use_glossary=False, beam_size=1, cache_result=False)
            for text, source, target in available
        ]
        return [(translation.text, _enum_value(translation.kind), _enum_value(translation.source))
                for translation in results]

    def lookup():
        return [cache.lookup(text, source, target) for text, source, target in available]

    def verify(before, after):
        if any(kind != "native" or source != "model" or not text for text, kind, source in before):
            raise AssertionError("Uncached NMT did not perform native inference")
        if any(hit is None or not hit.exact for hit in after):
            raise AssertionError("TM did not return an exact hit")
        _equals([text for text, *_ in before], [hit.text for hit in after])

    return _measure_pair(infer, lookup, verify, {
        "phrases": len(available), "directions": [f"{source}-{target}" for _, source, target in available],
        "includes_native_startup": False, "includes_cache_build": False,
        "scope": "Native translation versus preseeded exact cache lookup",
    })


def operator_microbenchmarks(nmt_engine, *, seed: int = 42) -> dict:
    operators = _optional_pipeline("operators")
    rng = np.random.default_rng(seed)
    runs = {
        "circular_audio_ring_buffer": ("CircularAudioRingBuffer", lambda cls: _bench_ring(cls, rng)),
        "aho_corasick_matcher": ("AhoCorasickMatcher", _bench_match),
        "vectorized_speaker_clustering": (None, lambda _: _bench_clustering(rng)),
        "zero_alloc_dsp_frontend": ("ZeroAllocSpectralFrontend", lambda cls: _bench_dsp(cls, rng)),
        "tm_exact_vs_native_nmt": (None, lambda _: _bench_tm(nmt_engine)),
    }
    report = {}
    for name, (symbol, measure) in runs.items():
        implementation = getattr(operators, symbol, None) if symbol else None
        if symbol and implementation is None:
            report[name] = _skipped(f"{symbol} is unavailable")
            continue
        try:
            report[name] = measure(implementation)
        except Exception as error:
            report[name] = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
    return report


_GLOSSARY_PROBES = (
    ("Please verify the Red Cedar service and the queue.", "en", "zh", {"Red Cedar": "赤杉服务", "queue": "任务队列"}),
    ("先核对蓝湾协议，再更新故障手册。", "zh", "en", {"蓝湾协议": "Blue Bay Protocol", "故障手册": "incident playbook"}),
    ("Maple Fleet reads telemetry from Maple Fleet.", "en", "zh", {"Maple Fleet": "枫行车队"}),
    ("请确认晨星芯片的校准结果。", "zh", "en", {"晨星芯片": "Morning Star chip", "校准": "calibration"}),
)


def _glossary_probes(engine) -> dict:
    entries = [
        {"src": term, "tgt": translation, "src_lang": source}
        for _, source, _, terms in _GLOSSARY_PROBES for term, translation in terms.items()
    ]
    engine.update_glossary(entries)
    cases = []
    for reference, source, target, terms in _GLOSSARY_PROBES:
        predicted = engine.translate(reference, src_lang=source, tgt_lang=target,
                                     use_tm=False, use_glossary=True, beam_size=4, cache_result=False)
        correct, expected = _glossary_counts(reference, predicted.text, terms)
        cases.append({
            "source_lang": source, "target_lang": target, "source_text": reference,
            "translated_text": predicted.text, "expected_terms": terms,
            "correct": correct, "expected": expected, "engine_kind": _enum_value(predicted.kind),
        })
    engine.update_glossary([])
    return {
        "glossary_compliance_rate_pct": _percent(_ratio(
            sum(case["correct"] for case in cases), sum(case["expected"] for case in cases),
        )),
        "cases": cases,
    }


def _nmt_reference_pass(engine, clips: list[Clip]) -> dict:
    cases = []
    try:
        for clip in clips:
            if not clip.translation:
                continue
            engine.update_glossary(_engine_glossary(clip))
            source = clip.language if clip.language != "mixed" else _dominant_language(clip.reference)
            output = engine.translate(clip.reference, src_lang=source, tgt_lang=clip.target_language,
                                      use_tm=False, use_glossary=True, beam_size=4, cache_result=False)
            correct, expected = _glossary_counts(clip.reference, output.text, clip.glossary)
            cases.append({
                "id": clip.id, "domain": clip.domain, "lang": clip.language,
                "engine_kind": _enum_value(output.kind), "ref_translation": clip.translation,
                "translated": output.text, **_translation_metrics(clip.translation, output.text),
                "glossary_correct": correct, "glossary_expected": expected,
            })
    finally:
        engine.update_glossary([])
    return {
        "clip_count": len(cases), "cases": cases,
        **{key: _average(cases, key) for key in ("chrf2", "bleu4", "completeness_ratio")},
        "glossary_compliance_rate_pct": _percent(_ratio(
            sum(case["glossary_correct"] for case in cases), sum(case["glossary_expected"] for case in cases),
        )),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(
    label: str = "baseline",
    out_json: Path | None = None,
    *,
    out_md: Path | None = None,
    manifest_path: Path = MANIFEST_PATH,
    asr_backend: str = "auto",
    nmt_backend: str = "auto",
    use_gtcrn: bool = False,
    skip_3db: bool = False,
    seed: int = 42,
) -> dict:
    clips = load_manifest(manifest_path)
    orch = _make_orchestrator(asr_backend, nmt_backend, use_gtcrn)
    probe = orch.create_session()
    try:
        configured = _probe_configuration(probe, asr_backend, nmt_backend, use_gtcrn)
        requested = {"asr_backend": asr_backend, "nmt_backend": nmt_backend, "use_gtcrn": use_gtcrn}
        errors = []
        details = {condition: [] for condition in SNR_LEVELS if condition != "snr_3db" or not skip_3db}
        report = {
            "schema_version": 2, "label": label, "generated_at": datetime.now(timezone.utc).isoformat(),
            "requested": requested, "engines": configured["active_engines"], "configuration_issues": configured["issues"],
            "configuration_note": getattr(orch, "eval_backend_note", None),
            "dataset": {
                "manifest": str(manifest_path), "sha256": _sha256(manifest_path), "clip_count": len(clips),
                "translation_ref_count": sum(clip.translation is not None for clip in clips),
                "language_counts": dict(Counter(clip.language for clip in clips)),
                "domain_counts": dict(Counter(clip.domain for clip in clips)), "audio_sha256": {},
            },
            "protocol": {
                "seed": seed, "sampling_rate_hz": SR, "chunk_samples": _pipeline("contracts").FRAME_N,
                "snr_db": {condition: SNR_LEVELS[condition] for condition in details},
                "skip_3db": skip_3db,
                "speech_recall": "Share of clips with a finalized VAD interval overlapping at least "
                                 "min(100 ms, 40% of voiced reference duration).",
                "speech_reference": "Manifest speech timestamps, otherwise a fixed energy mask on the clean waveform.",
                "content_recall": "Reference token matches in minimum-cost edit alignment, averaged by clip.",
                "noise_rejection": "Share of scenarios without VAD onset, finalized endpoint, or visible captions.",
                "hallucinated_chars": "Alphanumeric characters in stable captions. Draft counts are reported separately.",
                "translation_quality": "End-to-end against annotated target-language text, including empty outputs.",
                "chrf2": "Character orders 1–6, beta 2, case-sensitive, whitespace excluded, effective order.",
                "bleu4": "Mean sentence BLEU, case-sensitive mixed Han/Latin tokenization, effective order and exponential smoothing.",
            },
            "input_errors": errors, "details": details,
        }
        if configured["issues"]:
            report.update(
                status="unavailable", noise_stress=_noise_summary([]), summary={},
                quality_gate={"status": "not_evaluated", "checks": {}},
                glossary_probes=_skipped("Requested engine configuration is unavailable"), operator_microbenchmarks={},
                nmt_on_reference=_skipped("Requested engine configuration is unavailable"),
            )
            _write_reports(report, out_json, out_md)
            return report

        noises = generate_noise_scenarios(seed=seed)
        noise_cases = [_noise_case(name, pcm, stream_audio(orch, pcm, observe_noise=True))
                       for name, pcm in noises.items()]
        loaded = 0
        for index, clip in enumerate(sorted(clips, key=lambda sample: (sample.language, sample.domain, sample.id))):
            try:
                speech = read_wav_16k(clip.path)
                if not np.isfinite(speech).all() or not _rms(speech):
                    raise ValueError("Clip has no finite speech energy")
                reference_spans = _voiced_spans(clip, speech)
                if not reference_spans or reference_spans[-1][1] > speech.size * 1_000 / SR + 1.0:
                    raise ValueError("Reference has no valid in-clip speech timestamps")
                report["dataset"]["audio_sha256"][clip.id] = _sha256(clip.path)
            except (OSError, EOFError, ValueError, wave.Error) as error:
                errors.append({"id": clip.id, "path": str(clip.path), "reason": str(error)})
                continue
            loaded += 1
            profile = MIX_PROFILES[(index + seed) % len(MIX_PROFILES)]
            background = np.roll(noises[profile], (index * 7_919 + seed) % len(noises[profile]))
            for condition, rows in details.items():
                snr_db = SNR_LEVELS[condition]
                if snr_db is None:
                    pcm, actual_db = speech, None
                else:
                    reference_component, noise_component = _mix_components(speech, background, snr_db)
                    pcm = (reference_component + noise_component).astype(np.float32)
                    actual_db = 20 * math.log10(_rms(reference_component) / _rms(noise_component))
                result = stream_audio(orch, pcm, glossary=_engine_glossary(clip))
                rows.append(_clip_result(clip, result, reference_spans, profile if snr_db is not None else None, actual_db))

        summary = {condition: _summarize(rows) for condition, rows in details.items()}
        if "snr_3db" in details:
            clean_detections = {row["id"] for row in details["clean"] if row["speech_detected"]}
            extreme_detections = {row["id"] for row in details["snr_3db"] if row["speech_detected"]}
            summary["snr_3db"]["clean_detected_lost_pct"] = _percent(_ratio(
                len(clean_detections - extreme_detections), len(clean_detections),
            ))
        native_asr = configured["active_engines"]["asr"]["kind"] == "native" and all(
            all(kind == "native" for kind in row["asr_kinds"])
            for rows in details.values() for row in rows
        )
        noise_summary = _noise_summary(noise_cases)
        gate = quality_gates(summary, noise_summary, native_asr=native_asr, dataset_complete=bool(loaded) and not errors)
        streaming_cases = [*noise_cases, *(row for rows in details.values() for row in rows)]
        nmt_calls = Counter()
        for row in streaming_cases:
            nmt_calls.update(row["nmt_calls_by_engine"] or {})
        report["engines"]["nmt"]["observed_streaming_calls"] = dict(nmt_calls)
        if nmt_backend != "auto" and any(not _matches_engine(nmt_backend, actual) for actual in nmt_calls):
            gate["status"] = "not_evaluated"
            report["configuration_issues"].append(f"Requested {nmt_backend} fell back during streaming")
        if use_gtcrn:
            successes = sum(row["gtcrn_successes"] or 0 for row in streaming_cases)
            failures = sum(row["gtcrn_failures"] or 0 for row in streaming_cases)
            gtcrn_usage = {"successful_chunks_or_utterances": successes, "failures": failures}
            if successes == 0 or failures:
                gate["status"] = "fail" if successes and gate["status"] != "not_evaluated" else "not_evaluated"
                report["configuration_issues"].append("GTCRN did not process all inputs successfully")
            gate["gtcrn_usage"] = gtcrn_usage
        report.update(
            status="completed" if loaded and not errors else "incomplete",
            noise_stress=noise_summary, summary=summary,
            quality_gate=gate, nmt_on_reference=_nmt_reference_pass(probe.nmt, clips),
            glossary_probes=_glossary_probes(probe.nmt),
            operator_microbenchmarks=operator_microbenchmarks(probe.nmt, seed=seed),
        )
        report["dataset"]["loaded_clip_count"] = loaded
    finally:
        orch.remove_session(probe.session_id)
    _write_reports(report, out_json, out_md)
    return report


def _cell(value: Any) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(headers, rows) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(_cell(value) for value in row) + " |" for row in rows)
    return lines


def render_markdown(report: dict) -> str:
    dataset = report["dataset"]
    gate = report["quality_gate"]
    lines = [
        f"# Streaming evaluation v2 · {_cell(report['label'])}", "",
        f"Run status **{report['status']}**. Quality gate **{gate['status']}**.", "",
        f"Manifest clips **{dataset['clip_count']}**. Bilingual references **{dataset['translation_ref_count']}**.", "",
    ]
    lines += _table(("Stage", "Engine", "Kind"), (
        (stage, info["name"], info["kind"]) for stage, info in report["engines"].items()
    ))
    for issue in report["configuration_issues"]:
        lines.append(f"- {_cell(issue)}")
    if report["configuration_note"]:
        lines.append(f"- {_cell(report['configuration_note'])}")
    for error in report["input_errors"]:
        lines.append(f"- Input {_cell(error['id'])} unavailable: {_cell(error['reason'])}")
    lines += ["", "## Speech and translation", ""]
    speech_columns = (
        "clip_count", "zh_cer_pct", "zh_cer_itn_pct", "en_wer_pct", "mixed_mer_pct",
        "speech_recall_pct", "content_recall_pct", "chrf2", "bleu4", "completeness_ratio", "glossary_compliance_rate_pct",
    )
    lines += _table(
        ("Condition / slice", "Clips", "Strict CER %", "ITN CER %", "WER %", "MER %",
         "Speech recall %", "Content recall %", "chrF2", "BLEU-4", "Completeness", "Glossary %"),
        (
            (f"{condition}{suffix}", *(values.get(key) for key in speech_columns))
            for condition, summary in report["summary"].items()
            for suffix, values in [
                ("", summary),
                *((f" · {group_kind}: {group}", stats)
                  for group_kind in ("by_language", "by_domain", "by_noise_profile")
                  for group, stats in summary[group_kind].items()),
            ]
        ),
    )
    nmt = report["nmt_on_reference"]
    lines += ["", "## NMT on reference transcripts", ""]
    lines += _table(("Clips", "chrF2", "BLEU-4", "Completeness", "Glossary %"), (
        (nmt.get("clip_count"), nmt.get("chrf2"), nmt.get("bleu4"), nmt.get("completeness_ratio"),
         nmt.get("glossary_compliance_rate_pct")),
    ))
    noise = report["noise_stress"]
    lines += [
        "", "## Pure noise", "",
        f"NRR **{_cell(noise['noise_rejection_rate_pct'])}%**. "
        f"False triggers/min **{_cell(noise['false_triggers_per_min'])}**. "
        f"Stable hallucinated chars/min **{_cell(noise['hallucinated_chars_per_min'])}**.", "",
    ]
    lines += _table(("Scenario", "Seconds", "Triggers", "Stable characters", "Draft captions", "Attenuation dB"), (
        (case["scenario"], case["duration_s"], case["false_triggers"], case["stable_hallucinated_chars"],
         case["draft_caption_count"], case["attenuation_db"]) for case in noise["scenarios"]
    ))
    lines += ["", "## Quality gate", ""]
    lines += _table(("Check", "Value", "Criterion", "Status"), (
        (name, check["value"], f"{check['comparison']} {check['limit']}", check["status"])
        for name, check in gate["checks"].items()
    ))
    lines += ["", "## Operator microbenchmarks", ""]
    lines += _table(("Operator", "Status", "Baseline ms", "Optimized ms", "Speedup ×", "Reason"), (
        (name, result["status"], result.get("baseline_ms"), result.get("optimized_ms"),
         result.get("speedup"), result.get("reason")) for name, result in report["operator_microbenchmarks"].items()
    ))
    probes = report["glossary_probes"]
    lines += [
        "", f"Independent glossary probe compliance **{_cell(probes.get('glossary_compliance_rate_pct'))}%**.", "",
        "Operator rows compare median warmed workloads. JSON includes repeat ranges and verified output equivalence.", "",
    ]
    return "\n".join(lines)


def _write_reports(report: dict, out_json: Path | None, out_md: Path | None) -> None:
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown(report), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--out", type=Path, help="Write JSON to this path")
    parser.add_argument("--md", type=Path, help="Write Markdown to this path")
    parser.add_argument("--asr-backend", choices=("sensevoice", "whisper_turbo", "auto"), default="auto")
    parser.add_argument("--nmt-backend", choices=("opus", "hymt", "auto"), default="auto")
    parser.add_argument("--use-gtcrn", choices=("true", "false"), default="false")
    parser.add_argument("--skip-3db", action="store_true", help="Skip extreme SNR. The full gate stays unevaluated.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=42, help="Deterministic noise and operator seed")
    parser.add_argument("--report-only", action="store_true", help="Emit the report without requiring a passing gate")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.out is not None and args.md is not None and args.out.resolve() == args.md.resolve():
        parser.error("--out and --md must have different paths")
    try:
        report = evaluate(
            args.label, args.out, out_md=args.md, manifest_path=args.manifest,
            asr_backend=args.asr_backend, nmt_backend=args.nmt_backend, use_gtcrn=args.use_gtcrn == "true",
            skip_3db=args.skip_3db, seed=args.seed,
        )
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.exit(2, f"Streaming evaluation: {error}\n")
    if args.out is None and args.md is None:
        print(render_markdown(report))
    else:
        print(f"{report['label']}: {report['status']}, quality gate {report['quality_gate']['status']}")
    if report["status"] == "unavailable":
        return 2
    return int(not args.report_only and report["quality_gate"]["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
