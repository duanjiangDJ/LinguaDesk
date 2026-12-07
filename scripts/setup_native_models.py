"""Download, convert, and operator-optimize real open-source offline models.

Models installed into `<repo>/models/`:
1. VAD:     Silero VAD v5 ONNX (`models/vad/silero_vad.onnx`)
2. Speaker: 3D-Speaker CAM++ ONNX + INT8 dynamic quantized (`models/diarization/campplus_fp32.onnx`, `campplus_int8.onnx`)
3. ASR:     SenseVoiceSmall INT8 ONNX (`models/asr/sensevoice-int8/model.int8.onnx` + `tokens.txt`)
4. NMT:     Helsinki-NLP opus-mt-zh-en & opus-mt-en-zh -> CTranslate2 INT8 (`models/nmt/opus-mt-*-ct2-int8/`)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def curl_download(urls: list[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000:
        print(f"[skip] already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for url in urls:
        print(f"[download] {url} -> {dest.name}", flush=True)
        res = subprocess.run(
            ["curl.exe", "-L", "--fail", "--connect-timeout", "15", "--max-time", "300", "-sS", "-o", str(tmp), url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 10_000:
            tmp.replace(dest)
            print(f"[ok] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return dest
        print(f"[warn] curl failed ({res.returncode}): {res.stderr.strip()}", flush=True)
        tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {dest.name}")


def setup_silero_vad() -> None:
    curl_download(
        ["https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"],
        MODELS / "vad" / "silero_vad.onnx",
    )


def setup_campplus_speaker() -> None:
    fp32_path = MODELS / "diarization" / "campplus_fp32.onnx"
    int8_path = MODELS / "diarization" / "campplus_int8.onnx"
    curl_download(
        [
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        ],
        fp32_path,
    )
    if not int8_path.is_file():
        print(f"[optimize] Quantizing CAM++ FP32 -> INT8 dynamic operators...", flush=True)
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            print(
                f"[ok] CAM++ INT8: {fp32_path.stat().st_size/1e6:.1f} MB -> {int8_path.stat().st_size/1e6:.1f} MB",
                flush=True,
            )
        except Exception as e:
            print(f"[warn] CAM++ INT8 quantization skipped ({e})", flush=True)


def setup_sensevoice_int8() -> None:
    target_dir = MODELS / "asr" / "sensevoice-int8"
    curl_download(
        [
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
        ],
        target_dir / "model.int8.onnx",
    )
    curl_download(
        [
            "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
        ],
        target_dir / "tokens.txt",
    )


def setup_opus_mt_ct2(direction: str, hf_repo: str) -> None:
    out_dir = MODELS / "nmt" / f"opus-mt-{direction}-ct2-int8"
    if (out_dir / "model.bin").is_file() and (out_dir / "source.spm").is_file():
        print(f"[skip] already present: {out_dir}", flush=True)
        return
    print(f"[convert] {hf_repo} -> CTranslate2 INT8 ({out_dir})", flush=True)
    import ctranslate2
    from transformers import AutoTokenizer

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    converter = ctranslate2.converters.TransformersConverter(hf_repo)
    converter.convert(str(out_dir), quantization="int8", force=True)

    tok = AutoTokenizer.from_pretrained(hf_repo)
    tok.save_pretrained(str(out_dir))
    size_mb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / 1e6
    print(f"[ok] Opus-MT {direction} CTranslate2 INT8 ready ({size_mb:.1f} MB)", flush=True)


def main() -> None:
    setup_silero_vad()
    setup_campplus_speaker()
    setup_opus_mt_ct2("zh-en", "Helsinki-NLP/opus-mt-zh-en")
    setup_opus_mt_ct2("en-zh", "Helsinki-NLP/opus-mt-en-zh")
    setup_sensevoice_int8()
    print("\n=== ALL NATIVE OPEN-SOURCE MODELS READY ===", flush=True)


if __name__ == "__main__":
    main()
