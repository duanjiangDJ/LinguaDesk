"""Unified offline model downloader for LinguaDesk.

Supports:
  - Listing all models with size, hardware scope, and license (`--list`)
  - Downloading presets (`--preset core | sota | all`)
  - Downloading one or more specific models (`--model qwen3_asr qwen3_8b`)
  - Setting a unified root models directory (`--models-dir D:\\models`)
  - Downloading a single model to a custom path (`--model qwen3_8b --dest D:\\llm\\qwen3-8b`)
  - Generating/updating `models.config.json` automatically (`--write-config`)

Examples:
  python scripts/download_models.py --list
  python scripts/download_models.py --preset core
  python scripts/download_models.py --preset all --models-dir D:\\linguadesk-models --write-config
  python scripts/download_models.py --model qwen3_asr --dest D:\\my-models\\qwen3-asr --write-config
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _detect_macos_p_cores() -> int:
    """Return Apple Silicon performance core count (4 on base M2, 6-8 on M2 Pro/Max)."""
    if sys.platform != "darwin":
        return 5
    try:
        res = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            check=False,
        )
        val = int((res.stdout or "").strip())
        if val >= 2:
            return max(2, min(8, val))
    except Exception:
        pass
    return 4


@dataclass(frozen=True)
class ModelSpec:
    key: str
    config_key: str
    preset: str          # "core" (universal CPU) | "sota" (enhanced / OpenVINO GPU)
    default_rel: str
    size_hint: str
    hardware: str
    license: str
    kind: str            # "file" | "files" | "campplus" | "opus_ct2" | "modelscope" | "hf_or_ms"
    source: dict


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "silero_vad": ModelSpec(
        key="silero_vad",
        config_key="vad",
        preset="core",
        default_rel="vad/silero_vad.onnx",
        size_hint="~2 MB",
        hardware="Universal CPU",
        license="MIT",
        kind="file",
        source={
            "urls": [
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
                "https://huggingface.co/csukuangfj/vad/resolve/main/silero_vad.onnx",
            ]
        },
    ),
    "gtcrn": ModelSpec(
        key="gtcrn",
        config_key="denoiser",
        preset="core",
        default_rel="denoiser/gtcrn_simple.onnx",
        size_hint="~0.2 MB",
        hardware="Universal CPU",
        license="MIT",
        kind="file",
        source={
            "urls": [
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx",
                "https://huggingface.co/csukuangfj/speech-enhancement-models/resolve/main/gtcrn_simple.onnx",
            ]
        },
    ),
    "campplus": ModelSpec(
        key="campplus",
        config_key="diarizer",
        preset="core",
        default_rel="diarization/campplus_fp32.onnx",
        size_hint="~27 MB",
        hardware="Universal CPU",
        license="Apache-2.0",
        kind="campplus",
        source={
            "urls": [
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
                "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
            ]
        },
    ),
    "eres2net_en": ModelSpec(
        key="eres2net_en",
        config_key="diarizer_secondary",
        preset="sota",
        default_rel="diarization/eres2net_en.onnx",
        size_hint="~26.5 MB",
        hardware="Universal CPU (Dual-Backbone Ensemble)",
        license="Apache-2.0",
        kind="file",
        source={
            "urls": [
                "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
                "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
            ]
        },
    ),
    "sensevoice": ModelSpec(
        key="sensevoice",
        config_key="asr_draft",
        preset="core",
        default_rel="asr/sensevoice-int8",
        size_hint="~228 MB",
        hardware="Universal CPU",
        license="Apache-2.0",
        kind="files",
        source={
            "files": {
                "model.int8.onnx": [
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
                ],
                "tokens.txt": [
                    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
                ],
            }
        },
    ),
    "opus_zh_en": ModelSpec(
        key="opus_zh_en",
        config_key="nmt_draft_zh_en",
        preset="core",
        default_rel="nmt/opus-mt-zh-en-ct2-int8",
        size_hint="~76 MB",
        hardware="Universal CPU",
        license="CC-BY-4.0",
        kind="opus_ct2",
        source={"hf_repo": "Helsinki-NLP/opus-mt-zh-en"},
    ),
    "opus_en_zh": ModelSpec(
        key="opus_en_zh",
        config_key="nmt_draft_en_zh",
        preset="core",
        default_rel="nmt/opus-mt-en-zh-ct2-int8",
        size_hint="~76 MB",
        hardware="Universal CPU",
        license="CC-BY-4.0",
        kind="opus_ct2",
        source={"hf_repo": "Helsinki-NLP/opus-mt-en-zh"},
    ),
    "whisper_ov": ModelSpec(
        key="whisper_ov",
        config_key="asr_en",
        preset="sota",
        default_rel="asr/whisper-large-v3-turbo-int4-ov",
        size_hint="~460 MB",
        hardware="OpenVINO (Intel Arc GPU / CPU)",
        license="MIT",
        kind="hf_or_ms",
        source={
            "modelscope": "OpenVINO/whisper-large-v3-turbo-int4-ov",
            "huggingface": "OpenVINO/whisper-large-v3-turbo-int4-ov",
        },
    ),
    "qwen3_asr": ModelSpec(
        key="qwen3_asr",
        config_key="asr_zh",
        preset="sota",
        default_rel="asr/qwen3-asr-0.6b-int8",
        size_hint="~988 MB",
        hardware="Universal CPU (tuned for P-cores)",
        license="Apache-2.0",
        kind="hf_or_ms",
        source={
            "modelscope": "jkman2023/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
            "huggingface": "csukuangfj/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
            "ignore_prefixes": ("test_wavs/",),
        },
    ),
    "hymt": ModelSpec(
        key="hymt",
        config_key="nmt_fast",
        preset="sota",
        default_rel="nmt/hy-mt1.5-1.8b-int4-ov",
        size_hint="~1.15 GB",
        hardware="OpenVINO (Intel Arc GPU / CPU)",
        license="Tencent-HY-MT",
        kind="hf_or_ms",
        source={
            "modelscope": "OpenVINO/HY-MT1.5-1.8B-int4-ov",
            "huggingface": "OpenVINO/HY-MT1.5-1.8B-int4-ov",
        },
    ),
    "qwen3_8b": ModelSpec(
        key="qwen3_8b",
        config_key="nmt_quality",
        preset="sota",
        default_rel="nmt/qwen3-8b-int4-ov",
        size_hint="~4.75 GB",
        hardware="OpenVINO (Intel Arc GPU >= 8 GB VRAM)",
        license="Apache-2.0",
        kind="hf_or_ms",
        source={
            "modelscope": "OpenVINO/Qwen3-8B-int4-cw-ov",
            "huggingface": "OpenVINO/Qwen3-8B-int4-cw-ov",
        },
    ),
    "whisper_mlx": ModelSpec(
        key="whisper_mlx",
        config_key="asr_en",
        preset="macos_sota",
        default_rel="asr/whisper-large-v3-turbo-mlx",
        size_hint="~1.60 GB",
        hardware="Apple Silicon MLX (Metal GPU)",
        license="MIT",
        kind="hf_or_ms",
        source={
            "huggingface": "mlx-community/whisper-large-v3-turbo",
            "modelscope": "mlx-community/whisper-large-v3-turbo",
        },
    ),
    "hymt_mlx": ModelSpec(
        key="hymt_mlx",
        config_key="nmt_fast",
        preset="macos_sota",
        default_rel="nmt/hy-mt1.5-1.8b-4bit-mlx",
        size_hint="~1.05 GB",
        hardware="Apple Silicon MLX (Metal GPU)",
        license="Tencent-HY-MT",
        kind="hf_or_ms",
        source={
            "huggingface": "mlx-community/HY-MT1.5-1.8B-4bit",
            "modelscope": "mlx-community/HY-MT1.5-1.8B-4bit",
        },
    ),
    "qwen3_8b_mlx": ModelSpec(
        key="qwen3_8b_mlx",
        config_key="nmt_quality",
        preset="macos_sota",
        default_rel="nmt/qwen3-8b-4bit-mlx",
        size_hint="~4.60 GB",
        hardware="Apple Silicon MLX (Metal GPU >= 16 GB RAM)",
        license="Apache-2.0",
        kind="hf_or_ms",
        source={
            "huggingface": "mlx-community/Qwen3-8B-4bit",
            "modelscope": "mlx-community/Qwen3-8B-4bit",
        },
    ),
}


def _curl_bin() -> str | None:
    return shutil.which("curl.exe") or shutil.which("curl")


def _download_file(urls: list[str], dest: Path, *, expected_size: int = 0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (
        (expected_size > 0 and dest.stat().st_size == expected_size)
        or (expected_size == 0 and dest.stat().st_size > 10_000)
    ):
        print(f"  [skip] {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest

    curl = _curl_bin()
    for url in urls:
        print(f"  [dl]   {url} -> {dest}", flush=True)
        if curl:
            res = subprocess.run(
                [curl, "-L", "--fail", "--retry", "5", "--connect-timeout", "15", "-C", "-", "-#", "-o", str(dest), url]
            )
            if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
                return dest
        else:
            tmp = dest.with_suffix(dest.suffix + ".part")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LinguaDesk-Downloader/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fp:
                    shutil.copyfileobj(resp, fp, length=1024 * 1024)
                tmp.replace(dest)
                return dest
            except Exception as exc:
                print(f"  [warn] failed ({exc})", flush=True)
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Download failed for {dest}")


def _download_modelscope_repo(repo: str, dst: Path, *, ignore_prefixes: tuple[str, ...] = ()) -> None:
    files_url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    req = urllib.request.Request(files_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = [
        f
        for f in (data.get("Data") or {}).get("Files") or []
        if f.get("Type") == "blob" and not any(f["Path"].startswith(p) for p in ignore_prefixes)
    ]
    if not files:
        raise RuntimeError(f"ModelScope repo {repo} returned no downloadable files")
    total_mb = sum(f.get("Size", 0) for f in files) / 1e6
    print(f"\n=== ModelScope {repo} ({len(files)} files, {total_mb:.1f} MB) -> {dst} ===", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        rel = f["Path"]
        expected = int(f.get("Size", 0))
        out = dst / rel
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{rel}"
        _download_file([url], out, expected_size=expected)


def _download_hf_repo(repo: str, dst: Path, *, ignore_prefixes: tuple[str, ...] = ()) -> None:
    print(f"\n=== HuggingFace {repo} -> {dst} ===", flush=True)
    from huggingface_hub import snapshot_download

    ignore = [f"{p}*" for p in ignore_prefixes]
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, local_dir=str(dst), ignore_patterns=ignore or None)


def _install_campplus(dest_int8: Path) -> None:
    if dest_int8.is_dir():
        dest_int8 = dest_int8 / "campplus_int8.onnx"
    fp32_path = dest_int8.parent / "campplus_fp32.onnx"
    _download_file(MODEL_REGISTRY["campplus"].source["urls"], fp32_path)
    if not dest_int8.is_file():
        print("  [opt]  Quantizing CAM++ FP32 -> INT8...", flush=True)
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(dest_int8),
                weight_type=QuantType.QUInt8,
            )
            print(f"  [ok]   {dest_int8} ({dest_int8.stat().st_size / 1e6:.1f} MB)", flush=True)
        except Exception as exc:
            print(f"  [warn] INT8 quantization skipped ({exc}); using FP32 weights.", flush=True)


def _install_opus_ct2(hf_repo: str, out_dir: Path) -> None:
    if (out_dir / "model.bin").is_file() and (out_dir / "source.spm").is_file():
        print(f"  [skip] {out_dir}", flush=True)
        return
    print(f"\n=== Convert {hf_repo} -> CTranslate2 INT8 ({out_dir}) ===", flush=True)
    try:
        import torch  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Converting Helsinki-NLP Opus-MT to CTranslate2 requires PyTorch. "
            "Install it once with: pip install torch"
        ) from exc
    import ctranslate2
    from transformers import AutoTokenizer

    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    ctranslate2.converters.TransformersConverter(hf_repo).convert(str(out_dir), quantization="int8", force=True)
    AutoTokenizer.from_pretrained(hf_repo).save_pretrained(str(out_dir))


def download_one(spec: ModelSpec, dest: Path, *, source_mode: str = "auto") -> Path:
    print(f"\n[{spec.key}] {spec.size_hint} | {spec.hardware} | License: {spec.license}", flush=True)
    if spec.kind == "file":
        target = dest / Path(spec.default_rel).name if dest.is_dir() else dest
        return _download_file(spec.source["urls"], target)
    if spec.kind == "campplus":
        _install_campplus(dest)
        return dest
    if spec.kind == "files":
        dest.mkdir(parents=True, exist_ok=True)
        for fname, urls in spec.source["files"].items():
            _download_file(urls, dest / fname)
        return dest
    if spec.kind == "opus_ct2":
        _install_opus_ct2(spec.source["hf_repo"], dest)
        return dest
    if spec.kind == "hf_or_ms":
        ignore = tuple(spec.source.get("ignore_prefixes", ()))
        if source_mode == "huggingface":
            _download_hf_repo(spec.source["huggingface"], dest, ignore_prefixes=ignore)
        elif source_mode == "modelscope":
            _download_modelscope_repo(spec.source["modelscope"], dest, ignore_prefixes=ignore)
        else:
            try:
                _download_modelscope_repo(spec.source["modelscope"], dest, ignore_prefixes=ignore)
            except Exception as exc:
                print(f"  [warn] ModelScope unavailable ({exc}), falling back to HuggingFace...", flush=True)
                _download_hf_repo(spec.source["huggingface"], dest, ignore_prefixes=ignore)
        return dest
    raise ValueError(f"Unsupported model kind: {spec.kind}")


def update_config_file(
    config_path: Path,
    models_dir: Path,
    custom_paths: dict[str, Path],
    *,
    preset: str | None = None,
) -> None:
    data: dict = {}
    if config_path.is_file():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["models_dir"] = str(models_dir)
    paths = data.get("paths") if isinstance(data.get("paths"), dict) else {}
    for cfg_key, resolved in custom_paths.items():
        paths[cfg_key] = str(resolved)
    data["paths"] = paths

    if preset in ("macos", "macos_lite") or _is_apple_silicon():
        hw = data.get("hardware") if isinstance(data.get("hardware"), dict) else {}
        hw.setdefault("qwen3_asr_threads", _detect_macos_p_cores())
        data["hardware"] = hw
    if preset == "macos_lite":
        mods = data.get("modules") if isinstance(data.get("modules"), dict) else {}
        mods["enable_qwen3_nmt"] = False
        data["modules"] = mods

    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[config] Updated {config_path}", flush=True)


def resolve_preset_keys(preset: str, *, apple_silicon: bool | None = None) -> list[str]:
    use_mlx = _is_apple_silicon() if apple_silicon is None else bool(apple_silicon)
    core_keys = [k for k, spec in MODEL_REGISTRY.items() if spec.preset == "core"]
    if preset == "core":
        return core_keys
    if preset == "macos":
        return core_keys + ["eres2net_en", "qwen3_asr", "whisper_mlx", "hymt_mlx", "qwen3_8b_mlx"]
    if preset == "macos_lite":
        return core_keys + ["eres2net_en", "qwen3_asr", "whisper_mlx", "hymt_mlx"]
    if preset == "sota":
        if use_mlx:
            return ["eres2net_en", "qwen3_asr", "whisper_mlx", "hymt_mlx", "qwen3_8b_mlx"]
        return [k for k, spec in MODEL_REGISTRY.items() if spec.preset == "sota"]
    if preset == "all":
        if use_mlx:
            return core_keys + ["eres2net_en", "qwen3_asr", "whisper_mlx", "hymt_mlx", "qwen3_8b_mlx"]
        return [k for k, spec in MODEL_REGISTRY.items() if spec.preset in ("core", "sota")]
    return []


def print_table() -> None:
    print(f"{'Model Key':<12} {'Preset':<6} {'Size':<20} {'Hardware':<36} {'License':<14} Default Path")
    print("-" * 124)
    for spec in MODEL_REGISTRY.values():
        print(
            f"{spec.key:<12} {spec.preset:<6} {spec.size_hint:<20} "
            f"{spec.hardware:<36} {spec.license:<14} {spec.default_rel}"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified model downloader for LinguaDesk.")
    ap.add_argument("--list", action="store_true", help="List all supported models and exit.")
    ap.add_argument(
        "--preset",
        choices=("core", "sota", "all", "macos", "macos_lite"),
        default=None,
        help=(
            "Preset bundle: core (CPU universal), sota (enhanced GPU/CPU), "
            "all (auto-selects OpenVINO on x86/Windows or MLX Metal on macOS arm64), "
            "macos (full Apple Silicon MLX stack, >=16 GB RAM), "
            "macos_lite (Apple Silicon MLX without 8B LLM, 8 GB RAM)."
        ),
    )
    ap.add_argument(
        "--model",
        nargs="+",
        choices=tuple(MODEL_REGISTRY.keys()),
        help="Download one or more specific models by key.",
    )
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=Path(os.environ.get("LINGUADESK_MODELS_DIR", str(DEFAULT_MODELS_DIR))),
        help="Unified root models directory (default: ./models or $LINGUADESK_MODELS_DIR).",
    )
    ap.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Custom destination path when downloading a SINGLE --model.",
    )
    ap.add_argument(
        "--source",
        choices=("auto", "modelscope", "huggingface"),
        default="auto",
        help="Preferred download source for large repos (default: auto).",
    )
    ap.add_argument(
        "--write-config",
        nargs="?",
        const=str(ROOT / "models.config.json"),
        default=None,
        help="Write/update models.config.json (or custom config file path) with downloaded paths.",
    )
    args = ap.parse_args()

    if args.list:
        print_table()
        return

    selected: list[str] = []
    if args.preset:
        for k in resolve_preset_keys(args.preset):
            if k not in selected:
                selected.append(k)
    if args.model:
        for k in args.model:
            if k not in selected:
                selected.append(k)
    if not selected:
        ap.print_help()
        print("\nTip: run with --list to see all available models, or --preset core / --preset all / --preset macos.")
        sys.exit(1)

    if args.dest is not None and len(selected) != 1:
        raise SystemExit("--dest can only be used when downloading a single --model.")

    models_dir = args.models_dir.expanduser().resolve()
    custom_written: dict[str, Path] = {}

    for key in selected:
        spec = MODEL_REGISTRY[key]
        target = args.dest.expanduser().resolve() if args.dest is not None else (models_dir / spec.default_rel)
        actual = download_one(spec, target, source_mode=args.source)
        custom_written[spec.config_key] = actual

    if args.write_config:
        update_config_file(
            Path(args.write_config).expanduser().resolve(),
            models_dir,
            custom_written,
            preset=args.preset,
        )

    print("\nAll requested models are ready.", flush=True)


if __name__ == "__main__":
    main()
