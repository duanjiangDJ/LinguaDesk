"""Resumable downloader for SOTA large offline models (ModelScope CDN).

Downloads:
  1. Qwen3-ASR 0.6B INT8 (sherpa-onnx 2.0.3, ~988 MB) -> models/asr/qwen3-asr-0.6b-int8/
     Replaces SenseVoiceSmall (234M) for Chinese & ZH<->EN code-switched stable ASR.
  2. OpenVINO/Qwen3-8B-int4-cw-ov (~4.75 GB) -> models/nmt/qwen3-8b-int4-ov/
     Replaces HY-MT1.5-1.8B on Intel Arc 140T GPU (16 GB VRAM) with 8.2B INT4 + /no_think
     + 1-sentence rolling context support.

Both engines are auto-discovered by PipelineOrchestrator & BidirectionalNmtEngine as soon
as download completes — simply restart the server after running this script.
Supports resuming interrupted downloads via `curl -C -`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def download_modelscope_repo(repo: str, dst: Path, *, ignore_prefixes: tuple[str, ...] = ()) -> None:
    files_url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
    req = urllib.request.Request(files_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = [
        f
        for f in data.get("Data", {}).get("Files", [])
        if f.get("Type") == "blob" and not any(f["Path"].startswith(p) for p in ignore_prefixes)
    ]
    total_mb = sum(f.get("Size", 0) for f in files) / 1e6
    print(f"\n=== ModelScope {repo} ({len(files)} files, {total_mb:.1f} MB) -> {dst} ===", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        rel = f["Path"]
        expected = int(f.get("Size", 0))
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.is_file() and expected > 0 and out.stat().st_size == expected:
            print(f"  [skip] {rel} ({expected/1e6:.1f} MB)", flush=True)
            continue
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{rel}"
        print(f"  [dl]   {rel} ({expected/1e6:.1f} MB)...", flush=True)
        cmd = ["curl.exe", "-L", "--fail", "--retry", "5", "-C", "-", "-#", "-o", str(out), url]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"Download failed for {rel} (exit {r.returncode}). Re-run script to resume.")
    print(f"[DONE] {repo} ready at {dst}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download SOTA Qwen3-ASR 0.6B & Qwen3-8B OpenVINO INT4 models.")
    ap.add_argument("--asr-only", action="store_true", help="Only download Qwen3-ASR 0.6B INT8 (~988 MB)")
    ap.add_argument("--nmt-only", action="store_true", help="Only download OpenVINO/Qwen3-8B-int4-cw-ov (~4.75 GB)")
    args = ap.parse_args()

    if not args.nmt_only:
        download_modelscope_repo(
            "jkman2023/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25",
            MODELS / "asr" / "qwen3-asr-0.6b-int8",
            ignore_prefixes=("test_wavs/",),
        )
    if not args.asr_only:
        download_modelscope_repo(
            "OpenVINO/Qwen3-8B-int4-cw-ov",
            MODELS / "nmt" / "qwen3-8b-int4-ov",
        )
    print("\nAll requested SOTA models downloaded. Restart the LinguaDesk server to activate them.", flush=True)


if __name__ == "__main__":
    main()
