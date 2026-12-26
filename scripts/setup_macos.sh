#!/usr/bin/env bash
# One-command macOS (Apple Silicon M1/M2/M3/M4 & Intel Mac) setup for LinguaDesk.
# Usage:
#   bash scripts/setup_macos.sh                 # Auto-detect RAM (>=16GB -> macos, 8GB -> macos_lite)
#   bash scripts/setup_macos.sh --preset macos  # Force full Apple Silicon MLX stack
#   bash scripts/setup_macos.sh --preset macos_lite  # 8 GB Mac stack (no 8B LLM)
#   bash scripts/setup_macos.sh --preset core   # Minimal CPU-only stack
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PRESET=""
SOURCE_MODE="auto"
SKIP_MODELS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --source)
      SOURCE_MODE="$2"
      shift 2
      ;;
    --skip-models)
      SKIP_MODELS=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

ARCH="$(uname -m)"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$((MEM_BYTES / 1024 / 1024 / 1024))"

if [[ -z "${PRESET}" ]]; then
  if [[ "${ARCH}" == "arm64" ]]; then
    if [[ "${MEM_GB}" -ge 16 ]]; then
      PRESET="macos"
    else
      PRESET="macos_lite"
    fi
  else
    PRESET="core"
  fi
fi

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "${cand}" >/dev/null 2>&1; then
      if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PYTHON_BIN="$(command -v "${cand}")"
        break
      fi
    fi
  done
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Python 3.10+ not found. Install via Homebrew: brew install python@3.12" >&2
  exit 1
fi

echo "==> LinguaDesk macOS Setup (${ARCH}, ${MEM_GB} GB RAM, preset=${PRESET})"
echo "    Python: ${PYTHON_BIN} ($(${PYTHON_BIN} --version))"

if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
  echo "==> Creating virtual environment .venv ..."
  "${PYTHON_BIN}" -m venv "${REPO_ROOT}/.venv"
fi

VENV_PY="${REPO_ROOT}/.venv/bin/python"
VENV_PIP="${REPO_ROOT}/.venv/bin/pip"

echo "==> Installing Python dependencies ..."
"${VENV_PIP}" install --upgrade pip
"${VENV_PIP}" install -r "${REPO_ROOT}/backend/requirements.txt"

# Ensure torch is available for converting Opus-MT weights on first download
if [[ "${SKIP_MODELS}" -eq 0 ]]; then
  if ! "${VENV_PY}" -c "import torch" >/dev/null 2>&1; then
    echo "==> Installing PyTorch (needed once to convert Opus-MT CTranslate2 weights) ..."
    "${VENV_PIP}" install torch
  fi
fi

echo "==> Building macOS native system audio capture helper (CoreAudio Process Tap) ..."
if bash "${REPO_ROOT}/scripts/build_macos_tap.sh"; then
  echo "    Native system audio loopback ready."
else
  echo "    [warn] Could not build CoreAudio Tap helper (requires macOS 14.2+ & Xcode CLT)."
  echo "           You can run 'xcode-select --install' or install BlackHole 2ch as a fallback."
fi

if command -v npm >/dev/null 2>&1; then
  echo "==> Building frontend UI ..."
  (cd "${REPO_ROOT}/frontend" && npm install && npm run build)
else
  echo "    [warn] Node.js / npm not found. Install Node.js 18+ (brew install node) and run 'cd frontend && npm install && npm run build'."
fi

if [[ "${SKIP_MODELS}" -eq 0 ]]; then
  echo "==> Downloading offline models (preset=${PRESET}, source=${SOURCE_MODE}) ..."
  "${VENV_PY}" "${REPO_ROOT}/scripts/download_models.py" \
    --preset "${PRESET}" \
    --source "${SOURCE_MODE}" \
    --write-config
fi

echo ""
echo "Setup complete! Start LinguaDesk with:"
echo "  bash scripts/start_app.sh"
