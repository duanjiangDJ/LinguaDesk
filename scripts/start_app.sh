#!/usr/bin/env bash
# Launch LinguaDesk (FastAPI + bundled Vite React UI) on macOS / Linux.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    for cand in python3.13 python3.12 python3.11 python3.10 python3 python; do
      if command -v "${cand}" >/dev/null 2>&1; then
        if "${cand}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
          PYTHON_BIN="$(command -v "${cand}")"
          break
        fi
      fi
    done
  fi
fi

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "Python 3.10+ not found. Set PYTHON=/path/to/python3 or run bash scripts/setup_macos.sh" >&2
  exit 1
fi

# Ensure macOS native CoreAudio Tap helper is built if on macOS 14.2+
if [[ "$(uname -s)" == "Darwin" && -f "${REPO_ROOT}/scripts/build_macos_tap.sh" ]]; then
  bash "${REPO_ROOT}/scripts/build_macos_tap.sh" >/dev/null 2>&1 || true
fi

# Build frontend automatically if missing and npm is installed
if [[ ! -f "${REPO_ROOT}/frontend/dist/index.html" ]] && command -v npm >/dev/null 2>&1; then
  echo "Frontend bundle missing; building frontend/dist ..."
  (cd "${REPO_ROOT}/frontend" && npm install && npm run build)
fi

HOST="${LINGUADESK_HOST:-127.0.0.1}"
PORT="${LINGUADESK_PORT:-8000}"

echo "Starting LinguaDesk on http://${HOST}:${PORT} ..."
exec "${PYTHON_BIN}" -m uvicorn backend.app.main:app --host "${HOST}" --port "${PORT}"
