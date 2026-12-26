#!/usr/bin/env bash
# Build LinguaDeskAudioTap.app (macOS 14.2+ native system audio loopback helper)
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[macos-tap] Skipped: not running on macOS."
  exit 0
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/backend/app/api/macos_audio_tap.swift"
APP_DIR="${REPO_ROOT}/data/bin/LinguaDeskAudioTap.app"
MACOS_DIR="${APP_DIR}/Contents/MacOS"
BIN_PATH="${MACOS_DIR}/LinguaDeskAudioTap"
PLIST_PATH="${APP_DIR}/Contents/Info.plist"

if ! command -v swiftc >/dev/null 2>&1; then
  echo "[macos-tap] swiftc not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

ARCH="$(uname -m)"
if [[ "${ARCH}" == "arm64" ]]; then
  TARGET="arm64-apple-macos14.2"
else
  TARGET="x86_64-apple-macos14.2"
fi

# Skip rebuild if binary is already newer than source
if [[ -x "${BIN_PATH}" && "${BIN_PATH}" -nt "${SRC}" && -f "${PLIST_PATH}" ]]; then
  echo "[macos-tap] Up to date: ${BIN_PATH}"
  exit 0
fi

mkdir -p "${MACOS_DIR}"

cat > "${PLIST_PATH}" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>LinguaDeskAudioTap</string>
  <key>CFBundleIdentifier</key>
  <string>com.linguadesk.audiotap</string>
  <key>CFBundleName</key>
  <string>LinguaDesk Audio Tap</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSAudioCaptureUsageDescription</key>
  <string>LinguaDesk 需要系统音频录制权限以实时转写和翻译本机播放的语音。</string>
</dict>
</plist>
EOF

echo "[macos-tap] Compiling ${SRC} (${TARGET}) ..."
swiftc -O -target "${TARGET}" -framework CoreAudio -framework Foundation "${SRC}" -o "${BIN_PATH}"
chmod +x "${BIN_PATH}"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "[macos-tap] Ready: ${BIN_PATH}"
