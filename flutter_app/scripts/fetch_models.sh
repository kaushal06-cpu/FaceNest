#!/usr/bin/env bash
set -euo pipefail

# Downloads InsightFace MobileFaceNet (buffalo_sc -> w600k_mbf.onnx) once on
# the developer's PC so the built APK runs 100% offline on the phone.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="$APP_DIR/assets/models"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$MODELS_DIR"

ZIP_URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
echo "Downloading buffalo_sc.zip (MobileFaceNet)..."
curl -fL "$ZIP_URL" -o "$TMP_DIR/buffalo_sc.zip"

echo "Extracting w600k_mbf.onnx..."
unzip -o -j "$TMP_DIR/buffalo_sc.zip" "*w600k_mbf.onnx" -d "$MODELS_DIR"

echo "Done:"
ls -lh "$MODELS_DIR/w600k_mbf.onnx"
