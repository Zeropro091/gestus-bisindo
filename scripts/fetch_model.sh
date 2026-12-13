#!/usr/bin/env bash
# Unduh model MediaPipe Holistic yang dibutuhkan gestus.landmarker.
set -euo pipefail
mkdir -p models
URL="https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
OUT="models/holistic_landmarker.task"
if [ -s "$OUT" ]; then
  echo "sudah ada: $OUT"
else
  echo "mengunduh $URL"
  curl -L --fail -o "$OUT" "$URL"
fi
ls -lh "$OUT"
