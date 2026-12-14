#!/usr/bin/env bash
# Fetch and SHA-256 verify the open-weight FP16 ONNX beat/downbeat model for opendj-analyzer.
#
# Contract:
#   Input:  mel_spec    float32 [B, T, 128] (50 fps log-Mel, 30 Hz..11 kHz, ln(1 + 1000 * mel))
#   Output: activations float32 [B, T, 2]   ([beat, downbeat] logits or probabilities)
#
# Usage:
#   OPENDJ_BEAT_MODEL_URL="https://.../beat_this_fp16.onnx" \
#   OPENDJ_BEAT_MODEL_SHA256="<expected-sha256>" \
#     ./models/fetch_beat_model.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_PATH="${OPENDJ_BEAT_MODEL_PATH:-${SCRIPT_DIR}/beat_this_fp16.onnx}"
MODEL_URL="${OPENDJ_BEAT_MODEL_URL:-}"
EXPECTED_SHA256="${OPENDJ_BEAT_MODEL_SHA256:-}"

compute_sha256() {
  local file="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$file" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$file" | awk '{print $1}'
  else
    echo "error: neither shasum nor sha256sum found in PATH" >&2
    exit 1
  fi
}

if [[ -f "$TARGET_PATH" ]]; then
  ACTUAL_SHA256="$(compute_sha256 "$TARGET_PATH")"
  if [[ -n "$EXPECTED_SHA256" ]]; then
    if [[ "$ACTUAL_SHA256" == "$EXPECTED_SHA256" ]]; then
      echo "ok: verified existing model at $TARGET_PATH ($ACTUAL_SHA256)"
      exit 0
    else
      echo "error: existing $TARGET_PATH checksum mismatch:" >&2
      echo "  expected: $EXPECTED_SHA256" >&2
      echo "  actual:   $ACTUAL_SHA256" >&2
      exit 1
    fi
  else
    echo "ok: model already exists at $TARGET_PATH (sha256=$ACTUAL_SHA256)"
    exit 0
  fi
fi

if [[ -z "$MODEL_URL" ]]; then
  cat >&2 <<'EOF'
error: OPENDJ_BEAT_MODEL_URL is not set.

To obtain models/beat_this_fp16.onnx:
  1. Export Beat This! (MIT) locally following models/README.md, OR
  2. Re-run with OPENDJ_BEAT_MODEL_URL and OPENDJ_BEAT_MODEL_SHA256 set.

Note: opendj-analyzer works 100% offline using its clean-room spectral-flux
DspBeatTracker whenever no ONNX model path is configured.
EOF
  exit 2
fi

TMP_FILE="${TARGET_PATH}.tmp.$$"
trap 'rm -f "$TMP_FILE"' EXIT

echo "downloading beat model from $MODEL_URL ..."
curl -fsSL --retry 3 --output "$TMP_FILE" "$MODEL_URL"

ACTUAL_SHA256="$(compute_sha256 "$TMP_FILE")"
if [[ -n "$EXPECTED_SHA256" ]]; then
  if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
    echo "error: SHA-256 verification failed for $MODEL_URL" >&2
    echo "  expected: $EXPECTED_SHA256" >&2
    echo "  actual:   $ACTUAL_SHA256" >&2
    exit 1
  fi
  echo "verified SHA-256: $ACTUAL_SHA256"
else
  echo "warning: OPENDJ_BEAT_MODEL_SHA256 not set; downloaded sha256=$ACTUAL_SHA256" >&2
fi

mv "$TMP_FILE" "$TARGET_PATH"
trap - EXIT
echo "installed: $TARGET_PATH"
