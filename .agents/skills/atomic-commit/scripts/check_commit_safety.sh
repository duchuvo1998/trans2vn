#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
cd "$ROOT_DIR"

echo "[atomic-commit] Checking for forbidden secrets or heavy binaries..."
FORBIDDEN="$(find . -maxdepth 4 \
  -not -path './.git/*' \
  -not -path './.venv/*' \
  \( -name '*.pt' -o -name '*.pth' -o -name '*.onnx' -o -name '*.bin' \
     -o -name '*.safetensors' -o -name '*.pem' -o -name '*.key' \
     -o -name '*cloudflared*.json' -o -name '.env' -o -name '.env.*' \) 2>/dev/null || true)"

if [ -n "$FORBIDDEN" ]; then
  echo "ERROR: Forbidden secret or heavy binary files found:"
  echo "$FORBIDDEN"
  exit 1
fi

echo "[atomic-commit] Checking Hard Invariant: Zero PyTorch/Transformers/FastAPI in serve/ and inference/..."
if [ -d "src/trans2vn/serve" ] || [ -d "src/trans2vn/inference" ]; then
  if grep -rnE '^\s*(import|from)\s+(torch|transformers|fastapi)\b' src/trans2vn/serve src/trans2vn/inference 2>/dev/null; then
    echo "ERROR: Forbidden import found in serve/ or inference/!"
    exit 1
  fi
fi

echo "[atomic-commit] Checking Hard Invariant: Zero innerHTML in extension/..."
if [ -d "extension" ]; then
  if grep -rn 'innerHTML' extension/ 2>/dev/null; then
    echo "ERROR: Forbidden innerHTML usage found in extension/!"
    exit 1
  fi
fi

echo "[atomic-commit] All safety & Hard Invariant checks PASSED."
