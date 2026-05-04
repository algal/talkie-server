#!/usr/bin/env bash
# Install talkie-server's Python venv.
#
# Usage: ./install.sh
#
# Creates ./.venv/ if it doesn't already exist, then installs the deps
# that were tested on a DGX Spark. Idempotent; safe to re-run.

set -euo pipefail

cd "$(dirname "$0")"

VENV_DIR=".venv"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating venv at $VENV_DIR ..."
  python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip

# torch: cu130 nightly is required for GB10 / sm_121 SASS support.
# Last known-good wheel: torch 2.13.0.dev20260501+cu130.
echo "Installing torch (cu130 nightly) ..."
pip install --pre --index-url https://download.pytorch.org/whl/nightly/cu130 torch

echo "Installing transformers + server deps ..."
pip install \
  transformers \
  accelerate \
  safetensors \
  tokenizers \
  huggingface_hub \
  fastapi \
  "uvicorn[standard]"

echo
echo "Sanity check:"
python - <<'PY'
import torch, transformers
print(f"  torch       : {torch.__version__} (cuda={torch.version.cuda})")
print(f"  transformers: {transformers.__version__}")
if torch.cuda.is_available():
    print(f"  cuda device : {torch.cuda.get_device_name(0)}")
else:
    print("  WARNING: torch.cuda.is_available() is False; the server will run on CPU")
PY

echo
echo "Install complete. Next steps:"
echo "  (optional pre-download) .venv/bin/hf download lewtun/talkie-1930-13b-it-hf"
echo "  start server          .venv/bin/python server.py"
