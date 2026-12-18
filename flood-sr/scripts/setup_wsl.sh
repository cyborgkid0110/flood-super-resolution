#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/.venvs/flood-sr}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV_DIR"
  PIP=(uv pip install --python "$VENV_DIR/bin/python")
else
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install -q --upgrade pip
  PIP=("$VENV_DIR/bin/python" -m pip install -q)
fi

"${PIP[@]}" torch --index-url "$TORCH_INDEX"
"${PIP[@]}" -r "$ROOT/requirements.txt"

"$VENV_DIR/bin/python" - <<'EOF'
import torch
print("cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
EOF
