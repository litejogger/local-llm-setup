#!/usr/bin/env bash
#
# Run on the GPU host. Creates the venv and installs a recent vLLM.
set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/venvs/qwen-opencode}"
HF_HOME="${HF_HOME:-$HOME/hf_cache}"

mkdir -p "$HF_HOME" "$(dirname "$VENV_DIR")"

if [[ ! -d "$VENV_DIR" ]]; then
  python3 -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
pip install uv
uv pip install vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly

echo
echo "Installed:"
vllm --version
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo
echo "GPU check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
