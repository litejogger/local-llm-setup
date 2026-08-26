#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-cyankiwi/Qwen3.5-27B-AWQ-4bit}"
SERVED_NAME="${SERVED_NAME:-qwen35-27b-awq}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
HF_HOME="${HF_HOME:-$HOME/hf_cache}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/qwen-opencode}"

if [[ -z "${LOCAL_LLM_API_KEY:-}" ]]; then
  echo "ERROR: LOCAL_LLM_API_KEY is not set." >&2
  echo "Generate one with: openssl rand -hex 32" >&2
  exit 1
fi

source "$VENV_DIR/bin/activate"
export HF_HOME

exec vllm serve "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --served-model-name "$SERVED_NAME" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --api-key "$LOCAL_LLM_API_KEY"
