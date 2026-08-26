#!/usr/bin/env bash
#
# Ephemeral-instance bootstrap: from a fresh GPU instance to a serving vLLM +
# OpenCode harness in one command. Idempotent; safe to re-run.
#
# Usage:
#   ./bootstrap.sh all         # everything, in order
#   ./bootstrap.sh preflight   # basics: git, curl, python venv, tmux, GPU check
#   ./bootstrap.sh runtime     # venv + vLLM install
#   ./bootstrap.sh weights     # pre-download model weights
#   ./bootstrap.sh serve       # start vLLM in a tmux session
#   ./bootstrap.sh harness     # install OpenCode + write local config
#   ./bootstrap.sh status      # report current state
set -euo pipefail

SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_URL="${REPO_URL:-https://github.com/litejogger/local-llm-setup.git}"
MODEL_ID="${MODEL_ID:-cyankiwi/Qwen3.5-27B-AWQ-4bit}"
SERVED_NAME="${SERVED_NAME:-qwen35-27b-awq}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/qwen-opencode}"
HF_HOME="${HF_HOME:-$HOME/hf_cache}"
TMUX_SESSION="${TMUX_SESSION:-vllm}"
MIN_DISK_GB="${MIN_DISK_GB:-80}"
ENV_FILE="${ENV_FILE:-$HOME/.local_llm_env}"

log() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok() { printf '\033[1;32m  OK\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m WARN\033[0m %s\n' "$*"; }
die() { printf '\033[1;31mFAIL\033[0m %s\n' "$*" >&2; exit 1; }

load_env() {
  [[ -f "$ENV_FILE" ]] && source "$ENV_FILE"
  return 0
}

ensure_api_key() {
  load_env
  if [[ -z "${LOCAL_LLM_API_KEY:-}" ]]; then
    LOCAL_LLM_API_KEY="$(openssl rand -hex 32)"
    umask 077
    printf 'export LOCAL_LLM_API_KEY=%q\n' "$LOCAL_LLM_API_KEY" > "$ENV_FILE"
    umask 022
    ok "generated API key -> $ENV_FILE"
  fi
}

stage_preflight() {
  log "preflight"
  [[ $(id -u) -ne 0 ]] || warn "running as root; expected a normal user"

  if ! command -v git >/dev/null; then
    sudo apt-get update -y && sudo apt-get install -y git curl tmux
  fi
  for c in git curl tmux python3 openssl; do
    command -v "$c" >/dev/null && ok "$c" || die "missing: $c (apt-get install $c)"
  done

  python3 -m venv --help >/dev/null 2>&1 \
    || sudo apt-get install -y python3-venv
  ok "python3 venv module"

  command -v nvidia-smi >/dev/null || die "nvidia-smi not found - no GPU driver"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/  GPU: /'

  local avail_gb
  avail_gb=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
  (( avail_gb >= MIN_DISK_GB )) \
    || die "only ${avail_gb}GB free under \$HOME (need ~${MIN_DISK_GB}GB for weights + cache)"
  ok "disk: ${avail_gb}GB free"
}

stage_runtime() {
  log "runtime (venv + vLLM)"
  SETUP_DIR/01_install_vllm.sh
}

stage_weights() {
  log "weights ($MODEL_ID)"
  source "$VENV_DIR/bin/activate"
  export HF_HOME
  pip show huggingface_hub >/dev/null 2>&1 || pip install huggingface_hub
  python -m huggingface_cli download "$MODEL_ID" --max-workers 8
}

stage_serve() {
  log "serve (tmux session: $TMUX_SESSION)"
  ensure_api_key
  source "$VENV_DIR/bin/activate"

  if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    warn "tmux session '$TMUX_SESSION' already exists; kill it first: tmux kill-session -t $TMUX_SESSION"
    return 0
  fi

  tmux new-session -d -s "$TMUX_SESSION" \
    "cd '$SETUP_DIR' && LOCAL_LLM_API_KEY='$LOCAL_LLM_API_KEY' HF_HOME='$HF_HOME' VENV_DIR='$VENV_DIR' MODEL_ID='$MODEL_ID' SERVED_NAME='$SERVED_NAME' ./02_serve_qwen.sh 2>&1 | tee -a '$HOME/vllm_serve.log'"
  ok "launched in tmux; attach with: tmux attach -t $TMUX_SESSION"
  ok "log tail: tail -f ~/vllm_serve.log"

  echo "waiting for /v1/models (first start loads weights, may take minutes)..."
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/v1/models \
        -H "Authorization: Bearer $LOCAL_LLM_API_KEY" >/dev/null 2>&1; then
      ok "server is up"
      return 0
    fi
    sleep 10
  done
  die "server not up after 20 min; check ~/vllm_serve.log"
}

stage_harness() {
  log "harness (OpenCode)"
  ensure_api_key

  if ! command -v opencode >/dev/null; then
    curl -fsSL https://opencode.ai/install | bash
    export PATH="$HOME/.opencode/bin:$PATH"
  fi
  ok "opencode $(opencode --version 2>/dev/null || echo installed)"

  mkdir -p "$HOME/.config/opencode"
  cat > "$HOME/.config/opencode/opencode.jsonc" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "model": "qwen-local/$SERVED_NAME",
  "small_model": "qwen-local/$SERVED_NAME",
  "share": "disabled",
  "provider": {
    "qwen-local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen3.5-27B AWQ local via vLLM",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "{env:LOCAL_LLM_API_KEY}",
        "timeout": 600000,
        "chunkTimeout": 120000
      },
      "models": {
        "$SERVED_NAME": {
          "name": "Qwen3.5-27B AWQ (local)",
          "reasoning": true,
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  },
  "permission": {
    "edit": "ask",
    "bash": "ask"
  }
}
EOF
  ok "wrote ~/.config/opencode/opencode.jsonc (bash/edit gated to ask)"

  SETUP_DIR/03_validate_api.sh
}

stage_status() {
  log "status"
  load_env
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || warn "no GPU"
  [[ -d "$VENV_DIR" ]] && ok "venv exists" || warn "no venv"
  tmux has-session -t "$TMUX_SESSION" 2>/dev/null && ok "vLLM tmux session running" || warn "no vLLM tmux session"
  command -v opencode >/dev/null && ok "opencode installed" || warn "opencode missing"
  if [[ -n "${LOCAL_LLM_API_KEY:-}" ]]; then
    curl -sf http://127.0.0.1:8000/v1/models -H "Authorization: Bearer $LOCAL_LLM_API_KEY" >/dev/null \
      && ok "API responding on :8000" || warn "API not responding"
  fi
}

case "${1:-}" in
  preflight) stage_preflight ;;
  runtime)   stage_runtime ;;
  weights)   stage_weights ;;
  serve)     stage_serve ;;
  harness)   stage_harness ;;
  status)    stage_status ;;
  all)
    stage_preflight
    stage_runtime
    stage_weights
    stage_serve
    stage_harness
    stage_status
    log "done. start using it:"
    echo "  export PATH=\"\$HOME/.opencode/bin:\$PATH\""
    echo "  opencode"
    ;;
  *) die "usage: $0 {all|preflight|runtime|weights|serve|harness|status}" ;;
esac
