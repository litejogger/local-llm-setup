# local_llm_setup

Deployment bundle for serving a Qwen3.5-27B AWQ 4-bit model with vLLM on
short-term GPU instances (A40 48 GB), together with an OpenCode harness
installed on the same instance. Instances are ephemeral (<12 days): everything
is rebuilt from scratch via `bootstrap.sh` each time. Design rationale lives in
`docs/local_llm_implementation.md`.

## Ephemeral-instance quickstart

From your workstation:

```bash
ssh user@gpu-host
```

On the instance:

```bash
sudo apt-get update -y && sudo apt-get install -y git   # if the image lacks git
git clone https://github.com/litejogger/local-llm-setup.git
cd local-llm-setup
./bootstrap.sh all
```

Requires: Ubuntu/Debian with `sudo`, an NVIDIA driver (`nvidia-smi` must work),
and at least 80 GB free disk for the weights and venv.

The repo is public and holds no secrets, so the instance needs no credentials --
no `ssh -A`, no deploy key. Nothing on a rented box can reach your other repos.
The vLLM API key is generated per instance at first run (`openssl rand -hex 32`)
into `~/.local_llm_env`, and never leaves it.

That runs preflight checks, installs vLLM, downloads weights (~17-20 GB),
starts the server under tmux, installs OpenCode, writes its config, and
validates the API end to end. The API key is generated once per instance and
stored with restrictive permissions in `~/.local_llm_env`.

Stages can be run individually: `preflight`, `runtime`, `weights`, `serve`,
`harness`, `status`.

## Contents

| File | Runs on | Purpose |
|---|---|---|
| `bootstrap.sh` | GPU host | One-command setup from a bare instance |
| `01_install_vllm.sh` | GPU host | Create venv, install vLLM nightly |
| `02_serve_qwen.sh` | GPU host | Launch vLLM server (foreground) |
| `03_validate_api.sh` | GPU host | Check `/v1/models`, completion, tool call |
| `opencode.local.jsonc` | Workstation only | Reference provider snippet |
| `vllm-qwen.service` | Persistent hosts only | systemd unit (not used on ephemeral instances) |

## Model variants

Default is `cyankiwi/Qwen3.5-27B-AWQ-4bit`. Override with `MODEL_ID`, e.g.
`MODEL_ID=mattbucci/Qwen3.5-27B-AWQ ./bootstrap.sh all`.

## Notes

- Server binds to 127.0.0.1; OpenCode runs on the same instance, so no tunnel.
- vLLM is started inside tmux (`tmux attach -t vllm`); logs land in
  `~/vllm_serve.log`.
- Qwen3-family models can loop under greedy decoding. If OpenCode sets
  temperature 0, override sampling in the request or rely on the model's
  recommended defaults (temperature 0.7, top_p 0.95, top_k 20).
- vLLM version requirements for Qwen3.5 are moving; the install script pins
  to nightly. If serving fails on model load, update vLLM first before
  changing anything else.
