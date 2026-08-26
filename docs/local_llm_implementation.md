# Local LLM Implementation Plan

## Objective

Run an open-weight Qwen model plus an OpenCode harness on short-term GPU instances (A40-class, <12-day lifetime). Each new instance is rebuilt from scratch with one command; nothing on it is precious.

**Ready-to-run scripts live in the repo root. Follow the README for the operational sequence; this document records the decisions behind it.**

## Target Architecture

```text
ssh into ephemeral instance
    |
    | git clone https://github.com/litejogger/local-llm-setup.git  (public, no creds)
    v
bootstrap.sh all
    |
    +-- vLLM serving cyankiwi/Qwen3.5-27B-AWQ-4bit (tmux, 127.0.0.1:8000)
    +-- OpenCode installed on the instance, pointed at localhost
```

OpenCode runs on the instance itself — no tunnel needed since server and
harness share the host. SSH agent forwarding provides repo access without
storing keys on the instance. The API key is generated per instance.

## Model Decision

The serving target is **`cyankiwi/Qwen3.5-27B-AWQ-4bit`**, a community AWQ INT4 quantization of `Qwen/Qwen3.5-27B` (~17-20 GB weights), chosen 2026-08-26.

- Base model license: Apache-2.0.
- Native context: 262,144 tokens; served at 32,768 initially.
- Tool calling: vLLM's `qwen3_coder` parser with `--enable-auto-tool-choice`.
- Alternate quants, swappable via `MODEL_ID`: `mattbucci/Qwen3.5-27B-AWQ`, or official `Qwen/Qwen3.5-27B-GPTQ-Int4` (~30 GB, tighter fit).

Why not BF16 or FP8:

- BF16 (`Qwen/Qwen3.5-27B`) needs ~55 GB of weights — exceeds the A40's 48 GB.
- FP8 requires Hopper/Ada or newer; the A40 is Ampere (SM80) and has no native FP8 kernels.

Considered and deferred: `Qwen/Qwen3.6-27B` (April 2026, better SWE-bench at similar VRAM). Revisit if Qwen3.5 agentic performance disappoints.

## Hardware Constraints

- Target instances: one A40, 48 GB VRAM (Ampere), ~88-core CPU, ~500 GB RAM.
- Instances are ephemeral (<12 days): weights (~17-20 GB) are re-downloaded
  each spin-up; no persistent volume assumed.
- AWQ INT4 weights leave roughly 25 GB for KV cache and activations — comfortable at 32K context given the hybrid GDN architecture's small KV footprint.
- Do not begin with the full 262K context. Increase `--max-model-len` incrementally only after validating memory usage.

## Phase 1: Inspect the GPU Host

Record the following before installing software:

```bash
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 --version
```

Confirm:

- GPU model, count, and VRAM.
- NVIDIA driver and CUDA compatibility.
- Available disk space for model weights and Hugging Face cache.
- Whether OpenCode will run on the GPU host or on a separate workstation.

## Phase 2: Install the Runtime

Create an isolated Python environment on the Linux GPU host:

```bash
python3 -m venv ~/venvs/qwen-opencode
source ~/venvs/qwen-opencode/bin/activate
python -m pip install --upgrade pip
pip install uv
uv pip install vllm \
  --torch-backend=auto \
  --extra-index-url https://wheels.vllm.ai/nightly
```

Use a current vLLM build because Qwen3.5 support may require features newer than the stable release.

Set a persistent model cache outside a small home directory if needed:

```bash
export HF_HOME=/srv/huggingface
```

## Phase 3: Start vLLM

For the A40, use this initial configuration (wrapped by `../scripts/local_llm_setup/02_serve_qwen.sh`):

```bash
export LOCAL_LLM_API_KEY='replace-with-a-long-random-secret'

vllm serve cyankiwi/Qwen3.5-27B-AWQ-4bit \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name qwen35-27b-awq \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --api-key "$LOCAL_LLM_API_KEY"
```

Notes:

- No `--dtype` flag: AWQ weights carry their own quantization config.
- No `--language-model-only`: community AWQ quants of this VL model vary in whether they preserve the vision tower; drop that flag if a quant errors on it.
- Higher context: increase `--max-model-len` incrementally and monitor GPU memory.

Keep the server bound to `127.0.0.1`; remote access goes through the SSH tunnel (Phase 4 of the setup README). Do not expose port 8000 to the LAN without TLS.

## Phase 4: Validate the API

Check model discovery:

```bash
curl http://127.0.0.1:8000/v1/models \
  -H "Authorization: Bearer $LOCAL_LLM_API_KEY"
```

Check a normal completion with the OpenAI-compatible endpoint. Then test a request containing a tool definition and verify that the response contains a structured tool call rather than raw XML or JSON in ordinary text.

## Phase 5: Integrate OpenCode

Add a custom provider to `~/.config/opencode/opencode.jsonc`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen-local/qwen35-27b-awq",
  "small_model": "qwen-local/qwen35-27b-awq",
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
        "qwen35-27b-awq": {
          "name": "Qwen3.5-27B AWQ (local A40)",
          "reasoning": true,
          "limit": {
            "context": 32768,
            "output": 8192
          }
        }
      }
    }
  }
}
```

A copy is kept at `../scripts/local_llm_setup/opencode.local.jsonc` for merging into the workstation's config.

Set the key in the shell that launches OpenCode:

```bash
export LOCAL_LLM_API_KEY='replace-with-a-long-random-secret'
```

Verify the resolved configuration and model selection:

```bash
opencode debug config
opencode models
opencode run --model qwen-local/qwen35-27b-awq "Inspect this repository and summarize its architecture."
```

The current global configuration permits all operations. During initial testing, change Bash and file modification permissions to `ask` so an untested local model cannot make unattended changes.

Known quirk: Qwen3-family models can loop under greedy decoding (temperature 0). If the agent stalls repeating itself, set sampling to temperature 0.7, top_p 0.95, top_k 20.

## Phase 6: Test Agentic Behavior

Run progressively more capable tests:

1. Read-only repository inspection.
2. Create a small file after approval.
3. Run a harmless shell command after approval.
4. Make a small code change and inspect the diff.
5. Run the project's existing short test or validation workflow.
6. Test a multi-step task involving search, editing, execution, and correction.

Record failures in tool selection, malformed arguments, reasoning leakage, context exhaustion, latency, and GPU memory usage.

## Phase 7: Operational Notes for Ephemeral Instances

- systemd is not used; vLLM runs under tmux (`tmux attach -t vllm`), logs in `~/vllm_serve.log`.
- API key lives in `~/.local_llm_env` with restrictive permissions, generated on first bootstrap.
- The server stays bound to `127.0.0.1`; only OpenCode on the same instance talks to it.
- Monitor GPU memory, throughput, and request failures while evaluating the model.
- Nothing on the instance needs backup — the repo and this plan are the durable state.

## Accessing From a Workstation

If you need to poke at the API from your laptop, forward the port. No agent
forwarding: the instance never needs credentials of yours.

```bash
ssh -L 8000:127.0.0.1:8000 user@gpu-host
```

OpenCode's tools operate on whatever machine OpenCode runs on; project files
edited by the agent live on the instance.

## Acceptance Criteria

- vLLM starts without GPU out-of-memory errors.
- `/v1/models` returns `qwen35-27b-awq`.
- On-instance OpenCode lists and selects `qwen-local/qwen35-27b-awq`.
- Normal responses stream successfully.
- Reasoning content is handled as reasoning, not displayed as ordinary answer text.
- OpenCode tool calls are parsed and executed correctly.
- Bash and file changes remain permission-gated during initial use.
- No requests leave the instance's loopback interface.

## Resolved Decisions (2026-08-26)

- GPU target: A40-class, 48 GB VRAM, ~88-core CPU, ~500 GB RAM.
- Instances are ephemeral (<12 days); full rebuild per spin-up via `bootstrap.sh`.
- OpenCode harness installs on the instance itself; loopback access only.
- Repo access via public HTTPS clone; the instance holds no credentials.
- Model weights re-downloaded each spin-up (~17-20 GB).
- Starting context: 32K.
- Model: Qwen3.5-27B community AWQ 4-bit.
- Vision input: not initially.

## Remaining Decisions

- Whether Qwen Code should be evaluated as a backup harness for Qwen-specific tool calling.
- Whether to migrate to `Qwen/Qwen3.6-27B` after initial validation.

## References

- Base model: https://huggingface.co/Qwen/Qwen3.5-27B
- Serving target: https://huggingface.co/cyankiwi/Qwen3.5-27B-AWQ-4bit
- vLLM recipe for the base model: https://recipes.vllm.ai/Qwen/Qwen3.5-27B
- OpenCode providers: https://opencode.ai/docs/providers/
- OpenCode configuration: https://opencode.ai/docs/config/
- vLLM tool calling: https://docs.vllm.ai/en/stable/features/tool_calling/

## Repo split (2026-08-26)

Extracted from `personal_code/scripts/local_llm_setup/` into its own public repo.

The bundle previously bootstrapped by cloning all of the private `personal_code`
over SSH with agent forwarding, which handed a rented, ephemeral GPU box the use
of a GitHub SSH key and pulled down every unrelated personal project to serve one
model. Splitting it out lets the repo be public -- it holds no secrets, since the
vLLM API key is generated per instance at runtime -- so the instance clones over
HTTPS with no credentials and can reach nothing else.

Kept separate from the `workstation` provisioning repo deliberately: that one
bootstraps WSL-on-Windows (`wslpath`, `/mnt/c`, `cmd.exe`) for persistent daily
machines and carries agent configs and a secrets template. This targets bare
Ubuntu + CUDA on disposable hardware. Different OS, lifecycle, and trust level.
