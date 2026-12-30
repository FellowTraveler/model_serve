# Model Serve

A local AI model gateway built around [llama-swap](https://github.com/mostlygeek/llama-swap) that unifies **llama.cpp**, **Ollama**, **MLX**, **custom OpenAI-compatible runtimes** (like Fermion Neutrino-2), **LM Studio**, and **remote OpenAI-compatible servers** behind a single OpenAI-compatible API port (`5846`).

Designed for users who want to serve many models without duplicate disk storage, keep RAM usage predictable across apps via a shared `ms/default` alias, security-scan every GGUF before it runs, and control per-model samplers, vision projectors, and thinking budgets.

Works on **macOS** (Intel and Apple Silicon) and **Linux**.

## Why This Exists

**One Shared Default (`ms/default`)** - Point all your apps (editors, coding agents, email clients, web UIs) at `ms/default` so they share one loaded model instead of fighting over RAM. Switch it anytime with `./model default <name>` (takes effect immediately, no restart).

**No Duplicate Models** - Store each model file once. Ollama blobs are symlinked into LM Studio's models folder so Ollama, `llama-server`, and LM Studio share the exact same bytes on disk.

**Single API Port Across Every Backend** - Connect every client to `http://127.0.0.1:5846/v1`. Whether a model runs via `llama-server`, Ollama, MLX, a custom runtime, LM Studio, or a remote GPU box, the client just passes the `ms/...` model ID.

**On-Demand Loading & Busy-Aware Pressure Unloading** - Models load on first request and stay warm until idle TTL or memory pressure. The unloader checks live `llama-server` `/metrics` so in-flight and queued requests are never killed mid-generation.

**Security Scanning Before Execution** - Every GGUF is scanned with [gguf-radar](https://github.com/Root0ne/gguf-radar) before linking to catch hidden payloads and poisoned chat templates, with built-in quarantine and `./model repair`.

## Features

- **Unified OpenAI-compatible gateway** - One port (`5846`) serving `llama-swap` (`llama-server`), Ollama, MLX (`mlx_lm.server`), LM Studio, custom runtimes (`cmd:` / `server_bin:`), and remote LAN/cloud OpenAI-compatible servers
- **Shared `ms/default` alias** - Hot-reloaded from `.env` via `./model default`; works across every local and remote backend with zero restarts
- **Zero-duplicate storage** - Symlinks Ollama blobs into LM Studio (including `--mmproj` vision projectors) so models are never stored twice
- **Multimodal vision (`--mmproj`)** - Attach vision projector GGUFs per model so `llama-server` handles text + images on the same loaded instance
- **Live cross-backend discovery** - `./model list --served --size` lists every live `ms/` model across all backends with disk size, context window, and alias targets
- **Automatic GGUF security scanning** - `gguf-radar` scans every pulled/synced model before linking, quarantines suspicious files, and supports `./model repair`
- **Reasoning & thinking control** - Per-model `--reasoning-budget` caps, `--chat-template-kwargs`, and non-thinking `-fast` variants to prevent runaway CoT
- **GPT-OSS Harmony, MXFP4, & Embeddings** - Automatic Harmony encoding/decoding (with tool calls), transparent Ollama routing for MXFP4/Ollama-only formats and `/v1/embeddings`
- **Busy-aware LRU auto-unloading** - Unloads idle models by TTL or memory pressure without interrupting active or queued requests
- **Optional Keychain authentication** - Opt-in Bearer / `x-api-key` auth backed by macOS Keychain (or env var on Linux) for both client access and remote upstream backends
- **Advanced per-model samplers & aliases** - Fine-tune min-p, top-n-sigma (top-σ), KV cache types, custom chat templates, and zero-reload aliases per model

## Prerequisites

- **macOS** (Intel or Apple Silicon) or **Linux**
- [Ollama](https://ollama.ai) - required for pulling and managing models
- **Python 3** with pip - for the management scripts
- [Homebrew](https://brew.sh) (macOS) - used by `install.sh` to install llama.cpp and Go
- **Go compiler** - required to build lm-studio-ollama-bridge (installed via Homebrew if missing)
- **Optional:** [LM Studio](https://lmstudio.ai) - if installed, Ollama models appear in both UIs

**Note:** On Linux, install Go and [llama.cpp](https://github.com/ggerganov/llama.cpp) before running `install.sh`. The script will download the correct llama-swap binary automatically and build the bridge from source.

## Installation

```bash
# Clone the repo with submodules
git clone --recursive https://github.com/FellowTraveler/model_serve.git
cd model_serve

# Install dependencies (will prompt for sudo to install llama-swap)
./install.sh

# Generate config from existing Ollama models
./model sync

# (Optional) Install as system service for auto-start on boot
./setup_service.sh install   # Recommended: launchd (macOS) or systemd (Linux)
# OR
./setup_cron.sh start        # Fallback: hourly cron job
```

If you cloned without `--recursive`:
```bash
git submodule update --init --recursive
./install.sh
```

## Usage

### Server Control

```bash
# Start the server (runs in background, logs to model_serve.log)
./model start

# Check if services are running
./model status

# Stop all services
./model stop
```

The Harmony proxy listens on port 5846 by default - this is the client-facing endpoint. All clients should connect here regardless of model. The proxy automatically handles Harmony encoding/decoding for GPT-OSS models and passes through all other models unchanged.

**MXFP4 Models:** Models with "MXFP4" in the name (case-insensitive) are automatically routed to Ollama instead of llama-swap, since llama.cpp doesn't support MXFP4 quantization. This happens transparently - just use the model name as usual.

**Embedding Models:** Models with "embed" in the name are routed to Ollama for the `/v1/embeddings` endpoint. Available models include `nomic-embed-text` (768 dimensions) and `mxbai-embed-large` (1024 dimensions). Pull them with `ollama pull nomic-embed-text` and `ollama pull mxbai-embed-large`.

### Model Management

```bash
# Pull a new model: security-scans it with gguf-radar, then syncs config
./model pull gemma3:27b

# Security-scan models with gguf-radar (all models and LM Studio downloads, or Ollama names matching a filter)
./model scan
./model scan gemma3

# Rebuild a quarantined model from a gguf-radar sanitized copy, then release it (asks first)
./model repair <name> [--template original.jinja | --strip-template]

# Remove a model (or bulk-remove matching a filter, with confirmation)
./model rm gemma3:27b
./model rm --filter gemma3

# List Ollama models (with optional --size sorting and filter)
./model list
./model list --size qwen

# List llama-swap model names and configured aliases from config
./model list --config
./model list --config gemma

# List all live ms/ models across every backend (llama-swap, Ollama, MLX, remote servers, aliases)
./model list --served          # or --all
./model list --served --size   # largest first
./model list --served neutrino

# Show grouped llama-swap model names and alias targets
./model names gemma

# Show, set, or clear ms/default (works across all backends; no restart needed)
./model default
./model default ms/gemma4-26b-a4b-it-q4_k_m
./model default --clear

# Show full config for a model (all settings)
./model show gemma3:12

# Manual sync (after direct ollama commands)
./model sync

# Show running models with resource usage
./model stats

# Run a model interactively
./model run gemma3:12b
```

**Finding model names:** Ollama model names don't always match the served `ms/` IDs (and non-Ollama models like MLX, custom runtimes, or remote servers don't appear in `ollama list` at all). Use `./model list --served` (or `./model list --served --size`) to see every live `ms/` model ID across all backends, or `./model names` / `./model list --config` for `llama-swap` config names.

The `stats` command shows all loaded models with context size, slots, state, and system memory:
```
======================================================================
MODEL                                              CTX  SLOTS    STATE
======================================================================
ms/gemma3:27.4b-q8_0                            32,768      1    ready
ms/codestral:22.2b-q8_0                         32,768      1    ready
======================================================================
TOTAL                                           65,536      2

System Memory: 65.2% used (83.5GB / 128.0GB)
```

### API Endpoints

Connect to port 5846 (Harmony proxy) for all models. The proxy handles Harmony encoding/decoding for GPT-OSS models automatically and passes through all other models unchanged.

```bash
# Chat completion (OpenAI-compatible) - use ms/default or any served ms/ model ID
curl http://127.0.0.1:5846/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "ms/default", "messages": [{"role": "user", "content": "Hello"}]}'

# GPT-OSS models work the same way - Harmony handled automatically
# Tool calls are fully supported for agentic workflows
curl http://127.0.0.1:5846/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "ms/gpt-oss-20b-derestricted-gguf-20.9b-q8_0", "messages": [{"role": "user", "content": "Hello"}]}'

# MXFP4 models route to Ollama automatically (llama.cpp doesn't support MXFP4)
curl http://127.0.0.1:5846/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "hf.co/Felladrin/gguf-MXFP4-gpt-oss-20b-Derestricted:latest", "messages": [{"role": "user", "content": "Hello"}]}'

# Embeddings - models with "embed" in name route to Ollama
curl http://127.0.0.1:5846/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "ms/nomic-embed-text-137m-f16", "input": "Hello world"}'

# List available models
curl http://127.0.0.1:5846/v1/models

# Health check
curl http://127.0.0.1:5846/health

# Direct llama-swap access (port 5847) - for debugging only
curl http://127.0.0.1:5847/running
curl -X POST "http://127.0.0.1:5847/unload?model=ms/gemma3:12.2b-q8_0"
```

## Configuration

### Environment Variables (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `HARMONY_PROXY_PORT` | 5846 | Client-facing API port (connects here) |
| `LLAMA_SWAP_PORT` | 5847 | Internal llama-swap port (proxy forwards here) |
| `OLLAMA_BASE` | http://localhost:11434 | Ollama backend URL for MXFP4 models |
| `MODEL_TTL` | 1800 | Idle timeout in seconds (30 min) |
| `MEMORY_PRESSURE_THRESHOLD` | 75 | Memory % to trigger auto-unload (increase to 85+ for 128GB systems) |
| `PRESSURE_CHECK_INTERVAL` | 30 | Seconds between memory pressure checks |
| `MIN_MODEL_AGE_SECONDS` | 5 | Minimum idle time before a model can be unloaded (protects recently-used models) |
| `MODELS_DIR` | ~/.cache/lm-studio/models | Where model symlinks are created (see below) |
| `BRIDGE_SCRIPT` | (bundled) | Path to lm-studio-ollama-bridge (uses submodule by default) |
| `MODEL_PREFIX` | `ms/` | Prefix for model names to distinguish from Ollama in Open WebUI |
| `DEFAULT_MODEL` | (unset) | Target for `{MODEL_PREFIX}default` (`ms/default`); set via `./model default <name>` |
| `DEFAULT_CTX_SIZE` | 8192 | Default context size for models without custom settings |
| `DEFAULT_PARALLEL` | 1 | Slots per model (1 = single-user, saves memory; 4 = multi-user) |
| `BRIDGE_SYNC_INTERVAL` | 3600 | Seconds between automatic syncs (when using start.sh) |
| `HARMONY_MODELS_CONFIG` | harmony_models.yaml | Path to Harmony models config file |
| `LM_STUDIO_BASE` | http://127.0.0.1:1234 | LM Studio backend URL (for models with `backend: lm_studio`) |
| `LMS_CLI_PATH` | lms | Path to LM Studio CLI (for auto-start) |
| `REMOTE_BACKENDS_CONFIG` | remote_backends.yaml | Optional gitignored YAML listing remote OpenAI-compatible backends |
| `REMOTE_MODELS_TIMEOUT_SECONDS` | 3 | Timeout (seconds) for remote `/v1/models` discovery |
| `PROXY_AUTH_KEYCHAIN_SERVICE` | (unset) | Optional macOS Keychain service name to require Bearer/`x-api-key` auth on the proxy |
| `PROXY_AUTH_ENV_VAR` | (unset) | Optional env var name for proxy Bearer/`x-api-key` auth (tests / Linux) |

### Models Directory Structure

The bridge syncs Ollama models to `MODELS_DIR` with this structure:

```
MODELS_DIR/
└── ollama/
    ├── gemma3/
    │   └── gemma3-11.8B-Q4_K_M.gguf  → (symlink to Ollama blob)
    ├── qwen3.5/
    │   └── qwen3.5-9.0B-Q8_0.gguf  → (symlink to Ollama blob)
    └── ...
```

**LM Studio is optional.** The default `MODELS_DIR` is LM Studio's cache directory, so if you have LM Studio installed, synced models appear in both UIs automatically. But you can set `MODELS_DIR` to any directory—the bridge creates the required structure.

### Storing Each Model Once

The goal is one copy of every model file on disk, used by every engine that can read it. Which
engines can read a file depends on its format:

| Format | Ollama | llama-server (llama-swap) | LM Studio | Where it's stored |
|---|---|---|---|---|
| Standard GGUF (Hugging Face: unsloth, bartowski, mradermacher, ...) | yes | yes | yes | where it was downloaded; the others link to it |
| Ollama's own GGUF variant (many Ollama library tags, e.g. `gemma4:*`) | yes | no | no | Ollama only |
| MLX (safetensors) | no | no | yes (MLX engine) | Hugging Face cache or LM Studio's folder, linked to the other |

Rules:

1. **Pull GGUF models through Ollama when you can: `./model pull hf.co/<org>/<repo>:<quant>`.**
   Ollama stores the file once, the bridge links it into `MODELS_DIR/ollama/`, and Ollama,
   llama-swap and LM Studio all use that one file.
2. **Use plain Ollama library tags (`gemma4:26b`) only when you want Ollama's own build.** More and
   more of them are Ollama's own GGUF variant, which only Ollama can run. When a standard GGUF of
   the same model exists on Hugging Face, prefer it (rule 1).
3. **Files only Ollama can read are listed in `bridge_exclude.yaml` (`ollama_only`).** The bridge
   doesn't link them, so LM Studio and llama-swap don't list models they can't load. model_serve
   still serves them through their `backend: ollama` routes in `custom_models.yaml`. To find them,
   load every linked file in llama-server; a file that fails with "wrong number of tensors" or a
   missing tensor or metadata key is Ollama's variant. List every name the model has in
   `ollama list`.
4. **LM Studio downloads are fine for GGUF.** Files under `MODELS_DIR/<publisher>/<model>/` are
   served by llama-swap too. Don't import them into Ollama (`ollama create FROM file.gguf`): that
   writes a second full copy into Ollama's blob store.
5. **MLX: one copy, linked to the other side.** `mlx_lm` (model_serve's MLX backend) downloads into
   the Hugging Face cache. To use the same model in LM Studio, link its files into
   `MODELS_DIR/<publisher>/<model>/` instead of downloading it again. llama-swap ignores MLX
   folders, because it only looks for `.gguf` files.
6. **Every model is security-scanned before it is linked.** Every sync (`./model pull`, `update`,
   `rm`, `sync`, and the hourly sync loop) runs [gguf-radar](https://github.com/Root0ne/gguf-radar)
   on any Ollama model file it hasn't scanned before, at background priority, before the bridge
   links anything. So a model pulled with plain `ollama pull`, or by another tool, is checked too.
   Each file is scanned once: its verdict is remembered by sha256 in `MODEL_SCAN_CACHE`, for that
   gguf-radar version (a new version rescans everything; a scan error is retried next sync). It looks for hidden payloads and poisoned chat templates without running either. A model
   that doesn't scan clean is added to `quarantined` in `bridge_exclude.yaml`, so it's never linked
   for LM Studio or llama-swap. Review it, then do one of three things:
   - **Delete it** (`./model rm`). This is often right: a file that hides data says its publisher acted maliciously.
   - **Repair it** (`./model repair <name>`). This rebuilds each weight file with `gguf-radar sanitize`,
     which removes data after the last tensor, non-zero padding and the unused bytes of zero-scale
     blocks without changing a weight the model uses. It then checks the copy scans CLEAN, re-creates
     the model from it with its own settings, and releases it from quarantine. Disk use peaks at
     about twice the model's size. A poisoned chat template isn't removed by rebuilding: add
     `--template original.jinja` (a trusted template, usually the original model's) or
     `--strip-template`. Repair is never automatic. It can't detect weights trained to misbehave,
     so only repair a model whose publisher you trust.
   - **If it's a false alarm**, record the file in `scan_reviewed.yaml` and delete its quarantined entry. LM Studio's own
   downloads aren't scanned automatically: run `./model scan` after downloading in LM Studio. `install.sh` installs
   gguf-radar from the reviewed commit pinned in `GGUF_RADAR_SOURCE`.

### Model Naming

Models are prefixed with `ms/` (model_serve) by default so you can distinguish them from Ollama models in Open WebUI:
- **model_serve**: `ms/gemma3:12.2b-q8_0`
- **Ollama**: `hf.co/mradermacher/Gemma-3-27B-Derestricted-GGUF:q8_0`

Change the prefix in `.env` by setting `MODEL_PREFIX` (or set to empty to disable).

### Custom Model Settings (Optional)

Custom settings are **optional** - the defaults work fine for most models. Add them later if you want to fine-tune specific models.

Edit `custom_models.yaml` to configure per-model settings:

```yaml
models:
  # Use model name WITHOUT the ms/ prefix (use ./model names to find names)
  # Standard settings
  gemma3:12.2b-q8_0:
    sampler_args: "--top-nsigma 1.5 --min-p 0.05 --temp 1.0"
    ctx_size: 32768

  # Alias: same model file, different settings (appears as ms/gemma3-creative)
  # Useful for having "creative" vs "precise" variants of the same model
  gemma3-creative:
    base_model: gemma3:12.2b-q8_0
    sampler_args: "--top-nsigma 2.0 --min-p 0.02 --temp 1.4"
    ctx_size: 8192  # Smaller context = less memory

  # Coding model with lower temperature
  codestral:22.2b-q8_0:
    sampler_args: "--top-nsigma 1.5 --min-p 0.05 --temp 0.4"
    ctx_size: 32768
    ttl: 3600  # Keep loaded longer for coding sessions

  # LM Studio backend - route model to LM Studio instead of llama-swap
  my-lm-studio-model:
    backend: lm_studio
    lm_studio_model: "model-name@quantization"  # Model identifier in LM Studio (from lms ls)
    sampler_args: --temp 0.4 --min-p 0.05 --top-p 0.95
    ctx_size: 32768
```

Available settings:
- `sampler_args`: Additional args appended to `llama-server` command (e.g. samplers, `--reasoning-budget`, `--cache-type-k q8_0`, `--override-kv`)
- `ctx_size`: Context size (overrides auto-estimated value based on model size)
- `ttl`: Custom idle timeout in seconds
- `aliases`: Extra `ms/` names served by the **same** loaded process (no reload; shown in `/v1/models` and `./model list --served`)
- `base_model`: Create a separate preset pointing to another model's GGUF file (same file on disk, different settings/process)
- `mmproj`: Vision projector GGUF path to enable multimodal image input via `--mmproj` (relative paths resolve against the repo directory; see `mmproj/README.md`)
- `jinja`: Explicitly enable (`true`) or disable (`false`) `--jinja` tool-calling/template parsing
- `chat_template_kwargs` / `chat_template_file`: Pass `--chat-template-kwargs` (e.g. `'{"enable_thinking": false}'`) or a custom Jinja template file
- `server_bin`: Per-model alternate `llama-server` binary (e.g. `bin/llama-server-dory` for architectures awaiting upstream `llama.cpp` merge; relative paths resolve against the repo directory)
- `cmd`: Full command override for custom OpenAI-compatible runtimes (supports `${SCRIPT_DIR}`, `${MODEL_PATH}`, and `${PORT}` placeholders)
- `backend`: Route to a different backend - `llama_swap` (default), `ollama`, `mlx`, or `lm_studio`
- `ollama_model` / `mlx_model` / `lm_studio_model`: Upstream model identifier for non-`llama_swap` backends

**LM Studio backend setup:**

1. Open LM Studio GUI and load the model you want to use
2. Enable the local server: Developer tab > Local Server > Start Server
3. The proxy will route requests to LM Studio on port 1234

**Note:** LM Studio's headless mode (`lms server start`) has a known issue where it cannot auto-load models. You must load models in the GUI before using them via the API.

**Supported parameters for LM Studio:** LM Studio's REST API is OpenAI-compatible and supports `temperature`, `top_p`, `top_k`, `min_p`, and `repeat_penalty` from `sampler_args`. However, `--top-nsigma` and `--repeat-last-n` are llama.cpp-specific and not supported via LM Studio.

**Sampler args** (passed to llama-server via `sampler_args`):

| Arg | Default | Description |
|-----|---------|-------------|
| `--temp` | 0.8 | Temperature (1.0 balanced, 1.4 creative, 0.4 coding) |
| `--top-k` | 40 | Top-k sampling (0 = disabled) |
| `--top-p` | 0.95 | Top-p / nucleus sampling (1.0 = disabled) |
| `--min-p` | 0.05 | Min-p sampling - filters tokens below X% of top token prob (0.0 = disabled) |
| `--top-nsigma` | -1 | Top-n-sigma - adaptive sampling based on logit std deviation (-1 = disabled, try 1.5-2.0) |
| `--repeat-penalty` | 1.0 | Penalize repeated tokens (1.0 = disabled) |
| `--presence-penalty` | 0.0 | Presence penalty for repetition (0.0 = disabled) |
| `--frequency-penalty` | 0.0 | Frequency penalty for repetition (0.0 = disabled) |
| `--reasoning-budget` | -1 | For thinking models: -1 = unlimited, 0 = disable thinking |
| `--reasoning-format` | none | For thinking models: `deepseek` extracts thoughts to `reasoning_content` |

**Recommended combinations:**
- **Balanced**: `--top-nsigma 1.5 --min-p 0.05 --temp 1.0` (top-p/top-k disabled)
- **Creative**: `--top-nsigma 2.0 --min-p 0.02 --temp 1.4`
- **Coding**: `--top-nsigma 1.5 --min-p 0.05 --temp 0.4`
- **Mistral models**: Use `--temp 0.7` (these models prefer lower temperature)

After editing, run `./model sync` to regenerate config. If llama-swap is running and the config changed, it will automatically restart to pick up the new settings. Configured `aliases:` are exposed in `GET /v1/models` (with `meta.llamaswap.type: "alias"` and `meta.llamaswap.modelID`) as well as `./model list --config` and `./model names`.

### Default Model Alias (`ms/default`)

On RAM-constrained laptops, configuring multiple apps (editors, agents, email clients, web UIs) to different models can accidentally load several large models at once. Set a single default model so every app can point at `ms/default` (or `{MODEL_PREFIX}default`) and share one loaded process:

```bash
# Point ms/default at any local or remote model (takes effect immediately; no restart)
./model default ms/gemma4-26b-a4b-it-q4_k_m

# Check the current default
./model default

# Remove ms/default
./model default --clear
```

`./model default` updates `DEFAULT_MODEL` in `.env` (gitignored, per-machine). `harmony_proxy` hot-reloads `.env` on change, exposes `ms/default` in `GET /v1/models` with `meta.model_serve.alias_of`, and resolves `ms/default` before routing — so it works seamlessly with `llama-swap`, `ollama`, `mlx`, `lm_studio`, and remote backends alike.

### Remote OpenAI-Compatible Backends (Optional)

You can expose models hosted on external/LAN OpenAI-compatible servers (vLLM, remote llama-server, LiteLLM, etc.) through the same port without committing private URLs or keys to git:

1. Copy `remote_backends.yaml.example` to `remote_backends.yaml` (gitignored) and define one or more named backends:
   ```yaml
   backends:
     gpu:
       base_url: http://gpu-box.local:8080/v1
       keychain_service: apikey:GPU_API_KEY
   ```
2. Store the API key in macOS Keychain (never in the YAML file; `harmony_proxy` queries `/usr/bin/security` directly so `launchd` services work without shell env vars, and refreshes once on HTTP 401):
   ```zsh
   read -rs "?Paste key: " K; echo; security add-generic-password -U -a "$USER" -s apikey:GPU_API_KEY -l apikey:GPU_API_KEY -T /usr/bin/security -w "$K"; echo "stored ${#K} chars"; unset K
   ```
3. Restart `model_serve`. Models from each remote backend's `GET /v1/models` are discovered dynamically and exposed as `{MODEL_PREFIX}<name>/<upstream_model_id>` (e.g. `ms/gpu/qwen3-72b`). If a remote host is offline, local models continue working normally.

### Optional Proxy Authentication

By default, `harmony_proxy` binds to `127.0.0.1` with no client authentication. To require a Bearer token (or `x-api-key` header) on all routes except `/health`:

1. Store a dedicated random key in macOS Keychain:
   ```zsh
   K=$(openssl rand -hex 32); security add-generic-password -U -a "$USER" -s apikey:MODEL_SERVE_API_KEY -l apikey:MODEL_SERVE_API_KEY -T /usr/bin/security -w "$K"; echo "stored ${#K} chars"; unset K
   ```
2. Set `PROXY_AUTH_KEYCHAIN_SERVICE=apikey:MODEL_SERVE_API_KEY` (or `PROXY_AUTH_ENV_VAR=MODEL_SERVE_API_KEY` on Linux) in `.env` and restart `model_serve`. When enabled, auth fails closed (`503`) if the secret cannot be loaded.

### Run as System Service (Recommended)

For persistent operation that survives logout and auto-starts on boot:

```bash
# Install and start the service
./setup_service.sh install

# Check status
./setup_service.sh status

# Stop/start the service
./setup_service.sh stop
./setup_service.sh start

# Uninstall completely
./setup_service.sh uninstall
```

This uses **launchd** on macOS and **systemd** on Linux. The service auto-restarts if it crashes and starts on login.

### Keep-Alive with Cron (Fallback)

If system services don't work for your setup, use cron as a fallback:

```bash
# Install cron job AND start server now
./setup_cron.sh start

# Check current status
./setup_cron.sh

# Remove cron job AND stop server
./setup_cron.sh stop
```

The cron job runs `./model start` hourly. If the server is already running, it exits immediately. If not, it starts the full stack.

**Note:** Cron jobs may not survive logout on some systems. Use `setup_service.sh` for reliable persistence.

## How It Works

1. **Ollama** downloads and manages model files (stored as blobs)
2. **model_scan.py** security-scans new Ollama GGUFs with `gguf-radar` and quarantines suspicious files before linking
3. **lm-studio-ollama-bridge** (bundled) creates symlinks in `MODELS_DIR` pointing to verified Ollama blobs
4. **generate_config.py** scans `MODELS_DIR` for GGUF files, merges `custom_models.yaml` (samplers, aliases, `mmproj`, `server_bin`, custom `cmd` runtimes), and writes `config.yaml`
5. **harmony_proxy.py** receives all API requests on port 5846:
   - Optional Bearer / `x-api-key` auth (`proxy_auth.py`)
   - Resolves `ms/default` (`default_model.py`) before routing
   - Routes Ollama-only, MXFP4, embedding, MLX, LM Studio, and remote backend (`remote_backends.py`) models to their respective servers
   - Applies Harmony encoding/decoding (with tool calls) for GPT-OSS models
   - Forwards standard GGUF and custom-runtime models to `llama-swap`
6. **llama-swap** spawns `llama-server` (or custom OpenAI-compatible runtimes) on demand
7. **pressure_unloader.py** monitors memory and unloads idle models using LRU across `llama-swap` and Ollama, checking `llama-server` `/metrics` so busy/queued requests are never interrupted
8. **sync_loop.sh** periodically re-syncs models and reloads `llama-swap` when config changes

## File Structure

```
model_serve/
├── model                      # Main CLI (pull, rm, list, names, default, scan, repair, sync, stats, start/stop)
├── start.sh                   # Start the server stack
├── stop.sh                    # Stop all services
├── status.sh                  # Check running status
├── install.sh                 # Install dependencies (including uv venv + gguf-radar)
├── setup_service.sh           # Install as system service (launchd/systemd)
├── setup_cron.sh              # Cron-based keep-alive (fallback)
├── harmony_proxy.py           # Client-facing proxy (routing, Harmony, tool calls, streaming)
├── default_model.py           # Proxy-level ms/default alias (DEFAULT_MODEL in .env)
├── remote_backends.py         # Generic remote OpenAI-compatible backends + Keychain auth
├── proxy_auth.py              # Optional Bearer / x-api-key authentication middleware
├── served_models.py           # Live /v1/models client, disk size + CTX resolver, table formatter
├── model_scan.py              # gguf-radar security scanner and scan cache
├── model_repair.py            # Quarantine repair via gguf-radar sanitize
├── generate_config.py         # Discover models → config.yaml
├── sync_bridge.sh             # Sync wrapper with PATH setup (used by sync_loop.sh)
├── sync_loop.sh               # Periodic sync loop (used by start.sh)
├── pressure_unloader.py       # Busy-aware LRU memory pressure monitor (llama-swap + Ollama)
├── custom_models.yaml         # Per-model samplers, aliases, vision mmproj, backends, custom runtimes
├── bridge_exclude.yaml        # Ollama-only and quarantined models excluded from LM Studio linking
├── harmony_models.yaml        # List of models requiring Harmony encoding
├── mmproj/                    # Vision projector GGUFs / symlinks (git-ignored) + README.md
├── ollama_fixes/              # Repo-stored Modelfile fixes re-applied after ollama pull
├── lm-studio-ollama-bridge/   # Submodule: Ollama-LM Studio sync tool
├── config.yaml                # Auto-generated llama-swap config (git-ignored)
├── remote_backends.yaml.example # Template for remote_backends.yaml (git-ignored)
├── .env.example               # Environment template
└── .env                       # Your local config (git-ignored)
```

## Troubleshooting

**Models not appearing after `ollama pull`:**

Use `./model pull` instead of `ollama pull` to automatically sync:
```bash
# Pull from Ollama registry
./model pull glm-4.7-flash:q4_K_M

# Pull from HuggingFace (use hf.co/ prefix)
./model pull hf.co/unsloth/GLM-4.7-Flash-GGUF:Q8_K_XL
```

If you already used `ollama pull` directly, run sync manually:
```bash
./model sync
```

**Server won't start:**
```bash
# Check if port is in use
lsof -i :5847

# Check llama-swap is installed
which llama-swap
```

**Model loading fails:**
```bash
# Check the model symlink exists (default MODELS_DIR shown)
ls -la ~/.cache/lm-studio/models/ollama/<model-name>/
```

**Bridge not built:**
```bash
./install.sh
```

**Models keep getting unloaded (memory pressure):**

If you have plenty of RAM but models keep unloading, raise the memory threshold in `.env`:
```bash
MEMORY_PRESSURE_THRESHOLD=85  # or higher for 128GB+ systems
```
Then restart the server.

**Check what's running:**
```bash
./model stats    # Show loaded models with resource usage
./status.sh      # Check all services
```

## License

MIT

## See my AGI Articles:

### [Pondering AGI](https://christopherdavidodom.substack.com/p/pondering-agi)
[![Pondering AGI](https://substackcdn.com/image/fetch/w_600,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2Fed39229d-fefd-4030-8b62-52f8cb2b0f05_1024x768.jpeg)](https://christopherdavidodom.substack.com/p/pondering-agi)

### [Pondering AGI Part 2](https://christopherdavidodom.substack.com/p/pondering-agi-part-2)
[![Pondering AGI Part 2](https://substackcdn.com/image/fetch/w_600,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F6815d224-5ae0-4e71-bd50-f14c3525cce9_725x522.png)](https://christopherdavidodom.substack.com/p/pondering-agi-part-2)

### [Pondering AGI Part 3](https://christopherdavidodom.substack.com/p/pondering-agi-part-3)
[![Pondering AGI Part 3](https://substackcdn.com/image/fetch/$s_!ooN_!,f_auto,q_auto:good,fl_progressive:steep/https%3A%2F%2Fsubstack-post-media.s3.amazonaws.com%2Fpublic%2Fimages%2F504d2f57-a02f-4313-b76e-aa279783df7f_796x568.png)](https://christopherdavidodom.substack.com/p/pondering-agi-part-3)

