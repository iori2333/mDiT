# mdit Recipes

Ready-to-run weight download scripts, server/CLI launch scripts, default Request JSON manifests, and per-architecture runtime notes organized by recipe.

## Directory Convention

```text
recipes/
  _common.sh            # Shared binary lookup and resumable Hugging Face download helpers
  <recipe>/
    README.md           # Model manifest, VRAM/residency budgets, quick start, API examples, baselines
    request.json        # Canonical Request JSON for preloading or one-shot CLI generation
    download.sh         # Fetch official weights into ./models (hf CLI with curl fallback, idempotent)
    serve.sh            # Launch `mdit serve` with recipe preloading, env overrides, and --dry-run
    generate.sh         # Run one-shot `mdit generate` with env overrides and --dry-run
```

All recipe scripts share a consistent interface:

- **Single-binary resolution**: Automatically locate `mdit` in `target/release/mdit`, `target/debug/mdit`, or `PATH` (override via `MDIT_BIN`).
- **Multi-arch by default**: All compiled GPU architectures (`SM120` Blackwell, `SM89` Ada Lovelace, `SM86` Ampere) consume the exact same checkpoint files and select their precision policy automatically at runtime via `arch_precision_policy`.
- **Download controls (`download.sh`)**:
  - Defaults to `./models` (override via `MODELS_DIR` or first positional directory argument).
  - Uses Hugging Face CLI (`hf download --local-dir`, resumable) when available and falls back to `curl -fL -C -` (override via `DOWNLOAD_TOOL=hf|curl`).
  - Supports `HF_ENDPOINT` (e.g. `https://hf-mirror.com`), `HF_TOKEN`, `--dry-run`, `--check`, and `--force`.
- **Launch controls (`serve.sh` / `generate.sh`)**:
  - Accept overrides via environment variables (`HOST`, `PORT`, `DEVICE`, `MODELS_DIR`, `OUTPUT_DIR`, `RESIDENCY`, `PRELOAD`, `OPEN_UI`, `PROMPT`, `WIDTH`, `HEIGHT`, `STEPS`, `SEED`, `OUTPUT`) or trailing CLI arguments forwarded via `"$@"`.
  - Support `--dry-run` to print the resolved `mdit` command without executing.

## Available Recipes

| Recipe ID | Pipeline & Weights | Gated HF Repo? | Path |
| :--- | :--- | :---: | :--- |
| **`krea2/t2i`** | Qwen3-VL-4B FP8 + Krea 2 Turbo NVFP4 + Wan2.1 VAE (`3840×2160`, 8 steps) | No | [`krea2/`](krea2/README.md) |
| **`flux3_klein/t2i`** | Qwen3-VL-4B FP8 + FLUX.3 Klein NVFP4 + FLUX.2 VAE (`1024×1024`, 16 steps, no CFG) | Yes (`black-forest-labs/flux-3-image-klein-comfy`) | [`flux3_klein/`](flux3_klein/README.md) |

> Both recipes share `models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors` (~4.9 GiB), so downloading one avoids re-downloading the text encoder for the other.

## Quick Start

```bash
# 1. Build multi-arch single binary (SM86 + SM89 + SM120)
cargo build --release

# 2. Download weights for a recipe (e.g. krea2 or flux3_klein)
./recipes/krea2/download.sh
# or
./recipes/flux3_klein/download.sh

# 3. Launch HTTP/SSE server + embedded Web UI with the recipe preloaded
./recipes/krea2/serve.sh
# or run a one-shot CLI generation
./recipes/flux3_klein/generate.sh
```
