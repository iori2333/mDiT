# mdit Recipes

Ready-to-run weight download scripts, one-shot CLI generation scripts (`generate_t2i.sh` / `generate_i2i.sh`), default Request JSON manifests, and per-architecture runtime notes organized by **model family**.

## Directory Convention

```text
recipes/
  _common.sh                # Shared binary lookup and resumable Hugging Face download helpers
  <model>/
    README.md               # Model manifest, VRAM/residency budgets, quick start, API examples, baselines
    download.sh             # Fetch shared official weights into ./models (hf CLI with curl fallback, idempotent)
    request_t2i.json        # Canonical Request JSON for text-to-image (`<model>/t2i`)
    request_i2i.json        # Canonical Request JSON for image-to-image (`<model>/i2i`)
    generate_t2i.sh         # Run one-shot `mdit generate` for T2I with env overrides and --dry-run
    generate_i2i.sh         # Run one-shot `mdit generate` for I2I with env overrides and --dry-run
```

> **Web UI / Server**: No per-recipe `serve.sh` wrapper is needed — run `./target/release/mdit serve --open` directly and switch between any compiled T2I / I2I recipe dynamically in the embedded Web UI (or pass `--preload-request recipes/<model>/request_t2i.json` when preloading at startup).

All recipe scripts share a consistent interface:

- **Single-binary resolution**: Automatically locate `mdit` in `target/release/mdit`, `target/debug/mdit`, or `PATH` (override via `MDIT_BIN`).
- **Multi-arch by default**: All compiled GPU architectures (`SM120` Blackwell, `SM89` Ada Lovelace, `SM86` Ampere) consume the exact same checkpoint files and select their precision policy automatically at runtime via `arch_precision_policy`.
- **Download controls (`download.sh`)**:
  - Defaults to `./models` (override via `MODELS_DIR` or first positional directory argument).
  - Uses Hugging Face CLI (`hf download --local-dir`, resumable) when available and falls back to `curl -fL -C -` (override via `DOWNLOAD_TOOL=hf|curl`).
  - Supports `HF_ENDPOINT` (e.g. `https://hf-mirror.com`), `HF_TOKEN`, `--dry-run`, `--check`, and `--force`.
- **CLI generation controls (`generate_t2i.sh` / `generate_i2i.sh`)**:
  - Accept overrides via environment variables (`DEVICE`, `MODELS_DIR`, `RESIDENCY`, `OUTPUT`, `PROMPT`, `WIDTH`, `HEIGHT`, `STEPS`, `SEED`, `INPUT_IMAGE` / `REF_IMAGES`, etc.) or trailing CLI arguments forwarded via `"$@"`.
  - Support `--dry-run` to print the resolved `mdit` command without executing.

## Available Model Families & Recipes

| Model Family | Recipes | Shared Weights | Gated HF Repo? | Path |
| :--- | :--- | :--- | :---: | :--- |
| **Krea 2 Turbo** | `krea2/t2i`, `krea2/i2i` | Qwen3-VL-4B FP8 + Krea 2 Turbo NVFP4 + Wan2.1 VAE | No | [`krea2/`](krea2/README.md) |
| **FLUX.3 Klein** | `flux3_klein/t2i`, `flux3_klein/i2i` | Qwen3-VL-4B FP8 + FLUX.3 Klein NVFP4 + FLUX.2 Full VAE | Yes (`black-forest-labs/flux-3-image-klein-comfy`) | [`flux3_klein/`](flux3_klein/README.md) |
| **MOSS-Image** | `moss_image/t2i`, `moss_image/i2i` | Qwen3.5-9B W4A8-GPTQ + MOSS-Image SFT INT8 ConvRot + FLUX.2 Full VAE *(+ optional Edit LoRA)* | No (`Comfy-Org/MOSS-Image`) | [`moss_image/`](moss_image/README.md) |

> T2I and I2I within each model family share the exact same checkpoint files (no additional weights required). `krea2` and `flux3_klein` share `models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors` (~5.24 GB), and `flux3_klein` and `moss_image` share the exact same FLUX.2 VAE (`models/vae/flux2-vae.safetensors` / `flux2_vae_full.safetensors`, ~321 MiB).

## Quick Start

```bash
# 1. Build multi-arch single binary (SM86 + SM89 + SM120)
cargo build --release

# 2. Download weights for a model family (covers both T2I and I2I)
./recipes/krea2/download.sh
./recipes/flux3_klein/download.sh
./recipes/moss_image/download.sh --with-edit-lora

# 3. Launch HTTP/SSE server + embedded Web UI (switch T2I / I2I recipes live in the browser)
./target/release/mdit serve --open

# 4. Or run one-shot CLI generation directly
./recipes/krea2/generate_t2i.sh
INPUT_IMAGE=output/krea2_t2i.png ./recipes/krea2/generate_i2i.sh

./recipes/flux3_klein/generate_t2i.sh
REF_IMAGES=output/flux3_klein_t2i.png ./recipes/flux3_klein/generate_i2i.sh

./recipes/moss_image/generate_t2i.sh
REF_IMAGES=output/moss_image_t2i.png ./recipes/moss_image/generate_i2i.sh
```
