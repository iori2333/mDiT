# FLUX.3 Klein (`flux3_klein/t2i`)

Download and launch recipe for **FLUX.3 Klein** (`Qwen3-VL-4B FP8` 8-tap right-padded text encoder + BFL mixed-precision `NVFP4 + BF16` Flow-Map DiT + `FLUX.2` 512ch tiled VAE), running 16 distilled steps without CFG using a single parameterized static CUDA Graph across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

| Role | Local Path (under `models/`) | Hugging Face Source | Gated? | Size |
| :--- | :--- | :--- | :---: | ---: |
| Text Encoder | `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | [`Comfy-Org/Qwen3-VL`](https://huggingface.co/Comfy-Org/Qwen3-VL) | No | `5.24 GB` |
| Diffusion DiT | `diffusion_models/flux3-image-klein-nvfp4.safetensors` | [`black-forest-labs/flux-3-image-klein-comfy`](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) | Yes | `5.28 GB` |
| VAE Decoder | `vae/flux2-vae.safetensors` | [`black-forest-labs/flux-3-image-klein-comfy`](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) | Yes | `336 MB` |

> **Gated repository access**: Before downloading from `black-forest-labs/flux-3-image-klein-comfy`, accept the license on its Hugging Face page and authenticate with `hf auth login` (or export `HF_TOKEN=hf_...`).
>
> **Filename compatibility**: `request.json` uses `"models": {}` so `mdit` automatically discovers both the current upstream names (`flux3-image-klein-nvfp4.safetensors`, `flux2-vae.safetensors`) and earlier local names (`flux3_image_klein_nvfp4.safetensors`, `flux2_vae_full.safetensors`); `download.sh` recognizes both and skips re-downloading existing files.

## Hardware & Residency Budgets

All architectures consume the exact same checkpoint files and select their execution kernels automatically at runtime:

| GPU Architecture | 28 NVFP4 DiT Blocks | 10 Official BF16 Blocks | Text Encoder | Attention (`D=128`) |
| :--- | :--- | :--- | :--- | :--- |
| **SM120 (Blackwell)** | Hybrid `W4A4` / `W4A8-FP8` | Native BF16 (cuBLASLt) | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM89 (Ada Lovelace)** | `W4A8-FP8` | Native BF16 (cuBLASLt) | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM86 (Ampere)** | `W4A8-INT8` (`BK=128`) | Native BF16 (cuBLASLt) | `W8A16` (FP8→BF16 TC) | Full-INT8 SageAttention (`kv≥256`) / BF16 FA2 (`kv<256`) |

1K (`1024×1024`) peak VRAM by residency policy:

| `RESIDENCY` | Resident Components | 1K Peak VRAM | Default In |
| :--- | :--- | ---: | :--- |
| `stage_partitioned` | None (loads/unloads per stage) | `~5.6 GB` | `generate.sh` |
| `dit_resident` | DiT + VAE | `~6.0 GB` | `serve.sh` |
| `all_resident` | Text Encoder + DiT + VAE | `~11.0 GB` | Opt-in (`RESIDENCY=all_resident`) |

## Quick Start

### 1. Download Weights

```bash
# Authenticate once for the gated BFL repository (or set HF_TOKEN)
hf auth login

./recipes/flux3_klein/download.sh

# Optional: verify presence only, preview commands, or use a mirror
./recipes/flux3_klein/download.sh --check
./recipes/flux3_klein/download.sh --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/flux3_klein/download.sh
```

### 2. Launch Server & Embedded Web UI

```bash
./recipes/flux3_klein/serve.sh

# Open browser automatically and keep all stages resident on GPU 0
OPEN_UI=1 RESIDENCY=all_resident ./recipes/flux3_klein/serve.sh

# Preview resolved command without launching
./recipes/flux3_klein/serve.sh --dry-run
```

Verify readiness:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/recipe
```

### 3. One-Shot CLI Generation

```bash
# Default 1024x1024, 16 steps (no CFG)
./recipes/flux3_klein/generate.sh

# 2K widescreen with custom prompt and output path
WIDTH=2048 HEIGHT=1152 PROMPT="A cozy rainy bookstore at dusk with warm glowing signs" \
  OUTPUT=output/bookstore_2k.png ./recipes/flux3_klein/generate.sh

# Override residency or steps directly
RESIDENCY=dit_resident STEPS=16 SEED=1234 ./recipes/flux3_klein/generate.sh
```

## Configuration Overrides

### `serve.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `MDIT_BIN` | auto (`target/release/mdit`) | Path to compiled `mdit` binary |
| `HOST` / `PORT` | `127.0.0.1` / `8080` | HTTP bind address and listen port |
| `DEVICE` | `0` | CUDA device ordinal |
| `MODELS_DIR` | `./models` | Root models directory |
| `OUTPUT_DIR` | `./output` | Directory for generated images & gallery |
| `RESIDENCY` | `dit_resident` | `stage_partitioned`, `dit_resident`, or `all_resident` |
| `PRELOAD` | `1` | Set `0` to start without preloading `request.json` |
| `PRELOAD_REQUEST` | `./request.json` | Request JSON used for startup preload |
| `OPEN_UI` | `0` | Set `1` to pass `--open` |

### `generate.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request.json` | Base Request JSON |
| `DEVICE` | `0` | CUDA device ordinal |
| `MODELS_DIR` | `./models` | Root models directory |
| `RESIDENCY` | `stage_partitioned` | `stage_partitioned`, `dit_resident`, or `all_resident` |
| `OUTPUT` | `./output/flux3_klein.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` | from `request.json` | Prompt override (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `1024` / `1024` / `16` / `42` | Generation parameter overrides (`--set`) |
| `ALPHA` / `USE_CUDA_GRAPH` | `16.0` / `true` | Flow-Map `alpha` and CUDA Graph overrides (`--set`) |

## HTTP API Example

```bash
curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "prompt": "close up portrait of an astronaut holding a glowing lantern, dramatic rim lighting",
    "width": 1024,
    "height": 1024,
    "steps": 16,
    "alpha": 16.0,
    "seed": 42,
    "stream": false
  }'
```

## Measured Reference Performance

| GPU | Workload | Residency | Denoise (16 steps) | VAE Decode | Engine Total |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **RTX 3080 20GB (`SM86`)** | `1024×1024`, 16 steps | `dit_resident` | **`5.05 s`** (`0.32 s/it`) | `0.22 s` | **`5.92 s`** |
| **RTX 3080 20GB (`SM86`)** | `1024×1024`, 16 steps | `stage_partitioned` | **`5.04 s`** (`0.315 s/it`) | `0.21 s` | **`6.72 s`** |
| **RTX 5060 Ti 16GB (`SM120`)** | `1024×1024`, 16 steps | `all_resident` | **`5.48 s`** (`0.34 s/it`) | `0.38 s` | **`5.99 s`** |
| **RTX 5060 Ti 16GB (`SM120`)** | `2048×1152` (2K), 16 steps | `stage_partitioned` | **`14.06 s`** (`0.88 s/it`) | `2.02 s` | **`19.88 s`** |
