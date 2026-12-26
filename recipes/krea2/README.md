# Krea 2 Turbo (`krea2/t2i` & `krea2/i2i`)

Download and CLI generation scripts for **Krea 2 Turbo NVFP4** (`Qwen3-VL-4B FP8` 12-tap text encoder + 28-layer `Krea2DiT` with 48:12 GQA + `Wan2.1` 2D tiled VAE encoder/decoder), supporting both **Text-to-Image (`krea2/t2i`, native 1K–4K)** and **Image-to-Image (`krea2/i2i`, Rectified Flow SDEdit & native `index_timestep_zero` reference conditioning)** across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

Both `krea2/t2i` and `krea2/i2i` share the exact same weights hosted in the public [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2) repository (no gated approval required):

| Role | Local Path (under `models/`) | Hugging Face Source | Size |
| :--- | :--- | :--- | ---: |
| Text Encoder | `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | `Comfy-Org/Krea-2` | `5.24 GB` |
| Diffusion DiT | `diffusion_models/krea2_turbo_nvfp4.safetensors` | `Comfy-Org/Krea-2` | `7.67 GB` |
| VAE Encoder & Decoder | `vae/qwen_image_vae.safetensors` | `Comfy-Org/Krea-2` | `254 MB` |

## Hardware & Residency Budgets

All architectures consume the exact same checkpoint files and select their execution kernels automatically at runtime:

| GPU Architecture | DiT Precision | Text Encoder | Attention (`D=128`) |
| :--- | :--- | :--- | :--- |
| **SM120 (Blackwell)** | Hybrid `W4A4` / `W4A8-FP8` | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM89 (Ada Lovelace)** | `W4A8-FP8` (`BK=128` zero-SMEM-B) | `W8A8-FP8` | FP8→FP16 FA2 (fused Q-RoPE) |
| **SM86 (Ampere)** | `W4A8-INT8` (`BK=128`) | `W8A16` (FP8→BF16 TC) | Full-INT8 SageAttention (`kv≥256`, `br128` for `kv≤65536` / FP32-acc `d128` for `kv>65536`) / BF16 FA2 (`kv<256`) |

4K (`3840×2160`) peak VRAM by residency policy:

| `RESIDENCY` | Resident Components | 4K Peak VRAM | Typical Usage |
| :--- | :--- | ---: | :--- |
| `stage_partitioned` | None (loads/unloads per stage) | `~9.4 GB` | One-shot CLI default (`generate_*.sh`) |
| `dit_resident` | DiT + VAE | `~9.6 GB` | `mdit serve` default (`request_*.json`) |
| `all_resident` | Text Encoder + DiT + VAE | `~11.7 GB` | Opt-in (`RESIDENCY=all_resident`) |

## Quick Start

### 1. Download Shared Weights

```bash
./recipes/krea2/download.sh

# Optional: verify presence only, preview commands, or use a mirror
./recipes/krea2/download.sh --check
./recipes/krea2/download.sh --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/krea2/download.sh
```

### 2. Web UI / HTTP Server

Launch `mdit serve` directly and select or switch between `krea2/t2i` and `krea2/i2i` inside the embedded Web UI:

```bash
./target/release/mdit serve --open

# Optional: preload T2I or I2I at startup
./target/release/mdit serve --preload-request recipes/krea2/request_t2i.json --open
```

### 3. One-Shot CLI Generation

```bash
# Text-to-Image: default 1024x1024 (8 steps)
./recipes/krea2/generate_t2i.sh

# Text-to-Image: native 4K with custom prompt
WIDTH=3840 HEIGHT=2160 PROMPT="A neon-lit Tokyo alley in autumn rain" OUTPUT=output/tokyo_4k.png \
  ./recipes/krea2/generate_t2i.sh

# Image-to-Image: default SDEdit (1024x1024, 8 steps, denoise=0.75)
INPUT_IMAGE=output/krea2_t2i.png ./recipes/krea2/generate_i2i.sh

# Image-to-Image: custom prompt, widescreen resolution, and denoise strength
INPUT_IMAGE=output/krea2_t2i.png WIDTH=1024 HEIGHT=576 DENOISE=0.70 \
  PROMPT="Anime winter sunrise over the alpine observatory covered in fresh snow, warm peach clouds" \
  OUTPUT=output/krea2_winter.png ./recipes/krea2/generate_i2i.sh

# Preview resolved commands without executing
./recipes/krea2/generate_t2i.sh --dry-run
INPUT_IMAGE=output/krea2_t2i.png ./recipes/krea2/generate_i2i.sh --dry-run
```

## Configuration Overrides

### `generate_t2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_t2i.json` | Base Request JSON |
| `DEVICE` / `MODELS_DIR` / `RESIDENCY` | `0` / `./models` / `stage_partitioned` | Runtime overrides |
| `OUTPUT` | `./output/krea2_t2i.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` / `NEGATIVE_PROMPT` | from `request_t2i.json` | Prompt overrides (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `1024` / `1024` / `8` / `42` | Generation parameter overrides (`--set`) |
| `CFG_SCALE` / `SHIFT` / `USE_CUDA_GRAPH` | `1.0` / `1.15` / `true` | Sampling and CUDA Graph overrides (`--set`) |
| `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` | `128` / `8` | Tiled Wan2.1 VAE controls (`--set`) |

### `generate_i2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_i2i.json` | Base Request JSON |
| `INPUT_IMAGE` | *(required)* | Local image path (CLI) or `output:<filename>` |
| `MODE` | `sdedit` | `sdedit` (Rectified Flow noise-scaled repaint) or `reference` (`index_timestep_zero`) |
| `OUTPUT` | `./output/krea2_i2i.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` / `NEGATIVE_PROMPT` | from `request_i2i.json` | Prompt overrides (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `DENOISE` | `1024` / `1024` / `8` / `0.75` | Dimensions (multiple of 16), step count, and denoise strength in `(0, 1]` |
| `SEED` / `CFG_SCALE` / `SHIFT` / `REF_MEGAPIXELS` | `42` / `1.0` / `1.15` / `1.0` | Sampling and reference-mode scale overrides (`--set`) |
| `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` / `USE_CUDA_GRAPH` | `128` / `8` / `true` | VAE tiling and CUDA Graph overrides (`--set`) |

## HTTP API Examples

```bash
# T2I
curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "recipe": "krea2/t2i",
    "params": {
      "prompt": "A serene alpine observatory under a starry twilight sky, dramatic lighting",
      "width": 1920,
      "height": 1088,
      "steps": 8,
      "seed": 42
    },
    "stream": false
  }'

# I2I (HTTP requires data:image/... base64 URL or output:<filename>)
curl -N http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -H "accept: text/event-stream" \
  -d '{
    "recipe": "krea2/i2i",
    "save_name": "auto",
    "params": {
      "input_image": "output:krea2_t2i.png",
      "mode": "sdedit",
      "prompt": "Richly textured oil painting at golden hour, dramatic warm light",
      "width": 1024,
      "height": 1024,
      "steps": 8,
      "denoise": 0.75,
      "seed": 42
    }
  }'
```

## Measured Reference Performance

Measured on **RTX 3080 20 GB (`SM86`)** (`stage_partitioned` cold unless noted, `vae_tile_size=128`, `use_cuda_graph=true`), **NVIDIA L4 24 GB (`SM89`, 72 W TDP)**, and **RTX 5060 Ti 16 GB (`SM120`)**:

| GPU & Recipe | Resolution & Steps | VAE Enc | Denoise | VAE Dec | Engine Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **RTX 3080 (`SM86`) · `krea2/t2i`** | `1024×1024`, 8 steps | — | **`5.99 s`** (`0.75 s/it`) | `0.08 s` | **`8.28 s`** |
| **RTX 3080 (`SM86`) · `krea2/t2i`** | `2048×2048`, 8 steps | — | **`31.43 s`** (`3.93 s/it`) | `0.67 s` | **`34.35 s`** |
| **RTX 3080 (`SM86`) · `krea2/t2i`** | `3840×2160` (4K 16:9), 4 steps | — | **`38.54 s`** (`9.64 s/it`) | `0.89 s` | **`41.68 s`** |
| **RTX 3080 (`SM86`) · `krea2/t2i`** | `4096×4096` (4K 1:1, `T>65536`), 4 steps | — | **`132.22 s`** (`33.05 s/it`) | `1.84 s` | **`136.40 s`** |
| **RTX 3080 (`SM86`) · `krea2/i2i`** | `1024×1024`, 4 steps (`sdedit`) | `0.12 s` | **`3.02 s`** (`0.76 s/it`) | `0.08 s` | **`5.40 s`** |
| **RTX 3080 (`SM86`) · `krea2/i2i`** | `2048×2048`, 8 steps (`sdedit`) | `0.46 s` | **`31.17 s`** (`3.90 s/it`) | `0.67 s` | **`34.54 s`** |
| **RTX 3080 (`SM86`) · `krea2/i2i`** | `4096×4096` (`T>65536`), 4 steps (`sdedit`) | `1.17 s` | **`131.95 s`** (`32.99 s/it`) | `1.84 s` | **`137.26 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `krea2/t2i`** | `1024×1024`, 8 steps (`dit_resident`) | — | **`10.37 s`** (`1.30 s/it`) | `0.15 s` | **`13.93 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `krea2/t2i`** | `3840×2160` (4K 16:9), 8 steps | — | **`130.92 s`** (`16.37 s/it`) | `1.74 s` | **`144.66 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `krea2/i2i`** | `1024×1024`, 8 steps (`sdedit`, `dit_resident`) | `0.21 s` | **`10.36 s`** (`1.30 s/it`) | `0.15 s` | **`13.89 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `krea2/i2i`** | `1024×1024`, 8 steps (`reference`, `dit_resident`) | `0.21 s` | **`22.72 s`** (`2.84 s/it`) | `0.16 s` | **`26.50 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `krea2/i2i`** | `3840×2160` (4K 16:9), 4 steps (`sdedit`) | `1.26 s` | **`64.87 s`** (`16.22 s/it`) | `1.79 s` | **`79.22 s`** |
| **RTX 5060 Ti (`SM120`) · `krea2/t2i`** | `3840×2160` (4K 16:9), 8 steps | — | **`80.98 s`** (`10.12 s/it`) | `1.50 s` | **`92.10 s`** |
