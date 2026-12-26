# FLUX.3 Klein (`flux3_klein/t2i` & `flux3_klein/i2i`)

Download and CLI generation scripts for **FLUX.3 Klein** (`Qwen3-VL-4B FP8` 8-tap right-padded text encoder + BFL mixed-precision `NVFP4 + BF16` Flow-Map DiT + `FLUX.2` 512ch tiled VAE encoder/decoder), supporting both **Text-to-Image (`flux3_klein/t2i`)** and **1–10 Multi-Reference Editing (`flux3_klein/i2i`, `<ref_image_0>`, `<ref_image_1>`, ...)** using a single parameterized static CUDA Graph across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

Both `flux3_klein/t2i` and `flux3_klein/i2i` share the exact same weights (`emb_in.image_cond`, `content_mode_blocks.image_cond.0..4`, and the FLUX.2 VAE encoder are all built into the official checkpoints):

| Role | Local Path (under `models/`) | Hugging Face Source | Gated? | Size |
| :--- | :--- | :--- | :---: | ---: |
| Text Encoder | `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | [`Comfy-Org/Qwen3-VL`](https://huggingface.co/Comfy-Org/Qwen3-VL) | No | `5.24 GB` |
| Diffusion DiT | `diffusion_models/flux3-image-klein-nvfp4.safetensors` | [`black-forest-labs/flux-3-image-klein-comfy`](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) | Yes | `5.28 GB` |
| VAE Encoder & Decoder | `vae/flux2-vae.safetensors` | [`black-forest-labs/flux-3-image-klein-comfy`](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) | Yes | `336 MB` |

> **Gated repository access**: Before downloading from `black-forest-labs/flux-3-image-klein-comfy`, accept the license on its Hugging Face page and authenticate with `hf auth login` (or export `HF_TOKEN=hf_...`).
>
> **Filename compatibility**: `request_t2i.json` and `request_i2i.json` use `"models": {}` so `mdit` automatically discovers both upstream names (`flux3-image-klein-nvfp4.safetensors`, `flux2-vae.safetensors`) and earlier local names (`flux3_image_klein_nvfp4.safetensors`, `flux2_vae_full.safetensors`); `download.sh` recognizes both and skips re-downloading existing files.

## Hardware & Residency Budgets

All architectures consume the exact same checkpoint files and select their execution kernels automatically at runtime:

| GPU Architecture | 28 NVFP4 DiT Blocks | 10 Official BF16 Blocks | Text Encoder | Attention (`D=128`) |
| :--- | :--- | :--- | :--- | :--- |
| **SM120 (Blackwell)** | Hybrid `W4A4` / `W4A8-FP8` | Native BF16 (cuBLASLt) | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM89 (Ada Lovelace)** | `W4A8-FP8` (`BK=128` zero-SMEM-B) | Native BF16 (cuBLASLt) | `W8A8-FP8` | FP8→FP16 FA2 (fused Q-RoPE) |
| **SM86 (Ampere)** | `W4A8-INT8` (`BK=128`) | Native BF16 (cuBLASLt) | `W8A16` (FP8→BF16 TC) | Full-INT8 SageAttention (`kv≥256`, `br128` for `kv≤65536` / FP32-acc `d128` for `kv>65536`) / BF16 FA2 (`kv<256`) |

1K (`1024×1024`) peak VRAM by residency policy:

| `RESIDENCY` | Resident Components | 1K Peak VRAM | Typical Usage |
| :--- | :--- | ---: | :--- |
| `stage_partitioned` | None (loads/unloads per stage) | `~5.6 GB` | One-shot CLI default (`generate_*.sh`) |
| `dit_resident` | DiT + VAE | `~6.0 GB` | `mdit serve` default (`request_*.json`) |
| `all_resident` | Text Encoder + DiT + VAE | `~11.0 GB` | Opt-in (`RESIDENCY=all_resident`) |

## Quick Start

### 1. Download Shared Weights

```bash
# Authenticate once for the gated BFL repository (or set HF_TOKEN)
hf auth login

./recipes/flux3_klein/download.sh

# Optional: verify presence only, preview commands, or use a mirror
./recipes/flux3_klein/download.sh --check
./recipes/flux3_klein/download.sh --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/flux3_klein/download.sh
```

### 2. Web UI / HTTP Server

Launch `mdit serve` directly and select or switch between `flux3_klein/t2i` and `flux3_klein/i2i` inside the embedded Web UI:

```bash
./target/release/mdit serve --open

# Optional: preload T2I or I2I at startup
./target/release/mdit serve --preload-request recipes/flux3_klein/request_t2i.json --open
```

### 3. One-Shot CLI Generation

```bash
# Text-to-Image: default 1024x1024, 16 steps (no CFG)
./recipes/flux3_klein/generate_t2i.sh

# Text-to-Image: 2K widescreen with custom prompt and output path
WIDTH=2048 HEIGHT=1152 PROMPT="A cozy rainy bookstore at dusk with warm glowing signs" \
  OUTPUT=output/bookstore_2k.png ./recipes/flux3_klein/generate_t2i.sh

# Image-to-Image: single-reference edit (1024x1024, 16 steps)
REF_IMAGES=output/flux3_klein_t2i.png \
  PROMPT="In <ref_image_0>, re-render the scene under dramatic cyberpunk neon lighting with vibrant cyan and magenta rim highlights" \
  OUTPUT=output/flux3_edit.png ./recipes/flux3_klein/generate_i2i.sh

# Image-to-Image: multi-reference composition (comma-separated paths)
REF_IMAGES="output/flux3_klein_t2i.png,output/krea2_t2i.png" \
  PROMPT="Place the subject from <ref_image_0> standing on the mountain path in front of the observatory from <ref_image_1> under a starry twilight sky" \
  OUTPUT=output/flux3_compose.png ./recipes/flux3_klein/generate_i2i.sh

# Preview resolved commands without executing
./recipes/flux3_klein/generate_t2i.sh --dry-run
REF_IMAGES="output/flux3_klein_t2i.png,output/krea2_t2i.png" ./recipes/flux3_klein/generate_i2i.sh --dry-run
```

## Configuration Overrides

### `generate_t2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_t2i.json` | Base Request JSON |
| `DEVICE` / `MODELS_DIR` / `RESIDENCY` | `0` / `./models` / `stage_partitioned` | Runtime overrides |
| `OUTPUT` | `./output/flux3_klein_t2i.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` | from `request_t2i.json` | Prompt override (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `1024` / `1024` / `16` / `42` | Generation parameter overrides (`--set`) |
| `ALPHA` / `USE_CUDA_GRAPH` | `16.0` / `true` | Flow-Map `alpha` and CUDA Graph overrides (`--set`) |
| `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` | `128` / `16` | Tiled FLUX.2 VAE controls (`--set`) |

### `generate_i2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_i2i.json` | Base Request JSON |
| `REF_IMAGES` | *(required)* | Single path or comma-separated list of 1–10 reference images (alias: `INPUT_IMAGE`) |
| `OUTPUT` | `./output/flux3_klein_i2i.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` | from `request_i2i.json` | Edit/composition prompt referencing `<ref_image_0>`, `<ref_image_1>`, ... |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `1024` / `1024` / `16` / `42` | Output dimensions (multiple of 16), step count, and seed |
| `ALPHA` / `DENOISE` / `REF_MEGAPIXELS` | `16.0` / `1.0` / `1.0` | Flow-Map `alpha`, optional SDEdit blend, and reference scale target (MP) |
| `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` / `USE_CUDA_GRAPH` | `128` / `16` / `true` | Tiled FLUX.2 VAE and CUDA Graph overrides (`--set`) |

## HTTP API Examples

```bash
# T2I
curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "recipe": "flux3_klein/t2i",
    "params": {
      "prompt": "close up portrait of an astronaut holding a glowing lantern, dramatic rim lighting",
      "width": 1024,
      "height": 1024,
      "steps": 16,
      "alpha": 16.0,
      "seed": 42
    },
    "stream": false
  }'

# I2I (HTTP requires data:image/... base64 URL or output:<filename>)
curl -N http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -H "accept: text/event-stream" \
  -d '{
    "recipe": "flux3_klein/i2i",
    "save_name": "auto",
    "params": {
      "reference_images": ["output:flux3_klein_t2i.png"],
      "prompt": "In <ref_image_0>, re-render under dramatic golden sunset studio rim light, preserving exact subject identity",
      "width": 1024,
      "height": 1024,
      "steps": 16,
      "seed": 42
    }
  }'
```

## Measured Reference Performance

Measured on **RTX 3080 20 GB (`SM86`)** (`stage_partitioned` cold unless noted, `vae_tile_size=128`, `use_cuda_graph=true`), **NVIDIA L4 24 GB (`SM89`, 72 W TDP)**, and **RTX 5060 Ti 16 GB (`SM120`)**:

| GPU & Recipe | Workload | VAE Enc | Denoise | VAE Dec | Engine Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **RTX 3080 (`SM86`) · `flux3_klein/t2i`** | `1024×1024`, 16 steps | — | **`4.88 s`** (`0.305 s/it`) | `0.15 s` | **`6.49 s`** |
| **RTX 3080 (`SM86`) · `flux3_klein/t2i`** | `2048×2048`, 16 steps | — | **`26.35 s`** (`1.65 s/it`) | `1.23 s` | **`29.07 s`** |
| **RTX 3080 (`SM86`) · `flux3_klein/t2i`** | `4096×4096` (`T=66,048`), 16 steps | — | **`261.54 s`** (`16.35 s/it`) | `3.54 s` | **`266.69 s`** |
| **RTX 3080 (`SM86`) · `flux3_klein/i2i`** | `1024×1024`, 1 ref, 16 steps | `0.14 s` | **`10.56 s`** (`0.66 s/it`) | `0.15 s` | **`12.45 s`** |
| **RTX 3080 (`SM86`) · `flux3_klein/i2i`** | `2048×2048`, 1 ref, 16 steps | `0.14 s` | **`36.47 s`** (`2.28 s/it`) | `1.27 s` | **`39.54 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `flux3_klein/t2i`** | `1024×1024`, 16 steps (`dit_resident`) | — | **`8.09 s`** (`0.51 s/it`) | `0.28 s` | **`11.61 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `flux3_klein/t2i`** | `3840×2160` (4K 16:9), 16 steps | — | **`116.95 s`** (`7.31 s/it`) | `4.34 s` | **`129.19 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `flux3_klein/i2i`** | `1024×1024`, 1 ref, 16 steps (`dit_resident`) | `0.25 s` | **`17.86 s`** (`1.12 s/it`) | `0.29 s` | **`21.52 s`** |
| **NVIDIA L4 (`SM89`, 72W) · `flux3_klein/i2i`** | `2048×1152` (2K), 1 ref, 16 steps | `0.25 s` | **`32.88–34.69 s`** (`2.06–2.17 s/it`) | `1.70 s` | **`43.86–45.69 s`** |
| **RTX 5060 Ti (`SM120`) · `flux3_klein/t2i`** | `1024×1024`, 16 steps (`all_resident`) | — | **`5.48 s`** (`0.34 s/it`) | `0.38 s` | **`5.99 s`** |
| **RTX 5060 Ti (`SM120`) · `flux3_klein/t2i`** | `2048×1152` (2K), 16 steps | — | **`14.06 s`** (`0.88 s/it`) | `2.02 s` | **`19.88 s`** |
