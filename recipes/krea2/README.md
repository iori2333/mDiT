# Krea 2 Turbo (`krea2/t2i`)

Download and launch recipe for **Krea 2 Turbo NVFP4** (`Qwen3-VL-4B FP8` 12-tap text encoder + 28-layer `Krea2DiT` with 48:12 GQA + `Wan2.1` 2D tiled VAE), supporting native 4K (`3840×2160`) in 8 steps across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

All weights are hosted in the public [`Comfy-Org/Krea-2`](https://huggingface.co/Comfy-Org/Krea-2) repository (no gated approval required):

| Role | Local Path (under `models/`) | Hugging Face Source | Size |
| :--- | :--- | :--- | ---: |
| Text Encoder | `text_encoders/qwen3vl_4b_fp8_scaled.safetensors` | `Comfy-Org/Krea-2` | `5.24 GB` |
| Diffusion DiT | `diffusion_models/krea2_turbo_nvfp4.safetensors` | `Comfy-Org/Krea-2` | `7.67 GB` |
| VAE Decoder | `vae/qwen_image_vae.safetensors` | `Comfy-Org/Krea-2` | `254 MB` |

## Hardware & Residency Budgets

All architectures consume the exact same checkpoint files and select their execution kernels automatically at runtime:

| GPU Architecture | DiT Precision | Text Encoder | Attention (`D=128`) |
| :--- | :--- | :--- | :--- |
| **SM120 (Blackwell)** | Hybrid `W4A4` / `W4A8-FP8` | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM89 (Ada Lovelace)** | `W4A8-FP8` | `W8A8-FP8` | FP8→FP16 FA2 |
| **SM86 (Ampere)** | `W4A8-INT8` (`BK=128`) | `W8A16` (FP8→BF16 TC) | Full-INT8 SageAttention (`kv≥256`) / BF16 FA2 (`kv<256`) |

4K (`3840×2160`) peak VRAM by residency policy:

| `RESIDENCY` | Resident Components | 4K Peak VRAM | Default In |
| :--- | :--- | ---: | :--- |
| `stage_partitioned` | None (loads/unloads per stage) | `~9.4 GB` | `generate.sh` |
| `dit_resident` | DiT + VAE | `~9.6 GB` | `serve.sh` |
| `all_resident` | Text Encoder + DiT + VAE | `~11.7 GB` | Opt-in (`RESIDENCY=all_resident`) |

## Quick Start

### 1. Download Weights

```bash
./recipes/krea2/download.sh

# Optional: verify presence only, preview commands, or use a mirror
./recipes/krea2/download.sh --check
./recipes/krea2/download.sh --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/krea2/download.sh
```

### 2. Launch Server & Embedded Web UI

```bash
./recipes/krea2/serve.sh

# Open browser automatically and keep all stages resident on GPU 0
OPEN_UI=1 RESIDENCY=all_resident ./recipes/krea2/serve.sh

# Preview resolved command without launching
./recipes/krea2/serve.sh --dry-run
```

Verify readiness:

```bash
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/recipe
```

### 3. One-Shot CLI Generation

```bash
# Default native 4K (3840x2160, 8 steps)
./recipes/krea2/generate.sh

# Quick FHD run with custom prompt and output path
WIDTH=1920 HEIGHT=1088 PROMPT="A neon-lit Tokyo alley in autumn rain" OUTPUT=output/tokyo_fhd.png \
  ./recipes/krea2/generate.sh

# Fast preview with CFG
WIDTH=1024 HEIGHT=576 CFG_SCALE=3.0 NEGATIVE_PROMPT="blurry, lowres" \
  ./recipes/krea2/generate.sh --set steps=8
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
| `OUTPUT` | `./output/krea2.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` / `NEGATIVE_PROMPT` | from `request.json` | Prompt overrides (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `3840` / `2160` / `8` / `42` | Generation parameter overrides (`--set`) |
| `CFG_SCALE` / `SHIFT` / `USE_CUDA_GRAPH` | `1.0` / `1.15` / `true` | Sampling and CUDA Graph overrides (`--set`) |

## HTTP API Example

```bash
curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "prompt": "A serene alpine observatory under a starry twilight sky, dramatic lighting",
    "width": 1920,
    "height": 1088,
    "steps": 8,
    "seed": 42,
    "cfg_scale": 1.0,
    "shift": 1.15,
    "stream": false
  }'
```

## Measured Reference Performance

| GPU | Workload | Denoise (8 steps) | Cold E2E (Engine) |
| :--- | :--- | ---: | ---: |
| **RTX 3080 20GB (`SM86`)** | `1024×576`, `cfg=3.0` | **`6.91 s`** (`0.86 s/it`) | **`9.26 s`** |
| **RTX 3080 20GB (`SM86`)** | `1920×1088`, `cfg=1.0` | **`12.93 s`** (`1.62 s/it`) | **`15.48 s`** |
| **RTX 3080 20GB (`SM86`)** | `3840×2160` (4K), `cfg=1.0` | **`~81 s`** (`~10.1 s/it`) | **`~85 s`** |
| **RTX 5060 Ti 16GB (`SM120`)** | `3840×2160` (4K), `cfg=1.0` | **`~81 s`** (`~10.1 s/it`) | **`~92 s`** |
