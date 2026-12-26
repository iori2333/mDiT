# MOSS-Image (`moss_image/t2i` & `moss_image/i2i`)

Download and CLI generation scripts for **MOSS-Image** (`Qwen3.5-9B` W4A8-GPTQ ConvRot256 hybrid GatedDeltaNet + GatedAttention text encoder + `MOSS-Image SFT` 5B 42-layer INT8 ConvRot256 single-stream DiT with SiTU & 4D centered split-half RoPE + `FLUX.2` 512ch tiled VAE encoder & decoder + optional `Moss-Image-Edit` rank-64 LoRA) across SM120 (Blackwell), SM89 (Ada Lovelace), and SM86 (Ampere).

## Model Manifest

| Role | Local Path (under `models/`) | Hugging Face Source | Gated? | Size |
| :--- | :--- | :--- | :---: | ---: |
| Text Encoder | `text_encoders/qwen3.5_9b_w4a8_gptq.safetensors` | [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image) | No | `6.9 GiB` |
| Diffusion DiT | `diffusion_models/moss_image_sft_int8_convrot.safetensors` | [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image) | No | `5.1 GiB` |
| VAE (Enc + Dec) | `vae/flux2-vae.safetensors` *(or `flux2_vae_full.safetensors`)* | [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image) | No | `321 MiB` |
| Edit LoRA *(for `i2i` `edit` mode)* | `loras/moss_image_edit_lora_rank_64_bf16.safetensors` | [`Comfy-Org/MOSS-Image`](https://huggingface.co/Comfy-Org/MOSS-Image) | No | `284 MiB` |

> **Shared VAE**: `Comfy-Org/MOSS-Image`'s `vae/flux2-vae.safetensors` is SHA256-identical to `models/vae/flux2_vae_full.safetensors` used by `flux3_klein`. Both `download.sh` and `mdit` recognize either filename automatically without re-downloading.
>
> **Edit LoRA Auto-Discovery**: When `loras/moss_image_edit_lora_rank_64_bf16.safetensors` is present (fetched via `./recipes/moss_image/download.sh --with-edit-lora`), `moss_image/i2i` automatically attaches it (`strength=1.0`) and merges all 252 rank-64 patches directly on GPU in the ConvRot256 basis at load time (`+0.26 s` load, **0 runtime latency / 0 extra VRAM**). `MODE=sdedit` works with zero LoRAs.

## Execution & Residency Budgets

| Component | Quantization / Kernel Path | Notes |
| :--- | :--- | :--- |
| **Qwen3.5-9B Text Encoder** | `asym_w4a8_int8` (`group_size=16`, 16-entry codebook + FP8 `s_rel`) unpacked on-the-fly into W8A8-INT8 ConvRot256 GEMM (`m16n8k32.s8.s8.s32`) | 24 deterministic FP32 GatedDeltaNet layers + 8 GatedAttention (`D=256`, `rotary_dim=64`, 16:4 GQA) layers; CPU-mmap `embed_tokens` |
| **MOSS-Image 5B DiT** | `int8_tensorwise` ConvRot256 (`H_256 = H_4^{⊗4}/16`) W8A8-INT8 TC GEMM + fused RMSNorm/AdaLN/SiTU+ConvRot256+INT8 quant + static CUDA Graphs | 42 single-stream blocks (`3072d`, `8192` SiTU FFN); `i2i` `edit` mode precomputes `t=0` `ref_kv` ONCE (shared across `cond` + `uncond` and all 30 steps) and merges Edit LoRA in ConvRot256 basis at load time |
| **FLUX.2 Full VAE** | BF16 NHWC 2D Implicit-GEMM tiled encoder & decoder (`vae_tile_size=128`, `overlap=16`) | Reused directly with zero code duplication |

1K (`1024×1024`) VRAM by residency policy (measured on RTX 3080 20 GB):

| `RESIDENCY` | Resident Components | T2I VRAM | I2I (`edit`, 1 MP ref) VRAM | Typical Usage |
| :--- | :--- | ---: | ---: | :--- |
| `stage_partitioned` | None (loads/unloads per stage) | `~5.8 GB` peak | `~8.0 GB` peak | One-shot CLI default (`generate_*.sh`) |
| `dit_resident` | DiT + VAE | `~5.8 GB` resident | `~5.9 GB` resident (`~8.0 GB` peak) | `mdit serve` default (`request_*.json`) |
| `all_resident` | Qwen3.5-9B + DiT + VAE | **`9.21 GiB`** (`9,431 MiB`) | **`9.34 GiB`** (`9,563 MiB`) resident | Zero reload latency (`0.83–1.14 s` startup) |

## Quick Start

### 1. Download Weights

```bash
# Base weights (T2I + I2I SDEdit)
./recipes/moss_image/download.sh

# Base weights + official Edit LoRA (recommended for moss_image/i2i edit mode)
./recipes/moss_image/download.sh --with-edit-lora

# Verify presence, preview commands, or use a mirror
./recipes/moss_image/download.sh --with-edit-lora --check
./recipes/moss_image/download.sh --with-edit-lora --dry-run
HF_ENDPOINT=https://hf-mirror.com ./recipes/moss_image/download.sh --with-edit-lora
```

### 2. Web UI / HTTP Server

```bash
./target/release/mdit serve --open

# Optional: preload moss_image/t2i or moss_image/i2i at startup
./target/release/mdit serve --preload-request recipes/moss_image/request_t2i.json --residency all_resident --open
./target/release/mdit serve --preload-request recipes/moss_image/request_i2i.json --residency all_resident --open
```

### 3. One-Shot CLI Generation

#### Text-to-Image (`moss_image/t2i`)

```bash
# Default 1024x1024, 25 steps, er_sde, cfg=2.5
./recipes/moss_image/generate_t2i.sh

# Bilingual Chinese + English signage with official SkipLayerGuidance (layer 22)
PROMPT='A warm minimalist specialty coffee shop chalkboard menu reading "墨思咖啡 MOSS CAFE" and "今日手冲 TODAY SPECIAL"' \
  SLG_LAYER=22 SEED=101 OUTPUT=output/moss_cafe.png ./recipes/moss_image/generate_t2i.sh

# OpenMOSS official deterministic Euler sampling (50 steps, cfg=3.0)
SAMPLER=euler STEPS=50 CFG_SCALE=3.0 OUTPUT=output/moss_euler.png ./recipes/moss_image/generate_t2i.sh

# 2K widescreen (2048x1152)
WIDTH=2048 HEIGHT=1152 OUTPUT=output/moss_2k.png ./recipes/moss_image/generate_t2i.sh
```

#### Image-to-Image / Edit (`moss_image/i2i`)

```bash
# Official Moss-Image-Edit (auto-matches source size via width=0 height=0, 30 steps, euler+normal, cfg=4.0, slg=22)
REF_IMAGES=output/moss_image_t2i.png \
  PROMPT='Change only the white wool coat to a tailored crimson red leather trench coat. Keep the model, face, hair, pose, illuminated MOSS theatre marquee, wet street and composition unchanged.' \
  OUTPUT=output/moss_image_i2i.png ./recipes/moss_image/generate_i2i.sh

# Chinese text-editing instruction
REF_IMAGES=output/moss_image_t2i.png \
  PROMPT='仅将剧院上方巨大的发光灯泡招牌文字从 "MOSS" 修改为 "EDIT"，保持模特、服装、姿势与街道夜景构图完全不变。' \
  OUTPUT=output/moss_image_i2i_cn.png ./recipes/moss_image/generate_i2i.sh

# Multi-reference edit (up to 4 reference images, comma-separated)
REF_IMAGES="ref_scene.png,ref_garment.png" REF_MEGAPIXELS=0.5 WIDTH=1024 HEIGHT=1024 \
  PROMPT='Keep the person and street scene from the first photo, wearing the crimson leather coat from the second photo.' \
  OUTPUT=output/moss_image_multiref.png ./recipes/moss_image/generate_i2i.sh

# Zero-LoRA Rectified Flow SDEdit repaint (no Edit LoRA required)
REF_IMAGES=output/moss_image_t2i.png MODE=sdedit DENOISE=0.70 STEPS=25 CFG_SCALE=2.5 SAMPLER=er_sde SCHEDULER=simple SLG_LAYER=-1 \
  PROMPT='Golden-hour autumn twilight street scene with warm reflections' \
  OUTPUT=output/moss_image_sdedit.png ./recipes/moss_image/generate_i2i.sh

# Preview resolved command without executing
REF_IMAGES=output/moss_image_t2i.png ./recipes/moss_image/generate_i2i.sh --dry-run
```

## Configuration Overrides

### `generate_t2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_t2i.json` | Base Request JSON |
| `DEVICE` / `MODELS_DIR` / `RESIDENCY` | `0` / `./models` / `stage_partitioned` | Runtime overrides |
| `OUTPUT` | `./output/moss_image_t2i.png` | Output image path (`.png` / `.jpg` / `.webp`) |
| `PROMPT` / `NEGATIVE_PROMPT` | from `request_t2i.json` | Positive / negative prompt overrides (`--set`) |
| `WIDTH` / `HEIGHT` / `STEPS` / `SEED` | `1024` / `1024` / `25` / `42` | Dimensions (multiples of 16), step count, seed |
| `CFG_SCALE` / `SHIFT` / `SAMPLER` | `2.5` / `5.0` / `er_sde` | Guidance scale (`1.0` disables CFG), DiscreteFlow shift, `er_sde` or `euler` |
| `SLG_LAYER` / `SLG_START_PERCENT` / `SLG_END_PERCENT` | `-1` / `0.0` / `0.5` | SkipLayerGuidanceDiTSimple (`-1` off, `22` official negative-branch skip) |
| `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` / `USE_CUDA_GRAPH` | `128` / `16` / `true` | Tiled FLUX.2 VAE and static CUDA Graph controls |

### `generate_i2i.sh`

| Variable | Default | Notes |
| :--- | :--- | :--- |
| `REQUEST_FILE` | `./request_i2i.json` | Base Request JSON |
| `REF_IMAGES` *(or `INPUT_IMAGE`)* | *(required)* | Single path or comma-separated list of 1–4 reference images |
| `MODE` | `edit` | `edit` (official `t=0` Ref-KV + Edit LoRA) or `sdedit` (zero-LoRA repaint) |
| `PROMPT` / `NEGATIVE_PROMPT` | from `request_i2i.json` | Edit instruction and negative prompt |
| `WIDTH` / `HEIGHT` / `REF_MEGAPIXELS` | `0` / `0` / `1.0` | `0×0` auto-matches scaled `ref_images[0]` (Lanczos3, 16px aligned) |
| `STEPS` / `DENOISE` / `CFG_SCALE` / `SHIFT` | `30` / `1.0` / `4.0` / `5.0` | Official `Moss-Image-Edit` defaults (`sdedit` recommends `DENOISE=0.55–0.80`) |
| `SAMPLER` / `SCHEDULER` | `euler` / `normal` | `euler` or `er_sde`; `normal` (official Edit) or `simple` |
| `SLG_LAYER` / `SLG_START_PERCENT` / `SLG_END_PERCENT` | `22` / `0.0` / `1.0` | Official Edit workflow skips layer 22 on uncond across the full schedule |
| `SEED` / `VAE_TILE_SIZE` / `VAE_TILE_OVERLAP` / `USE_CUDA_GRAPH` | `42` / `128` / `16` / `true` | Seed, tiled FLUX.2 VAE, and static CUDA Graph controls |

## HTTP API Examples

```bash
# T2I
curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "recipe": "moss_image/t2i",
    "params": {
      "prompt": "Cinematic night street photograph under an illuminated theatre marquee spelling \"MOSS\"",
      "width": 1024, "height": 1024, "steps": 25, "cfg_scale": 2.5,
      "sampler": "er_sde", "shift": 5.0, "seed": 42
    },
    "stream": false
  }'

# I2I (load moss_image/i2i with auto-discovered Edit LoRA, then edit an output image)
curl -s http://127.0.0.1:8080/v1/recipes/load \
  -H "content-type: application/json" \
  -d '{"recipe": "moss_image/i2i", "residency": "all_resident", "models": {}}'

curl -s http://127.0.0.1:8080/v1/generate \
  -H "content-type: application/json" \
  -d '{
    "recipe": "moss_image/i2i",
    "params": {
      "reference_images": ["output:moss_image_t2i.png"],
      "mode": "edit",
      "prompt": "Change only the white wool coat to a tailored crimson red leather trench coat. Keep everything else unchanged.",
      "width": 0, "height": 0, "steps": 30, "cfg_scale": 4.0,
      "sampler": "euler", "scheduler": "normal", "slg_layer": 22, "slg_end_percent": 1.0, "seed": 42
    },
    "stream": false
  }'
```

## Measured Reference Performance

Measured on **NVIDIA GeForce RTX 3080 20 GB (`SM86`)** (`vae_tile_size=128`, `use_cuda_graph=true`):

| Recipe, Workload & Residency | VAE Enc | Text Load + Enc | DiT Load (+LoRA) | Cond + Ref-KV | Denoise | VAE Dec | Engine Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`t2i` `1024×1024` (`all_resident`, warm, 25 steps `er_sde`)** | — | `0.00 s` + **`184.0 ms`** | `0.00 s` | `5.4 ms` | **`15.70 s`** (`0.63 s/it`) | `0.15 s` | **`16.06 s`** |
| **`t2i` `1024×1024` (`stage_partitioned`, cold, 25 steps `er_sde`)** | — | `0.34 s` + **`181.9 ms`** | `0.45 s` | `5.9 ms` | **`15.21 s`** (`0.61 s/it`) | `0.15 s` | **`16.63 s`** |
| **`t2i` `2048×1152` (`stage_partitioned`, cold, 25 steps `er_sde`)** | — | `0.34 s` + **`183.1 ms`** | `0.45 s` | `6.5 ms` | **`42.07 s`** (`1.68 s/it`) | `0.85 s` | **`44.22 s`** |
| **`i2i` `edit` `1024×1024` (`all_resident`, warm, 30 steps `euler+normal` CFG 4 SLG 22)** | `74.7 ms` | `0.00 s` + **`94.3 ms`** | `0.00 s` | `2.4 ms` + **`311.5 ms`** | **`22.77 s`** (`0.76 s/it`) | `0.16 s` | **`23.43 s`** |
| **`i2i` `edit` `1024×1024` (`stage_partitioned`, cold, 30 steps `euler+normal`)** | `141–145 ms` | `0.34 s` + **`96.5–99.4 ms`** | `0.70 s` | `6.8–7.1 ms` + **`298.3–299.1 ms`** | **`21.98–22.13 s`** (`0.73–0.74 s/it`) | `0.15 s` | **`24.18–24.35 s`** |
| **`i2i` `sdedit` `1024×1024` (`stage_partitioned`, cold, 25 steps `er_sde`)** | `140.5 ms` | `0.34 s` + **`101.4 ms`** | `0.70 s` | `5.9 ms` | **`15.24 s`** (`0.61 s/it`) | `0.15 s` | **`17.09 s`** |
