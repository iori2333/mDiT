# mdit

A single-binary static C++20/CUDA + Rust text-to-image and image-to-image inference engine with an embedded React + TypeScript + Sass studio UI. Zero Python, PyTorch, or CUTLASS runtime dependencies.

## Highlights

- **Single Executable**: Compiles into a standalone `mdit` binary bundling static C++/CUDA kernels, all built-in recipes, the Axum HTTP/WebSocket server, the embedded Web UI, and gzip-compressed Qwen tokenizer assets.
- **Multi-Arch CUDA Backend**: Unified architecture precision policy across SM120 Blackwell (`W4A4` / `W4A8-FP8` hybrid NVFP4 GEMM, `W8A8` FP8 GEMM, FP8→FP16 GQA FA2), SM89 Ada Lovelace (`W4A8-FP8` NVFP4 GEMM, `W8A8` FP8 GEMM, FP8→FP16 GQA FA2), and SM86 Ampere (`W4A8-INT8` `BK=128` zero-SMEM-B NVFP4 GEMM + `W8A16` bit-exact FP8→BF16 GEMM + fused Q/K RoPE `BR=128` direct-INT32 Full-INT8 SageAttention & short-seq BF16→FP32 FA2), plus K-loop fused multi-LoRA, single parameterized static CUDA Graphs, and 2D NHWC Implicit-GEMM tiled VAE encoders & decoders (`Wan2.1 VAE` and `FLUX.2 Full VAE`, BF16/FP16 templated).
- **Compile-Time GPU Arch Selection**: Default builds bundle all supported GPU architectures (`sm86` + `sm89` + `sm120`) and all static recipes into one multi-arch binary via `cxx` (zero hand-written C ABI); single-arch builds remain selectable via Cargo features (`sm86`, `sm89`, `sm120`).
- **Dynamic Recipe Registry & Schema-Driven UI**: `mdit serve` starts immediately without preloading weights; each recipe declares its own `model_schema`, `request_schema` (including `image` and multi-reference `image_list` upload/gallery widgets), and `pipeline_spec`, and the Web UI renders controls dynamically, scans local `models/`, embeds PNG/JPEG metadata, and validates drag-and-drop Request JSON files.
- **Cooperative GPU Cancellation**: Cancelling an active request, disconnecting WebSocket, switching/unloading a recipe, or sending `SIGINT` (`Ctrl+C`) cleanly interrupts running CUDA loops at the next step/tile boundary and releases VRAM.

## Supported Recipes

| Recipe ID | Pipeline & Precision | Default | Recipe Scripts |
| --- | --- | --- | --- |
| **`krea2/t2i`** | Qwen3-VL-4B (12-tap, SM89/120 W8A8 FP8 · SM86 W8A16) + Krea 2 DiT (SM120 Hybrid W4A4/W4A8-FP8 · SM89 W4A8-FP8 · SM86 W4A8-INT8 + SageAttn) + Wan2.1 2D VAE | `3840×2160`, 8 steps | [`recipes/krea2/`](recipes/krea2/README.md) |
| **`krea2/i2i`** | Wan2.1 2D Tiled VAE Encoder/Decoder + Qwen3-VL-4B + Krea 2 DiT (`sdedit` Rectified Flow repaint & native `index_timestep_zero` reference mode, single parameterized CUDA Graph) | `1024×1024`, 8 steps (`denoise=0.75`) | [`recipes/krea2/`](recipes/krea2/README.md) |
| **`flux3_klein/t2i`** | Qwen3-VL-4B (8-tap right-pad, SM89/120 W8A8 FP8 · SM86 W8A16) + FLUX.3 Klein Flow-Map DiT (SM120 Hybrid W4A4/W4A8-FP8 · SM89 W4A8-FP8 · SM86 W4A8-INT8 + SageAttn + official BF16 blocks) + FLUX.2 512ch VAE | `1024×1024`, 16 steps (no CFG) | [`recipes/flux3_klein/`](recipes/flux3_klein/README.md) |
| **`flux3_klein/i2i`** | FLUX.2 512ch Tiled VAE Encoder/Decoder + Qwen3-VL-4B + FLUX.3 Klein native multi-reference DiT (1–10 `<ref_image_N>` refs via `image_cond` early blocks + 3-span joint blocks + 4D RoPE, single CUDA Graph) | `1024×1024`, 16 steps (no CFG) | [`recipes/flux3_klein/`](recipes/flux3_klein/README.md) |
| **`moss_image/t2i`** | Qwen3.5-9B (`asym_w4a8_int8` ConvRot256, 24 GatedDeltaNet + 8 GatedAttn D=256) + MOSS-Image 5B DiT (42-layer W8A8-INT8 ConvRot256 + SiTU + 4D centered split-half RoPE + ER-SDE/Euler + optional SLG + CUDA Graph) + FLUX.2 512ch VAE | `1024×1024`, 25 steps (`er_sde`, CFG 2.5) | [`recipes/moss_image/`](recipes/moss_image/README.md) |
| **`moss_image/i2i`** | FLUX.2 512ch Tiled VAE Encoder/Decoder + Qwen3.5-9B + MOSS-Image 5B DiT (load-time ConvRot256 Edit LoRA merge + one-shot `t=0` Ref-KV cache for 1–4 refs + `euler`/`normal` + SLG=22, plus zero-LoRA `sdedit` mode) | `1024×1024` (auto-match), 30 steps (`euler`, CFG 4.0) | [`recipes/moss_image/`](recipes/moss_image/README.md) |
| **`qwen_image21/t2i`** | Qwen3-VL-8B and Qwen-Image 2.1 INT8 ConvRot, BF16 VAE, optional LoRA | `768×768`, 40 steps | [Example](examples/qwen_image21_t2i_request.example.json) |
| **`qwen_image21/i2i`** | 1–16 references and an optional grayscale edit mask | `768×768`, 40 steps | [Example](examples/qwen_image21_i2i_request.example.json) |

See [resident sessions](docs/residency.md) for model filenames, adapter requirements, lifecycle and repeatable latency tests.

## Supported GPU Architectures & Unified Precision Policy

All target GPU architectures consume the exact same checkpoint files (ComfyUI NVFP4 DiT + official `qwen3vl_4b_fp8_scaled` text encoder + BF16 VAE) and select their precision path automatically at runtime via `arch_precision_policy`:

| GPU Architecture | NVFP4 DiT (Smooth / Sensitive) | FP8 Text Encoder | Attention (`D=128`) | Measured E2E Highlights |
| --- | --- | --- | --- | --- |
| **SM120 (Blackwell, RTX 50xx)** | `W4A4` / `W4A8-FP8` Hybrid | `W8A8-FP8` (FP32 acc) | FP8→FP16 FA2 | RTX 5060 Ti 16 GB: Krea 2 4K **`~81 s`** denoise; FLUX.3 1K **`5.33 s`** denoise; MOSS T2I 1K **`17.39 s`** / 2K **`47.08 s`**, I2I edit 1K **`24.36 s`** (`ref_kv 353.9 ms`) |
| **SM89 (Ada Lovelace, RTX 40xx / L4)** | `W4A8-FP8` / `W4A8-FP8` | `W8A8-FP8` (FP32 acc) | FP8→FP16 FA2 | L4 24 GB (72W): MOSS T2I 1K **`25.56 s`** / 2K **`71.52 s`**, I2I edit 1K **`35.85 s`** (`ref_kv 473.7 ms`) |
| **SM86 (Ampere, RTX 30xx)** | `W4A8-INT8` (`BK=128`, `74–75% TC SOL`) | `W8A16` (bit-exact FP8→BF16 TC) | Fused Q/K-RoPE Full-INT8 SageAttention (`kv≥256`, `br128` ≤65536 / FP32-acc `d128` >65536) / BF16→FP32 FA2 (`kv<256`) | RTX 3080 20 GB (`stage_partitioned`): FLUX.3 T2I 1K **`4.88 s`** denoise / `0.15 s` VAE dec, 2K **`26.88 s`**; FLUX.3 I2I 1K **`10.56 s`** denoise, 2K **`36.47 s`**; Krea 2 T2I 1K **`5.99 s`**, 2K **`31.43 s`**, 4K `3840×2160` **`9.64 s/it`** (`0.89 s` VAE dec) |

## Prerequisites

- Rust toolchain (`rustc` / `cargo`, 1.80+)
- CUDA Toolkit (12.8+ / 13.x for SM120a) + C++20 compiler (MSVC on Windows, GCC/Clang on Linux) + CMake & Ninja
- Node.js & npm (only required on the first build when `web/dist` is absent, or when modifying `web/`)

## Build

```bash
# Default multi-arch build (all recipes + SM86 Ampere + SM89 Ada + SM120 Blackwell)
cargo build --release

# Optional single-arch builds for faster local compilation
cargo build --release --no-default-features --features sm120
cargo build --release --no-default-features --features sm89
cargo build --release --no-default-features --features sm86
```

Optional build-time environment variables:

- `HF_ENDPOINT` — Hugging Face mirror endpoint (default: `https://huggingface.co`)
- `MDIT_QWEN_TOKENIZER_DIR` — Local directory with Qwen3-VL `vocab.json`, `merges.txt`, `tokenizer_config.json` for offline builds
- `MDIT_QWEN35_TOKENIZER_DIR` — Local directory with Qwen3.5 `vocab.json`, `merges.txt`, `tokenizer_config.json` for offline builds
- `MDIT_CUDA_ARCHS` — Override `CMAKE_CUDA_ARCHITECTURES` (e.g. `86-real;89-real;120a-real`)
- `MDIT_WEB_NODE_MODULES_DIR` — External local directory for Web UI `node_modules` / shadow build workspace (avoids putting `node_modules` on slow remote mounts such as Colab Google Drive; accepts either `<dir>` or `<dir>/node_modules`)
- `MDIT_SKIP_WEB_BUILD` — Set to `1` to skip automatic `tsc -b && vite build` when `web/dist` is pre-built externally (used by CI)

## Usage

### 0. Download Weights & Run CLI Recipes (Recommended)

Browse [`recipes/README.md`](recipes/README.md) for per-model weight downloaders, one-shot CLI generation scripts (`generate_t2i.sh` / `generate_i2i.sh`), env overrides, and `--dry-run` support:

```bash
# Download official shared weights into ./models (covers both T2I and I2I per model)
./recipes/krea2/download.sh
./recipes/flux3_klein/download.sh
./recipes/moss_image/download.sh --with-edit-lora

# Run one-shot CLI generation directly (T2I or I2I)
./recipes/krea2/generate_t2i.sh
INPUT_IMAGE=output/krea2_t2i.png ./recipes/krea2/generate_i2i.sh

./recipes/flux3_klein/generate_t2i.sh
REF_IMAGES=output/flux3_klein_t2i.png ./recipes/flux3_klein/generate_i2i.sh

./recipes/moss_image/generate_t2i.sh
REF_IMAGES=output/moss_image_t2i.png ./recipes/moss_image/generate_i2i.sh
```

### 1. Start the Server & Embedded Web UI Directly

```bash
# Instant startup — select and switch any compiled T2I/I2I recipe dynamically in the browser
./target/release/mdit serve --open

# Optional flags: --host 127.0.0.1 --port 8080 --models-dir models --output-dir output --device 0
# Optional pre-load at startup (with optional --residency override):
./target/release/mdit serve --preload-request recipes/flux3_klein/request_t2i.json --residency dit_resident --open
```

In the Web UI, open **Recipes & Models** (or drop a Request JSON directly onto the page) to pick models/LoRAs, load or switch recipes, preview the live static pipeline graph, stream per-step WebSocket progress, cancel in-flight jobs, inspect embedded image metadata, and zoom/copy/save-as/delete generated images.

### 2. One-Shot CLI Generation

```bash
# FLUX.3 Klein 1K (16 steps, no CFG)
./target/release/mdit generate -r examples/flux3_klein_t2i_request.example.json -o output/flux3_1k.png

# Krea 2 Turbo (override any recipe parameter with --set key=value)
./target/release/mdit generate -r examples/krea2_t2i_request.example.json \
  --set width=1024 --set height=576 --set steps=4 -o output/krea2_fast.png
```

### 3. Export SafeTensors to NVFP4 & Microbenchmark

```bash
# GPU-accelerated BF16/FP8 -> ComfyUI NVFP4 SafeTensors conversion
./target/release/mdit export input.safetensors output_nvfp4.safetensors

# Inspect detected GPU arch, active precision policy, compiled recipes, and embedded UI status
./target/release/mdit info

# Benchmark NVFP4 GEMM (auto-selects w4a4 on SM120, w4a8 on SM89/SM86)
./target/release/mdit bench-gemm
```

## Request JSON Format

Requests bind a registered `recipe`, its `residency` policy (`stage_partitioned` / `dit_resident` / `all_resident`), `models`, and recipe-defined `params`. See:

- [examples/flux3_klein_t2i_request.example.json](examples/flux3_klein_t2i_request.example.json)
- [examples/flux3_klein_i2i_request.example.json](examples/flux3_klein_i2i_request.example.json)
- [examples/krea2_t2i_request.example.json](examples/krea2_t2i_request.example.json)
- [examples/krea2_i2i_request.example.json](examples/krea2_i2i_request.example.json)
- [examples/moss_image_t2i_request.example.json](examples/moss_image_t2i_request.example.json)
- [examples/moss_image_i2i_request.example.json](examples/moss_image_i2i_request.example.json)

## HTTP & WebSocket API

- `GET /` — Embedded React Studio SPA
- `GET /v1/ws` — Persistent WebSocket control & streaming channel (`ping`/`pong` heartbeat, live `server_info` & `outputs_changed` push, recipe load/unload, model scan, outputs management, cooperative cancel, and streaming `generate` events: `accepted`, `queued`, `started`, `progress`, `result`, `cancelled`, `error`)
- `GET /health`, `GET /v1/recipe`, `GET /v1/models`, `GET /v1/recipes` — Server state, registered recipes, `model_schema`, `request_schema`, and active pipeline topology
- `GET /v1/models/scan` — Scan local `models/` directory by category
- `POST /v1/recipes/load`, `POST /v1/recipes/unload` — Cancel active jobs, release VRAM, and dynamically load/unload a recipe
- `POST /v1/generate` — Synchronous JSON inference endpoint for CLI/scripts (use `/v1/ws` for real-time streaming progress)
- `POST /v1/generate/{request_id}/cancel`, `POST /v1/cancel_all` — Cooperatively cancel queued or running GPU jobs
- `GET /v1/outputs`, `GET /v1/outputs/{filename}[?download=1]`, `DELETE /v1/outputs/{filename}` — Manage generated images, embedded metadata, and `.meta.json` sidecars

## Design Documentation

Design docs are split by core module and workflow under [`docs/design/`](docs/design/README.md):

- [Architecture Overview](docs/design/README.md) — Three-layer static architecture, directory layout, build pipeline, and recipe onboarding guide
- [CUDA Backend & Multi-Arch Kernels](docs/design/cuda-backend.md) — SM120/SM89/SM86 dispatch & unified precision policy, NVFP4/FP8 Tensor Core GEMM, K-loop multi-LoRA, FP8 FA2 / INT8 SageAttention, fused DiT/VAE ops, and ComfyUI weight I/O
- [Runtime, HTTP/WebSocket Serving & Web UI](docs/design/runtime-serving.md) — `cxx` FFI boundaries, SM120/SM89/SM86 precision labels, dynamic recipe registry, residency modes, cooperative GPU cancellation, metadata, and schema-driven SPA
- [Workflow: `krea2/t2i`](docs/design/workflows/krea2-t2i.md) — Krea 2 Turbo 4K pipeline and SM120/SM86 benchmarks
- [Workflow: `krea2/i2i`](docs/design/workflows/krea2-i2i.md) — Krea 2 Turbo Image-to-Image (Wan2.1 VAE Encoder, SDEdit & `index_timestep_zero`, SM86 benchmarks)
- [Workflow: `flux3_klein/t2i`](docs/design/workflows/flux3-klein-t2i.md) — FLUX.3 Klein Flow-Map pipeline, precision ablation, static parameterized CUDA Graph, and SM120/SM86 benchmarks
- [Workflow: `flux3_klein/i2i`](docs/design/workflows/flux3-klein-i2i.md) — FLUX.3 Klein native multi-reference editing (`FLUX.2` VAE Encoder, `image_cond` 3-span DiT, 4D RoPE, `nsys` optimizations & SM86 benchmarks)
- [Workflow: `moss_image/t2i`](docs/design/workflows/moss-image-t2i.md) — MOSS-Image SFT (`Qwen3.5-9B` W4A8-GPTQ GatedDeltaNet+GatedAttn, `MOSSImageDiT` W8A8-INT8 ConvRot256 + SiTU, ER-SDE/Euler + SLG & SM86 benchmarks)
- [Workflow: `moss_image/i2i`](docs/design/workflows/moss-image-i2i.md) — MOSS-Image Edit & SDEdit (ConvRot256 load-time Edit LoRA merge, one-shot `t=0` Ref-KV cache for 1–4 refs, `normal` scheduler + SLG=22 & SM86 benchmarks)
- [Recipe Scripts](recipes/README.md) — Per-model `download.sh`, `generate_t2i.sh`, `generate_i2i.sh`, and default `request_*.json`

## Repository Layout

```text
├── Cargo.toml / build.rs   # Feature-gated static CMake + cxx build and asset embedding
├── csrc/
│   ├── mdit/               # Reusable CUDA kernels, arch dispatch, and model components
│   └── mdit-recipes/       # Per-family static recipes (krea2, flux3_klein, moss_image) and cxx bridges
├── src/                    # Rust CLI, Axum HTTP/WebSocket server, recipe registry, exporter, tokenizer
├── web/                    # Modular Studio SPA (`web/src/client/` WebSocket layer + `web/src/` UI)
├── recipes/                # Per-model download & T2I/I2I CLI generation scripts + manifests
├── examples/               # Sample Request JSON files
└── docs/design/            # Modular architecture and workflow design documents
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
