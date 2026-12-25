# mdit

A single-binary static C++20/CUDA + Rust text-to-image inference engine with an embedded React + TypeScript + Sass studio UI. Zero Python, PyTorch, or CUTLASS runtime dependencies.

## Highlights

- **Single Executable**: Compiles into a standalone `mdit` binary bundling static C++/CUDA kernels, all built-in recipes, the Axum HTTP/SSE server, the embedded Web UI, and gzip-compressed Qwen tokenizer assets.
- **Multi-Arch CUDA Backend**: Custom SM120 Blackwell (`W4A4` / `W4A8-FP8` hybrid NVFP4 GEMM), SM89 Ada Lovelace (`W4A8-FP8` NVFP4 GEMM), and SM86 Ampere (`W4A8-INT8` zero-SMEM-B repacked NVFP4 GEMM + `W8A16` FP8→BF16 GEMM + Full-INT8 SageAttention / BF16 FA2) Tensor Core kernels, `W8A8` FP8 GEMM, FP8→FP16 native GQA Gated FlashAttention-2, K-loop fused multi-LoRA execution, static CUDA Graphs, and 2D NHWC Implicit-GEMM tiled VAE decoders (`Wan2.1 VAE` and `FLUX.2 Full VAE`).
- **Compile-Time GPU Arch Selection**: Default builds bundle all supported GPU architectures (`sm86` + `sm89` + `sm120`) and all static recipes into one multi-arch binary via `cxx` (zero hand-written C ABI); single-arch builds remain selectable via Cargo features (`sm86`, `sm89`, `sm120`).
- **Dynamic Recipe Registry & Schema-Driven UI**: `mdit serve` starts immediately without preloading weights; each recipe declares its own `model_schema`, `request_schema`, and `pipeline_spec`, and the Web UI renders controls dynamically, scans local `models/`, embeds PNG/JPEG metadata, and validates drag-and-drop Request JSON files.
- **Cooperative GPU Cancellation**: Cancelling an active request, disconnecting SSE, switching/unloading a recipe, or sending `SIGINT` (`Ctrl+C`) cleanly interrupts running CUDA loops at the next step/tile boundary and releases VRAM.

## Supported Recipes

| Recipe ID | Pipeline & Precision | Default | Example Request |
| --- | --- | --- | --- |
| **`krea2/t2i`** | Qwen3-VL-4B (12-tap, SM89/120 W8A8 FP8 · SM86 W8A16) + Krea 2 DiT (SM120 Hybrid W4A4/W4A8-FP8 · SM89 W4A8-FP8 · SM86 W4A8-INT8 + SageAttn + K-loop multi-LoRA) + Wan2.1 2D VAE | `3840×2160`, 8 steps | [krea2_request.example.json](examples/krea2_request.example.json) |
| **`flux3_klein/t2i`** | Qwen3-VL-4B (8-tap right-pad, SM89/120 W8A8 FP8 · SM86 W8A16) + FLUX.3 Klein Flow-Map DiT (SM120 Hybrid W4A4/W4A8-FP8 · SM89 W4A8-FP8 · SM86 W4A8-INT8 + SageAttn + official BF16 blocks) + FLUX.2 512ch VAE | `1024×1024`, 16 steps (no CFG) | [flux3_klein_request.example.json](examples/flux3_klein_request.example.json) |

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
- `MDIT_QWEN_TOKENIZER_DIR` — Local directory with `vocab.json`, `merges.txt`, `tokenizer_config.json` for offline builds
- `MDIT_CUDA_ARCHS` — Override `CMAKE_CUDA_ARCHITECTURES` (e.g. `120a-real`)

## Usage

### 1. Start the Server & Embedded Web UI

```bash
# Instant startup — select and load any compiled recipe dynamically in the browser
./target/release/mdit serve --open

# Optional flags: --host 127.0.0.1 --port 8080 --models-dir models --output-dir output --device 0
# Optional pre-load at startup:
./target/release/mdit serve --preload-request examples/flux3_klein_request.example.json --open
```

In the Web UI, open **Model Config** (or drop a Request JSON directly onto the page) to pick models/LoRAs, load or switch recipes, preview the live static pipeline graph, stream per-step SSE progress, cancel in-flight jobs, inspect embedded image metadata, and zoom/copy/save-as/delete generated images.

### 2. One-Shot CLI Generation

```bash
# FLUX.3 Klein 1K (16 steps, no CFG)
./target/release/mdit generate -r examples/flux3_klein_request.example.json -o output/flux3_1k.png

# Krea 2 Turbo (override any recipe parameter with --set key=value)
./target/release/mdit generate -r examples/krea2_request.example.json \
  --set width=1024 --set height=576 --set steps=4 -o output/krea2_fast.png
```

### 3. Export SafeTensors to NVFP4 & Microbenchmark

```bash
# GPU-accelerated BF16/FP8 -> ComfyUI NVFP4 SafeTensors conversion
./target/release/mdit export input.safetensors output_nvfp4.safetensors

# Inspect detected GPU arch, compiled recipes, and embedded UI status
./target/release/mdit info

# Benchmark NVFP4 GEMM (auto-selects w4a4 on SM120, w4a8 on SM86/SM89)
./target/release/mdit bench-gemm
```

## Request JSON Format

Requests bind a registered `recipe`, its `residency` policy (`stage_partitioned` / `dit_resident` / `all_resident`), `models`, and recipe-defined `params`. See:

- [examples/flux3_klein_request.example.json](examples/flux3_klein_request.example.json)
- [examples/krea2_request.example.json](examples/krea2_request.example.json)

## HTTP / SSE API

- `GET /` — Embedded React Studio SPA
- `GET /health`, `GET /v1/recipe`, `GET /v1/models`, `GET /v1/recipes` — Server state, registered recipes, `model_schema`, `request_schema`, and active pipeline topology
- `GET /v1/models/scan` — Scan local `models/` directory by category
- `POST /v1/recipes/load`, `POST /v1/recipes/unload` — Cancel active jobs, release VRAM, and dynamically load/unload a recipe
- `POST /v1/generate` — Run inference (`stream: true` emits SSE events: `accepted`, `queued`, `started`, `progress`, `result`, `cancelled`, `error`)
- `POST /v1/generate/{request_id}/cancel`, `POST /v1/cancel_all` — Cooperatively cancel queued or running GPU jobs
- `GET /v1/outputs`, `GET /v1/outputs/{filename}[?download=1]`, `DELETE /v1/outputs/{filename}` — Manage generated images, embedded metadata, and `.meta.json` sidecars

## Design Documentation

Design docs are split by core module and workflow under [`docs/design/`](docs/design/README.md):

- [Architecture Overview](docs/design/README.md) — Three-layer static architecture, directory layout, build pipeline, and recipe onboarding guide
- [CUDA Backend & Multi-Arch Kernels](docs/design/cuda-backend.md) — SM120/SM89/SM86 dispatch & unified precision policy, NVFP4/FP8 Tensor Core GEMM, K-loop multi-LoRA, FP8 FA2 / INT8 SageAttention, fused DiT/VAE ops, and ComfyUI weight I/O
- [Runtime, HTTP/SSE Serving & Web UI](docs/design/runtime-serving.md) — `cxx` FFI boundaries, dynamic recipe registry, residency modes, cooperative GPU cancellation, metadata, and schema-driven SPA
- [Workflow: `krea2/t2i`](docs/design/workflows/krea2-t2i.md) — Krea 2 Turbo 4K pipeline, LoRA bypass, and SM120/SM86 benchmarks
- [Workflow: `flux3_klein/t2i`](docs/design/workflows/flux3-klein-t2i.md) — FLUX.3 Klein Flow-Map pipeline, precision ablation, static parameterized CUDA Graph, and SM120/SM86 benchmarks

## Repository Layout

```text
├── Cargo.toml / build.rs   # Feature-gated static CMake + cxx build and asset embedding
├── csrc/
│   ├── mdit/               # Reusable CUDA kernels, arch dispatch, and model components
│   └── mdit-recipes/       # Per-family static recipes (krea2, flux3_klein) and cxx bridges
├── src/                    # Rust CLI, Axum HTTP/SSE server, recipe registry, exporter, tokenizer
├── web/                    # Schema-driven React + TypeScript + Sass frontend
├── examples/               # Sample Request JSON files
└── docs/design/            # Modular architecture and workflow design documents
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
