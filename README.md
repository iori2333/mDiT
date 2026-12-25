# mdit

A single-binary static C++20/CUDA + Rust text-to-image inference engine with an embedded React + Sass studio UI. Zero Python, PyTorch, or CUTLASS runtime dependencies.

## Highlights

- **Single Executable**: Compiles into a standalone `mdit` binary (~17 MB) bundling static C++/CUDA kernels, selected recipes, the Axum HTTP/SSE server, the embedded Web UI, and gzip-compressed tokenizer assets.
- **High-Throughput CUDA Backend**: Custom SM120 Blackwell (`W4A4` / `W4A8` hybrid NVFP4 GEMM) and SM89 Ada Lovelace (`W4A8` NVFP4 GEMM) Tensor Core kernels, `W8A8` FP8 GEMM, FP8→FP16 GQA Gated FlashAttention-2, K-loop fused multi-LoRA execution, per-step static CUDA Graphs, and tiled 2D Wan2.1 VAE decoding.
- **Compile-Time Recipe & Arch Selection**: Cargo features gate which GPU architectures (`sm86`, `sm89`, `sm120`) and static recipes (`recipe-krea2-t2i`) are compiled and linked via `cxx` (no hand-written C ABI).
- **Dynamic Recipe Registry & Schema-Driven UI**: `mdit serve` starts immediately without preloading weights; recipes declare their own `model_schema` and `request_schema`, and the Web UI renders controls dynamically, scans local `models/`, and validates drag-and-drop Request JSON files.
- **Cooperative GPU Cancellation**: Cancelling an active request, disconnecting SSE, switching/unloading a recipe, or sending `SIGINT` (`Ctrl+C`) cleanly interrupts running CUDA loops at the next step/tile boundary and releases VRAM.

## Prerequisites

- Rust toolchain (`rustc` / `cargo`, 1.80+)
- CUDA Toolkit (12.8+ / 13.x for SM120a) + C++20 compiler (MSVC on Windows, GCC/Clang on Linux) + CMake & Ninja
- Node.js & npm (only required on the first build when `web/dist` is absent, or when modifying `web/`)

## Build

```bash
# Default build (all recipes + SM120, auto-fetches tokenizer from HF into target/hf_cache)
cargo build --release

# Custom GPU arch / recipe selection (SM89 Ada, SM120 Blackwell, or fat multi-arch binary)
cargo build --release --no-default-features --features all-recipes,sm89
cargo build --release --no-default-features --features all-recipes,sm89,sm120
```

Optional build-time environment variables:

- `HF_ENDPOINT` — Hugging Face mirror endpoint (default: `https://huggingface.co`)
- `MDIT_QWEN_TOKENIZER_DIR` — Local directory with `vocab.json`, `merges.txt`, `tokenizer_config.json` for offline builds
- `MDIT_CUDA_ARCHS` — Override `CMAKE_CUDA_ARCHITECTURES` (e.g. `120a-real`)

## Usage

### 1. Start the Server & Embedded Web UI

```bash
# Instant startup — select and load a recipe dynamically in the browser
./target/release/mdit serve --open

# Optional flags: --host 127.0.0.1 --port 8080 --models-dir models --output-dir output --device 0
# Optional pre-load at startup:
./target/release/mdit serve --preload-request examples/krea2_request.example.json --open
```

In the Web UI, open **Model Config** (or drop a Request JSON directly onto the page) to pick models/LoRAs, load or switch recipes, preview the live static pipeline graph, stream per-step SSE progress, cancel in-flight jobs, and zoom/copy/save-as/delete generated images.

### 2. One-Shot CLI Generation

```bash
./target/release/mdit generate -r examples/krea2_request.example.json -o output/out.png

# Override any recipe parameter with --set key=value
./target/release/mdit generate -r examples/krea2_request.example.json \
  --set width=1024 --set height=576 --set steps=4 -o output/fast.png
```

### 3. Export SafeTensors to NVFP4 & Microbenchmark

```bash
# GPU-accelerated BF16/FP8 -> ComfyUI NVFP4 SafeTensors conversion
./target/release/mdit export input.safetensors output_nvfp4.safetensors

# Inspect detected GPU arch, compiled recipes, and embedded UI status
./target/release/mdit info

# Benchmark NVFP4 GEMM (auto-selects w4a4 on SM120, w4a8 on SM89)
./target/release/mdit bench-gemm
```

## Request JSON Format

Requests bind a registered `recipe`, its `residency` policy, `models`, and recipe-defined `params` (see `examples/krea2_request.example.json`):

```json
{
  "recipe": "krea2/t2i",
  "residency": "dit_resident",
  "models": {
    "text_encoder": "text_encoders/text_encoder_fp8.safetensors",
    "dit": "diffusion_models/dit_model_nvfp4.safetensors",
    "vae": "vae/vae_model.safetensors",
    "loras": [
      { "path": "loras/style_a.safetensors", "strength": 0.45 }
    ]
  },
  "params": {
    "prompt": "A serene alpine observatory under a starry twilight sky",
    "negative_prompt": "",
    "width": 3840,
    "height": 2160,
    "steps": 8,
    "seed": 42,
    "cfg_scale": 1.0,
    "shift": 1.15,
    "vae_tile_size": 64,
    "vae_tile_overlap": 8,
    "use_cuda_graph": true,
    "image_format": "png"
  }
}
```

## HTTP / SSE API

- `GET /` — Embedded React Studio SPA
- `GET /health`, `GET /v1/recipes` — Server state, registered recipes, `model_schema`, `request_schema`, and active pipeline topology
- `GET /v1/models/scan` — Scan local `models/` directory by category
- `POST /v1/recipes/load`, `POST /v1/recipes/unload` — Cancel active jobs, release VRAM, and dynamically load/unload a recipe
- `POST /v1/generate` — Run inference (`stream: true` emits SSE events: `accepted`, `queued`, `started`, `progress`, `result`, `cancelled`, `error`)
- `POST /v1/generate/{request_id}/cancel`, `POST /v1/cancel_all` — Cooperatively cancel queued or running GPU jobs
- `GET /v1/outputs`, `GET /v1/outputs/{filename}[?download=1]`, `DELETE /v1/outputs/{filename}` — Manage generated images and `.meta.json` sidecars

## Repository Layout

```text
├── Cargo.toml / build.rs   # Feature-gated static CMake + cxx build and asset embedding
├── csrc/
│   ├── mdit/               # Reusable CUDA kernels, arch dispatch, and model components
│   └── mdit-recipes/       # Per-family static recipes and cxx C++ bridges
├── src/                    # Rust CLI, Axum HTTP/SSE server, recipe registry, exporter, tokenizer
├── web/                    # Schema-driven React + TypeScript + Sass frontend
├── examples/               # Sample Request JSON files
└── docs/                   # Design notes
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
