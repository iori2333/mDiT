# mdit 设计文档总览

> **定位**：单二进制静态 C++20/CUDA + Rust 文生图推理引擎，内置 React + TypeScript + Sass Web Studio，零 Python、PyTorch 或 CUTLASS 运行时依赖。

## 1. 文档导航

设计文档按**核心模块**与**具体工作流（Recipe）**拆分为以下独立文档：

| 分类 | 文档 | 覆盖内容 |
| --- | --- | --- |
| **总览** | [README.md](./README.md)（本文） | 三层静态架构、真实目录布局、单二进制构建链路与扩展指南 |
| **核心模块** | [cuda-backend.md](./cuda-backend.md) | SM120 / SM89 编译期分派、NVFP4 / FP8 Tensor Core GEMM、FP8 FlashAttention-2、融合 DiT/VAE 算子与 ComfyUI 权重 I/O |
| **核心模块** | [runtime-serving.md](./runtime-serving.md) | `cxx` FFI 边界、动态 Recipe 注册表、显存驻留策略、协作式 GPU 取消、Axum HTTP/SSE 服务、内嵌元数据与 Schema 驱动前端 |
| **工作流** | [workflows/krea2-t2i.md](./workflows/krea2-t2i.md) | `krea2/t2i`：Qwen3-VL-4B (12-tap) + Krea 2 DiT + K-loop 融合多 LoRA + Wan2.1 2D VAE（原生 4K 实测） |
| **工作流** | [workflows/flux3-klein-t2i.md](./workflows/flux3-klein-t2i.md) | `flux3_klein/t2i`：Qwen3-VL-4B (8-tap right-pad) + FLUX.3 Klein DiT (Hybrid W4A4/W4A8 + 原生 BF16) + FLUX.2 512ch VAE（1K/2K 实测与精度消融） |

---

## 2. 总体分层架构

`mdit` 严格遵守层间边界，避免通用动态图框架抽象拖累热路径性能，同时保证模型组件和前端界面高度复用：

```mermaid
flowchart TD
    subgraph UI["web/ — Schema 驱动前端 (React + TS + Sass)"]
        SPA["Embedded Studio SPA\n(rust-embed 静态打包)"]
    end

    subgraph RS["src/ — Rust 运行时、CLI 与服务层"]
        CLI["CLI (info / export / generate / serve / bench-gemm)"]
        SRV["Axum HTTP + SSE Server\n(路径校验 / 协作取消 / PNG+JPEG 元数据)"]
        REG["Dynamic Recipe Registry\n(model_schema / request_schema / pipeline_spec)"]
        FFI["cxx Bridges (src/ffi/*.rs)\n零手写 C ABI"]
    end

    subgraph CPP["csrc/ — 静态 C++20 / CUDA 推理引擎"]
        REC["Layer 3: Workflow 特化静态 Recipes\ncsrc/mdit-recipes/{krea2,flux3_klein}/"]
        MOD["Layer 2: 可复用单模型组件\ncsrc/mdit/models/{weights_io,qwen3vl,krea2_dit,flux3_dit,wan_vae,flux2_vae}"]
        OPS["Layer 1: 编译期架构分派 CUDA 算子库\ncsrc/mdit/cuda/{arch/sm120,arch/sm89,dit_ops,vae_ops,attention,nvfp4_linear}"]
    end

    SPA <-->|"/v1/* HTTP + SSE"| SRV
    CLI --> REG
    SRV --> REG
    REG --> FFI
    FFI -->|"cxx static link"| REC
    REC --> MOD
    MOD --> OPS
```

### 各层职责边界
1. **`csrc/mdit/cuda/`（Layer 1：通用 CUDA 算子与运行时底座）**
   - 纯 GPU 计算与内存原语（无 HTTP、无应用状态），按 `GpuArch`（`SM89` / `SM120`）在编译期门控编译和零开销分派。
2. **`csrc/mdit/models/`（Layer 2：可复用单模型组件）**
   - 封装单个模型的 SafeTensors mmap 加载、权重重排与前向原语（`Qwen3VLEncoder`、`Krea2DiT`、`Flux3DiT`、`WanVAE`、`Flux2VAE`），不耦合具体采样工作流或显存驻留策略。
3. **`csrc/mdit-recipes/`（Layer 3：Workflow 特化静态 Recipe）**
   - 仅固定多模型调用拓扑、采样器、静态 CUDA Graph 策略与三档显存驻留模式；每次生成参数通过独立 `Request` 结构体传入，并在步间/瓦片间检查 `CancelCheck`。
4. **`src/`（Rust CLI / Server / Recipe Registry / `cxx` FFI）**
   - 所有 Rust↔C++ 交互严格走 `cxx` 静态桥接，禁用手写 `extern "C"` 胶水；各 Recipe 自声明 `model_schema`、`request_schema` 与 `pipeline_spec`。
5. **`web/`（Schema 驱动前端）**
   - 不硬编码任何具体 Recipe 的表单或字段，完全根据后端下发的 Schema 动态渲染参数面板、校验拖放的 Request JSON 并展示实时管线拓扑。

---

## 3. 仓库目录结构

```text
mdit/
├── Cargo.toml / build.rs              # Cargo feature 门控、CMake+Ninja 静态编译、cxx 桥接、前端与 Tokenizer 内嵌
├── README.md                          # 用户快速上手与构建指南
├── AGENTS.md                          # 工程规范与剖析验证准则
├── docs/design/                       # 模块化设计文档（本目录）
├── examples/
│   ├── krea2_request.example.json     # krea2/t2i 请求示例
│   └── flux3_klein_request.example.json # flux3_klein/t2i 请求示例
├── csrc/
│   ├── CMakeLists.txt                 # 静态库 mdit_core 与按 feature 门控的 mdit_recipe_*
│   ├── mdit/
│   │   ├── types.hpp                  # DeviceId / WeightDType / CancelledError 等基础类型
│   │   ├── bridge_core.hpp / .cpp     # cxx 公共桥接（GPU 架构查询、NVFP4 量化导出、GEMM benchmark）
│   │   ├── cuda/
│   │   │   ├── arch_dispatch.hpp      # GpuArch、ArchTraits<ARCH>、dispatch_gpu_arch
│   │   │   ├── buffer.hpp / runtime.hpp
│   │   │   ├── mma_sm80.cuh           # 通用 cp.async / ldmatrix / swizzle 工具
│   │   │   ├── nvfp4.hpp / .cu        # ComfyUI 128x4 scale 与 nibble 编解码、LoRA 辅助
│   │   │   ├── nvfp4_linear.hpp / .cpp# Nvfp4PreparedWeight 与 Nvfp4ArchOps<ARCH>
│   │   │   ├── attention.hpp / .cpp   # FP8 FlashAttention-2 接口与 KV 工作区
│   │   │   ├── dit_ops.hpp / .cu      # RMSNorm/LayerNorm+AdaLN+Quant、RoPE、SwiGLU+Quant、Euler/CFG、Philox
│   │   │   ├── vae_ops.hpp / .cu      # 2D NHWC Implicit-GEMM Conv、GroupNorm32、Wan RMSNorm、Unpatchify、Tile 羽化
│   │   │   └── arch/
│   │   │       ├── sm120/             # Blackwell SM120a (W4A4/W4A8/W4A16/W8A8 GEMM + FP8 FA2)
│   │   │       └── sm89/              # Ada Lovelace SM89 (W4A8/W4A16/W8A8 GEMM + FP8 FA2)
│   │   └── models/
│   │       ├── weights_io.hpp / .cpp  # SafeTensors mmap、Pinned DMA 上传、LoRA 倒排索引
│   │       ├── qwen3vl.hpp / .cpp     # Qwen3-VL-4B 文本编码器（可配置 tap 层与右填充掩码）
│   │       ├── krea2_dit.hpp / .cpp   # Krea 2 SingleStreamDiT
│   │       ├── flux3_dit.hpp / .cpp   # FLUX.3 Klein DiT (Flow-Map + Hybrid W4A4/W4A8 + BF16)
│   │       ├── wan_vae.hpp / .cpp     # Wan2.1 2D 折叠分块 VAE
│   │       └── flux2_vae.hpp / .cpp   # FLUX.2 512ch ComfyUI LDM 分块 VAE
│   └── mdit-recipes/
│       ├── krea2/                     # t2i.{hpp,cpp} + t2i_bridge.{hpp,cpp}
│       └── flux3_klein/               # t2i.{hpp,cpp} + t2i_bridge.{hpp,cpp}
├── src/
│   ├── main.rs                        # CLI 入口（info / export / generate / serve / bench-gemm）
│   ├── server.rs                      # Axum HTTP/SSE 服务、队列调度、协作取消、路径安全
│   ├── request.rs                     # Request JSON 解析、models/ 扫描与路径收敛校验
│   ├── image_meta.rs                  # PNG tEXt/iTXt 与 JPEG COM/EXIF 元数据读写
│   ├── export.rs                      # GPU 加速 ComfyUI NVFP4 SafeTensors 导出器
│   ├── tokenizer.rs                   # 内嵌 Gzip Qwen ByteLevel BPE（支持 Krea2 与 FLUX.3 模板）
│   ├── ffi/                           # cxx 桥接声明（core / krea2_t2i / flux3_klein_t2i）
│   └── recipes/                       # RegisteredRecipe / LoadedRecipe 注册与各 Recipe Schema
└── web/                               # Schema 驱动 React + TypeScript + Sass 前端（Vitest 单测）
```

---

## 4. 单二进制构建与 Feature 门控

`build.rs` 在 `cargo build --release` 期间串联完整构建流程，最终产出单一可执行文件（无外部 Python / 共享库依赖，仅动态链接系统 `cublas` / CUDA 驱动）：

1. **Cargo Features 门控**：
   - **GPU 架构**：`sm120`（默认）、`sm89`、`sm86`；支持单架构裁剪或同时启用 `sm89,sm120` 构建多架构胖二进制；亦可通过 `MDIT_CUDA_ARCHS` 显式覆盖。
   - **静态 Recipe**：`all-recipes`（默认包含 `recipe-krea2-t2i` 与 `recipe-flux3-klein-t2i`），可按需单独编译单个 Recipe 以缩短编译时间与二进制体积。
2. **静态 C++/CUDA 编译**：`build.rs` 调用 CMake + Ninja 生成 `libmdit_core` 及启用的 `libmdit_recipe_*` 静态库，并通过 `cxx_build::bridges(...)` 生成类型安全的 FFI 桥接代码。
3. **离线资产内嵌**：
   - Qwen Tokenizer（`vocab.json` / `merges.txt` / `tokenizer_config.json`）在构建期缓存到 `target/hf_cache`（或由 `MDIT_QWEN_TOKENIZER_DIR` 指定离线目录），gzip 压缩后通过 `include_bytes!` 编入二进制。
   - `web/dist` 若不存在则自动执行 `npm ci && npm run build`，随后通过 `rust-embed` 内嵌进二进制。

---

## 5. 新增 Recipe 接入规范

新增一个模型族或工作流时，按以下 4 步接入即可自动获得 CLI、HTTP/SSE、Web UI 与协作取消支持：

1. 在 `csrc/mdit/models/` 复用或新增单模型组件；通用算子沉淀到 `csrc/mdit/cuda/`。
2. 在 `csrc/mdit-recipes/<family>/` 实现静态 Recipe（支持 `ResidencyMode`、`ProgressCallback`、`CancelCheck`）与 `cxx` 桥接 `*_bridge.{hpp,cpp}`。
3. 在 `src/ffi/` 添加 `cxx::bridge` 模块，在 `src/recipes/<family>/` 实现 `RegisteredRecipe` / `LoadedRecipe`（声明 `model_schema`、`request_schema`、`pipeline_spec`），并在 `src/recipes/mod.rs`、`Cargo.toml`、`build.rs`、`csrc/CMakeLists.txt` 注册 feature。
4. 在 `examples/` 提供标准 Request JSON 示例，并补充 Rust schema/validation 单测与端到端 CLI/SSE 验证——**无需修改 `src/server.rs` 或 `web/` 前端代码**。
