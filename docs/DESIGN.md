# mdit：静态文生图推理引擎设计文档（首发：SM120 / Krea 2 Turbo 4K）

> **设计原则**：构建一套 **“高性能静态推理底座 + 可复用单模型组件 + Workflow 特化静态 Recipe”** 的纯 C++20/CUDA 文生图推理引擎（Python 仅做轻量 CLI、纯 Python BPE Tokenizer、权重导出编排与标准库 HTTP+SSE 服务，通过 `nanobind` + `scikit-build-core` 接入），零 PyTorch / 零 CUTLASS 运行时依赖。
> **当前范围**：首期聚焦 **NVIDIA Blackwell SM120（`sm_120a`，RTX 5060 Ti 16 GB）** 与 **Krea 2 Turbo 4K** 端到端垂直打穿；推理侧直接消费标准 **ComfyUI `.safetensors` 权重**（DiT 与 Qwen3-VL-4B 统一采用 NVFP4，支持启动时动态指定任意 `0..N` 个 LoRA）；同时内置 **`mdit export`** 命令，可在 GPU 上将 BF16/FP8 源权重（如 Qwen3-VL-4B）自动导出为标准 ComfyUI NVFP4 `.safetensors`；Recipe 层将模型/LoRA 拓扑与单次生成参数解耦，对外提供 `mdit generate` 一次性 CLI 与 `mdit serve` HTTP JSON + SSE 流式进度 API 服务。

---

## 1. 目标硬件、基线与当前实测结果

### 1.1 目标硬件与工具链
- **GPU**：NVIDIA GeForce RTX 5060 Ti（Blackwell GB206，Compute Capability `12.0`）
  - **SM 数量**：`36 SMs`；**L2 Cache**：`32.0 MB`；**SMEM / SM**：`100 KB`；**Registers / SM**：`65536`
  - **显存**：`15.90 GB` GDDR7（`448 GB/s` 带宽；Windows WDDM 桌面约占 `~2.7 GB`，可用净显存 **`~13.0 GB`**）
  - **关键 Tensor Core 理论峰值**：BF16(FP32 acc) `~47.4 TFLOPS`；FP8→FP16 `~205 TFLOPS`；NVFP4 稠密 `~379 TFLOPS`
- **构建与剖析工具链**：`CUDA 13.5`（`120a-real`）、`CMake`、`Ninja`、`nanobind`、`scikit-build-core`、`Nsight Systems`、`Nsight Compute`。

### 1.2 ComfyUI 基线与当前 `mdit` 4K 实测对比
基准配置：原生 4K `3840×2160`，8 steps，Euler + simple，`shift=1.15`，`cfg=1.0`，6 个 LoRA，`L ≈ 32,700` tokens，28 层 `C=6144, H_q=48, H_kv=12, D=128, M=16384`：

| 指标 | ComfyUI 基线 | `mdit` 当前实现（W4A4 + FP8 FA2） | 相对提速 |
| --- | ---: | ---: | ---: |
| **DiT 8 步去噪总计** | `219.00 s`（首步 `41.27 s`，稳态 `27.50 s/it`） | **`68.20 s`**（稳态 **`8.53 s/it`**） | **3.22×** |
| **冷启动端到端（含模型加载 + 6 LoRA + PNG）** | `259.14 s` | **`80.63 s`** | **3.21×** |
| **热态计算耗时（DiT + VAE + TE）** | — | **`70.57 s`** | — |
| **关键算子 `ncu` 实测** | — | NVFP4 W4A4 GEMM **`289–304 TFLOPS`**；SM120 FP8→FP16 GQA Gated FA2 **`162.55 TFLOPS`**（`161.67 ms`，Tensor Pipe Active `81.60%`，内循环 0 spill） | — |

> 注：当前版本在速度上已达标，但经与 ComfyUI 参考图定量对比，发现了若干可定位的精度损失（详见第 7 节），将作为下一阶段精度-性能平衡优化的重点。

---

## 2. 总体架构与仓库目录结构

### 2.1 三层解耦设计
- **Layer 1 — 通用静态算子与运行时底座（`csrc/mdit/cuda/`，按 GPU 架构编译期分派）**：
  - 编译期架构分派：`GpuArch` 枚举（`SM86` / `SM89` / `SM120`）、`ArchTraits<ARCH>`、`dispatch_gpu_arch`；CMake 按 `CMAKE_CUDA_ARCHITECTURES`（当前 `120a-real`）门控编译 `cuda/arch/smXX/`。
  - 通用原语：`Nvfp4ArchOps<ARCH>`（`W4A4` / `W4A8` / `W4A16`）、SM120 FP8→FP16 原生 GQA Gated FlashAttention-2（支持 `GateMode::{NONE, PER_HEAD, PER_ELEMENT}`、可选 Causal Mask、可选直接融合输出 NVFP4 或 BF16）、通用 DiT 融合算子（跨块残差 + RMSNorm + AdaLN + 动态量化、Interleaved & Split-Half RoPE、SwiGLU→Quant、Euler/CFG 采样、Philox RNG）、2D NHWC Implicit-GEMM VAE 算子，以及 `DeviceBuffer` / `PinnedBuffer` / `Stream` / `Event`。
- **Layer 2 — 可复用单模型组件（`csrc/mdit/models/`）**：
  - 封装单个模型的 SafeTensors mmap 加载、权重转换与基础前向原语（`weights_io`、`qwen3vl`、`krea2_dit`、`wan_vae`），与具体工作流编排及显存驻留策略解耦。
- **Layer 3 — Workflow 特化静态 Recipes（`csrc/mdit-recipes/<model>/`）**：
  - **Recipe 仅固定模型间的调用拓扑与权重/LoRA 配置**（加载哪些模型、挂载哪些 LoRA 及强度、显存驻留策略），**不写死单次生成参数**。
  - 单次生成的所有动态参数（正/负向 prompt token、分辨率、步数、`cfg_scale`、`shift`、`seed`、VAE tile 参数、CUDA Graph 开关）打包为单个 `Request` 结构体传入 `recipe.generate(request, on_progress)`。
  - 未来扩展新 workflow（如参考图编辑、高分修复）或新模型族时，直接在 `csrc/mdit-recipes/` 新增特化实现即可，避免引入通用动态图抽象拖累热路径性能。

### 2.2 当前仓库目录结构

```text
mdit/
├── pyproject.toml                     # scikit-build-core + nanobind 构建配置与 mdit CLI 入口
├── .gitignore
├── docs/
│   └── DESIGN.md                      # 本架构设计文档
├── examples/
│   └── krea2_request.example.json     # POST /v1/generate 示例请求体
├── csrc/
│   ├── CMakeLists.txt                 # C++20/CUDA20，SM120a 门控编译
│   ├── .clang-format
│   ├── mdit/                          # 通用静态推理底座 + 单模型组件
│   │   ├── bindings.cpp               # nanobind 薄绑定（Recipe/Request、Progress 回调、export、bench）
│   │   ├── types.hpp                  # DeviceId、WeightDType 等基础类型
│   │   ├── cuda/
│   │   │   ├── arch_dispatch.hpp      # GpuArch、ArchTraits<ARCH>、dispatch_gpu_arch
│   │   │   ├── buffer.hpp             # DeviceBuffer<T>、PinnedBuffer<T>
│   │   │   ├── runtime.hpp            # check_cuda、DeviceGuard、Stream、Event、CublasHandle
│   │   │   ├── mma_sm80.cuh           # 通用 cp.async / ldmatrix / swizzle 工具
│   │   │   ├── nvfp4.hpp / .cu        # ComfyUI NVFP4 编解码（128x4 scale、hi/lo nibble 互转）与 LoRA 累加
│   │   │   ├── nvfp4_linear.hpp / .cpp# Nvfp4PreparedWeight 与 Nvfp4ArchOps<ARCH> 分派
│   │   │   ├── dit_ops.hpp / .cu      # 融合 RMSNorm+AdaLN+Quant、QKNorm+RoPE、SwiGLU+Quant、Euler/CFG、Philox
│   │   │   ├── attention.hpp / .cpp   # FlashAttention-2 接口与 FP8 KV 工作区
│   │   │   ├── vae_ops.hpp / .cu      # 2D NHWC Implicit-GEMM Conv、Wan2.1 RMSNorm+SiLU、Unscale、Tile 羽化
│   │   │   └── arch/
│   │   │       └── sm120/
│   │   │           ├── mma.cuh        # SM120a inline PTX：E2M1/FP8 cvt、m16n8k64 NVFP4、m16n8k32 FP8 MMA
│   │   │           ├── nvfp4_linear.cu# SM120 W4A4 / W4A8 / W4A16 GEMM + 权重 repack
│   │   │           └── flash_attention.cu # SM120 FP8->FP16 原生 GQA Gated FA2（支持 BF16 或融合 NVFP4 输出）
│   │   └── models/
│   │       ├── weights_io.hpp / .cpp  # SafeTensors mmap、Pinned DMA 异步上传、LoRA 倒排索引与键名映射
│   │       ├── qwen3vl.hpp / .cpp     # Qwen3-VL-4B NVFP4 文本编码器（跳过 visual、CPU mmap embed_tokens、12 层 tap）
│   │       ├── krea2_dit.hpp / .cpp   # Krea 2 SingleStreamDiT（Krea2Conditioning 与可复用 Workspace 分离）
│   │       └── wan_vae.hpp / .cpp     # Wan2.1 VAE（加载期 3D->2D 折叠 + 4K 分块羽化解码）
│   └── mdit-recipes/
│       └── krea2/
│           └── t2i_4k.hpp / .cpp      # Krea 2 T2I Recipe（有状态常驻策略、单 Request 入口、CFG、逐 Step CUDA Graph）
└── src/
    └── mdit/
        ├── __init__.py                # CUDA DLL 路径注册与 _native 导入
        ├── cli.py                     # CLI 入口：export / generate / serve / bench-gemm
        ├── server.py                  # 标准库 ThreadingHTTPServer HTTP JSON + SSE 流式进度 API 服务
        ├── export_weights.py          # 零 PyTorch GPU NVFP4 导出器（输出标准 ComfyUI SafeTensors）
        ├── weights.py                 # 轻量 SafeTensors 头索引工具
        ├── tokenizer.py               # 纯 Python 零外部依赖 Qwen2/Qwen3 ByteLevel BPE + Krea2 模板拼装
        └── assets/qwen_tokenizer/     # vocab.json / merges.txt / tokenizer_config.json
```

---

## 3. 核心 SM120 算子实现

### 3.1 NVFP4 Tensor Core GEMM（`csrc/mdit/cuda/arch/sm120/nvfp4_linear.cu`）
- **SM120a 原生指令**（`mma.cuh`）：直接通过 inline PTX 调度 `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3` 与 `cvt.rn.f16x2.e2m1x2`。
- **三种精度模式并存**：
  - `W4A4`：4-bit NVFP4 权重 × 4-bit NVFP4 动态激活（16 元素 E4M3 块缩放 + 行级 FP32 缩放），在 Krea 2 4K 形状上实测 **`289–304 TFLOPS`**。
  - `W4A8`：4-bit NVFP4 权重 × 8-bit FP8 E4M3 激活（支持 FP16/FP32 累加）。
  - `W4A16`：4-bit NVFP4 权重在线反量化 × BF16 激活（BF16 Tensor Core MMA + FP32 累加，零额外权重显存）。
- **权重布局重排**：初始化加载期通过 GPU `repack` 将行优先打包权重与缩放因子整理为 SM120 Tensor Core 无冲突瓦片布局。

### 3.2 SM120 FP8→FP16 原生 GQA Gated FlashAttention-2（`csrc/mdit/cuda/arch/sm120/flash_attention.cu`）
- **原生 GQA**：内核内部按 `kv_head = head / gqa_ratio` 直接索引 K/V，4K 下 Krea 2（`48:12` GQA）的 FP8 KV 工作区仅占用 **`~100 MB`**（相比展开的 BF16 KV 节省 8× 显存与带宽）。
- **数值防溢出与低寄存器设计**：采用 `QK_FP8_RANGE = 8.0`、`P_FP8_SCALE = 16.0`、`V_FP8_RANGE = 16.0`，配合 FP32 Online Softmax 与直接 FP16 输出累加器 `o_h[16][2]` + `__launch_bounds__(256, 2)`，在 4K `L=32,700` 下实现 **`162.55 TFLOPS`**、**Tensor Pipe Active `81.60%`**、**内循环 0 register spill**。
- **灵活门控与输出模式**：通过编译期模板支持 `GateMode::{NONE, PER_HEAD, PER_ELEMENT}`（适配 Qwen3-VL 无门控与 Krea 2 逐元素 `out * sigmoid(gate)`）、Causal/非 Causal，以及直接输出 BF16 或融合量化输出 NVFP4。

### 3.3 融合 DiT 与 VAE 算子（`dit_ops.cu` / `vae_ops.cu`）
- **跨块残差融合**：`fused_residual_rmsnorm_adaln_quant` 在共享内存中单遍完成上一子层的门控残差加（`x += gate * out`）→ 零中心化 RMSNorm → AdaLN 调制 → 动态量化，消除中间 BF16 往返。
- **单遍 QK-Norm + RoPE + FP8 K 布局**：`per_head_rmsnorm_rope_to_fp8_k` 同时支持 Krea 2 3-axis `INTERLEAVED` RoPE 与 Qwen3-VL 1D `SPLIT_HALF` RoPE，直接写入 FA2 消费的 FP8 K 布局。
- **2D NHWC Implicit-GEMM Wan2.1 VAE**：加载期将 3D CausalConv 权重截取 `t = kt - 1` 折叠为 2D `3×3` `OHWI` 布局，配合分块羽化（`tile_size=64, overlap=8`）在 4K 下仅 ~1.5s 完成无接缝解码。

---

## 4. 权重格式、`mdit export` 与加载期处理

### 4.1 标准 ComfyUI SafeTensors 兼容
- **NVFP4 权重约定**：对齐 ComfyUI `comfy_kitchen` 标准键（`.weight` U8、`hi_first=True` nibble 顺序、`.weight_scale` `128×4` blocked E4M3、`.weight_scale_2` FP32 标量）。加载器在 GPU 上自动完成 `hi_first ↔ lo_first` nibble 交换与 `128×4` scale 解块，导出器双向逆变换，保证与 ComfyUI 100% 互操作。
- **`mdit export`**：零 PyTorch GPU 流式量化导出器，可将 BF16/FP8 源权重（如 `qwen3vl_4b_fp8_scaled.safetensors`）转换为标准 ComfyUI NVFP4 权重并跳过无用的 `model.visual.*` 视觉塔（体积由 5.24 GB 降至 2.82 GB），逐层输出 `SNR (dB)` 与 `rel_l2_err` 质检报告。
- **LoRA 键名兼容**：`LoraIndex` 自动兼容 `diffusion_model.*` 与 Diffusers `transformer.*` 两套 Krea 2 LoRA 键名（含 `transformer_blocks`、`text_fusion`、`img_in`/`final_layer`/`time_embed`/`txt_in`），支持任意 `0..N` 个不同 rank / dtype（FP16/BF16/FP32）的 LoRA。
- **异步 Pinned DMA 上传**：权重加载使用可复用 pinned staging buffer + `cudaEvent` 同步，使主机内存拷贝与 GPU 预处理内核流水重叠。

---

## 5. Recipe 显存驻留策略、单 DiT Block 流水与逐 Step CUDA Graph

### 5.1 三档显存驻留策略（`ResidencyMode`）
针对 16 GB WDDM 环境（可用净显存 ~13 GB），`T2I4KRecipe` 提供三档显存驻留模式：

| 模式 | 驻留模型 | 4K 峰值显存 | 适用场景 |
| --- | --- | ---: | --- |
| `stage_partitioned` | 逐阶段加载与释放（TE → DiT → VAE） | **~9.4 GB** | `mdit generate` 一次性 CLI 默认 |
| `dit_resident` | **DiT + VAE 常驻 GPU**，Qwen3-VL 每次请求按需加载（~1.0–1.3s） | **~9.6 GB** | **`mdit serve` 常驻服务默认**（零 DiT 重载，16 GB WDDM 绝对安全） |
| `all_resident` | Qwen3-VL + DiT + VAE 全常驻（`embed_tokens` 留 CPU mmap） | **~11.7 GB** | 连续高频请求 0 ms 权重重载 |

### 5.2 单 DiT Block 执行流与 2-Chunk MLP
- **Conditioning 与 Workspace 解耦**：`Krea2Conditioning` 独立保存每个 prompt 经 `txtfusion + txtmlp` 预计算的结果与 3-axis RoPE 表；开启 CFG（`cfg_scale != 1.0` 且提供 `negative_prompt`）时，正/负向条件共用同一份 `Krea2DiTWorkspace`（按 `max(pos_txt_len, neg_txt_len)` 分配）。
- **共享 Scratch 复用**：Attention 临时缓冲（`Q/K/V/Gate/FP8 KV`）与 2-Chunk MLP 缓冲（`chunk_size = 16,350`）共享同一块预分配 `shared_scratch`，将 4K 激活峰值压在 `~1.55 GB`。
- **逐 Step CUDA Graph**：按单去噪步（`step = 0..steps-1`）分别捕获 `cudaGraphExec_t`（`cudaStreamCaptureModeThreadLocal`），单步内包含完整 28 层前向（以及 CFG 时的负向分支 + `flow_euler_cfg_step_f32`），兼顾 **步内零 host launch gap** 与 **步间实时 SSE 进度回传**。

---

## 6. CLI 与 HTTP JSON + SSE API 服务

### 6.1 命令行接口（`src/mdit/cli.py`）
- `mdit export <src> <dst>`：将 BF16/FP8 `.safetensors` 导出为标准 ComfyUI NVFP4 权重。
- `mdit generate`：构造单次 `Krea2T2I4KRequest` 执行生图，支持 `--workflow` 或显式 `--dit`/`--text-encoder`/`--vae`/`--lora path:strength`、`--prompt`/`--negative-prompt`、`--cfg-scale`、`--width`/`--height`/`--steps`/`--seed`/`--shift`。
- `mdit serve`：启动常驻 Recipe HTTP + SSE 服务（`--host`、`--port`、`--residency`、`--output-dir`）。
- `mdit bench-gemm`：针对 Krea 2 4K 核心矩阵形状测量 SM120 NVFP4 GEMM 吞吐。

### 6.2 HTTP + SSE API 协议（`src/mdit/server.py`）
基于 Python 标准库 `ThreadingHTTPServer` 实现（零额外 Web 框架依赖），内部通过互斥锁串行化 GPU 推理并支持请求排队提示：
- `GET /health`、`GET /v1/recipe`、`GET /v1/models`：返回已加载模型/LoRA 列表、驻留策略、启动加载耗时与当前 GPU 队列状态。
- `POST /v1/generate`：接收 JSON 请求体并打包为单个 `Krea2T2I4KRequest`：
  - 请求字段：`prompt`（必填）、`negative_prompt`、`width`、`height`、`steps`、`cfg_scale`、`shift`、`seed`、`vae_tile_size`、`vae_tile_overlap`、`use_cuda_graph`、`stream`（默认 `true`）、`image_format`（`png`/`jpeg`/`webp`）、`return_base64`、`save_name`（经路径穿越校验写入 `--output-dir`）。
  - **SSE 流式响应（`stream: true`，`Content-Type: text/event-stream`）**：依次推送 `event: queued`（排队时）→ `event: started` → `event: progress`（覆盖 `text_encode`、`prepare_cond`、逐 step `denoise` 与 `vae_decode`）→ `event: result`（含各阶段耗时、`image_base64` 及可选 `saved_path`）或 `event: error`，空闲超过 15s 自动发送 `: keepalive`。
  - **非流式响应（`stream: false`）**：推理完成后直接返回 `application/json`。

---

## 7. 已知精度问题与下一阶段优化方向

通过与 ComfyUI 原生 4K 输出的定量对比，当前初版追求极限吞吐时引入了三处明确的精度退化（已全部定位）：

1. **LoRA Round-to-Nearest NVFP4 重定量擦除**：6 个风格/光影 LoRA 单层相对幅值仅 `0.25%–3.24%`，远小于 NVFP4 4-bit 步长，RN 重定量导致联合保留率仅剩 `19%–28%`（单 LoRA 甚至低至 `0%–4%`）。后续需评估 **精确 BF16 低秩旁路（`y += (x @ A^T) @ B^T`）**、**Stochastic Rounding** 或混合方案。
2. **未遵守权重元数据中的 `full_precision_matrix_mult: true`**：`krea2_turbo_nvfp4.safetensors` 明确标记每层的 `attn.gate`、`attn.wo`、`mlp.down`（含 `txtfusion`）应避免 W4A4 激活量化，而当前统一使用了 W4A4（且 `attn.wo` 前叠加了固定 `FIXED_S2=0.125` 的融合 NVFP4 epilogue）。需评估在这 3 层切换为 `W4A16` 或 `W4A8` 的画质与吞吐平衡。
3. **文本侧（Qwen3-VL 与 `txtfusion`）W4A4 激活量化**：Stage 1 + `txtfusion` 单图仅执行一次（总计 ~40 ms），切回 `W4A16`（BF16 激活）几乎零耗时代价即可大幅恢复长 prompt 语义保真度；另需对照评估 DiT Attention 中 FP8 QKV 与 BF16 Attention 的细节差异。
