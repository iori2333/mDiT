# CUDA 算子底座与多架构后端设计

本文描述 Layer 1（`csrc/mdit/cuda/`）与通用权重 I/O（`csrc/mdit/models/weights_io.*`）的设计。所有推理热路径均为纯 CUDA C++20 / inline PTX 实现，零 PyTorch / CUTLASS 运行时依赖。

---

## 1. 编译期多架构分派（`arch_dispatch.hpp`）

`mdit` 通过 `GpuArch` + `ArchTraits<ARCH>` + `dispatch_gpu_arch` 在编译期门控不同 GPU 架构的内核特化，运行时按设备 Compute Capability（缓存查询结果）直接分派，零虚函数开销：

```cpp
enum class GpuArch : std::uint16_t { SM86 = 86, SM89 = 89, SM120 = 120 };
```

| 架构 | Cargo Feature / CMake 宏 | `HAS_FP8_TC` | `HAS_FP4_TC` | NVFP4 主线性路径 | 文本编码器 FP8 路径 |
| --- | --- | :---: | :---: | --- | --- |
| **SM120 (Blackwell)** | `sm120` / `MDIT_HAS_SM120` (`120a-real`) | ✅ | ✅ | **Hybrid `W4A4` / `W4A8`**（敏感输出层走 W4A8） | `W8A8` FP8 (FP32 acc) |
| **SM89 (Ada Lovelace)** | `sm89` / `MDIT_HAS_SM89` (`89-real`) | ✅ | ❌ | 全 **`W4A8`**（FP4 权重要点寄存器解包至 FP8 + FP8 MMA） | `W8A8` FP8 (FP32 acc) |
| **SM86 (Ampere)** | `sm86` / `MDIT_HAS_SM86` | ❌ | ❌ | 架构脚手架（`HAS_INT8_FASTPATH`） | — |

各架构专属内核隔离在 `csrc/mdit/cuda/arch/sm120/` 与 `csrc/mdit/cuda/arch/sm89/`，对外统一暴露 `Nvfp4ArchOps<ARCH>` 与 `flash_attention_fp8_d128_arch<ARCH>`。上层模型（`Krea2DiT`、`Flux3DiT`、`Qwen3VLEncoder`）通过 `ArchTraits<ARCH>::HAS_FP4_TC` 自动选择最优激活格式，无需手写架构判断分支。

---

## 2. 量化 Tensor Core GEMM（`nvfp4_linear.*`）

### 2.1 执行模式矩阵

| 模式 | 权重格式 | 激活格式 | 累加 / 输出 | SM120 实测（RTX 5060 Ti） | 典型用途 |
| --- | --- | --- | --- | --- | --- |
| **`W4A4`** | NVFP4 (E2M1 + UE4M3 block16 + FP32 `scale_2`) | 动态 NVFP4 (`FIXED_S2=0.125`) | FP32 acc → BF16 | **289–325 TFLOPS** | SM120 DiT 平滑归一化后的输入投影（`q/k/v`、`mlp_in`/`gate`/`up`） |
| **`W4A8`** | NVFP4（寄存器内高效解包至 FP8） | 动态 per-row FP8 E4M3 | FP16 / FP32 acc → BF16 | **171–174 TFLOPS**（Compute SOL `85–86%`） | SM120 敏感输出投影（`attn_out`、`mlp_out`、`attn.gate`、`txtfusion`、`LoRA A`）；SM89 全 NVFP4 层 |
| **`W4A16`** | 标准 NVFP4 | BF16 | FP32 acc → BF16 | — | 一次性 prompt 预处理 / 兼容回退 |
| **`W8A8`** | Row-major FP8 E4M3 + tensor scale | 动态 per-row FP8 E4M3 | FP32 acc → BF16 | 零重排、零权重精度损 | `Qwen3-VL-4B` 官方 `fp8_scaled` 权重 |

### 2.2 SM120 vs SM89 底层指令实现
- **SM120 (`arch/sm120/mma.cuh`)**：通过 inline PTX 直接调用 Blackwell 原生指令：
  - `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`（原生 4-bit×4-bit 块缩放 Tensor Core MMA）
  - `mma.sync.aligned.m16n8k32.row.col.f16/f32.e4m3.e4m3.f16/f32`（W4A8 / W8A8）
  - `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32`
- **SM89 (`arch/sm89/mma.cuh`)**：基于 Ada 原生 `m16n8k32` FP8 MMA，将 NVFP4 权重的 E2M1 nibble 与 UE4M3 block16 scale 在寄存器内向量化解包为 E4M3 FP8（`W4A8`），兼顾显存压缩与 Ada 峰值 FP8 Tensor Core 吞吐。

### 2.3 K-loop 融合多 LoRA（`linear_prequantized_with_lora`）
针对微调 LoRA 幅值远小于主权重（单层仅 `0.25%–3.24%`）导致离线合并重定量会损失 `72%–81%` 增量的问题：
- 保持官方 NVFP4 基座权重原样不动。
- 加载期将任意 `0..N` 个 LoRA 按 `rms(A_i) = 1.0` 均衡缩放并拼接为 16-col 块对齐的独立 NVFP4 旁路（`A`、`B`）。
- 推理期先用 `W4A8` 计算低秩隐层 `h = X @ A^T`，随后在 `nvfp4_w4a4_lora` / `nvfp4_w4a8_lora` 内核中，**同一个 CTA 的寄存器累加器内先完成 `LoRA B` K-tile 并按 `(h_scale * b_scale_2) / (x_scale * w_scale_2)` 重缩放到基座标尺，再直接累加主权重 K-loop**。每层仅写 1 次 BF16 输出到 HBM，彻底消除独立 `LoRA B add` 的 HBM RMW 带宽墙。

### 2.4 为何采用 Hybrid W4A4/W4A8 而非全 W4A4
- LayerNorm / RMSNorm + AdaLN 之后的隐藏状态分布平滑，4-bit 激活量化误差极低，适合 `W4A4`。
- Attention 输出和 SwiGLU 门控输出呈明显重尾分布，直接压成 4-bit 激活（且固定 `scale_2=0.125` 会在 `>336` 处截断）会引起明显精度损失（Krea 2 敏感层 SNR 下降 ~11 dB；FLUX.3 密集文字场景 PSNR 仅 `22.76 dB`）。
- 因此两条管线在 SM120 上均统一采用 **Hybrid W4A4/W4A8**：输入投影走 `W4A4`，`attn_out` / `mlp_out`（及 Krea 2 标记 `full_precision_matrix_mult` 的层）走 8-bit 激活 `W4A8`。

---

## 3. 原生 GQA Gated FlashAttention-2（`attention.*` & `arch/*/flash_attention.cu`）

- **原生 GQA 索引**：内核直接通过 `kv_head = head / gqa_ratio` 访问 K/V，无需在 HBM 中展开 KV（4K Krea 2 `48:12` GQA 的 FP8 KV 工作区仅占 `~100 MB`，相比展开 BF16 节省 8× 显存与带宽）。
- **FP8→FP16 数值稳定设计**：采用 `QK_FP8_RANGE = 8.0`、`P_FP8_SCALE = 16.0`、`V_FP8_RANGE = 16.0`，配合 FP32 Online Softmax 与 FP16 输出累加器 `o_h[16][2]`，在 4K `L=32,700` 下实测 **`162.55 TFLOPS`**（Tensor Pipe Active `81.60%`）。
- **零寄存器 Spill 优化**：SM120 内核通过 `__launch_bounds__(256, 2)`、KV 主循环 `#pragma unroll 1` 以及 `FUSED_NVFP4_OUT` 分支的两遍 SMEM staging（先释放 32 个累加器寄存器再量化），经 `ncu` 实测所有路径均实现 **`0 / 0` local memory spills**。
- **编译期模板适配多模型**：
  - `GateMode::{NONE, PER_HEAD, PER_ELEMENT}`：同时覆盖 `Qwen3-VL` / `FLUX.3`（无门控）与 `Krea 2`（逐元素 `out * sigmoid(gate)`）。
  - `CAUSAL` 与可独立指定的 `kv_tokens <= q_tokens`：支持 `Qwen3-VL` 因果注意力以及 FLUX.3 右填充场景下直接截断无效 padding token 作为 Key/Value。

---

## 4. 通用 DiT 与 VAE 融合算子

### 4.1 DiT 融合算子（`dit_ops.hpp / .cu`）
- **跨块残差 + 归一化 + AdaLN + 动态量化**：
  - `fused_residual_rmsnorm_adaln_quant`（Krea 2 零中心化 RMSNorm）。
  - `layernorm_adaln_spans_bf16` / `fused_layernorm_adaln_quant_spans`（FLUX.3 无权重 LayerNorm，支持 2-span 调制参数 `[image, text]` 与上一块门控残差融合 `x += prev_res * prev_gate`）。
- **单遍 QK-Norm + RoPE + FP8 K 预量化**：`per_head_rmsnorm_rope_inplace`（Q）与 `per_head_rmsnorm_rope_to_fp8_k`（K），统一支持 `INTERLEAVED`（Krea 2 / FLUX.3）与 `SPLIT_HALF`（Qwen3-VL），支持 1D 常规/右填充（pad 位置映射为 `pos=1`）、3D 图像+文本 RoPE、以及 FLUX.3 4D RoPE（`axes=[32,32,32,32]`，`image_rope_scale=0.5`）。
- **激活与量化融合**：`fused_swiglu_quant`（拼接 `[gate, up]`）与 `fused_swiglu_quant_split`（分离 `gate`/`up`）直接输出 NVFP4 或 FP8。
- **静态 CUDA Graph 设备指针原语**：`flux_timestep_embed_ptr_bf16` 与 `flow_euler_step_ptr_f32` 直接从设备内存读取 `sigma`、`target_sigma`、`dt`，使整个去噪循环只需捕获 1 份静态图并在各步间通过 16 字节异步 H2D 更新标量参数即可复用。

### 4.2 2D NHWC Implicit-GEMM VAE 算子（`vae_ops.hpp / .cu`）
- **通用 2D `3×3` Conv**：NHWC 布局 + Implicit-GEMM（`conv2d_3x3_nhwc_bf16`）直接调用 Tensor Core，消除 `im2col` 显存膨胀。
- **多家族 VAE 归一化支持**：
  - `wan_rmsnorm_nhwc_bf16` + `wan_unscale_nchw_to_nhwc_bf16`（Wan2.1 VAE）。
  - `groupnorm32_nhwc_bf16`（支持高达 512 通道的向量化 FP32 统计归约 + 可选融合 SiLU）与 `flux2_bn_unpatchify_nchw_to_nhwc_bf16`（BatchNorm 反归一化 + `2×2` unpatchify，FLUX.2 VAE）。
- **分块羽化合成**：支持任意分辨率无接缝分块解码，避免高分辨率下中间特征图显存溢出。

---

## 5. 权重 I/O 与 ComfyUI 格式互操作（`weights_io.*` & `src/export.rs`）

- **SafeTensors mmap + Pinned DMA**：零拷贝映射权重文件，通过可复用 pinned staging buffer + `cudaEvent` 异步流水上传，重叠主机拷贝与 GPU 权重重排。
- **ComfyUI NVFP4 双向兼容**：完全对齐 ComfyUI `comfy_kitchen` 规范（`.weight` U8、`hi_first=True` nibble、`.weight_scale` `128×4` blocked E4M3、`.weight_scale_2` FP32 标量）。加载器在 GPU 上自动解块并重排为目标架构最优布局；`mdit export` 命令可执行反向 GPU 流式量化导出并输出逐层 `SNR (dB)` / `rel_l2_err` 报告。
- **LoRA 倒排索引**：`LoraIndex` 自动兼容 `diffusion_model.*` 与 Diffusers `transformer.*` 命名，支持任意 `0..N` 个不同 rank / dtype 的 LoRA。
