# CUDA 算子底座与多架构后端设计

本文描述 Layer 1（`csrc/mdit/cuda/`）与通用权重 I/O（`csrc/mdit/models/weights_io.*`）的设计。所有推理热路径均为纯 CUDA C++20 / inline PTX 实现，零 PyTorch / CUTLASS 运行时依赖。

---

## 1. 编译期多架构分派（`arch_dispatch.hpp`）

`mdit` 通过 `GpuArch` + `ArchTraits<ARCH>` + `dispatch_gpu_arch` 在编译期门控不同 GPU 架构的内核特化，运行时按设备 Compute Capability（缓存查询结果）直接分派，零虚函数开销：

```cpp
enum class GpuArch : std::uint16_t { SM86 = 86, SM89 = 89, SM120 = 120 };
```

| 架构 | Cargo Feature / CMake 宏 | `HAS_FP8_TC` | `HAS_FP4_TC` | NVFP4 主/敏感路径 | 文本编码器 FP8 路径 | Attention (`D=128`) |
| --- | --- | :---: | :---: | --- | --- | --- |
| **SM120 (Blackwell)** | `sm120` / `MDIT_HAS_SM120` (`120a-real`) | ✅ | ✅ | **Hybrid `W4A4` / `W4A8-FP8`** | `W8A8` FP8 (FP32 acc) | FP8→FP16 FA2 |
| **SM89 (Ada Lovelace)** | `sm89` / `MDIT_HAS_SM89` (`89-real`) | ✅ | ❌ | 全 **`W4A8-FP8`** | `W8A8` FP8 (FP32 acc) | FP8→FP16 FA2 |
| **SM86 (Ampere)** | `sm86` / `MDIT_HAS_SM86` (`86-real`) | ❌ | ❌ | 全 **`W4A8-INT8`**（零 SMEM-B 重排 INT8 TC） | **`W8A16`**（bit-exact FP8→BF16 解包 × BF16 TC） | Full-INT8 SageAttention (`kv≥256`) + BF16→FP32 FA2 (`kv<256`) |

各架构专属内核隔离在 `csrc/mdit/cuda/arch/{sm120,sm89,sm86}/`，对外统一暴露 `Nvfp4ArchOps<ARCH>` 与 `flash_attention_d128_arch<ARCH>`。`ArchTraits<ARCH>` 与 `arch_precision_policy(GpuArch)` 构成全仓库唯一的精度策略真相源，上层模型（`Krea2DiT`、`Flux3DiT`、`Qwen3VLEncoder`）与 Rust UI 均直接读取该策略，零手写架构分支。

---

## 2. 量化 Tensor Core GEMM（`nvfp4_linear.*`）

### 2.1 执行模式矩阵

| 模式 | 权重格式 | 激活格式 | 累加 / 输出 | 实测吞吐 | 典型用途 |
| --- | --- | --- | --- | --- | --- |
| **`W4A4`** | NVFP4 (E2M1 + UE4M3 block16 + FP32 `scale_2`) | 动态 NVFP4 (`FIXED_S2=0.125`) | FP32 acc → BF16 | SM120 (RTX 5060 Ti): **289–325 TFLOPS** | SM120 DiT 平滑归一化后的输入投影（`q/k/v`、`mlp_in`/`gate`/`up`） |
| **`W4A8-FP8`** | NVFP4（寄存器解包至 FP8） | 动态 per-row FP8 E4M3 | FP16 / FP32 acc → BF16 | SM120: **171–174 TFLOPS**（Compute SOL `85–86%`） | SM120 敏感输出投影（`attn_out`、`mlp_out`、`attn.gate`、`txtfusion`、`LoRA A`）；SM89 全 NVFP4 层 |
| **`W4A8-INT8`** | NVFP4（加载期重排为 `Sm86RepackedW4A8`：`packed_w` + `mult_u8` + `smax_f32`） | 动态 per-row signed INT8（行宽按 128 填充以无分支 `cp.async.cg`） | `k=128` / `k=256` INT32 → FP32 提升 → BF16 | SM86 (RTX 3080): 生产 `ncu` Tensor Pipe **`74.1%–75.1%`**（独立微基准 `196.7 TOPS` / `76.2% TC SOL`，`0/0` spill） | SM86 全 NVFP4 层与 K-loop 融合 LoRA（相对 BF16 反量化基准 SNR `28.9–33.1 dB`） |
| **`W8A8`** | Row-major FP8 E4M3 + tensor scale | 动态 per-row FP8 E4M3 | FP32 acc → BF16 | SM89 / SM120 零重排、零权重精度损 | SM89/SM120 `Qwen3-VL-4B` 官方 `fp8_scaled` 权重 |
| **`W8A16`** | Row-major FP8 E4M3 + tensor scale（零重排、零额外显存） | 原生 BF16 | FP32 acc → BF16 | SM86 (RTX 3080): `160×2560→9728` **0.18 ms**，相对 FP32 SNR **55.59 dB**，`0/0` spill | SM86 `Qwen3-VL-4B` 官方 `fp8_scaled` 权重 |

### 2.2 SM120 vs SM89 vs SM86 底层指令实现
- **SM120 (`arch/sm120/mma.cuh`)**：通过 inline PTX 直接调用 Blackwell 原生指令：
  - `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`（原生 4-bit×4-bit 块缩放 Tensor Core MMA）
  - `mma.sync.aligned.m16n8k32.row.col.f16/f32.e4m3.e4m3.f16/f32`（W4A8 / W8A8）
  - `cvt.rn.f16x2.e2m1x2` / `cvt.rn.satfinite.e2m1x2.f32`
- **SM89 (`arch/sm89/mma.cuh`)**：基于 Ada 原生 `m16n8k32` FP8 MMA，将 NVFP4 权重的 E2M1 nibble 与 UE4M3 block16 scale 在寄存器内向量化解包为 E4M3 FP8（`W4A8-FP8`），兼顾显存压缩与 Ada 峰值 FP8 Tensor Core 吞吐。
- **SM86 (`arch/sm86/mma.cuh`, `arch/sm86/nvfp4_linear.cu`)**：Ampere 缺乏硬件 FP4/FP8 Tensor Core，提供三条零溢出原生内核：
  - **零 SMEM-B 重排 `W4A8-INT8`**：加载期 `repack_nvfp4_w4a8_sm86_kernel` 将每组 `k=256`（16 个 block16）的 `e4m3` scale 归一化为整数乘子 `mult_u8 ∈ [0, 21]` 与 `smax_f32`（完成后立即释放原始缓冲）；GEMM 主路径 `nvfp4_w4a8_bk128_sm86_kernel` 采用 8 warps（`1M×8N`, `128×128×128`, 3-stage `cp.async.cg` 占 48 KiB 静态 SMEM，2 CTAs/SM = 16 warps/SM），激活暂存区按 128 行对齐填充实现无分支加载；权重经 `__ldg` 直入寄存器，使用 `PRMT RZ, sel, 0xFF` 符号掩码、非均匀 R-reg 常量 `0x03020100` 与 `__byte_perm` 乘子提取（热循环消除 22 条冗余 `IMAD` 指令，缩减至 `523` 条 SASS）解码 4 个带符号 INT8 并驱动 `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`（每 `k=128` 原地提升至 FP32）；`!ACCUMULATE` 尾声复用已释放的 48 KiB `s_a`（`s_out[128][136]` 无 bank 冲突填充）合并写出 16B `STG.E.128`；生产 `ncu` 实测 Tensor Core SOL 达 **`74.06%–75.12%`**（`0 / 0` spill），小网格或非 128 对齐形状自动回落至 `128×64×64` 变体。
  - **Bit-exact `W8A16`（`fp8_w8a16_sm86_kernel`）**：`64×128×64` 8-warp tile（32 KiB SMEM，111 regs，0 spill），寄存器内将 `F8_E4M3` 逐字节无损解码为 `BF16`（乘 `2^8` 规避 subnormal 损失，epilogue 回乘 `scale * 2^-8`），驱动 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`。

### 2.3 K-loop 融合多 LoRA（`linear_prequantized_with_lora`）
针对微调 LoRA 幅值远小于主权重（单层仅 `0.25%–3.24%`）导致离线合并重定量会损失 `72%–81%` 增量的问题：
- 保持官方 NVFP4 基座权重原样不动。
- 加载期将任意 `0..N` 个 LoRA 按 `rms(A_i) = 1.0` 均衡缩放并拼接为 16-col 块对齐的独立 NVFP4 旁路（`A`、`B`）。
- 推理期先用 `W4A8`（SM120/SM89 为 `W4A8-FP8`，SM86 为 `W4A8-INT8`）计算低秩隐层 `h = X @ A^T`，随后在融合内核中于同一 CTA 寄存器累加器内先完成 `LoRA B` K-tile 再接续主权重 K-loop：SM120/SM89（`nvfp4_w4a4_lora` / `nvfp4_w4a8_lora`）按 `(h_scale * b_scale_2) / (x_scale * w_scale_2)` 重缩放到基座标尺，SM86（`nvfp4_w4a8_bk128_lora_sm86_kernel`）直接在同一 FP32 累加器中分别按各自 `smax * act_scale * scale_2` 累加（`168–170 TFLOPS`，`0 / 0` spill）。每层仅写 1 次 BF16 输出到 HBM，彻底消除独立 `LoRA B add` 的 HBM RMW 带宽墙。

### 2.4 为何采用 Hybrid W4A4/W4A8 而非全 W4A4
- LayerNorm / RMSNorm + AdaLN 之后的隐藏状态分布平滑，4-bit 激活量化误差极低，适合 `W4A4`。
- Attention 输出和 SwiGLU 门控输出呈明显重尾分布，直接压成 4-bit 激活（且固定 `scale_2=0.125` 会在 `>336` 处截断）会引起明显精度损失（Krea 2 敏感层 SNR 下降 ~11 dB；FLUX.3 密集文字场景 PSNR 仅 `22.76 dB`）。
- 因此两条管线在 SM120 上均统一采用 **Hybrid W4A4/W4A8**：输入投影走 `W4A4`，`attn_out` / `mlp_out`（及 Krea 2 标记 `full_precision_matrix_mult` 的层）走 8-bit 激活 `W4A8`。

---

## 3. 原生 GQA Gated FlashAttention-2 / SageAttention（`attention.*` & `arch/*/flash_attention.cu`）

- **原生 GQA 索引**：内核直接通过 `kv_head = head / gqa_ratio` 访问 K/V，无需在 HBM 中展开 KV（4K Krea 2 `48:12` GQA 的 8-bit KV 工作区仅占 `~100 MB`，相比展开 BF16 节省 8× 显存与带宽）。
- **SM120 / SM89（FP8→FP16 FA2）**：采用 `QK_FP8_RANGE = 8.0`、`P_FP8_SCALE = 16.0`、`V_FP8_RANGE = 16.0`，配合 FP32 Online Softmax 与 FP16 输出累加器 `o_h[16][2]`，在 4K `L=32,700` 下实测 **`162.55 TFLOPS`**（Tensor Pipe Active `81.60%`），经 `ncu` 实测所有路径 **`0 / 0` local memory spills**。
- **SM86（Full-INT8 SageAttention + 短序列 BF16→FP32 FA2）**：
  - **长序列（`kv_tokens >= 256`，DiT 自注意力与长 Prompt）**：Split-T 确定性 K/V 通道均值平滑（`compute_kv_stats_split_sm86_kernel` + `reduce_kv_stats_sm86_kernel` + `prequant_kv_sage_sm86_kernel`，可选融合 K RMSNorm + 交错 RoPE，复用空闲 `ws.k_fp8` 零额外显存）。非因果大网格（`kv_tokens <= 65536` 且 CTA 数 `≥ 96`）主路径 `gated_sage_attention_br128_sm86_kernel` 采用 `BR=128, BC=64, 256 threads`（8 warps，2 CTAs/SM，32.5 KiB SMEM），融合 Q RMSNorm + RoPE，在 `Q·K^T` 中双缓冲 `kb[2][4]`，使用 `cvt.rni.sat.u8.f32 + __byte_perm` 饱和打包 `P_u8`（零 `IMAD.SHL`），并将后半块 `eval_pair(4..7)` 及 `tile_l` 归约重叠藏入 `pa0 @ V_lo` 的 Tensor Core MMA 中，全部 8/8 实例化变体（含非 64 对齐 tail）严格 **`0 / 0` spill**；在 RTX 3080 独立微基准达 **`73.83% TC SOL`**（理论上限 `76.4%` 的 96.6%）。
  - **超长上下文（`kv_tokens > 65536`，如 `4096×4096` T2I/I2I `T=66,048–69,700`）**：`launch_sage_sm86` 自动切至 FP32 累加器变体 `gated_sage_attention_d128_sm86_kernel`（彻底避免 `int32 o_i32` 超过 `65536 × 255 × 127` 溢出，全部 8/8 非因果含融合 Q-RoPE 变体均严格 **`0 / 0` spill**）。
  - **短序列（`kv_tokens < 256`，Qwen3-VL 编码与 Krea 2 TxtFusion）**：自动旁路预量化，直跑精确 BF16→FP32 Tensor Core FA2（`gated_flash_attention_d128_bf16_sm86_kernel`，32 KiB SMEM，**`0 / 0` spill**，SNR **`55.3 dB`**）。
- **编译期模板适配多模型**：
  - `GateMode::{NONE, PER_HEAD, PER_ELEMENT}`：同时覆盖 `Qwen3-VL` / `FLUX.3`（无门控）与 `Krea 2`（逐元素 `out * sigmoid(gate)`）。
  - `CAUSAL` 与可独立指定的 `kv_tokens <= q_tokens`：支持 `Qwen3-VL` 因果注意力以及 FLUX.3 右填充场景下直接截断无效 padding token 作为 Key/Value。

---

## 4. 通用 DiT 与 VAE 融合算子

### 4.1 DiT 融合算子（`dit_ops.hpp / .cu`）
- **跨块残差 + 归一化 + AdaLN + 动态量化**（统一支持 `ActFormat::{NVFP4, FP8, INT8}`）：
  - `fused_residual_rmsnorm_adaln_quant`（Krea 2 零中心化 RMSNorm）。
  - `layernorm_adaln_spans_bf16` / `fused_layernorm_adaln_quant_spans`（FLUX.3 无权重 LayerNorm，支持 2-span 调制参数 `[image, text]` 与上一块门控残差融合 `x += prev_res * prev_gate`）。
  - SM86 `ActFormat::INT8` 暂存区（`QuantizedActScratch`）自动按 128 行对齐填充并置 `row_padded_128 = true`，使 `BK=128` GEMM/LoRA 走无分支 `cp.async.cg`；`quantize_rows_i8_vec4` 对 `columns <= 8192` 采用寄存器缓存单遍读取 DRAM。
- **单遍 QK-Norm + RoPE + KV 预量化**：`per_head_rmsnorm_rope_inplace`（Q 及 SM86 K）与 `per_head_rmsnorm_rope_to_fp8_k`（SM89/SM120 K 融合 FP8 预量化），统一支持 `INTERLEAVED`（Krea 2 / FLUX.3）与 `SPLIT_HALF`（Qwen3-VL），支持 1D 常规/右填充（pad 位置映射为 `pos=1`）、3D 图像+文本 RoPE、以及 FLUX.3 4D RoPE（`axes=[32,32,32,32]`，`image_rope_scale=0.5`）；SM86 长序列通过 `compute_kv_stats_sm86_kernel` + `prequant_kv_sage_sm86_kernel` 完成 K/V 通道均值平滑与 INT8 预量化。
- **激活与量化融合**：`fused_swiglu_quant`（拼接 `[gate, up]`）、`fused_swiglu_quant_split`（分离 `gate`/`up`）与 `split_quantize_rows_w4a8` 统一支持 `NVFP4` / `FP8` / `INT8`；另有 `swiglu_split_bf16` 专供 SM86 Qwen3-VL `W8A16` 路径。
- **静态 CUDA Graph 设备指针原语**：`flux_timestep_embed_ptr_bf16` 与 `flow_euler_step_ptr_f32` 直接从设备内存读取 `sigma`、`target_sigma`、`dt`，使整个去噪循环只需捕获 1 份静态图并在各步间通过 16 字节异步 H2D 更新标量参数即可复用。

### 4.2 2D NHWC Implicit-GEMM VAE 算子（`vae_ops.hpp / .cu`）
- **通用 2D `3×3` Conv（BF16 / FP16 双 `HalfTraits` 模板）**：`conv2d_3x3_implicit_gemm_kernel<HalfT, HAS_RESIDUAL, STRIDE, BN>` 采用 3-stage `cp.async` 流水线（输入 `cp.async.ca` 保留 L1 空间复用，权重 `cp.async.cg` 绕过 L1 避免挤占，42/48 KiB 静态 SMEM + `MaxShared` 2 CTAs/SM）、`c_blk` 内循环 / `tap` 外循环、预计算 9-bit `a_tap_mask` 与 `a_center` 指针、1D `SWIZZLE_GROUP_M=8` L2 CTA 调度，以及 **`BN ∈ {96, 128}`** 通道自适应分派（消除 Wan2.1 VAE `96`/`192` 通道 25% 填充浪费）；全部 36 个（12 实例化 × 3 架构）内核严格 **`0 / 0` spill**，在 RTX 3080 上 `ncu` 实测 Flux2 `128→128` / `256→256` 达 **`84.75%–86.67% TC SOL`**（`93.7–106.8 TFLOPS`），Stride-2 达 **`92.20% DRAM SOL`**，Wan2.1 `96→96` / `192→192` 吞吐提升 **+40%–50%**。首尾 3 通道另有寄存器/SMEM 特化核 `conv2d_3x3_in3` / `conv2d_3x3_out3`。
- **多家族 VAE 归一化支持**：
  - `wan_rmsnorm_nhwc` + `wan_unscale_nchw_to_nhwc`（Wan2.1 VAE 像素级 RMSNorm）。
  - `groupnorm32_nhwc`（16B `uint4` 合并单遍统计归约 + 向量化应用与可选融合 SiLU）与 `flux2_bn_unpatchify_nchw_to_nhwc` / `finalize_flux2_latent_f32`（FLUX.2 VAE）。
- **均匀分块羽化合成**：`compute_tile_starts` 在最小分块数内将所有分块起点均匀分布在 `[0, total - tile_size]` 并按相邻分块实际重叠宽度设置羽化带（`2048×2048` 512px 羽化、`4096×4096` 256px 羽化，零额外分块），彻底消除空间 `GroupNorm32` VAE（如 FLUX.2）在 2K/4K 高对比场景下的分块亮度接缝。

---

## 5. 权重 I/O 与 ComfyUI 格式互操作（`weights_io.*` & `src/export.rs`）

- **SafeTensors mmap + Pinned DMA**：零拷贝映射权重文件，通过可复用 pinned staging buffer + `cudaEvent` 异步流水上传，重叠主机拷贝与 GPU 权重重排。
- **ComfyUI NVFP4 双向兼容**：完全对齐 ComfyUI `comfy_kitchen` 规范（`.weight` U8、`hi_first=True` nibble、`.weight_scale` `128×4` blocked E4M3、`.weight_scale_2` FP32 标量）。加载器在 GPU 上自动解块并重排为目标架构最优布局；`mdit export` 命令可执行反向 GPU 流式量化导出并输出逐层 `SNR (dB)` / `rel_l2_err` 报告。
- **LoRA 倒排索引**：`LoraIndex` 自动兼容 `diffusion_model.*` 与 Diffusers `transformer.*` 命名，支持任意 `0..N` 个不同 rank / dtype 的 LoRA。
