# 工作流设计：`flux3_klein/i2i`

> **对应代码**：`csrc/mdit-recipes/flux3_klein/i2i.{hpp,cpp}`、`csrc/mdit-recipes/flux3_klein/bridge.{hpp,cpp}`、`csrc/mdit/models/flux3_dit.{hpp,cpp}`、`src/recipes/flux3_klein/i2i.rs`、`src/ffi/flux3_klein.rs`、`recipes/flux3_klein/`。

## 1. 官方多参考图编辑管线（对标 BFL FLUX.3 / ComfyUI）

`flux3_klein/i2i` 严格遵循官方 FLUX.3 多流参考图编辑规范，**直接复用 `flux3_klein/t2i` 的权重文件**（`flux3-image-klein-nvfp4` 已内置 `emb_in.image_cond`、`content_mode_blocks.image_cond.0..4` 与 `image_cond` 调制层；`flux2-vae` 已内置完整编码器）：

```mermaid
flowchart LR
    REFS["1–10 张参考图\n(data URL / output: / CLI path)"] -->|"按 ref_megapixels 等比缩放\n(16px 对齐)"| VENC["Stage 0: FLUX.2 Full VAE Encoder\nNHWC Implicit-GEMM + 2x2 Patchify + BN"]
    TXT["Prompt (<ref_image_0>...)"] -->|"Qwen3-VL-4B FP8\n8-tap right-pad"| COND["prepare_conditioning\ntxt_in + emb_in.image_cond + 4D RoPE"]
    VENC --> COND
    COND --> DIT["Stage 2: Flux3DiT (16 steps, No CFG)\n5×Early(txt/image_cond/image) + 28×3-Span Single\nSingle Parameterized CUDA Graph"]
    DIT --> VDEC["Stage 3: FLUX.2 Full VAE Decoder\nBN Denorm + Unpatchify + NHWC Conv"]
    VDEC --> OUT["RGB8 -> PNG / JPEG / WebP"]
```

核心数学与架构细节：
1. **FLUX.2 VAE 编码与 Patchify 归一化**：
   - `Flux2VAE::encode_tiled_from_rgb_u8` 完整运行 `encoder.conv_in`（`3→128`）→ 4 级 DownBlock（`128/256/512/512`，含 `GroupNorm32 + SiLU + Stride-2 Asym Conv`）→ MidBlock（含 `512ch` 空间自注意力）→ `quant_conv`（`64→64`）。
   - `finalize_flux2_latent_f32` 取前 32 通道均值 `mu`，执行 `2×2` patchify（`[32, 2h, 2w] -> [128, h, w]`）与 BatchNorm 归一化 `(mu - bn_mean) / sqrt(bn_var + 1e-4)`，与解码器 `flux2_bn_unpatchify_nchw_to_nhwc` 严格互逆。
2. **多参考图 4D RoPE 与独立条件流**：
   - 联合序列布局：`[image (l=0), ref_0 (l=-1), ref_1 (l=-2), ..., txt]`，由 `build_flux3_rope_image_segment` 与 `build_flux3_rope_text_segment` 在 `prepare_conditioning` 中一次性生成。
   - 每步先以 `vec_zero = time_in(0) + ref_time_in(target)` 调制运行 5 层 `txt_early`（BF16）和 5 层 `content_mode_blocks.image_cond.0..4`（NVFP4），再以 `vec_img = time_in(sigma) + ref_time_in(target)` 运行 5 层 `image_early`，最后在 28 层 `single_blocks`（前 24 层 NVFP4 + 后 4 层官方 BF16）上使用 **3-span 融合 LayerNorm + AdaLN + Quant**（`image` / `image_cond` / `txt` 三段独立 `scale/shift/gate`）全联合交互。
   - 全部 43 个 Transformer 块打包进 **1 个参数化静态 CUDA Graph**（每步仅 `cudaMemcpyAsync` 12 字节 `[sigma*1000, target*1000, 0.0]` + `dt`）。
   - 支持可选叠加 `denoise < 1.0` 的首图 SDEdit 初始化（默认 `denoise = 1.0` 为纯官方原生参考编辑）。

---

## 2. `nsys` 剖析驱动的关键优化

### 2.1 FLUX.2 VAE 全链路优化（`344.8 ms -> 272.3 ms`，零精度损失）
通过 `nsys` 实测锁定 `GroupNorm32` 与首尾 3 通道卷积为主要非 GEMM 瓶颈，逐项重写后全部保持 `LOCAL:0, STACK:0`（`sm_86`/`sm_89`/`sm_120a`）：

| CUDA Kernel（`1024×1024` 编+解） | 优化前 (`nsys`) | 优化后 (`nsys`) | 加速比 | 优化要点 |
| :--- | ---: | ---: | ---: | :--- |
| `groupnorm32_stats_nhwc` (52 calls) | `57.10 ms` | **`8.11 ms`** | **7.04×** | 消除按组跨步访存；改为合并 16B `uint4` 单遍读 + 寄存器分组累加 + 共享内存归约 |
| `groupnorm32_apply_nhwc` (52 calls) | `22.25 ms` | **`16.48 ms`** | **1.35×** | 16B `uint4` 向量化 + 2 的幂位掩码消除 64 位取模 |
| `conv2d_3x3_out3` (`128→3` `conv_out`) | `13.77 ms` | **`1.37 ms`** | **10.05×** | 全部权重驻留 SMEM + 16 线程子 Warp 合并读 `uint4` 同出 RGB 3 通道 |
| `conv2d_3x3_in3` (`3→128` `conv_in`) | `4.28 ms` | **`1.42 ms`** | **3.01×** | 每线程寄存器驻留 27 权重，复用 `3×18×3` SMEM 水平处理 8 像素 |
| `upsample2x_nearest` (3 calls) | `4.27 ms` | **`1.61 ms`** | **2.65×** | 2D Grid + 16B `uint4` 向量化拷贝 |
| `row_softmax_inplace` (`16384×16384`) | `5.73 ms` | **`4.68 ms`** | **1.22×** | 2-Pass 向量化 `uint4` Online Softmax，减少整张 512 MB 注意力矩阵一次 HBM 读取 |
| **FLUX.2 VAE 往返实测（BF16）** | Enc `116.89` / Dec `227.92 ms` | **Enc `93.41` / Dec `178.92 ms`** | **-21.0%** | PSNR 严格保持 **`35.85 dB`**（MAE `2.451`，0 NaN）；FP16 `35.81 dB` |

### 2.2 SM86 DiT 融合 Q/K RMSNorm + Interleaved RoPE + Split-T KV Stats
- `compute_kv_stats_split_sm86_kernel<true>`（`SPLIT_T=8`，`24×16 = 384` CTAs 满载 68 SMs，零 `atomicAdd`、零 `cudaMemsetAsync`、复用空闲 `ws.k_fp8` 零额外显存）将 K 的 RMSNorm + 4D Interleaved RoPE 与 KV 统计合并；`gated_sage_attention_br128_sm86_kernel<..., FUSED_Q_ROPE=true>` 将 Q 的 RMSNorm + RoPE 直接融进 Q Prolog（`LOCAL:0, STACK:0`）。
- 38 层/步中全部 76 次 `per_head_rmsnorm_rope_128_kernel` 发射完全消除，Q/K RoPE + KV 统计耗时从 `15.54 ms/step` 降至 **`7.71 ms/step`**（**2.02×**，达到 **`681 GB/s`** ≈ 90% RTX 3080 HBM 带宽屋顶线）。
- 其余热核均已逼近硬件屋顶线：`nvfp4_w4a8_bk128_sm86` **165 TFLOPS**、`gated_sage_attention_br128_sm86` **172 TFLOPS**、`ampere_bf16` **104 TFLOPS**、`fused_swiglu_quant` **733 GB/s**（96% HBM SOL）。

### 2.3 SM89 DiT 优化（`BK=128` 零 SMEM-B W4A8-FP8 + 8-Warp 无冲突 SwiGLU + 融合 Q-RoPE FA2）
- 28 个 NVFP4 块（含 `content_mode_blocks.image_cond.0..4`）统一升级为 **`BK=128` 零 SMEM-B 3-Stage `W4A8-FP8`**（`nvfp4_w4a8_bk128_sm89_kernel`，`BM=128, BN=128, BK=128`，3-stage `s_a` 48 KiB 满载 2 CTAs/SM，权重按 `[N/8, K/128, 32] uint4` 合并驻留 L2 并通过 `__ldg` 直读，4 个 `k32` 子步解码 100% 隐藏于 MMA 后，`REG:119–120, STACK:0, LOCAL:0`，`ncu` TC SOL 达 **`76.7%–81.3%`**）。
- 融合 `Gate+Up -> SiLU*Up` 内核同步升级为 `nvfp4_w4a8_bk128_swiglu_sm89_kernel`（`REG:119, STACK:0`），Epilogue 采用无冲突 `s_xchg[2][64][36]`（SMEM bank 冲突下降 **13.3×**）+ 8 Warp 并行计算，`ncu` TC SOL 从 `73.4%` 跃升至 **`81.4%`**；输出经单遍 `uint4` 预缩放量化内核（`quantize_rows_fp8_prescaled_vec8`，`REG:22, STACK:0`）直出 FP8。
- 配套非 GEMM 访存优化：`prequant_kv_fp8_sm89_kernel` 改为 `uint4` 合并加载 + `8.25 KiB` 填充 SMEM + `4×4 __byte_perm` / 4-lane `__shfl_xor_sync` 转置 + `uint4` 合并写（`REG:41/55, STACK:0`，L4 DRAM 屋顶线由 `65.6%` 跃升至 **`91.6%`**）；`per_head_rmsnorm_rope_to_fp8_k_128_kernel` 去除了 `32 KiB` SMEM（`k_reg[8][4]` 寄存器驻留，`dram__throughput` 达 **`88.3%`**）；`quantize_rows_fp8_vec8_smem` 实现单次 HBM 读行量化（-33% 访存）；`swiglu_concat_bf16_vec8_kernel` 实现 2D Grid `uint4` 向量化。
- `flash_attention_d128_rope_sm89`（`FUSED_Q_ROPE=true`）将 Q 的 per-head RMSNorm + 4D Interleaved RoPE 融进 FP8 FA2 Q Prolog，保持 2-CTA/SM `BC=64` 与精确 FP32 在线 Softmax（`71.3% TC + 19.0% FMA = 90.3%` SM 管线利用率），在 16 步中消除全部 688 次 Q 侧独立 `per_head_rmsnorm_rope_128_kernel` 发射。

---

## 3. RTX 3080 20 GB (SM86) 与 NVIDIA L4 24 GB (SM89) 多尺度端到端实测

环境：NVIDIA GeForce RTX 3080 20 GB (SM86)（`stage_partitioned` 冷启动）与 NVIDIA L4 24 GB (SM89, 72 W TDP)，`use_cuda_graph: true`，`vae_tile_size: 128`，`vae_tile_overlap: 16`（RTX 3080 Roofline 优化后独立往返 FLUX.2 VAE BF16 实测 Encode **`83.06 ms`** / Decode **`157.71 ms`**，PSNR **`35.85 dB`**，0 NaN）：

| GPU & 场景 | 分辨率 | 步数 | 序列总长度 | Stage 0 VAE Enc | Stage 2 Denoise | Stage 3 VAE Dec | 引擎总耗时 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **RTX 3080 (`SM86`) · 1 参考图 1K** | `1024×1024` | 16 | `8,704` | `135 ms` | **10.56 s** (`0.66 s/it`) | **0.15 s** | **12.45 s** |
| **RTX 3080 (`SM86`) · 1 参考图 2K** | `2048×2048` | 16 | `20,992` | `136 ms` | **36.47 s** (`2.28 s/it`) | **1.27 s** | **39.54 s** |
| **RTX 3080 (`SM86`) · 1 参考图 4K (`T>65536`)** | `4096×4096` | 4 (压力) | `~69,700` | `138 ms` | **72.22 s** (`18.06 s/it`) | **3.54 s** | **77.66 s** |
| **NVIDIA L4 (`SM89`, 72W) · 1 参考图 1K (`dit_resident`)** | `1024×1024` | 16 | `8,704` | `247 ms` | **17.86 s** (`1.12 s/it`) | **0.29 s** | **21.52 s** |
| **NVIDIA L4 (`SM89`, 72W) · 1 参考图 2K (`stage_partitioned`)** | `2048×1152` | 16 | `13,824` | `245 ms` | **32.88–34.69 s** (`2.06–2.17 s/it`, 72W TDP) | **1.70 s** | **43.86–45.69 s** |
