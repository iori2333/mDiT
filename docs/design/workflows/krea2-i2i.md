# 工作流设计：`krea2/i2i`

> **对应代码**：`csrc/mdit-recipes/krea2/i2i.{hpp,cpp}`、`csrc/mdit-recipes/krea2/bridge.{hpp,cpp}`、`src/recipes/krea2/i2i.rs`、`src/ffi/krea2.rs`、`recipes/krea2/`。

## 1. 管线拓扑与双模式语义

`krea2/i2i` 复用 `krea2/t2i` 的全套磁盘权重（`qwen3vl_4b_fp8_scaled` + `krea2_turbo_nvfp4` + `qwen_image_vae`），并新增 **Stage 0: Wan2.1 2D Tiled VAE Encoder** 与静态单图参数化 CUDA Graph：

```mermaid
flowchart LR
    IMG["Input RGB8\n(data URL / output: / CLI path)"] -->|"Lanczos3 16px 对齐"| ENC["Stage 0: Wan2.1 VAE Encoder\nNHWC Implicit-GEMM Stride-1/2\n(16ch Latent + Mean/Std 归一化)"]
    TXT["Prompt (+ Negative)"] -->|"Qwen3-VL 4B FP8\n12-tap"| DIT["Stage 2: Krea2DiT (28 Layers)\nSingle Parameterized CUDA Graph"]
    ENC -->|"SDEdit 加噪 / Reference 拼接"| DIT
    DIT -->|"Euler (+可选 CFG)"| DEC["Stage 3: Wan2.1 VAE Decoder\n2D Tiled NHWC Implicit-GEMM"]
    DEC --> OUT["RGB8 -> PNG / JPEG / WebP"]
```

支持两种图生图模式：

1. **`mode: "sdedit"`（默认，推荐）**：
   - 将输入图像按目标 `(width, height)` 做 Lanczos3 缩放，由 `Wan21VAE::encode_tiled_from_rgb_u8` 直接输出 GPU FP32 归一化 Latent `[16, H/8, W/8]`（`(mu - WAN21_MEAN) / WAN21_STD`）。
   - 时间表对齐 ComfyUI `FluxSimple` + `denoise` 截断公式：`new_steps = max(steps, floor(steps / denoise))`，取完整时间表末尾 `steps + 1` 个 sigma。
   - 初始状态遵循 Rectified Flow `CONST::noise_scaling`：`x_init = sigma_0 * eps + (1 - sigma_0) * z_src`（`flow_init_sdedit_f32`）。
2. **`mode: "reference"`（原生 `index_timestep_zero` 参考条件）**：
   - 参考图按 `ref_megapixels` 保持纵横比缩放（对齐 16 像素）并经 Wan2.1 VAE 编码；`Krea2DiT::prepare_conditioning` 一次性完成 `first` patch 投影与 3 轴 RoPE 构建（主图像 `index=0`，参考图 `index=1, 2, ...`）。
   - 28 个 `SingleStreamBlock` 通过 2-span `fused_residual_rmsnorm_adaln_quant`（`split_row = txt_len + img_tokens`）对参考 token 应用 `t = 0` 调制向量，同时兼容 2-chunk MLP 跨边界切分。

---

## 2. 核心性能优化与 `nsys` 剖析

### 2.1 Wan2.1 VAE 编解码加速（BF16 / FP16 双 `HalfTraits` 零 spill）
- **通用 Stride-2 非对称填充隐式 GEMM**：`conv2d_3x3_implicit_gemm_kernel<HalfT, HAS_RESIDUAL, STRIDE=2>` 在 Tensor Core 内核内原生实现 PyTorch `ZeroPad2d((0,1,0,1)) + Conv2d(stride=2)`，避免显式拷贝填充张量；所有 3 架构（`sm_86`/`sm_89`/`sm_120a`）`cuobjdump` 均为 `LOCAL:0, STACK:0`。
- **首尾 3 通道特化核**：
  - 编码器 `conv_in`（`3→96`）：`conv2d_3x3_in3_kernel` 每线程寄存器驻留 27 权重并复用 `3×18×3` SMEM 水平处理 8 像素（`3.33 ms -> 1.21 ms`，**2.75×**）。
  - 解码器 `head_conv`（`96→3`）：`conv2d_3x3_out3_kernel` 将全部权重驻留 SMEM，16 线程子 Warp 沿 `in_channels` 合并读取 16B `uint4` 并同时输出 RGB 3 通道（`20.35 ms -> 1.32 ms`，**15.4×**）。
- **访存瓶颈向量化与 Tile 优化**：
  - `wan_rmsnorm_nhwc_kernel` 改为单次读取 + 寄存器缓存 `Vec2` + SMEM `gamma`（`26.69 ms -> 12.35 ms`，**2.16×**）；`upsample2x_nearest_nhwc_vec8_kernel` 与 `add_bias_half_vec8_kernel` 全部 16B `uint4` 向量化（`7.12 ms -> 1.21 ms`）。
  - 默认 `vae_tile_size` 调整为 `128`（`1024×1024` 单块无重叠），Wan2.1 `1024×1024` 编解码延迟较 `tile=64` 整体提升 **>2×**（且零拼接缝）。
- **数值精度守卫**：`1024×1024` 实拍图 `Wan21VAE` 往返重建 PSNR **完全一致**：BF16 `29.13 dB`（MAE `5.042`，0 NaN），FP16 `29.14 dB`（MAE `5.036`，0 NaN）。

### 2.2 SM86 DiT 融合与单图 CUDA Graph
- **单图参数化 CUDA Graph**：`Krea2DiT::forward_step_ptr` 从设备端 `d_step_params` 读取步进时间步，整个去噪循环只捕获 1 次静态图（温态捕获 `0.60–0.67 ms`），零主循环 host 发射间隙。
- **SM86 Q/K RMSNorm + Interleaved RoPE + Split-T KV Stats 融合**：
  - `compute_kv_stats_split_sm86_kernel<true>`（`SPLIT_T=8`，192 CTAs 满载 68 SMs，零原子操作、复用空闲 `ws.k_fp8` 零额外显存）将 K 的 per-head RMSNorm + Interleaved RoPE 直接融入 KV 统计，并由 `gated_sage_attention_br128_sm86_kernel<..., FUSED_Q_ROPE=true>` 在 Q Prolog 寄存器内直接完成 Q RMSNorm + RoPE + INT8 量化（`LOCAL:0, STACK:0`）。
  - 消除全部 56 次/步 `per_head_rmsnorm_rope_128_kernel` 发射，28 层 K/V 预处理耗时从 `7.00 ms/step` 降至 **`2.11 ms/step`**（**3.32×**）。

---

## 3. RTX 3080 20 GB (SM86) 多尺度实测性能

环境：NVIDIA GeForce RTX 3080 20 GB (SM86)，`use_cuda_graph: true`，`vae_tile_size: 128`（SM86 Roofline 3-stage `BN={96,128}` Conv3×3 + `PRMT` W4A8-INT8 + 重叠 SageAttention 优化后）。

| 场景 | 驻留模式 | 分辨率 | 步数 / Denoise | Stage 0 VAE Enc | Stage 2 Denoise | Stage 3 VAE Dec | 引擎总耗时 |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| `sdedit` 1K 冷态 | `stage_partitioned` | `1024×1024` | 4 (`0.75`) | `115 ms` | **3.02 s** (`0.76 s/it`) | **80 ms** | **5.40 s** |
| `sdedit` 2K 冷态 | `stage_partitioned` | `2048×2048` | 8 (`0.75`) | `462 ms` | **31.17 s** (`3.90 s/it`) | **0.67 s** | **34.54 s** |
| `sdedit` 4K 1:1 (`T>65536`) | `stage_partitioned` | `4096×4096` | 4 (`0.55`) | `1.17 s` | **131.95 s** (`32.99 s/it`) | **1.84 s** | **137.26 s** |

> 独立往返基准（`1024×1024`）：3-stage + `BN=96` 升级后，Wan2.1 VAE BF16 编解码实测 **Encode `57.89 ms` / Decode `87.01 ms`**（合计 `144.9 ms`，较早期基线 `357.6 ms` 提速 **2.47×**），往返 PSNR 严格保持 **`29.13 dB`**（MAE `5.039`，0 NaN；FP16 `29.14 dB`）。
