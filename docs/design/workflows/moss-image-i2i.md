# 工作流设计：`moss_image/i2i`（MOSS-Image Edit & SDEdit）

> 对应源码：`csrc/mdit/cuda/int8_convrot.{hpp,cu}`、`csrc/mdit/cuda/dit_ops.{hpp,cu}`、`csrc/mdit/models/moss_dit.{hpp,cpp}`、`csrc/mdit/models/flux2_vae.{hpp,cpp}`、`csrc/mdit-recipes/moss_image/{t2i,i2i,bridge}.{hpp,cpp}`、`src/ffi/moss_image.rs`、`src/recipes/moss_image/i2i.rs`

## 1. 管线拓扑与双模式架构

`moss_image/i2i` 原生实现官方 `Comfy-Org/MOSS-Image` **`Moss-Image-Edit`**（`index_timestep_zero_text_start` 协议，支持 1–4 张参考图编辑）与零 LoRA **Rectified Flow SDEdit** 重绘双模式：

```mermaid
flowchart LR
    REF["1–4 Reference Images\n(Lanczos3 -> ref_megapixels, 16px 对齐)"] --> VE["Stage 0: FLUX.2 512ch VAE Encode\n(BF16 NHWC Implicit-GEMM Stride-2)"]
    P["Edit Instruction + Negative Prompt\n(内嵌 Qwen3.5 BPE, 纯文本)"] --> TE["Stage 1: Qwen3.5-9B\n(Asym W4A8-INT8 ConvRot256)"]
    LORA["moss_image_edit_lora_rank_64_bf16\n(ConvRot256 基加载期 GPU 融合, 0 运行开销)"] -.->|"load-time merge"| DIT
    VE -->|"ref_latents [128, Hr, Wr]"| PKV["One-Shot preprocess_refs (t=0)\n42 层 Ref-KV 缓存 [42, 2, L_ref, 3072]"]
    PKV -->|"cond & uncond 共享"| DIT["Stage 2: MOSS-Image 5B DiT\n(W8A8-INT8 ConvRot256 + 矩形 Attn + SLG=22)\n静态 CUDA Graph (cond / uncond_slg)"]
    TE -->|"pos/neg [L, 4096] BF16"| DIT
    DIT -->|"latent [128, H/16, W/16] FP32"| VD["Stage 3: FLUX.2 512ch VAE Decode\n(Tiled BF16 NHWC)"]
    VD --> OUT["RGB8 -> PNG / JPEG / WebP"]
```

### 1.1 ConvRot256 正交基下加载期 GPU LoRA 零开销融合
- 官方 `loras/moss_image_edit_lora_rank_64_bf16.safetensors`（284 MiB，rank 64，BF16，504 张量）在每层 42 个块内以 `moss-edit-lora` 格式存储 `layers.i.proj.{q,k,v,o,ffn_up_gate,ffn_down}.lora_{A,B}`（并在 `__metadata__.adapter_config` 中声明每模块 `alpha=64.0`；同时兼容标准 `.lora_A.weight`/`.lora_down.weight` 与 `.alpha` 张量）。
- 利用 $H_{256}$ 的线性正交性，直接在 ConvRot256 旋转基中完成加载期精确融合，避免基权重反旋转/再旋转的额外量化损失：
  $$(W + s B A) H_{256} = W_{\text{rot}} + s B (A H_{256})$$
  1. `dequant_i8_rowwise_to_f32`（`REG:40, STACK:0, LOCAL:0`）将 `W_i8 * W_scale` 还原为 `W_f32 [N, K]`；
  2. 对 `A [R, K]` 执行 `convrot256_host_inplace`，通过 pinned DMA 上传至 GPU，调用精确 FP32 `cublasSgemm`（`beta=1.0`）累加至目标切片（`q`/`k`/`v` 分别合并至融合 `proj.qkv` 的行 `[0..3071]`、`[3072..6143]`、`[6144..9215]`）；
  3. `quant_f32_rowwise_to_i8`（`REG:38/37, STACK:0, LOCAL:0`）重算逐行对称 INT8 权重与缩放因子。
- **开销**：全部 252 个 rank-64 LoRA 补丁在 RTX 3080 上加载期总融合耗时仅 **`+0.26 s`**（`load_dit` `0.45 s → 0.71 s`），推理期 **0 额外显存、0 额外 FLOPs**。

### 1.2 一次性 `t=0` Reference KV-Cache（`MossImageDiT::preprocess_refs`）
- 对齐 `comfy/ldm/moss_image/model.py` 的 `Moss-Image-Edit`（`index_timestep_zero_text_start`）合约：
  - 每张参考图 `r = 0..N-1`（最多 4 张）使用 `build_moss_rope_ref_segment` 构建 4D 居中 Split-Half RoPE 坐标 $(r + 1,\; 0,\; y - \frac{h_r-1}{2},\; x - \frac{w_r-1}{2})$；目标图像与文本保持 `f_offset = 0`（与 T2I 完全一致）。
  - 在 `t = 0.0` 下顺序通过 42 个 DiT 块，在每层 `split_qkv_rmsnorm_rope_128_bf16` 后缓存 post-norm/post-RoPE 的 `K` 与 `V` 至 `MossRefKV`（`[42, 2, L_ref, 3072]` BF16，单张 1.0 MP 参考图约 `1.97 GiB`），末层缓存后直接跳过冗余 Attention/FFN。
  - **去噪循环零参考 GEMM 开销**：同一份 `MossRefKV` 被 `cond` 与 `uncond` 两个 CFG 分支以及全部 30 个去噪步复用。每层仅将 `ref_kv` 通过异步 D2D `cudaMemcpyAsync` 拼接至 `k_buf`/`v_buf` 尾部并执行矩形 `flash_attention_d128_bf16`（`Q = L_img + L_txt`，`KV = Q + L_ref`）；`qkv` / `o` / `ffn_up_gate` / `ffn_down` 全部维持在 `Q` 长度，且 100% 兼容 `cond` / `uncond_norm` / `uncond_slg` 静态参数化 CUDA Graph。

### 1.3 官方 `normal` 调度器、SLG 与 SDEdit 双模式
- **官方 `edit` 默认参数**（对齐 `image_moss_image_edit.json`）：`steps=30`, `cfg_scale=4.0`, `sampler="euler"`, `scheduler="normal"`（精确复现 `ModelSamplingDiscreteFlow(shift=5.0, timesteps=1000)` 上 `linspace(sigma_max=1.0, sigma_min=time_snr_shift(5, 1/1000), steps)` 再经 `time_snr_shift` 映射）, `slg_layer=22`, `slg_start_percent=0.0`, `slg_end_percent=1.0`, `denoise=1.0`, `ref_megapixels=1.0`；`width=0, height=0` 时自动匹配首张参考图缩放后的分辨率。
- **`sdedit` 模式**：不依赖 Edit LoRA，通过 `FLUX.2 Full VAE` 编码源图并按 `flow_init_sdedit_f32`（ComfyUI `CONST::noise_scaling`）在截断后的 `sigmas[0]` 处加噪重绘；亦支持在 `edit` 模式下组合 `denoise < 1.0`。

## 2. 数值验证与 RTX 3080 (`SM86`) 实测性能

### 2.1 单算子数值精度验证（FP64 参考）
- **ConvRot256 加载期 LoRA 权重融合**（`N=1536, K=3072, R=64`，融合切片 `row_offset=512, N_slice=512`）：**`SNR = 46.11 dB`**，`rel_l2 = 0.00495`，`max_abs = 0.00554`
- **融合后 ConvRot256 INT8 GEMM vs FP64 `X @ (W + s·BA)^T`**（未对齐 `M=137`）：**`SNR = 40.05 dB`**，`rel_l2 = 0.00994`
- **`build_moss_rope_ref_segment`**（`13×17, r=2`）：`max_err = 2.965e-8`
- **矩形 Attention**（`Q=327, KV=711, H=24, D=128`，SM86 SageAttention）：**`SNR = 41.83 dB`**，`rel_l2 = 0.00810`

### 2.2 RTX 3080 20 GB (`SM86`) 端到端实测

全部测试启用 `use_cuda_graph=true`、`vae_tile_size=128`、`vae_tile_overlap=16`：

| 场景与驻留模式 | VAE 编码 | 文本加载 + 编码 | DiT 加载 (+LoRA) | Cond + Ref-KV | Denoise | VAE 解码 | 引擎总耗时 | 驻留/峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`edit` `1024×1024`（`all_resident` 热态，30 步 `euler+normal` CFG 4.0 SLG 22）** | `151.2 ms` | `0.00 s` + `103.8 ms` | `0.00 s` *(启动 `1.12 s`)* | `4.7 ms` + **`353.3 ms`** | **`25.66 s`**（`0.85 s/it`） | `163.1 ms` | **`26.46 s`** | **`9,517 MiB`** 驻留 |
| **`edit` `1024×1024`（`stage_partitioned` 冷态，30 步，英文/中文指令）** | `140–172 ms` | `0.34 s` + `100.5 ms` | `0.71 s` | `7.8 ms` + **`346.4 ms`** | **`24.64–25.26 s`**（`0.82–0.84 s/it`） | `147.8 ms` | **`26.90–27.57 s`** | `~8.0 GB` 峰值 |
| **`edit` 双参考图 `1024×1024`（`r=1,2`, `ref_mp=0.5`, 15 步，冷态）** | `142.2 ms` | `0.33 s` + `97.7 ms` | `0.71 s` | `6.4 ms` + **`348.6 ms`** | **`12.63 s`**（`0.84 s/it`） | `147.8 ms` | **`14.87 s`** | `~8.0 GB` 峰值 |
| **`sdedit` `1024×1024`（零 LoRA，`denoise=0.70`, 25 步 `er_sde`, 冷态）** | `171.2 ms` | `0.34 s` + `104.9 ms` | `0.45 s` | `4.5 ms` + `0 ms` | **`17.78 s`**（`0.71 s/it`） | `147.8 ms` | **`19.83 s`** | `~5.8 GB` 峰值 |
