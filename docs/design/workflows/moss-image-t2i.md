# 工作流设计：`moss_image/t2i`（MOSS-Image SFT）

> 对应源码：`csrc/mdit/cuda/int8_convrot.{hpp,cu}`、`csrc/mdit/cuda/qwen35_ops.{hpp,cu}`、`csrc/mdit/models/qwen35.{hpp,cpp}`、`csrc/mdit/models/moss_dit.{hpp,cpp}`、`csrc/mdit-recipes/moss_image/{t2i,bridge}.{hpp,cpp}`、`src/ffi/moss_image.rs`、`src/recipes/moss_image/t2i.rs`

## 1. 管线拓扑与核心特性

`moss_image/t2i` 原生适配 `Comfy-Org/MOSS-Image` 权重组合，零 Python / PyTorch 依赖运行 3 阶段文生图管线：

```mermaid
flowchart LR
    P["Prompt + Negative Prompt\n(内嵌 Qwen3.5 BPE, 248K 词表)"] --> TE["Stage 1: Qwen3.5-9B\n(24 GatedDeltaNet + 8 GatedAttn D=256)\nAsym W4A8-INT8 ConvRot256"]
    TE -->|"pos/neg [L, 4096] BF16"| DIT["Stage 2: MOSS-Image 5B DiT\n(2 TextBlocks + 42 Single-Stream Blocks)\nW8A8-INT8 ConvRot256 + SiTU + CUDA Graph"]
    DIT -->|"latent [128, H/16, W/16] FP32"| VAE["Stage 3: FLUX.2 512ch VAE\n(BF16 NHWC Implicit-GEMM Tiled Decode)"]
    VAE --> OUT["RGB8 -> PNG / JPEG / WebP"]
```

### 1.1 Tokenizer 与条件编码（Qwen3.5-9B）
- **内嵌 Qwen3.5 Tokenizer**（`src/tokenizer.rs`）：构建期从 `Qwen/Qwen3.5-9B` 缓存并 Gzip 压缩 `vocab.json`、`merges.txt`、`tokenizer_config.json` 编入单二进制（支持 `MDIT_QWEN35_TOKENIZER_DIR` 离线构建）。采用 `[\p{L}\p{M}]+` 预分词正则与 `MOSSImageTokenizer` 对话模板：
  `<|im_start|>user\n{prompt.trim()}<|im_end|>\n<|im_start|>assistant\n<think>\n`（`<|im_start|>=248045`, `<|im_end|>=248046`, `<think>=248068`）。
- **权重按需加载与 CPU-mmap 嵌入表**：加载 `qwen3.5_9b_w4a8_gptq.safetensors` 时跳过 `model.visual.*`、`mtp.*`、`lm_head.*`，并将 `embed_tokens`（`I8 [248320, 4096]` + `F32 [248320, 1]`，ConvRot256）保留在 CPU mmap 中，按 token 索引查表解量化并执行主机端 `H_256` 逆旋转后上传 BF16。
- **3:1 混合层架构**：
  - **24 层 GatedDeltaNet（`i % 4 != 3`）**：`in_proj_qkv` / `in_proj_z` / `out_proj` 走 `asym_w4a8_int8`（16-entry Lloyd-Max codebook + FP8 `s_rel` 实时解包到复用 `48 MiB` INT8 缓冲 + W8A8-INT8 TC GEMM）；`in_proj_a/b` 走 BF16 cuBLAS；`conv1d(k=4) + SiLU` 后进入确定性 FP32 状态递归核 `qwen35_gated_delta_rule_f32_kernel`（每 head 4 CTA，寄存器驻留 `S[128, 32]`，`REG:64, STACK:0, LOCAL:0`，4-warp 共享内存确定性规约替代 `atomicAdd`）+ 标准 `RMSNormGated(add=false)`。
  - **8 层 GatedAttention（`i % 4 == 3`）**：16:4 GQA，`head_dim=256`，零中心 QK RMSNorm（`1 + w`）+ 前 64 维部分 Split-Half RoPE（`theta=1e7`）+ 因果在线 Softmax + `out * sigmoid(gate)`。
  - 全部 `input_layernorm` / `post_attention_layernorm` / 终层 `model.language_model.norm` 均采用 `1 + w` 零中心 RMSNorm，直接输出 `[seq_len, 4096]` BF16。

### 1.2 MOSS-Image 5B DiT（INT8 ConvRot256）
- **ConvRot256 正交旋转与融合量化（`csrc/mdit/cuda/int8_convrot.cu`）**：
  - 实现对称自逆正规 Hadamard 变换 $H_{256} = H_4^{\otimes 4} / 16$（单 warp 4 阶段基 4 蝶形，`__syncwarp()` 零跨 warp 同步），并与 RMSNorm+AdaLN、SiTU、SwiGLU、零中心 RMSNorm 融合为单趟 SMEM 核 `fused_convrot256_quant_i8_kernel`（`REG:38..40, STACK:0, LOCAL:0`，自动对 `cols=12288` 配置 64 KiB 动态 SMEM）。
- **高吞吐 W8A8-INT8 Tensor Core GEMM（`SM80+` 通用）**：
  - 大 M 核 `int8_gemm_128x128x64_kernel`（3 级 `cp.async.cg` 流水、48 KiB SMEM、每 K-tile 单 `__syncthreads()` 重叠、融合 `bias` 与 `residual + res_gate * out` 批量 `__ldg` epilogue，`REG:122, STACK:0, LOCAL:0`）与小 M 核 `int8_gemm_32x128x64_kernel`（30 KiB SMEM，`REG:96, STACK:0, LOCAL:0`）。
- **一次预计算文本分支 + 融合 QKV/RoPE + 静态 CUDA Graph**：
  - `text_embedder.proj` 与 2 层 BF16 `TextBlock` 与时间步和噪声隐变量无关，在 `prepare_conditioning` 阶段仅计算一次。
  - 42 层单流块（`dim=3072`, `ffn_dim=8192` SiTU, 24 heads × 128d）采用 `split_qkv_rmsnorm_rope_128_bf16` 单趟融合 QKV 拆分 + 标准 RMSNorm + 4D 居中 Split-Half RoPE（轴 `[32,32,32,32]`），注意力复用全架构 `flash_attention_d128_bf16`（SM86 SageAttention INT8 / SM89 & SM120 FP8 FA2）。
  - 静态参数化 CUDA Graph 按需捕获最多 3 张图（`cond`、`uncond_norm`、`uncond_slg`），消除步间 host 发射间隙。

### 1.3 采样器与 SkipLayerGuidance
- **时间步调度**：精确复现 ComfyUI `ModelSamplingDiscreteFlow(shift=5.0, timesteps=1000)` + `simple_scheduler`。
- **双采样器支持**：
  - `er_sde`（默认，25 步 `cfg_scale=2.5`）：精确 VP ER-SDE-Solver-3（含 `offset_first_sigma_for_snr(1e-4)`、200 点数值积分、3 阶导数校正与步间确定性 Philox 注入噪声）。
  - `euler`（OpenMOSS 官方确定性常微分，推荐 50 步 `cfg_scale=3.0`）。
- **SLG（`SkipLayerGuidanceDiTSimple`）**：默认 `slg_layer = -1`（关闭，与 ComfyUI 官方模板开关一致）；设为 `22`（`slg_start_percent=0.0`, `slg_end_percent=0.5`）时在对应 sigma 区间跳过无条件分支第 22 层。

## 2. 数值验证与 RTX 3080 (`SM86`) 实测剖析

### 2.1 单算子数值精度验证（FP64 参考）
- `convrot256_host_inplace`：`max_abs = 2.71e-7`, `rel_l2 = 9.08e-8`, **`SNR = 140.84 dB`**
- `fused_swiglu_split_convrot256`（`rows=137, cols=12288`）：行缩放相对误差 `4.02e-8`, 尾部零填充精确, **`SNR = 40.82 dB`**
- `unpack_w4a8_asym_to_i8`：**`0 / 32,768` 位差异**（bit-exact）
- `int8_gemm_bf16`（`M=37` 与 `M=259`，含 bias + gated residual）：`rel_l2 = 1.63e-3`, **`SNR = 55.66–55.77 dB`**
- `qwen35_gated_delta_rule_bf16`：`rel_l2 = 1.68e-3`, **`SNR = 55.48 dB`**
- `qwen35_gated_attention_d256_bf16`：`rel_l2 = 2.29e-3`, **`SNR = 52.81 dB`**
- **端到端重复性**（去除 DeltaNet `atomicAdd` 后）：两次独立 25 步 1K 生成间像素 **`PSNR = 60.02 dB`**（`max_diff = 2`, `MAE = 0.065`）。

### 2.2 `ncu` / `nsys` 剖析与 RTX 3080 (`SM86`) 实测性能

通过 `ncu` 剖析消除 `int8_gemm_128x128x64_kernel` 冗余每 K-tile 第二道 `__syncthreads()` 并批量预取 epilogue `residual` `__ldg` 后：
- `proj.o`（融合 gated residual）：`stalled_long_scoreboard` 从 **`31.44%` → `11.47%`**，Tensor Core 活跃率从 **`54.73%` → `67.52%`**；
- `ffn_down`（融合 gated residual）：`stalled_long_scoreboard` 降至 **`6.28%`**，Tensor Core 活跃率从 **`61.24%` → `71.37%`**；
- `qkv` / `ffn_up_gate`：Tensor Core 活跃率 **`74.2%`**；整步 GPU 利用率 **`>99%`**。

RTX 3080 20 GB (`SM86`) 端到端实测（`steps=25`, `cfg_scale=2.5`, `sampler=er_sde`, `vae_tile_size=128`, `use_cuda_graph=true`）：

| 场景与驻留模式 | 文本加载 + 编码（pos+neg） | DiT 加载 + Cond + Graph | Denoise（25 步 / 50 次 DiT） | VAE 解码 | 引擎总耗时 | 驻留/峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1024×1024`（`all_resident` 热态）** | `0.00 s` + **`166.5 ms`** | `0.00 s` + `~6 ms` + `~12 ms` | **`18.13 s`**（`0.72 s/it`） | **`0.15 s`** | **`18.46 s`** | **`9,477 MiB`**（`9.25 GiB`） |
| **`1024×1024`（`stage_partitioned` 冷态）** | `0.34 s` + **`184.7 ms`** | `0.45 s` + `6.1 ms` + `11.7 ms` | **`17.85 s`**（`0.71 s/it`） | **`0.15 s`** | **`19.28 s`** | `~5.8 GB` 峰值 |
| **`2048×1152`（`stage_partitioned` 冷态）** | `0.34 s` + **`203.5 ms`** | `0.45 s` + `6.1 ms` + `11.4 ms` | **`47.21 s`**（`1.89 s/it`） | **`0.85 s`** | **`49.37 s`** | `~6.5 GB` 峰值 |
