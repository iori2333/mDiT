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
- **ConvRot256 正交旋转与纯寄存器融合量化（`csrc/mdit/cuda/int8_convrot.cu`）**：
  - 实现对称自逆正规 Hadamard 变换 $H_{256} = H_4^{\otimes 4} / 16$ 的纯寄存器 warp-shuffle 核 `convrot256_regs_inplace`（阶段 0 寄存器内基 4 蝶形 + 阶段 1–3 无分支 `h4_warp_step` `__shfl_xor_sync`），彻底消除共享内存行搬运与 bank conflicts；针对 MOSS/Qwen3.5 典型列宽 `cols ∈ {3072, 4096, 8192, 12288}` 提供零动态 SMEM 核 `fast_convrot256_quant_i8_kernel`（与 RMSNorm+AdaLN、SiTU、SwiGLU、零中心 RMSNorm 融合，100% 合并 `uint4/uint2` 访存，`REG:39..52, STACK:0, LOCAL:0`），其余列宽回退至复用同一无冲突寄存器蝶形的 `fused_convrot256_quant_i8_kernel`。
- **高吞吐 W8A8-INT8 Tensor Core GEMM（`SM80+` 通用）**：
  - 大 M 核 `int8_gemm_256x128x64_kernel`（`BM=256, BN=128, BK=64`, 3 级 `cp.async.cg` 流水、72 KiB 动态 SMEM、编译期 3 路展开主循环消除运行时 stage 取模、每 `nb` 组 MMA 内交错发射 `ldmatrix.x4` 与 `cp.async`、100% 合并 `uint4` SMEM 分级位精确 FP32 融合 `bias` 与 `residual + res_gate * out` epilogue，`REG:221..230, STACK:0, LOCAL:0`），在 RTX 3080 上全部 4 个 MOSS DiT 形状均超越原始 cuBLAS INT8 GEMM（`183–220 TOPS`）；中/小 M 自动分级回退至 `int8_gemm_128x128x64_kernel`（`REG:122, STACK:0, LOCAL:0`）与 `int8_gemm_32x128x64_kernel`（`REG:96, STACK:0, LOCAL:0`）。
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
- `fast_convrot256_quant_i8_kernel` + 回退路径（全部 5 种 `ConvRotPreOp`：`NONE` / `RMSNORM_ADALN` / `SITU_CONCAT` / `RMSNORM_ADD1` / `SWIGLU_SPLIT`，覆盖 `cols ∈ {512, 3072, 4096, 8192, 12288}`，未对齐 `rows=137, padded=256`）：尾部零填充 100% 精确，行缩放相对误差 **`1.91e-8–1.64e-7`**，**`SNR = 40.32–42.99 dB`**
- `unpack_w4a8_asym_to_i8`：**`0 / 32,768` 位差异**（bit-exact）
- `int8_gemm_bf16`（覆盖 `256×128×64` 全部 6 种 `<bias, res, gate>` 组合、边界 `K`-tile `nkt=1..6, 48, 128`、原地 `out==residual`、未对齐 `M=637/1001/4136` 以及 `32×128` / `128×128` 回退）：`rel_l2 = 1.64e-3–1.71e-3`, **`SNR = 55.33–55.73 dB`**（与旧核位精确一致）
- `split_qkv_rmsnorm_rope_128_bf16`（`tokens=137, heads=24`）：`Q_snr = 55.61 dB`, `K_snr = 55.60 dB`, `V_bitdiff = 0`
- `er_sde_cfg_step_f32`（1/2/3 阶、终步、CFG/无 CFG）：`max_abs <= 6.36e-6`
- `qwen35_gated_delta_rule_bf16`：`rel_l2 = 1.68e-3`, **`SNR = 55.48 dB`**；`qwen35_gated_attention_d256_bf16`：`rel_l2 = 2.29e-3`, **`SNR = 52.81 dB`**
- **多架构零溢出验证**（`cuobjdump --dump-resource-usage`）：`sm_86` / `sm_89` / `sm_120a` 全部 44 个核均为 **`STACK:0, LOCAL:0`**。

### 2.2 `ncu` / `nsys` 剖析与 RTX 3080 (`SM86`) 实测性能

Block 0 全核 `ncu` 优化前后实测对比（RTX 3080 20 GB `SM86`, `1024×1024`, `M=4136`）：

| 核函数 / 算子 | 优化前（`ncu`） | 优化后（`ncu`） | 加速比 | 关键硬件指标 |
| :--- | :--- | :--- | ---: | :--- |
| `convrot256<RMSNORM_ADALN>` (`3072`) | `132.9 µs` (`38.5%` DRAM, `4.99M` conflicts) | **`63.3 µs`** (`81.0%` DRAM, `899` conflicts) | **2.10×** | 零动态 SMEM，bank conflict 降 4 个数量级 |
| `convrot256<NONE>` (`3072`) | `93.9 µs` (`58.2%` DRAM, `4.90M` conflicts) | **`58.6 µs`** (`89.6%` DRAM, `406` conflicts) | **1.60×** | 贴近 90% HBM 屋顶线 |
| `convrot256<SITU_CONCAT>` (`8192`) | `295.7 µs` (`83.0%` DRAM, `13.23M` conflicts) | **`259.8 µs`** (`93.6%` DRAM, `0` LD conflicts) | **1.14×** | **93.6% DRAM SOL** |
| `int8_gemm` `qkv` (`4136×9216×3072`) | `1.40 ms` (`73.7%` TC, `2.00×` ST sectors) | **`1.19 ms`** (`89.2%` TC, `1.00×` ST sectors) | **1.18×** | **89.2% TC 活跃率**，超越 cuBLAS INT8 (`1.28 ms`) |
| `int8_gemm` `o` (`4136×3072×3072`, +res) | `520 µs` (`66.3%` TC, `2.00×` ST sectors) | **`432 µs`** (`82.1%` TC, `1.00×` ST sectors) | **1.20×** | **82.1% TC 活跃率**，超越 cuBLAS INT8 (`446 µs`) |
| `int8_gemm` `ffn_up_gate` (`4136×16384×3072`) | `2.48 ms` (`73.5%` TC, `2.00×` ST sectors) | **`2.10 ms`** (`89.7%` TC, `1.00×` ST sectors) | **1.18×** | **89.7% TC 活跃率**，超越 cuBLAS INT8 (`2.33 ms`) |
| `int8_gemm` `ffn_down` (`4136×3072×8192`, +res) | `1.27 ms` (`72.7%` TC, `2.00×` ST sectors) | **`1.02 ms`** (`92.5%` TC, `1.00×` ST sectors) | **1.25×** | **92.5% TC 活跃率**，barrier stall `23.6% → 8.1%` |
| `split_qkv_rmsnorm_rope_128` | `228 µs` (`91.5%` DRAM, `0` conflicts) | `228 µs` (`91.5%` DRAM, `0` conflicts) | `1.00×` | 已达 91.5% HBM 屋顶线 |

RTX 3080 20 GB (`SM86`) 端到端实测（`steps=25`, `cfg_scale=2.5`, `sampler=er_sde`, `vae_tile_size=128`, `use_cuda_graph=true`）：

| 场景与驻留模式 | 文本加载 + 编码（pos+neg） | DiT 加载 + Cond + Graph | Denoise（25 步 / 50 次 DiT） | VAE 解码 | 引擎总耗时 | 驻留/峰值显存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1024×1024`（`all_resident` 热态）** | `0.00 s` + **`184.0 ms`** | `0.00 s` + `5.4 ms` + `7.3 ms` | **`15.70 s`**（`0.63 s/it`） | **`0.15 s`** | **`16.06 s`** | **`9,431 MiB`**（`9.21 GiB`） |
| **`1024×1024`（`stage_partitioned` 冷态）** | `0.34 s` + **`181.9 ms`** | `0.45 s` + `5.9 ms` + `7.2 ms` | **`15.21 s`**（`0.61 s/it`） | **`0.15 s`** | **`16.63 s`** | `~5.8 GB` 峰值 |
| **`2048×1152`（`stage_partitioned` 冷态）** | `0.34 s` + **`183.1 ms`** | `0.45 s` + `6.5 ms` + `7.5 ms` | **`42.07 s`**（`1.68 s/it`） | **`0.85 s`** | **`44.22 s`** | `~6.5 GB` 峰值 |
| **`3840×2160` 4K 压测（`L≈32.4K`, 6 步冷态）** | `0.34 s` + **`183.3 ms`** | `0.45 s` + `8.3 ms` + `7.2 ms` | **`62.96 s`**（`10.49 s/it`） | **`2.13 s`** | **`66.42 s`** | 零溢出 / 零伪影 |

- **端到端质量守护**：同种子重复性 `PSNR = 56.27 dB`（`MAE = 0.14/255`）；2K 25 步优化前后对比 `PSNR = 29.93 dB`（4× 下采样 `30.89 dB`, `MAE = 2.85/255`）；原生 4K（`3840×2160`, `L = 32,440`）长上下文压测 `"MOSS"` 灯泡招牌文字锐利、无拼缝与精度漂移。
