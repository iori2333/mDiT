# 工作流设计：`flux3_klein/t2i`（FLUX.3 Klein 流映射文生图）

> **Recipe ID**：`flux3_klein/t2i`  
> **核心代码**：[flux3_dit.hpp](../../../csrc/mdit/models/flux3_dit.hpp) · [flux2_vae.hpp](../../../csrc/mdit/models/flux2_vae.hpp) · [t2i.cpp](../../../csrc/mdit-recipes/flux3_klein/t2i.cpp) · [t2i.rs](../../../src/recipes/flux3_klein/t2i.rs) · [示例请求](../../../examples/flux3_klein_t2i_request.example.json)

---

## 1. 管线拓扑与官方规范对齐

本工作流严格对齐 Black Forest Labs 官方 `black-forest-labs/flux-3-image-klein-comfy` 混合精度模型与 ComfyUI 推理规范：

```mermaid
flowchart LR
    P["Prompt\nChatML user->assistant\n右填充至 80 倍数 (pad=151643)"] --> TE["Qwen3-VL-4B\nSM89/120 W8A8 · SM86 W8A16\n8 层 tap (20480d)\nvalid_len 因果掩码 + pad pos=1"]
    TE --> COND["txt_in (20480->3072)\n+ 4D Interleaved RoPE"]
    COND --> DIT["FLUX.3 Klein DiT (Flow-Map)\n5 Early + 28 Single Blocks · C=3072\n28 NVFP4 (SM120 W4A4/W4A8 · SM89 W4A8-FP8 · SM86 W4A8-INT8) + 10 原生 BF16\n单图参数化静态 CUDA Graph (16 steps, 无 CFG)"]
    DIT --> VAE["FLUX.2 Full VAE (512ch)\nBN 反归一化 + 2x2 Unpatchify\nGroupNorm32 + 2D Conv (tile=128)"]
    VAE --> OUT["RGB 输出 (1K / 2K / 4K)"]
```

### 关键对齐细节
1. **Tokenizer 与 `Qwen3VLEncoder` 右填充语义**：
   - 模板：`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`（`Krea2Tokenizer::encode_flux3`）。
   - 使用 `<|endoftext|>` (`151643`) 右填充至 80 的倍数；padding 位置在 RoPE 中固定映射到 `position_id = 1`（`build_1d_rope_tables_padded`），因果 FA2 将 `kv_tokens` 截断为 `valid_len`，使 padding token 不参与任何注意力 Key/Value。
   - 提取 8 个隐层 tap `{4, 8, 12, 16, 20, 24, 28, 32}` 拼接为 `[txt_len, 20480]` BF16。
2. **Flow-Map 双时间步与调制**：
   - `time_in(sigma * 1000)` + `ref_time_in(target_sigma * 1000)`，文本侧基准时间固定为 `0.0`，生成 `early_stream_modulations.{image,txt}`、`single_stream_modulations.{image,txt}` 与 `final_layer.image.adaLN_modulation`。
   - 4D Interleaved RoPE（`axes = [32, 32, 32, 32]`，`theta = 10000.0`，图像 row/col 乘 `image_rope_scale = 0.5`，文本序列位于第 4 轴）。
3. **采样调度（Distilled Flow-Map，无 CFG）**：
   - 严格复现 ComfyUI `ModelSamplingFlux(shift = ln(alpha)) + simple_scheduler`（`TIMESTEPS = 10000`，默认 `steps = 16`，`alpha = 16.0` 即 `mu = ln(16) ≈ 2.77259`，单步 Euler 推进，每步 1 次前向）。
4. **FLUX.2 Full VAE（`Flux2VAE`，512ch ComfyUI LDM）**：
   - 消费官方 336 MB `flux2_vae_full.safetensors`：Latent `[128, H/16, W/16]` 经 `bn.running_mean/var` 反归一化与 `2×2` unpatchify 还原至 `[H/8, W/8, 32]`，再经 `GroupNorm32`（支持 512 通道向量化归约）+ NHWC Implicit-GEMM 2D 卷积上采样至 RGB。
   - 默认 `vae_tile_size = 128`（即 `1024px` 单块免重叠），在 `1024×1024` 下将 VAE 解码耗时从 `0.74s`（`tile=64` 9 块重叠）降至 **`0.38s`**（单块无拼接）。

---

## 2. 精度策略与消融实测

官方 `flux3_image_klein_nvfp4.safetensors`（5.28 GB）本身是 **BFL 混合精度权重**：
- **28 个 NVFP4 Block**：`content_mode_blocks.image.1..4`（4 个）+ `single_blocks.0..23`（24 个）
- **10 个原生 BF16 Block**：`content_mode_blocks.image.0`（首图像块）+ `txt_mode_blocks.0..4`（5 个轻量文本块）+ `single_blocks.24..27`（末 4 个输出前单流块）

我们在高密度多语种文字书店压测场景（`1024×1024`, `16 steps`, `seed=1234`, `all_resident`, RTX 5060 Ti SM120）下对 28 个 NVFP4 块与 5 个图像/末段 BF16 块做了系统消融：

| 配置方案 | 28 NVFP4 块路径 | 5 个 BF16 块路径 | 1K 常驻总耗时 | 相对参考图 PSNR | 相对参考图 SNR | MAE (/255) | 视觉质检 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **最终默认（Hybrid + 原生 BF16）** | **Hybrid W4A4/W4A8** | **原生 BF16** | **5.99 s** (`0.34 s/it`) | **基准 (58.37 dB 复现)** | **基准** | **0.09** | 英文/日文牌匾与书脊极度锐利 |
| 纯 W4A4 + 原生 BF16 | 全 W4A4 | 原生 BF16 | `5.25 s` (`0.29 s/it`) | `22.76 dB` | `15.21 dB` | `9.77` | `attn_out`/`mlp_out` 4-bit 量化导致细节偏移 |
| Hybrid + Row-wise FP8（FP16 累加） | Hybrid W4A4/W4A8 | Per-row FP8 (FP16 acc) | `4.88 s` (`0.27 s/it`) | `21.52 dB` | `13.97 dB` | `10.78` | K=9216 FP16 累加漂移导致木牌文字颜色反转 |
| Hybrid + Row-wise FP8（FP32 累加） | Hybrid W4A4/W4A8 | Per-row FP8 (FP32 acc) | `5.19 s` (`0.29 s/it`) | `21.94 dB` | `14.39 dB` | `10.51` | 牌匾字色恢复，但多本书脊色彩仍有肉眼可见漂移 |

### 最终决策
- **SM120 默认**：与 `Krea2DiT` 保持完全一致的 **Hybrid W4A4/W4A8**（`q/k/v/mlp_in` 走 W4A4，`attn_out`/`mlp_out` 走 8-bit 激活 W4A8）+ **严格保持官方 5 个关键 BF16 块为原生 BF16**（cuBLASLt Tensor Core，零量化误差）。
- **SM89 自动降级**：28 个 NVFP4 块走全 **`W4A8-FP8`** + 官方 10 个 BF16 块保持原生 BF16。
- **SM86 自动降级**：28 个 NVFP4 块走全 **`W4A8-INT8`** + 官方 10 个 BF16 块保持原生 BF16；`Qwen3-VL` FP8 权重走 bit-exact **`W8A16`**（BF16 TC）；DiT 注意力走 Full-INT8 SageAttention（`kv≥256`），短文本编码自动走精确 BF16→FP32 FA2（`kv<256`）。
- 所有未通过精度门槛的实验性纯 W4A4 / FP8-on-BF16 路径均已彻底移除，不保留冗余开关。

---

## 3. 静态参数化 CUDA Graph 与内存复用

- **单图复用全 16 步**：相比按每步捕获一张图，`Flux3DiT::forward_step_ptr` 与 `flow_euler_step_ptr_f32` 直接从设备数组 `d_step_params[4] = {sigma*1000, target*1000, 0.0, target-sigma}` 读取步参，**整个 16 步去噪仅需捕获 1 份 `cudaGraphExec_t`**（捕获耗时仅 `2–6 ms`），每步开始前仅异步 H2D 拷贝 16 字节标量并 `cudaGraphLaunch`。
- **Windows WDDM TDR 保护**：仅在 Windows 平台（`#ifdef _WIN32`）对超高分辨率（SM89/SM120 `img_tokens > 12288`，SM86 `img_tokens > 6144`）自动平滑回退至非图异步流发射，避免单次 graph replay 触发 WDDM 2s TDR 超时；Linux 无 TDR 限制，全分辨率启用静态图。
- **跨块残差融合与 Scratch 复用**：`layernorm_adaln_spans_bf16` / `fused_layernorm_adaln_quant_spans` 将上一块门控残差加融合进下一块归一化；Attention 临时区（`Q/K/V/8-bit KV`）与 MLP 临时区（`mlp_in_bf16 / mlp_act_bf16`）共享 `shared_scratch`。

---

## 4. 实测性能

### 4.1 RTX 5060 Ti 16 GB (SM120)

测试环境：默认精度（Hybrid W4A4/W4A8-FP8 + 原生 BF16），`16 steps`，`alpha=16.0`，`vae_tile_size=128`：

| 场景 | 分辨率 | 驻留模式 | Text Encode | Cond + Graph | DiT 16 步去噪 | VAE Decode | 常驻计算合计 | 含冷加载总计 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 书店密集文字压测 | `1024×1024` | `all_resident` | `30.1 ms` | `94.4 + 6.3 ms` | **`5.48 s`** (`0.34 s/it`) | **`0.38 s`** | **`5.99 s`** | `5.99 s` |
| 官方示例（人像+足球） | `1024×1024` | `stage_partitioned` | `29.1 ms` | `93.6 + 2.1 ms` | **`5.32 s`** (`0.33 s/it`) | **`0.38 s`** | **`~5.83 s`** | `9.51 s` |
| 二次元车站 2K 宽屏 | `2048×1152` | `stage_partitioned` | `38.2 ms` | `99.6 + 5.8 ms` | **`14.06 s`** (`0.88 s/it`) | **`2.02 s`** | **`~16.22 s`** | `19.88 s` |

### 4.2 RTX 3080 20 GB (SM86) 多尺度实测

测试环境：SM86 默认精度（`W4A8-INT8` + 原生 BF16 + Full-INT8 SageAttention + Qwen3-VL `W8A16`），`alpha=16.0`，`vae_tile_size=128`，`vae_tile_overlap=16`（均匀分块羽化）：

| 场景 | 分辨率 | 步数 | 驻留模式 | DiT 去噪 | VAE Decode | 引擎总计 |
| --- | --- | :---: | --- | ---: | ---: | ---: |
| 1K 1:1 | `1024×1024` | 16 | `stage_partitioned` | **`4.88 s`** (`0.305 s/it`) | **`0.15 s`** | **`6.49 s`** |
| 2K 1:1 | `2048×2048` | 16 | `stage_partitioned` | **`26.35 s`** (`1.65 s/it`) | **`1.23 s`** | **`29.07 s`** |
| 4K 1:1 (`T=66,048`) | `4096×4096` | 16 | `stage_partitioned` | **`261.54 s`** (`16.35 s/it`) | **`3.54 s`** | **`266.69 s`** |

> Roofline 迭代优化后（3-stage `conv2d_3x3` 达 `84.8%–86.7% TC SOL`、W4A8-INT8 达 `74.1%–75.1% TC SOL`、重叠 SageAttention 达 `73.8% TC SOL`），1K 16 步去噪由 `5.04 s` 降至 **`4.88 s`**，FLUX.2 VAE 1K 解码由 `0.21 s` 降至 **`0.15 s`**；2K/4K 均匀分块实际重叠羽化彻底消除 GroupNorm32 分块亮度接缝（0 额外分块）。

### 4.3 NVIDIA L4 24 GB (SM89, 72 W TDP) 多尺度实测

测试环境：SM89 默认精度（`BK=128` 零 SMEM-B `W4A8-FP8` + 8-Warp 无冲突融合 SwiGLU + 单遍预缩放 FP8 量化 + 融合 Q-RoPE FP8 FA2 + 原生 BF16），`16 steps`，`alpha=16.0`，`vae_tile_size=128`：

| 场景 | 分辨率 | 步数 | 驻留模式 | DiT 去噪 | VAE Decode | 引擎总计 |
| --- | --- | :---: | --- | ---: | ---: | ---: |
| 1K 1:1 | `1024×1024` | 16 | `dit_resident` | **`8.09 s`** (`0.51 s/it`) | **`0.28 s`** | **`11.61 s`** |
| 2K 宽屏 | `2048×1152` | 16 | `stage_partitioned` | **`20.46 s`** (`1.28 s/it`) | `2.09 s`（VAE 优化前） | **`31.20 s`** |
| 原生 4K 16:9 | `3840×2160` | 16 | `stage_partitioned` | **`116.95 s`** (`7.31 s/it`) | **`4.34 s`** | **`129.19 s`** |

> 相对优化前 L4 1K 基线（`denoise = 9.26 s`，`VAE Dec = 0.36 s`），`BK=128` 零 SMEM-B `W4A8-FP8`（`ncu` TC SOL `76.7%–81.4%`）、8-Warp 无冲突融合 SwiGLU、`91.6%` DRAM `prequant_kv` 与融合 Q-RoPE FA2 将 1K 去噪降至 **`8.09 s`**（**-12.6%**），原生 4K（`L=33,280`）全程保持精确 FP32 在线 Softmax 零漂移、零伪影。
