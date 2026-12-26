# 工作流设计：`krea2/t2i`（Krea 2 Turbo 4K 文生图）

> **Recipe ID**：`krea2/t2i`  
> **核心代码**：[krea2_dit.hpp](../../../csrc/mdit/models/krea2_dit.hpp) · [wan_vae.hpp](../../../csrc/mdit/models/wan_vae.hpp) · [t2i.cpp](../../../csrc/mdit-recipes/krea2/t2i.cpp) · [t2i.rs](../../../src/recipes/krea2/t2i.rs) · [示例请求](../../../examples/krea2_t2i_request.example.json)

---

## 1. 管线拓扑与模型规格

```mermaid
flowchart LR
    P["Prompt (+可选 Negative)\n内嵌 Qwen BPE + Krea2 模板"] --> TE["Qwen3-VL-4B\nSM89/120 W8A8 · SM86 W8A16\n12 层 tap (30720d)"]
    TE --> COND["txtfusion + txtmlp\n+ 3-Axis Interleaved RoPE"]
    COND --> DIT["Krea 2 SingleStreamDiT\n28 层 · C=6144 · 48:12 GQA\nSM120 W4A4/W4A8 · SM89 W4A8-FP8 · SM86 W4A8-INT8+SageAttn\n逐 Step CUDA Graph (8 steps)"]
    DIT --> VAE["Wan2.1 VAE\n3D->2D 折叠 NHWC\n分块羽化解码 (tile=64)"]
    VAE --> OUT["RGB 输出 (最高原生 4K 3840x2160)"]
```

- **Text Encoder（`Qwen3VLEncoder`）**：
  - 消费官方 `qwen3vl_4b_fp8_scaled.safetensors`（SM89/SM120 走 `W8A8` FP8，SM86 走 bit-exact `W8A16` FP8→BF16 TC，均 FP32 累加、零权重精度损）。
  - 跳过无用的 `model.visual.*` 视觉塔；`embed_tokens` 留 CPU mmap 查表节省显存；提取 12 个中间层 `{2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35}` 拼接输出 `[out_len, 12, 2560]`。
- **DiT（`Krea2DiT`）**：
  - 28 层 Single-Stream Transformer：`hidden=6144`，`H_q=48 / H_kv=12`（4:1 GQA），`D=128`，`mlp_hidden=16384`，带逐元素 Attention Gate（`GateMode::PER_ELEMENT`）。
  - 采样调度：ModelSamplingFlux（默认 `shift=1.15`）+ Euler，默认 `8 steps`；`cfg_scale == 1.0` 时自动跳过负向编码与负向去噪分支。
- **VAE（`WanVAE`）**：
  - 加载期将 3D CausalConv 权重截取 `t = kt - 1` 折叠为 2D `3×3` `OHWI` 布局，通过 NHWC Implicit-GEMM 与分块羽化（默认 `tile_size=128, overlap=8`；工作流默认分辨率对齐官方模板为 `1024×1024`，最高支持原生 4K `3840×2160`）完成无接缝解码。

---

## 2. 精度分派设计

- **SM120（Blackwell）**：遵守官方 `krea2_turbo_nvfp4.safetensors` 中标记的 `full_precision_matrix_mult: true` 元数据：
  - **W4A4**（5 层）：`wq`、`wk`、`wv`、`mlp.gate`、`mlp.up`（接收平滑 RMSNorm+AdaLN 输出，实测 `289–325 TFLOPS`）。
  - **W4A8**（3 个敏感层 + `txtfusion`）：`attn.gate`、`attn.wo`、`mlp.down`、`txtfusion`（FA2 输出 BF16→FP8，重尾 SwiGLU/Attention 输出 SNR 提升 **+11 dB**，实测 `171–174 TFLOPS`）。
- **SM89（Ada Lovelace）**：全 NVFP4 层自动切换为 **`W4A8-FP8`**，共享同一套权重与模型代码。
- **SM86（Ampere）**：全 NVFP4 层自动切换为 **`W4A8-INT8`**（`BK=128` 零 SMEM-B 重排 INT8 TC），DiT 自注意力走 `BR=128` 直累 INT32 Full-INT8 SageAttention（`kv≥256`，精确 FP32 分母），TxtFusion 自动走精确 BF16→FP32 FA2（`kv<256`）。

---

## 3. 显存控制与逐 Step CUDA Graph

- **Conditioning 与 Workspace 解耦**：`Krea2Conditioning` 独立保存每个 prompt 预计算的 `txtfusion + txtmlp` 结果与 3-axis RoPE 表；开启 CFG 时，正/负向条件共用同一份 `Krea2DiTWorkspace`（按 `max(pos_txt_len, neg_txt_len)` 分配）。
- **共享 Scratch + 2-Chunk MLP**：Attention 临时缓冲（`Q/K/V/Gate/8-bit KV`）与 2-Chunk MLP 缓冲（`chunk_size = 16,350`）复用同一块 `shared_scratch`，将原生 4K（`L ≈ 32,700`）激活显存峰值控制在 **`~1.55 GB`**。
- **逐 Step CUDA Graph**：按单去噪步分别捕获 `cudaGraphExec_t`（`cudaStreamCaptureModeThreadLocal`），单步内包含完整 28 层前向（及 CFG 分支 + `flow_euler_cfg_step_f32`），在保持步内零 host launch gap 的同时，允许步间实时推送 SSE 进度与响应协作取消。

---

## 4. 性能与显存实测

### 4.1 RTX 5060 Ti 16 GB (SM120) — 原生 4K `3840×2160`

测试配置：原生 4K `3840×2160`，`8 steps`，Euler + simple，`shift=1.15`，`cfg=1.0`，`L ≈ 32,700` tokens：

| 指标 | ComfyUI 基线 | `mdit` (`krea2/t2i`, SM120) | 相对提速 |
| --- | ---: | ---: | ---: |
| **DiT 8 步去噪总计** | `219.00 s`（稳态 `27.50 s/it`） | **`80.98 s`**（稳态 **`10.12 s/it`**） | **2.70×** |
| **冷启动端到端（含加载 + PNG）** | `259.14 s` | **`92.10 s`**（`load=6.83 s`） | **2.81×** |
| **热态 `dit_resident` 端到端（+PNG）** | — | **`~84.7 s`** | **3.06×** |

### 4.2 RTX 3080 20 GB (SM86) 多尺度实测

测试配置：`stage_partitioned` 冷启动，`vae_tile_size=128`，`use_cuda_graph=true`（SM86 Roofline 优化后）：

| 场景 | 分辨率 | 步数 / CFG | Text Encode | DiT 去噪 | VAE Decode | 引擎冷启动总计 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1K 1:1 | `1024×1024` | `8s`, `cfg=1.0` | `28 ms` | **`5.99 s`** (`0.75 s/it`) | **`0.08 s`** | **`8.28 s`** |
| 2K 1:1 | `2048×2048` | `8s`, `cfg=1.0` | `28 ms` | **`31.43 s`** (`3.93 s/it`) | **`0.67 s`** | **`34.35 s`** |
| 原生 4K 16:9 | `3840×2160` | `4s`, `cfg=1.0` | `28.2 ms` | **`38.54 s`** (`9.64 s/it`) | **`0.89 s`** | **`41.68 s`** |
| 超长上下文 4K 1:1 | `4096×4096` (`T>65536`) | `4s`, `cfg=1.0` | `28.2 ms` | **`132.22 s`** (`33.05 s/it`) | **`1.84 s`** | **`136.40 s`** |

> `4096×4096` 时序列总长 `T > 65536`，`launch_sage_sm86` 自动切换至 0-spill FP32 累加器 `d128` 路径规避 INT32 溢出，1K / 2K / 4K 全尺度均无伪影、无接缝。原生 `3840×2160` 单步降至 **`9.64 s/it`**（已超越 RTX 5060 Ti SM120 的 `10.12 s/it`），Wan2.1 4K VAE 解码耗时降至 **`0.89 s`**。

### 4.3 NVIDIA L4 24 GB (SM89, 72 W TDP) 多尺度实测

测试配置：SM89 默认精度（`BK=128` 零 SMEM-B `W4A8-FP8` + 8-Warp 无冲突分离式融合 SwiGLU + 融合 Q-RoPE 精确 FP32-softmax FP8 FA2），`use_cuda_graph=true`：

| 场景 | 分辨率 | 步数 / CFG | 驻留模式 | DiT 去噪 | VAE Decode | 引擎总计 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 1K 宽屏 | `1024×576` | `8s`, `cfg=1.0` | `dit_resident` | **`5.69 s`** (`0.71 s/it`) | `0.23 s` | **`9.24 s`** |
| 1K 1:1 | `1024×1024` | `8s`, `cfg=1.0` | `dit_resident` | **`10.37 s`** (`1.30 s/it`) | **`0.15 s`** | **`13.93 s`** |
| 2K 宽屏 | `1920×1088` | `8s`, `cfg=1.0` | `dit_resident` | **`22.02 s`** (`2.75 s/it`) | `0.59 s` | **`26.16 s`** |
| 原生 4K 16:9 | `3840×2160` | `8s`, `cfg=1.0` | `stage_partitioned` | **`130.92 s`** (`16.37 s/it`) | **`1.74 s`** | **`144.66 s`** |

### 4.4 4K 三档显存驻留峰值（16 GB WDDM 可用净显存 ~13.0 GB；RTX 3080 20 GB / L4 24 GB 三档均可安全常驻）

| `residency` 模式 | 常驻组件 | 4K 峰值显存 | 说明 |
| --- | --- | ---: | --- |
| `stage_partitioned` | 无（按阶段加载释放） | **~9.4 GB** | CLI 默认 |
| `dit_resident` | DiT + VAE | **~9.6 GB** | **Server 默认**（零 DiT 重载，16 GB 安全） |
| `all_resident` | Qwen3-VL + DiT + VAE | **~11.7 GB** | 0 ms 权重重载 |
