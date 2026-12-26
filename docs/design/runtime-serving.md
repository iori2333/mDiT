# Rust 运行时、HTTP/SSE 服务与 Schema 驱动前端设计

本文描述 `src/`（Rust CLI、`cxx` FFI、Recipe 注册表、Axum HTTP/SSE 服务、元数据模块）与 `web/`（嵌入式前端）的架构设计。

---

## 1. `cxx` FFI 边界（`src/ffi/`）

所有 Rust↔C++ 交互严格通过 `cxx` 静态代码生成完成，禁止手写 `extern "C"` 或裸指针胶水：

- **`src/ffi/core.rs` ↔ `csrc/mdit/bridge_core.{hpp,cpp}`**：
  - `query_device_arch(device_id)`：返回 GPU Compute Capability（`120` / `89` / `86`），驱动 `arch_precision_labels(arch)`（`src/recipes/mod.rs`）统一生成 `mdit info` 精度策略输出、GEMM benchmark 默认模式与前端管线精度标签。
  - `quantize_bf16_to_nvfp4(...)`：供 `mdit export` 调用的 GPU 量化原语。
  - `bench_nvfp4_gemm(...)`：供 `mdit bench-gemm` 使用（SM120 默认 `w4a4`，SM89/SM86 默认 `w4a8`）。
- **`src/ffi/krea2.rs` ↔ `csrc/mdit-recipes/krea2/bridge.{hpp,cpp}`**（统一桥接 `krea2/t2i` 与 `krea2/i2i`）。
- **`src/ffi/flux3_klein.rs` ↔ `csrc/mdit-recipes/flux3_klein/bridge.{hpp,cpp}`**（统一桥接 `flux3_klein/t2i` 与 `flux3_klein/i2i`）。

C++ 侧通过 `cxx::UniquePtr<...>` 管理 Recipe 生命周期（Drop 时同步流并立即释放 GPU 显存），通过 `ProgressSink` / `CancelFlag` 回调与 Rust 异步运行时通信。

---

## 2. 动态 Recipe 注册表与 Schema 驱动机制（`src/recipes/`）

`src/recipes/mod.rs` 定义统一抽象 `RegisteredRecipe` 与 `LoadedRecipe`，将服务端调度与具体模型家族彻底解耦：

- **内置注册**：`RecipeRegistry::builtin()` 静态注册全部内置 Recipe（当前为 `krea2/t2i` 与 `flux3_klein/t2i`）。
- **声明式 Schema**：每个 Recipe 自声明：
  - `model_schema`：所需模型槽位及扫描目录分类（`text_encoders` / `diffusion_models` / `vae` / 可选 `loras`）。
  - `request_schema`：按 `primary` / `sampling` / `advanced` 分组的 UI 控件定义（`textarea`、`resolution` + 预设、`integer`、`number`、`seed`、`select`、`boolean`）、默认值与范围约束。
  - `default_load` / `default_params`：一键加载与前端初始化默认值。
  - `pipeline_spec`：加载后根据当前设备架构（SM120 / SM89 / SM86，`arch_precision_labels(arch)`）、显存驻留模式和权重格式动态生成静态管线拓扑图节点，供前端 `WorkflowPreview` 实时展示。
- **严格参数校验**：`validate_params` 与 `generate` 均在 Recipe 内部反序列化并校验各自的参数结构体，共享的 `server.rs` 与 `web/` 代码不硬编码任何 Recipe 的字段名。

---

## 3. 显存驻留策略（`ResidencyMode`）

所有 Recipe 统一支持三档显存驻留策略，以适配 16 GB WDDM（可用净显存 ~13 GB）与更大显存环境：

| 策略 | 驻留组件 | 特点与适用场景 |
| --- | --- | --- |
| `stage_partitioned` | 逐阶段加载与释放（Text Encoder → DiT → VAE） | 最低峰值显存；`mdit generate` 单次 CLI 默认 |
| `dit_resident` | **DiT + VAE 常驻 GPU**，Text Encoder 按请求加载并在编码后释放 | 零 DiT 重载且 16 GB 显卡绝对安全；**`mdit serve` 默认推荐** |
| `all_resident` | Text Encoder + DiT + VAE 全常驻（`embed_tokens` 保留在 CPU mmap） | 连续请求 0 ms 权重重载，适合高频 API 服务 |

---

## 4. 协作式 GPU 取消机制（Cooperative Cancellation）

为避免长时间 GPU 循环无法响应取消或导致 CUDA 上下文损坏，`mdit` 实现了端到端协作取消链路：

1. **触发源**（任一事件都会将当前任务的 `Arc<AtomicBool>` 置为 `true`）：
   - 客户端调用 `POST /v1/generate/{request_id}/cancel` 或 `POST /v1/cancel_all`；
   - 客户端断开 SSE 连接（`Drop` guard 触发取消）；
   - 发起 `POST /v1/recipes/load`（切换模型/Recipe）或 `POST /v1/recipes/unload`；
   - 进程收到 `SIGINT`（`Ctrl+C`）。
2. **C++/CUDA 安全中断点**：
   - Recipe 在每个阶段边界（模型加载后、文本编码后、Conditioning 后）、**每个去噪步之前**以及 **每个 VAE 分块解码前**轮询 `CancelCheck`。
   - 命中取消后立即调用 `stream.synchronize()` 等待当前步/瓦片自然结束，随后抛出 `CancelledError`，沿 RAII 栈完整释放临时 `DeviceBuffer` 与 `cudaGraphExec_t`，绝不破坏 CUDA 状态。
3. **恢复验证**：取消后同一常驻 Recipe 无需重载即可直接承接下一笔生成请求。

---

## 5. Axum HTTP/SSE 服务、安全与元数据（`src/server.rs`, `src/request.rs`, `src/image_meta.rs`）

### 5.1 API 路由
| 方法与路径 | 说明 |
| --- | --- |
| `GET /` | 嵌入式 React Studio SPA（`rust-embed`） |
| `GET /health`、`GET /v1/recipe`、`GET /v1/models` | 当前服务状态、已加载 Recipe 信息、活跃管线拓扑与队列状态 |
| `GET /v1/recipes` | 所有已编译 Recipe 的完整 descriptor（含 `model_schema` 与 `request_schema`） |
| `GET /v1/models/scan` | 按目录分类扫描本地 `--models-dir` 下的 `.safetensors` 文件 |
| `POST /v1/recipes/load` | 取消在途任务 → 释放旧显存 → 动态加载指定 Recipe 与模型 |
| `POST /v1/recipes/unload` | 取消在途任务并释放全部 GPU 显存 |
| `POST /v1/generate` | 执行推理；`stream: true` 推送 SSE 事件：`accepted` → `queued`（可选）→ `started` → `progress` → `result` / `cancelled` / `error`（每 15s 发送 keepalive）；`stream: false` 返回 JSON |
| `POST /v1/generate/{request_id}/cancel`、`POST /v1/cancel_all` | 协作取消指定或全部排队/运行中任务 |
| `GET /v1/outputs`、`GET /v1/outputs/{filename}[?download=1]`、`DELETE /v1/outputs/{filename}` | 历史产物画廊列表、下载、删除及 `.meta.json` 读取 |

### 5.2 路径安全 Containment
- `resolve_model_path`（`src/request.rs`）与 `safe_output_path`（`src/server.rs`）严格校验所有用户输入的模型路径、输出文件名与静态路由：拒绝 `..`、绝对路径逃逸（除非显式启用 CLI 绝对路径模式）与目录穿越，且已通过专门的 Rust 单元测试覆盖。

### 5.3 内嵌图像元数据（`src/image_meta.rs`）
- 生成保存时同时写入：
  - **图像内嵌元数据**：PNG 使用 `tEXt`/`iTXt` chunk（支持 Unicode / 中文 prompt），JPEG 使用 `COM` segment，完整记录 `recipe`、`models`、`params`、`seed` 与各阶段耗时。
  - **`.meta.json` sidecar**：供画廊快速列表检索与 Lightbox 信息抽屉展示。

---

## 6. 嵌入式 Web Studio（`web/`）

基于 React + TypeScript + Sass 构建，通过 `rust-embed` 直接打入单一可执行文件，核心组件全部 Schema 驱动：

- `RecipeConfigModal.tsx`：基于 `model_schema` 渲染模型与 LoRA 选择器，支持目录扫描与动态切换/卸载 Recipe。
- `ParamPanel.tsx` & `requestValidation.ts`：完全依据当前 Recipe 的 `request_schema` 渲染控件并校验页面拖放的 Request JSON。
- `WorkflowPreview.tsx`：基于后端 `pipeline_spec` 实时绘制静态管线拓扑，并在 SSE `progress` 阶段高亮当前活跃阶段。
- `OutputStage.tsx` & `Lightbox.tsx`：实时预览生成结果、步进进度、取消按钮，支持放大查看、元数据抽屉、一键复制/另存为/删除。
