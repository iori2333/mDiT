#include "mdit/bridge_core.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/autotune.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/quant/nvfp4.hpp"
#include "cuda/quant/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"
#include "models/llm_sampler.hpp"
#include "models/qwen35/qwen35.hpp"
#include "models/qwen3vl/qwen3vl.hpp"
#include "models/weights_io.hpp"

#include <chrono>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::ffi {

namespace {

Nvfp4QuantOut to_ffi_quant(const mdit::gpu::Nvfp4QuantResult &res) {
  Nvfp4QuantOut out;
  extend_bytes(out.packed,
               rust::Slice<const std::uint8_t>(
                   reinterpret_cast<const std::uint8_t *>(res.packed.data()),
                   res.packed.size()));
  extend_bytes(
      out.scales_e4m3,
      rust::Slice<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t *>(res.scales_e4m3.data()),
          res.scales_e4m3.size()));
  out.scale_2 = res.scale_2;
  out.snr_db = static_cast<float>(res.snr_db);
  out.rel_l2_err = static_cast<float>(res.rel_l2_err);
  out.max_abs_err = static_cast<float>(res.max_abs_err);
  return out;
}

} // namespace

std::int32_t cuda_device_count() { return mdit::gpu::cuda_device_count(); }

std::int32_t query_device_arch(std::int32_t device_id) {
  return static_cast<std::int32_t>(
      mdit::gpu::query_device_arch(mdit::gpu::device_from_ordinal(device_id)));
}

DeviceProfileFfi query_device_profile(std::int32_t device_id) {
  const auto &p =
      mdit::gpu::query_device_profile(mdit::gpu::device_from_ordinal(device_id));
  DeviceProfileFfi out;
  out.device_id = p.device_id;
  out.arch = p.arch;
  out.name = rust::String(p.name);
  out.signature = rust::String(p.signature());
  out.sm_count = p.sm_count;
  out.total_vram_bytes = p.total_vram_bytes;
  out.l2_cache_bytes = p.l2_cache_bytes;
  out.max_smem_per_block_optin = p.max_smem_per_block_optin;
  out.max_smem_per_mp = p.max_smem_per_mp;
  out.regs_per_mp = p.regs_per_mp;
  out.has_kernel_timeout = p.has_kernel_timeout;
  return out;
}

void autotune_set_mode(std::uint8_t mode) {
  const auto m = (mode <= 2U) ? static_cast<mdit::gpu::AutotuneMode>(mode)
                              : mdit::gpu::AutotuneMode::CACHE_ONLY;
  mdit::gpu::autotune_set_mode(m);
}

std::size_t
autotune_load_entries(rust::Slice<const AutotuneEntryFfi> entries) {
  std::vector<mdit::gpu::AutotuneEntry> parsed;
  parsed.reserve(entries.size());
  for (const auto &e : entries) {
    mdit::gpu::AutotuneOp op{};
    const std::string op_s(e.op_name.data(), e.op_name.size());
    if (!mdit::gpu::parse_autotune_op_name(op_s, op)) {
      continue;
    }
    mdit::gpu::AutotuneEntry item;
    item.key = mdit::gpu::AutotuneKey{op, e.arch, e.m_bucket, e.n, e.k, e.flags};
    item.cfg_a = e.cfg_a;
    item.cfg_b = e.cfg_b;
    item.best_ms = e.best_ms;
    item.baseline_ms = e.baseline_ms;
    parsed.push_back(item);
  }
  mdit::gpu::autotune_load_entries(parsed);
  return parsed.size();
}

namespace {

AutotuneEntryFfi to_ffi_entry(const mdit::gpu::AutotuneEntry &e) {
  AutotuneEntryFfi out;
  out.op_name = rust::String(mdit::gpu::autotune_op_name(e.key.op));
  out.arch = e.key.arch;
  out.m_bucket = e.key.m_bucket;
  out.n = e.key.n;
  out.k = e.key.k;
  out.flags = e.key.flags;
  out.cfg_a = e.cfg_a;
  out.cfg_b = e.cfg_b;
  out.best_ms = e.best_ms;
  out.baseline_ms = e.baseline_ms;
  return out;
}

} // namespace

rust::Vec<AutotuneEntryFfi> autotune_export_entries() {
  const auto items = mdit::gpu::autotune_export_entries();
  rust::Vec<AutotuneEntryFfi> out;
  out.reserve(items.size());
  for (const auto &e : items) {
    out.push_back(to_ffi_entry(e));
  }
  return out;
}

bool autotune_take_dirty_flag() { return mdit::gpu::autotune_take_dirty_flag(); }

rust::Vec<TuneCaseResultFfi>
run_device_autotune(std::int32_t device_id, rust::Str scope, bool quick,
                    std::int32_t warmup, std::int32_t iters,
                    TuneProgressSink &sink) {
  mdit::gpu::TuneRequest req;
  req.device = mdit::gpu::device_from_ordinal(device_id);
  req.scope = std::string(scope.data(), scope.size());
  req.quick = quick;
  req.warmup = warmup;
  req.iters = iters;

  const auto results = mdit::gpu::run_device_autotune(
      req,
      [&](int done, int total, const mdit::gpu::TuneCaseResult &last) {
        emit_tune_progress(sink, done, total, rust::Str(last.label),
                           rust::Str(last.best_cfg_desc), last.entry.best_ms,
                           last.entry.baseline_ms);
      },
      [&]() -> bool { return is_tune_cancelled(sink); });

  rust::Vec<TuneCaseResultFfi> out;
  out.reserve(results.size());
  for (const auto &r : results) {
    TuneCaseResultFfi item;
    item.entry = to_ffi_entry(r.entry);
    item.label = rust::String(r.label);
    item.best_cfg_desc = rust::String(r.best_cfg_desc);
    item.baseline_cfg_desc = rust::String(r.baseline_cfg_desc);
    out.push_back(std::move(item));
  }
  return out;
}

float verify_int8_gemm_tiles(std::int32_t device_id) {
  const mdit::DeviceId dev = mdit::gpu::device_from_ordinal(device_id);
  mdit::gpu::DeviceGuard guard(dev);
  mdit::gpu::Stream stream(dev);

  constexpr int M = 317;
  constexpr int N = 384;
  constexpr int K = 576; // 9 K-tiles: exercises 4-stage steady unroll + tail
  std::vector<std::int8_t> h_a(M * K);
  std::vector<std::int8_t> h_w(N * K);
  std::vector<float> h_as(M);
  std::vector<float> h_ws(N);
  std::vector<__nv_bfloat16> h_bias(N);
  std::vector<__nv_bfloat16> h_res(M * N);
  std::vector<__nv_bfloat16> h_gate(N);

  std::uint32_t rng = 0x12345678U;
  auto next_u32 = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  for (auto &v : h_a) v = static_cast<std::int8_t>(static_cast<int>(next_u32() % 201) - 100);
  for (auto &v : h_w) v = static_cast<std::int8_t>(static_cast<int>(next_u32() % 201) - 100);
  for (auto &v : h_as) v = 0.002F + 0.001F * static_cast<float>(next_u32() % 17);
  for (auto &v : h_ws) v = 0.0015F + 0.0005F * static_cast<float>(next_u32() % 19);
  for (auto &v : h_bias) v = __float2bfloat16(0.05F * (static_cast<float>(next_u32() % 21) - 10.0F));
  for (auto &v : h_res) v = __float2bfloat16(0.1F * (static_cast<float>(next_u32() % 21) - 10.0F));
  for (auto &v : h_gate) v = __float2bfloat16(0.1F * static_cast<float>(next_u32() % 11));

  mdit::gpu::DeviceBuffer<std::int8_t> d_a(dev, h_a.size());
  mdit::gpu::DeviceBuffer<std::int8_t> d_w(dev, h_w.size());
  mdit::gpu::DeviceBuffer<float> d_as(dev, h_as.size());
  mdit::gpu::DeviceBuffer<float> d_ws(dev, h_ws.size());
  mdit::gpu::DeviceBuffer<__nv_bfloat16> d_bias(dev, h_bias.size());
  mdit::gpu::DeviceBuffer<__nv_bfloat16> d_res(dev, h_res.size());
  mdit::gpu::DeviceBuffer<__nv_bfloat16> d_gate(dev, h_gate.size());
  mdit::gpu::DeviceBuffer<__nv_bfloat16> d_out(dev, M * N);

  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_a.data(), h_a.data(), d_a.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D a");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_w.data(), h_w.data(), d_w.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D w");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_as.data(), h_as.data(), d_as.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D as");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_ws.data(), h_ws.data(), d_ws.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D ws");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_bias.data(), h_bias.data(), d_bias.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D bias");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_res.data(), h_res.data(), d_res.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D res");
  mdit::gpu::check_cuda(
      cudaMemcpyAsync(d_gate.data(), h_gate.data(), d_gate.bytes(),
                      cudaMemcpyHostToDevice, stream.get()),
      "H2D gate");

  // Compute exact FP32 CPU reference (rounded to BF16).
  std::vector<float> ref(M * N, 0.0F);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      std::int32_t acc = 0;
      for (int k = 0; k < K; ++k) {
        acc += static_cast<std::int32_t>(h_a[m * K + k]) *
               static_cast<std::int32_t>(h_w[n * K + k]);
      }
      float v = static_cast<float>(acc) * (h_as[m] * h_ws[n]) +
                __bfloat162float(h_bias[n]);
      v = v * __bfloat162float(h_gate[n]) + __bfloat162float(h_res[m * N + n]);
      ref[m * N + n] = __bfloat162float(__float2bfloat16(v));
    }
  }

  const auto prev_mode = mdit::gpu::autotune_get_mode();
  const auto prev_entries = mdit::gpu::autotune_export_entries();
  const auto &prof = mdit::gpu::query_device_profile(dev);
  mdit::gpu::autotune_set_mode(mdit::gpu::AutotuneMode::CACHE_ONLY);

  float worst_abs = 0.0F;
  std::vector<__nv_bfloat16> h_out(M * N);
  const mdit::gpu::AutotuneKey key{
      mdit::gpu::AutotuneOp::INT8_GEMM, static_cast<std::uint16_t>(prof.arch),
      mdit::gpu::autotune_bucket_dim(M), N, K, 7U};

  for (std::uint8_t tile_id = 0; tile_id <= 3; ++tile_id) {
    if (tile_id == 3 && prof.max_smem_per_block_optin < 72 * 1024) {
      continue;
    }
    mdit::gpu::autotune_store(
        mdit::gpu::AutotuneEntry{key, tile_id, 4U, 0.0F, 0.0F}, false);
    mdit::gpu::int8_gemm(stream.get(), d_a.data(), d_as.data(), d_w.data(),
                         d_ws.data(), d_bias.data(), d_res.data(),
                         d_gate.data(), d_out.data(), M, N, K);
    mdit::gpu::check_cuda(
        cudaMemcpyAsync(h_out.data(), d_out.data(), d_out.bytes(),
                        cudaMemcpyDeviceToHost, stream.get()),
        "D2H out");
    stream.synchronize();
    for (int i = 0; i < M * N; ++i) {
      const float diff = std::abs(__bfloat162float(h_out[i]) - ref[i]);
      if (diff > worst_abs) {
        worst_abs = diff;
      }
    }
  }

  mdit::gpu::autotune_clear_cache();
  mdit::gpu::autotune_load_entries(prev_entries);
  mdit::gpu::autotune_set_mode(prev_mode);
  return worst_abs;
}

Nvfp4QuantOut quantize_fp8_to_nvfp4(std::int32_t device_id,
                                    rust::Slice<const std::uint8_t> fp8_bytes,
                                    float weight_scale, std::int32_t rows,
                                    std::int32_t cols,
                                    bool comfy_blocked_scales) {
  const auto *ptr = reinterpret_cast<const std::byte *>(fp8_bytes.data());
  const std::span<const std::byte> span(ptr, fp8_bytes.size());
  const auto res = mdit::gpu::quantize_fp8_to_nvfp4_host(
      mdit::gpu::device_from_ordinal(device_id), span, weight_scale, rows, cols,
      comfy_blocked_scales);
  return to_ffi_quant(res);
}

Nvfp4QuantOut quantize_bf16_to_nvfp4(std::int32_t device_id,
                                     rust::Slice<const std::uint8_t> bf16_bytes,
                                     std::int32_t rows, std::int32_t cols,
                                     bool comfy_blocked_scales) {
  const auto *ptr = reinterpret_cast<const std::byte *>(bf16_bytes.data());
  const std::span<const std::byte> span(ptr, bf16_bytes.size());
  const auto res = mdit::gpu::quantize_bf16_to_nvfp4_host(
      mdit::gpu::device_from_ordinal(device_id), span, rows, cols,
      comfy_blocked_scales);
  return to_ffi_quant(res);
}

GemmBenchOut bench_nvfp4_gemm(std::int32_t device_id, std::int32_t rows,
                              std::int32_t in_features,
                              std::int32_t out_features, rust::Str mode_str,
                              std::int32_t warmup, std::int32_t iters) {
  const mdit::DeviceId dev = mdit::gpu::device_from_ordinal(device_id);
  const std::string mode_s(mode_str.data(), mode_str.size());
  const mdit::gpu::Nvfp4LinearMode mode =
      (mode_s == "w4a4") ? mdit::gpu::Nvfp4LinearMode::W4A4
                         : mdit::gpu::Nvfp4LinearMode::W4A8;

  mdit::gpu::DeviceGuard guard(dev);
  mdit::gpu::Stream stream(dev);
  const mdit::gpu::GpuArch arch = mdit::gpu::query_device_arch(dev);
  const mdit::gpu::ActFormat fmt = mdit::gpu::nvfp4_act_format(arch, mode);

  mdit::gpu::DeviceBuffer<__nv_bfloat16> x_bf16(
      dev, static_cast<std::size_t>(rows) * in_features);
  mdit::gpu::DeviceBuffer<__nv_bfloat16> y_bf16(
      dev, static_cast<std::size_t>(rows) * out_features);
  mdit::gpu::DeviceBuffer<std::uint8_t> w_packed(
      dev, static_cast<std::size_t>(out_features) * (in_features / 2));
  mdit::gpu::DeviceBuffer<std::uint8_t> w_scales(
      dev, static_cast<std::size_t>(out_features) * (in_features / 16));
  mdit::gpu::check_cuda(
      cudaMemsetAsync(x_bf16.data(), 0x3F, x_bf16.bytes(), stream.get()),
      "Init x");
  mdit::gpu::check_cuda(
      cudaMemsetAsync(w_packed.data(), 0x11, w_packed.bytes(), stream.get()),
      "Init w_packed");
  mdit::gpu::check_cuda(
      cudaMemsetAsync(w_scales.data(), 0x38, w_scales.bytes(), stream.get()),
      "Init w_scales");

  auto prepared = mdit::gpu::prepare_nvfp4_weight(
      dev, stream.get(), mode, w_packed, w_scales, 0.01F, in_features,
      out_features);
  auto act = mdit::gpu::allocate_act_scratch(dev, fmt, rows, in_features);
  mdit::gpu::quantize_rows(stream.get(), fmt, x_bf16.data(), act.view(),
                                rows, in_features);
  stream.synchronize();

  auto run_once = [&]() {
    mdit::gpu::dispatch_gpu_arch(arch, [&]<mdit::gpu::GpuArch ARCH>() {
      mdit::gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream.get(), mode, act.view(), prepared, nullptr, y_bf16.data(),
          rows, in_features, out_features);
    });
  };
  for (int i = 0; i < warmup; ++i) {
    run_once();
  }
  mdit::gpu::Event ev_start(dev, 0);
  mdit::gpu::Event ev_end(dev, 0);
  ev_start.record(stream.get());
  for (int i = 0; i < iters; ++i) {
    run_once();
  }
  ev_end.record(stream.get());
  ev_end.synchronize();

  const float avg_ms =
      ev_end.elapsed_ms_since(ev_start) / static_cast<float>(iters);
  const double flops = 2.0 * static_cast<double>(rows) *
                       static_cast<double>(in_features) *
                       static_cast<double>(out_features);
  const double tflops = flops / (static_cast<double>(avg_ms) * 1.0e9);

  GemmBenchOut out;
  out.avg_ms = avg_ms;
  out.tflops = tflops;
  return out;
}

rust::String llm_detect_arch(rust::Str model_path) {
  const std::string path(model_path.data(), model_path.size());
  mdit::models::SafeTensorsFile st(path);
  if (st.has("model.language_model.embed_tokens.weight")) {
    return rust::String("qwen35");
  }
  if (st.has("model.embed_tokens.weight") &&
      st.has("model.layers.0.self_attn.q_proj.weight")) {
    return rust::String("qwen3vl");
  }
  throw std::runtime_error(
      "Unsupported LLM checkpoint (expected Qwen3-VL FP8 or Qwen3.5 W4A8): " +
      path);
}

namespace {

mdit::models::LlmGenerateParams to_llm_params(const LlmGenerateReqFfi &req) {
  mdit::models::LlmGenerateParams params;
  params.max_new_tokens = req.max_new_tokens;
  params.temperature = req.temperature;
  params.top_p = req.top_p;
  params.top_k = req.top_k;
  params.repetition_penalty = req.repetition_penalty;
  params.seed = req.seed;
  params.stop_token_ids.assign(req.stop_token_ids.begin(),
                               req.stop_token_ids.end());
  return params;
}

LlmGenerateOutFfi to_llm_out(const mdit::models::LlmGenerateResult &gen_res,
                             double load_ms) {
  LlmGenerateOutFfi out;
  out.generated_ids.reserve(gen_res.generated_ids.size());
  for (std::int32_t tid : gen_res.generated_ids) {
    out.generated_ids.push_back(tid);
  }
  out.load_ms = load_ms;
  out.prefill_ms = gen_res.prefill_ms;
  out.decode_ms = gen_res.decode_ms;
  out.cancelled = gen_res.cancelled;
  out.stopped_by_eos = gen_res.stopped_by_eos;
  return out;
}

} // namespace

LlmGenerateOutFfi llm_generate_qwen3vl(
    DeviceId dev, cudaStream_t stream, models::qwen3vl::Encoder *resident,
    const std::string &model_path, const LlmGenerateReqFfi &req,
    const models::LlmTokenCallback &on_tok,
    const models::LlmCancelCheck &on_cancel) {
  mdit::gpu::DeviceGuard guard(dev);
  const auto params = to_llm_params(req);
  std::span<const std::int32_t> prompt_span(req.prompt_ids.data(),
                                            req.prompt_ids.size());
  if (resident != nullptr) {
    const auto gen_res =
        resident->generate(stream, prompt_span, params, on_tok, on_cancel);
    return to_llm_out(gen_res, 0.0);
  }
  const auto t_load0 = std::chrono::steady_clock::now();
  mdit::models::qwen3vl::Config cfg;
  cfg.num_layers_to_run = cfg.total_layers;
  cfg.load_lm_head = true;
  mdit::models::qwen3vl::Encoder enc(dev, stream, model_path, cfg);
  const double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load0)
                             .count();
  const auto gen_res =
      enc.generate(stream, prompt_span, params, on_tok, on_cancel);
  return to_llm_out(gen_res, load_ms);
}

LlmGenerateOutFfi llm_generate_qwen35(
    DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
    models::qwen35::Encoder *resident, const std::string &model_path,
    const LlmGenerateReqFfi &req, const models::LlmTokenCallback &on_tok,
    const models::LlmCancelCheck &on_cancel) {
  mdit::gpu::DeviceGuard guard(dev);
  const auto params = to_llm_params(req);
  std::span<const std::int32_t> prompt_span(req.prompt_ids.data(),
                                            req.prompt_ids.size());
  if (resident != nullptr) {
    const auto gen_res = resident->generate(blas, stream, prompt_span, params,
                                            on_tok, on_cancel);
    return to_llm_out(gen_res, 0.0);
  }
  const auto t_load0 = std::chrono::steady_clock::now();
  mdit::models::qwen35::Config cfg;
  cfg.load_lm_head = true;
  mdit::models::qwen35::Encoder enc(dev, stream, model_path, cfg);
  const double load_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_load0)
                             .count();
  const auto gen_res =
      enc.generate(blas, stream, prompt_span, params, on_tok, on_cancel);
  return to_llm_out(gen_res, load_ms);
}

struct LlmSessionHandle::Impl {
  DeviceId dev;
  gpu::Stream stream;
  std::unique_ptr<gpu::CublasHandle> blas;
  std::unique_ptr<models::qwen3vl::Encoder> qwen3vl;
  std::unique_ptr<models::qwen35::Encoder> qwen35;

  explicit Impl(DeviceId d) : dev(d), stream(d) {}
};

LlmSessionHandle::LlmSessionHandle(DeviceId dev, std::string model_path,
                                   std::string arch)
    : impl_(std::make_unique<Impl>(dev)), arch_(std::move(arch)) {
  mdit::gpu::DeviceGuard guard(dev);
  const auto t0 = std::chrono::steady_clock::now();
  if (arch_ == "qwen3vl") {
    mdit::models::qwen3vl::Config cfg;
    cfg.num_layers_to_run = cfg.total_layers;
    cfg.load_lm_head = true;
    impl_->qwen3vl = std::make_unique<mdit::models::qwen3vl::Encoder>(
        dev, impl_->stream.get(), model_path, cfg);
  } else {
    impl_->blas = std::make_unique<mdit::gpu::CublasHandle>(dev);
    mdit::models::qwen35::Config cfg;
    cfg.load_lm_head = true;
    impl_->qwen35 = std::make_unique<mdit::models::qwen35::Encoder>(
        dev, impl_->stream.get(), model_path, cfg);
  }
  load_ms_ = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t0)
                 .count();
}

LlmSessionHandle::~LlmSessionHandle() = default;

rust::String LlmSessionHandle::arch() const {
  return rust::String(arch_.data(), arch_.size());
}

LlmGenerateOutFfi LlmSessionHandle::generate(const LlmGenerateReqFfi &req,
                                             LlmTokenSink &sink) {
  auto on_tok = [&](std::int32_t tid) { emit_llm_token(sink, tid); };
  auto on_cancel = [&]() -> bool { return is_llm_cancelled(sink); };
  if (impl_->qwen3vl != nullptr) {
    return llm_generate_qwen3vl(impl_->dev, impl_->stream.get(),
                                impl_->qwen3vl.get(), "", req, on_tok,
                                on_cancel);
  }
  return llm_generate_qwen35(impl_->dev, impl_->blas->get(),
                             impl_->stream.get(), impl_->qwen35.get(), "", req,
                             on_tok, on_cancel);
}

std::unique_ptr<LlmSessionHandle>
create_llm_session(std::int32_t device_id, rust::Str model_path) {
  const std::string path(model_path.data(), model_path.size());
  const std::string arch = std::string(llm_detect_arch(model_path));
  const mdit::DeviceId dev = mdit::gpu::device_from_ordinal(device_id);
  return std::make_unique<LlmSessionHandle>(dev, path, arch);
}

} // namespace mdit::ffi
