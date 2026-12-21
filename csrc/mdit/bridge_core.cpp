#include "mdit/bridge_core.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/nvfp4.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"

#include <cstddef>
#include <span>
#include <string>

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
  const mdit::gpu::Nvfp4ActMode mode =
      (mode_s == "w4a4") ? mdit::gpu::Nvfp4ActMode::W4A4
                         : mdit::gpu::Nvfp4ActMode::W4A8;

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
  mdit::gpu::quantize_rows_bf16(stream.get(), fmt, x_bf16.data(), act.view(),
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

} // namespace mdit::ffi
