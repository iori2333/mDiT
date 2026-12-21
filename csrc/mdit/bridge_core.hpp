#pragma once

#include "mdit/src/ffi/core.rs.h"
#include "rust/cxx.h"

#include <cstdint>

namespace mdit::ffi {

std::int32_t cuda_device_count();
std::int32_t query_device_arch(std::int32_t device_id);

Nvfp4QuantOut quantize_fp8_to_nvfp4(std::int32_t device_id,
                                    rust::Slice<const std::uint8_t> fp8_bytes,
                                    float weight_scale, std::int32_t rows,
                                    std::int32_t cols,
                                    bool comfy_blocked_scales);

Nvfp4QuantOut quantize_bf16_to_nvfp4(std::int32_t device_id,
                                     rust::Slice<const std::uint8_t> bf16_bytes,
                                     std::int32_t rows, std::int32_t cols,
                                     bool comfy_blocked_scales);

GemmBenchOut bench_nvfp4_gemm(std::int32_t device_id, std::int32_t rows,
                              std::int32_t in_features,
                              std::int32_t out_features, rust::Str mode,
                              std::int32_t warmup, std::int32_t iters);

} // namespace mdit::ffi
