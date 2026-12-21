#pragma once

#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace mdit::gpu {

inline constexpr int NVFP4_BLOCK_SIZE = 16;
inline constexpr float NVFP4_MAX = 6.0F;
inline constexpr float NVFP4_E4M3_MAX = 448.0F;

struct Nvfp4QuantResult {
  std::vector<std::byte> packed;          // [rows, cols / 2] uint8 (2x E2M1)
  std::vector<std::byte> scales_e4m3;     // row-major [rows, cols / 16] or Comfy blocked
  float scale_2 = 0.0F;
  double snr_db = 0.0;
  double rel_l2_err = 0.0;
  double max_abs_err = 0.0;
};

struct LoraDevicePatch {
  const void *down = nullptr; // [rank, cols]
  const void *up = nullptr;   // [rows, rank]
  WeightDType dtype = WeightDType::BF16;
  int rank = 0;
  float scale = 1.0F; // strength * (alpha / rank)
};

// Swap low/high 4-bit nibbles in-place (converts between ComfyUI comfy_kitchen
// hi_first on-disk NVFP4 packing and SM120 PTX lo_first packing).
void swap_nvfp4_nibbles_inplace(cudaStream_t stream, std::uint8_t *data,
                                std::size_t nbytes);

// Convert between ComfyUI 128x4 blocked scale layout and row-major [rows, cols_blocks].
void unblock_comfy_scales_e4m3(cudaStream_t stream,
                               const std::uint8_t *src_blocked,
                               std::uint8_t *dst_rowmajor, int rows,
                               int cols_blocks);

void block_comfy_scales_e4m3(cudaStream_t stream,
                             const std::uint8_t *src_rowmajor,
                             std::uint8_t *dst_blocked, int rows,
                             int cols_blocks);

// Quantize row-major FP32 [rows, cols] -> row-major NVFP4 packed + scales + scale_2.
void quantize_f32_to_nvfp4(cudaStream_t stream, const float *src_f32,
                           std::uint8_t *dst_packed,
                           std::uint8_t *dst_scales_e4m3, float *d_scale_2,
                           int rows, int cols);

// Dequantize row-major NVFP4 -> FP32 or BF16 [rows, cols].
void dequantize_nvfp4_to_f32(cudaStream_t stream,
                             const std::uint8_t *src_packed,
                             const std::uint8_t *src_scales_e4m3,
                             float scale_2, float *dst_f32, int rows, int cols);

void dequantize_nvfp4_to_bf16(cudaStream_t stream,
                              const std::uint8_t *src_packed,
                              const std::uint8_t *src_scales_e4m3,
                              float scale_2, __nv_bfloat16 *dst_bf16, int rows,
                              int cols);

// Dequantize FP8 E4M3 (per-tensor scale) -> FP32 [rows, cols].
void dequantize_fp8_to_f32(cudaStream_t stream, const std::uint8_t *src_fp8,
                           float scale, float *dst_f32, std::size_t total);

// Cast BF16 / F16 -> F32 and F32 -> BF16.
void cast_bf16_to_f32(cudaStream_t stream, const __nv_bfloat16 *src,
                      float *dst, std::size_t total);
void cast_f16_to_f32(cudaStream_t stream, const void *src_f16, float *dst,
                     std::size_t total);
void cast_f32_to_bf16(cudaStream_t stream, const float *src,
                      __nv_bfloat16 *dst, std::size_t total);

// Accumulate arbitrary 0..N LoRA patches into row-major FP32 [rows, cols] on GPU.
void accumulate_loras_into_f32(cublasHandle_t blas, cudaStream_t stream,
                               float *d_merged,
                               std::span<const LoraDevicePatch> patches,
                               int rows, int cols);

// GPU-accelerated RMS-balanced LoRA scatter into padded FP32 buffers:
//   dst_a_f32[(dst_row_off + r) * in_f + c] = src_a[r, c] / rms_a
//   dst_b_f32[o * dst_padded_rank + dst_col_off + r] = src_b[o, r] * (scale * rms_a)
void scatter_balanced_lora_gpu(cudaStream_t stream, WeightDType dtype,
                               const void *d_src_a, const void *d_src_b,
                               float *d_dst_a_f32, float *d_dst_b_f32,
                               double *d_sum_sq, int rank, int in_features,
                               int out_features, int dst_row_off,
                               int dst_col_off, int dst_padded_rank,
                               float scale);

// Host-callable export helpers producing ComfyUI-compatible NVFP4 weights
// (`comfy_blocked_scales=true` writes 128x4 swizzled scales matching comfy_kitchen).
Nvfp4QuantResult quantize_fp8_to_nvfp4_host(DeviceId device,
                                            std::span<const std::byte> fp8_data,
                                            float weight_scale, int rows,
                                            int cols,
                                            bool comfy_blocked_scales = true);

Nvfp4QuantResult
quantize_bf16_to_nvfp4_host(DeviceId device,
                            std::span<const std::byte> bf16_data, int rows,
                            int cols, bool comfy_blocked_scales = true);

} // namespace mdit::gpu
