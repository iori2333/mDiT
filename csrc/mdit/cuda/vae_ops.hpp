#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mdit::gpu {

// Wan2.1 latent unscale + NCHW FP32 [16, H, W] -> NHWC BF16 [H, W, 16].
void wan_unscale_nchw_to_nhwc_bf16(cudaStream_t stream,
                                   const float *latent_nchw,
                                   __nv_bfloat16 *out_nhwc, int h, int w);

// FLUX.2 VAE BatchNorm denormalization + 2x2 unpatchify:
//   [128, H, W] FP32 -> [2H, 2W, 32] NHWC BF16.
void flux2_bn_unpatchify_nchw_to_nhwc_bf16(
    cudaStream_t stream, const float *latent_nchw, const float *bn_mean,
    const float *bn_var, float bn_eps, __nv_bfloat16 *out_nhwc, int lat_h,
    int lat_w);

// GroupNorm (32 groups, vectorized FP32 moment reduction) on NHWC BF16 with
// optional SiLU. `stats_buf` must have at least 64 floats (32 sum + 32 sum_sq).
void groupnorm32_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *weight,
                           const __nv_bfloat16 *bias, __nv_bfloat16 *out,
                           float *stats_buf, int pixels, int channels,
                           float eps, bool apply_silu);

// Wan2.1 RMS_norm along channel axis C (NHWC) with optional fused SiLU:
//   y[c] = (x[c] / max(||x||_2, 1e-12)) * sqrt(C) * gamma[c]
void wan_rmsnorm_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *gamma, __nv_bfloat16 *out,
                           int pixels, int channels, bool apply_silu);

// 2x nearest-exact spatial upsample: [H, W, C] -> [2H, 2W, C].
void upsample2x_nearest_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *in,
                                  __nv_bfloat16 *out, int h, int w,
                                  int channels);

// 2D 3x3 Conv (pad=1, stride=1) on NHWC BF16 with optional fused residual add.
// Weight layout: `weight_ohwi` [out_c, 9, in_c] BF16 (row-major over 9 taps x in_c).
// Uses Tensor Core Implicit-GEMM when in_c % 32 == 0 and out_c % 16 == 0,
// and direct generic kernel otherwise (16->384, 96->3).
void conv2d_3x3_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *input,
                          const __nv_bfloat16 *weight_ohwi,
                          const __nv_bfloat16 *bias,
                          const __nv_bfloat16 *residual, __nv_bfloat16 *output,
                          int height, int width, int in_channels,
                          int out_channels);

// 1-head spatial self-attention on NHWC BF16 [H*W, C] (C = 384) via cuBLAS +
// fused softmax. `qkv_buf` is [H*W, 3*C] BF16, `scores_buf` is [H*W, H*W] BF16.
void wan_mid_attention_nhwc_bf16(cublasHandle_t blas, cudaStream_t stream,
                                 const __nv_bfloat16 *qkv_bf16,
                                 __nv_bfloat16 *scores_bf16,
                                 __nv_bfloat16 *out_bf16, int pixels,
                                 int channels);

// Accumulate a decoded RGB tile [tile_h, tile_w, 3] BF16 into full-image FP32
// accumulators with linear feathering on interior borders.
void accumulate_rgb_tile_f32(cudaStream_t stream, const __nv_bfloat16 *tile_rgb,
                             float *rgb_accum, float *weight_accum, int full_h,
                             int full_w, int y0, int x0, int tile_h, int tile_w,
                             int feather_top, int feather_bottom,
                             int feather_left, int feather_right);

// Finalize FP32 RGB accumulator -> uint8 RGB [H, W, 3] clamped to [0, 255].
void finalize_rgb_f32_to_u8(cudaStream_t stream, const float *rgb_accum,
                            const float *weight_accum, std::uint8_t *rgb_u8,
                            int pixels);

} // namespace mdit::gpu
