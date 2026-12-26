#pragma once

#include "cuda/half_traits.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// All VAE 16-bit kernels are templated on `HalfT` (`__nv_bfloat16` or `__half`)
// via `HalfTraits<HalfT>` with FP32 internal accumulation (norms, conv MMA,
// softmax, tile feathering).

// Wan2.1 latent unscale + NCHW FP32 [16, H, W] -> NHWC HalfT [H, W, 16].
template <typename HalfT>
void wan_unscale_nchw_to_nhwc(cudaStream_t stream, const float *latent_nchw,
                              HalfT *out_nhwc, int h, int w);

// FLUX.2 VAE BatchNorm denormalization + 2x2 unpatchify:
//   [128, H, W] FP32 -> [2H, 2W, 32] NHWC HalfT.
template <typename HalfT>
void flux2_bn_unpatchify_nchw_to_nhwc(cudaStream_t stream,
                                      const float *latent_nchw,
                                      const float *bn_mean, const float *bn_var,
                                      float bn_eps, HalfT *out_nhwc, int lat_h,
                                      int lat_w);

// GroupNorm (32 groups, vectorized FP32 moment reduction) on NHWC HalfT with
// optional SiLU. `stats_buf` must have at least 64 floats (32 sum + 32 sum_sq).
template <typename HalfT>
void groupnorm32_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *weight,
                      const HalfT *bias, HalfT *out, float *stats_buf,
                      int pixels, int channels, float eps, bool apply_silu);

// Wan2.1 RMS_norm along channel axis C (NHWC) with optional fused SiLU:
//   y[c] = (x[c] / max(||x||_2, 1e-12)) * sqrt(C) * gamma[c]
template <typename HalfT>
void wan_rmsnorm_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *gamma,
                      HalfT *out, int pixels, int channels, bool apply_silu);

// 2x nearest-exact spatial upsample: [H, W, C] -> [2H, 2W, C].
template <typename HalfT>
void upsample2x_nearest_nhwc(cudaStream_t stream, const HalfT *in, HalfT *out,
                             int h, int w, int channels);

// 1x1 linear / pointwise conv: Y[rows, out] = X[rows, in] @ W[out, in]^T + bias
// (HalfT Tensor Core via cuBLAS, FP32 accumulation).
template <typename HalfT>
void vae_linear_nhwc(cublasHandle_t blas, cudaStream_t stream,
                     const HalfT *input, const HalfT *weights,
                     const HalfT *bias, HalfT *output, int rows,
                     int in_features, int out_features);

// Plain in-place residual add: x[i] += out[i] (FP32 accumulation).
template <typename HalfT>
void vae_residual_add(cudaStream_t stream, HalfT *x, const HalfT *out,
                      std::size_t count);

// 2D 3x3 Conv (pad=1, stride=1) on NHWC HalfT with optional fused residual add.
// Weight layout: `weight_ohwi` [out_c, 9, in_c] HalfT (row-major over 9 taps x in_c).
// Uses Tensor Core Implicit-GEMM when in_c % 32 == 0 and out_c % 16 == 0,
// fast shared-memory kernel when in_c == 3, and direct generic kernel otherwise.
template <typename HalfT>
void conv2d_3x3_nhwc(cudaStream_t stream, const HalfT *input,
                     const HalfT *weight_ohwi, const HalfT *bias,
                     const HalfT *residual, HalfT *output, int height,
                     int width, int in_channels, int out_channels);

// 2D 3x3 Stride-2 Downsample Conv with asymmetric padding (0, 1, 0, 1) on NHWC
// HalfT: input [in_h, in_w, in_c] -> output [in_h/2, in_w/2, out_c].
// Uses Tensor Core Implicit-GEMM when in_c % 32 == 0 and out_c % 16 == 0.
template <typename HalfT>
void conv2d_3x3_stride2_asym_nhwc(cudaStream_t stream, const HalfT *input,
                                  const HalfT *weight_ohwi, const HalfT *bias,
                                  HalfT *output, int in_height, int in_width,
                                  int in_channels, int out_channels);

// Extract RGB uint8 tile [tile_h, tile_w, 3] from device [full_h, full_w, 3]
// and normalize [0, 255] -> [-1.0, 1.0] HalfT NHWC.
template <typename HalfT>
void rgb_u8_tile_to_nhwc_half(cudaStream_t stream, const std::uint8_t *rgb_u8,
                              HalfT *out_nhwc, int full_h, int full_w, int y0,
                              int x0, int tile_h, int tile_w);

// Accumulate first `mu_channels` of encoder output tile [tile_h, tile_w, total_c]
// HalfT into full-latent FP32 NCHW accumulators [mu_channels, full_h, full_w]
// with linear feathering on interior tile borders.
template <typename HalfT>
void accumulate_latent_tile_f32(cudaStream_t stream, const HalfT *tile_nhwc,
                                int total_channels, int mu_channels,
                                float *lat_accum_nchw, float *weight_accum,
                                int full_h, int full_w, int y0, int x0,
                                int tile_h, int tile_w, int feather_top,
                                int feather_bottom, int feather_left,
                                int feather_right);

// Finalize Wan2.1 accumulated mu [16, lat_h, lat_w] -> normalized latent:
//   out[c, y, x] = (accum[c, y, x] / weight[y, x] - WAN21_MEAN[c]) / WAN21_STD[c]
void finalize_wan_latent_f32(cudaStream_t stream, const float *lat_accum_nchw,
                             const float *weight_accum, float *latent_nchw_out,
                             int lat_h, int lat_w);

// Finalize FLUX.2 accumulated mu [32, 2*lat_h, 2*lat_w] -> 2x2 patchified &
// BatchNorm-normalized latent [128, lat_h, lat_w] FP32.
void finalize_flux2_latent_f32(cudaStream_t stream, const float *unp_accum_nchw,
                               const float *weight_accum, const float *bn_mean,
                               const float *bn_var, float bn_eps,
                               float *latent_nchw_out, int lat_h, int lat_w);

// 1-head spatial self-attention on NHWC HalfT [H*W, C] via cuBLAS + fused
// FP32 softmax. `qkv_buf` is [H*W, 3*C], `scores_buf` is [H*W, H*W].
template <typename HalfT>
void wan_mid_attention_nhwc(cublasHandle_t blas, cudaStream_t stream,
                            const HalfT *qkv_buf, HalfT *scores_buf,
                            HalfT *out_buf, int pixels, int channels);

// Accumulate a decoded RGB tile [tile_h, tile_w, 3] HalfT into full-image FP32
// accumulators with linear feathering on interior borders.
template <typename HalfT>
void accumulate_rgb_tile_f32(cudaStream_t stream, const HalfT *tile_rgb,
                             float *rgb_accum, float *weight_accum, int full_h,
                             int full_w, int y0, int x0, int tile_h, int tile_w,
                             int feather_top, int feather_bottom,
                             int feather_left, int feather_right);

// Finalize FP32 RGB accumulator -> uint8 RGB [H, W, 3] clamped to [0, 255].
void finalize_rgb_f32_to_u8(cudaStream_t stream, const float *rgb_accum,
                            const float *weight_accum, std::uint8_t *rgb_u8,
                            int pixels);

} // namespace mdit::gpu
