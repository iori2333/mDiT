#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/quant/act.hpp"
#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// Y[rows, out] = X[rows, in] @ W[out, in]^T + bias[out] (BF16, FP32 acc).
void bf16_linear(cublasHandle_t blas, cudaStream_t stream,
                 const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                 const __nv_bfloat16 *bias, __nv_bfloat16 *output, int rows,
                 int in_features, int out_features);

// Y[rows, out] += X[rows, in] @ W[out, in]^T (BF16, FP32 acc).
void bf16_linear_add(cublasHandle_t blas, cudaStream_t stream,
                     const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                     __nv_bfloat16 *output, int rows, int in_features,
                     int out_features);

// Arch-specific fallback for architectures without native BF16 TC (e.g. SM75).
template <GpuArch ARCH>
void bf16_linear_fallback_arch(cudaStream_t stream, const __nv_bfloat16 *input,
                               const __nv_bfloat16 *weights,
                               const __nv_bfloat16 *bias, __nv_bfloat16 *output,
                               int rows, int in_features, int out_features,
                               bool accumulate);

// Add 1.0F to zero-centered RMSNorm scale weights in-place: w[i] = 1.0 + w[i].
void add_one_inplace(cudaStream_t stream, __nv_bfloat16 *w,
                          std::size_t count);

// Elementwise RMSNorm (weight optional, FP32 accumulation) -> BF16.
void rms_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                   const __nv_bfloat16 *weight, __nv_bfloat16 *out, int rows,
                   int cols, float eps);

// Fused (optional gated residual add: x += residual * prev_gate) +
// weighted RMSNorm (eps) + AdaLN ((1 + scale) * norm + shift) +
// dynamic activation quantization into `out_act` (NVFP4 or FP8).
// `mod6`: [6 * hidden_dim] BF16 containing {prescale, preshift, pregate,
// postscale, postshift, postgate} (already combined `tvec + block.lin`).
void fused_residual_rmsnorm_adaln_quant(
    cudaStream_t stream, ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate,
    const __nv_bfloat16 *norm_weight, const __nv_bfloat16 *mod_scale,
    const __nv_bfloat16 *mod_shift, QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row = -1,
    const __nv_bfloat16 *prev_gate_b = nullptr,
    const __nv_bfloat16 *mod_scale_b = nullptr,
    const __nv_bfloat16 *mod_shift_b = nullptr);

// Weighted RMSNorm + dynamic activation quantization (for Qwen3-VL / TextFusion).
void fused_rmsnorm_quant(cudaStream_t stream, ActFormat format,
                         const __nv_bfloat16 *x,
                         const __nv_bfloat16 *norm_weight,
                         QuantizedActView out_act, int rows, int hidden_dim,
                         float eps);

// Fused gated residual add: x[r, c] += out[r, c] * gate[c].
void gated_residual_add(cudaStream_t stream, __nv_bfloat16 *x,
                             const __nv_bfloat16 *out,
                             const __nv_bfloat16 *gate, int rows,
                             int hidden_dim);

// Plain residual add: x[i] += out[i].
void residual_add(cudaStream_t stream, __nv_bfloat16 *x,
                       const __nv_bfloat16 *out, std::size_t count);

// SwiGLU (silu(gate) * up) on concatenated [rows, 2 * mlp_dim] (layout:
// row r has gate[0..mlp_dim-1] followed by up[0..mlp_dim-1]) directly quantized
// into `out_act` (`ActFormat::NVFP4` or `ActFormat::FP8`).
void fused_swiglu_quant(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *gate_up, QuantizedActView out_act,
                        int rows, int mlp_dim);

// SwiGLU (silu(gate) * up) on two separate contiguous [rows, mlp_dim] buffers
// directly quantized into `out_act` (`ActFormat::NVFP4` or `ActFormat::FP8`).
void fused_swiglu_quant_split(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *gate,
                              const __nv_bfloat16 *up, QuantizedActView out_act,
                              int rows, int mlp_dim);

// Per-head QK RMSNorm (head_dim=128) + optional Interleaved 3-axis RoPE
// (cos/sin [tokens, 64] FP32) or Split-Half 1D RoPE (cos/sin [tokens, 64] FP32).
enum class RopeLayout : std::uint8_t {
  NONE,
  INTERLEAVED, // Krea 2 / Flux: pairs (2i, 2i+1)
  SPLIT_HALF,  // Qwen3-VL / Llama: pairs (i, i + D/2)
};

void per_head_rmsnorm_rope_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                                   const __nv_bfloat16 *weight,
                                   const float *rope_cos, const float *rope_sin,
                                   int tokens, int num_heads, int head_dim,
                                   float eps, RopeLayout layout);

// Single-pass per-head RMSNorm + RoPE directly into SM120 FA2 FP8 K layout:
// `k_fp8` [num_kv_heads, padded_kv, 128] and `k_sc` [num_kv_heads, padded_kv].
void per_head_rmsnorm_rope_to_fp8_k(cudaStream_t stream,
                                    const __nv_bfloat16 *k_bf16,
                                    const __nv_bfloat16 *weight,
                                    const float *rope_cos,
                                    const float *rope_sin, std::uint8_t *k_fp8,
                                    float *k_sc, int tokens, int num_kv_heads,
                                    int head_dim, float eps, RopeLayout layout);

// Krea 2 LastLayer norm+modulation: y = (1 + scale) * rmsnorm(x, w) + shift.
void rmsnorm_modulate(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *norm_weight,
                           const __nv_bfloat16 *scale,
                           const __nv_bfloat16 *shift, __nv_bfloat16 *out,
                           int rows, int hidden_dim, float eps);

// Elementwise GELU(approximate="tanh") in-place on BF16.
void gelu_tanh_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                            std::size_t count);

// Elementwise SiLU in-place on BF16.
void silu_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                       std::size_t count);

// Elementwise SiLU(gate) * up from concatenated [rows, 2*mlp_dim] -> [rows, mlp_dim] BF16.
void swiglu_concat(cudaStream_t stream, const __nv_bfloat16 *mlp_in,
                        __nv_bfloat16 *out, int rows, int mlp_dim);

// Elementwise SiLU(gate) * up from two separate [rows, mlp_dim] buffers -> [rows, mlp_dim] BF16.
void swiglu_split(cudaStream_t stream, const __nv_bfloat16 *gate,
                       const __nv_bfloat16 *up, __nv_bfloat16 *out, int rows,
                       int mlp_dim);

// Transpose [channels, h, w] FP32 -> [h * w, channels] BF16 and inverse.
void nchw_to_nhwc(cudaStream_t stream, const float *in_nchw,
                           __nv_bfloat16 *out_nhwc, int channels, int h, int w);

void nhwc_to_nchw(cudaStream_t stream, const __nv_bfloat16 *in_nhwc,
                           float *out_nchw, int channels, int h, int w);

// Broadcast vector add: out[c] = a[c] + b[c] (for `tvec + block.mod.lin`).
void vec_add(cudaStream_t stream, const __nv_bfloat16 *a,
                  const __nv_bfloat16 *b, __nv_bfloat16 *out,
                  std::size_t count);

// Precompute 1D RoPE (cos, sin) [seq_len, head_dim/2] FP32 on GPU.
void build_1d_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                          int seq_len, int head_dim, float theta);

// Precompute 1D RoPE (cos, sin) [seq_len, head_dim/2] FP32 with right-padding
// mapped to position 1 for `tok >= valid_len` (Flux3 Qwen3-VL convention).
void build_1d_rope_tables_padded(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int seq_len, int valid_len,
                                 int head_dim, float theta);

// Sinusoidal timestep embedding ([cos(phase), sin(phase)], max_period=10000)
// taking a pre-scaled scalar `timestep_scaled` (e.g. sigma * 1000).
void sinusoidal_timestep_embed(cudaStream_t stream, float timestep_scaled,
                                    __nv_bfloat16 *out_bf16, int dim);

// Device-parameterized sinusoidal timestep embedding reading pre-scaled scalar
// from `d_timestep_scaled_f32[0]` for static CUDA Graph reuse.
void sinusoidal_timestep_embed_ptr(cudaStream_t stream,
                                        const float *d_timestep_scaled_f32,
                                        __nv_bfloat16 *out_bf16, int dim);

} // namespace mdit::gpu
