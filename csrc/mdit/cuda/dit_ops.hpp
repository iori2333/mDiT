#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/buffer.hpp"
#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

// Quantized activation format (`ActFormat`) is declared in `cuda/arch_dispatch.hpp`.

struct QuantizedActView {
  void *data = nullptr;
  void *block_scales = nullptr;
  float *row_scales = nullptr;
  // True when `data` has at least `align_up(rows, 128)` rows allocated,
  // enabling unconditional 128-row-tile cp.async loads on SM86.
  bool row_padded_128 = false;
};

struct QuantizedActScratch {
  DeviceBuffer<std::byte> data;
  DeviceBuffer<std::byte> block_scales;
  DeviceBuffer<float> row_scales;
  bool row_padded_128 = false;

  QuantizedActView view() noexcept {
    return QuantizedActView{
        data.empty() ? nullptr : data.data(),
        block_scales.empty() ? nullptr : block_scales.data(),
        row_scales.empty() ? nullptr : row_scales.data(),
        row_padded_128,
    };
  }

  std::size_t allocated_bytes() const noexcept {
    return data.bytes() + block_scales.bytes() + row_scales.bytes();
  }
};

QuantizedActScratch allocate_act_scratch(DeviceId device, ActFormat format,
                                         int max_rows, int max_cols);

// Y[rows, out] = X[rows, in] @ W[out, in]^T + bias[out] (BF16, FP32 acc).
void bf16_linear(cublasHandle_t blas, cudaStream_t stream,
                 const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                 const __nv_bfloat16 *bias, __nv_bfloat16 *output, int rows,
                 int in_features, int out_features);

// Dynamic row-wise BF16 activation quantization into `out_act` (`cols % 16 == 0`).
void quantize_rows_bf16(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *input, QuantizedActView out_act,
                        int rows, int cols);

// Single-pass row-wise BF16 -> FP8 quantization using precomputed `out_act.row_scales`
// (`cols % 8 == 0`, e.g. emitted by a fused GEMM+SwiGLU epilogue).
void quantize_rows_fp8_prescaled(cudaStream_t stream,
                                 const __nv_bfloat16 *input,
                                 QuantizedActView out_act, int rows, int cols);

// Add 1.0F to zero-centered RMSNorm scale weights in-place: w[i] = 1.0 + w[i].
void add_one_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *w,
                          std::size_t count);

// Elementwise RMSNorm (weight optional, FP32 accumulation) -> BF16.
void rms_norm_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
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

// Single-pass residual + RMSNorm + AdaLN writing BOTH NVFP4 (for W4A4 layers)
// and FP8 (for W4A8 sensitive/LoRA layers) from shared memory.
void fused_residual_rmsnorm_adaln_quant_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *mod_scale, const __nv_bfloat16 *mod_shift,
    QuantizedActView out_nvfp4, QuantizedActView out_fp8, int rows,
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
void gated_residual_add_bf16(cudaStream_t stream, __nv_bfloat16 *x,
                             const __nv_bfloat16 *out,
                             const __nv_bfloat16 *gate, int rows,
                             int hidden_dim);

// Plain residual add: x[i] += out[i].
void residual_add_bf16(cudaStream_t stream, __nv_bfloat16 *x,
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

// Split-and-quantize a slice [split_begin .. split_begin + split_count) of
// [rows, total_splits * split_cols] BF16 into contiguous W4A8 buffers
// (`ActFormat::FP8` on SM89/SM120, `ActFormat::INT8` on SM86).
void split_quantize_rows_w4a8(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *src_bf16,
                              void *dst_data_base, float *dst_scales_base,
                              int rows, int total_splits, int split_begin,
                              int split_count, int split_cols);

// Split-and-quantize a slice [split_begin .. split_begin + split_count) of
// [rows, total_splits * split_cols] BF16 into contiguous NVFP4 buffers
// (`split_cols % 128 == 0`, k128-major block scales for SM120 W4A4).
void split_quantize_rows_nvfp4(cudaStream_t stream,
                               const __nv_bfloat16 *src_bf16,
                               std::uint8_t *dst_packed_base,
                               std::uint8_t *dst_blk_scales_base,
                               float *dst_row_scales_base, int rows,
                               int total_splits, int split_begin,
                               int split_count, int split_cols);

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
void rmsnorm_modulate_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *norm_weight,
                           const __nv_bfloat16 *scale,
                           const __nv_bfloat16 *shift, __nv_bfloat16 *out,
                           int rows, int hidden_dim, float eps);

// Elementwise GELU(approximate="tanh") in-place on BF16.
void gelu_tanh_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                            std::size_t count);

// Elementwise SiLU in-place on BF16.
void silu_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                       std::size_t count);

// Elementwise SiLU(gate) * up from concatenated [rows, 2*mlp_dim] -> [rows, mlp_dim] BF16.
void swiglu_concat_bf16(cudaStream_t stream, const __nv_bfloat16 *mlp_in,
                        __nv_bfloat16 *out, int rows, int mlp_dim);

// Elementwise SiLU(gate) * up from two separate [rows, mlp_dim] buffers -> [rows, mlp_dim] BF16.
void swiglu_split_bf16(cudaStream_t stream, const __nv_bfloat16 *gate,
                       const __nv_bfloat16 *up, __nv_bfloat16 *out, int rows,
                       int mlp_dim);

// Transpose [channels, h, w] FP32 -> [h * w, channels] BF16 and inverse.
void nchw_f32_to_nhwc_bf16(cudaStream_t stream, const float *in_nchw,
                           __nv_bfloat16 *out_nhwc, int channels, int h, int w);

void nhwc_bf16_to_nchw_f32(cudaStream_t stream, const __nv_bfloat16 *in_nhwc,
                           float *out_nchw, int channels, int h, int w);

// Unweighted LayerNorm + AdaLN ((1 + scale) * LN(x) + shift) -> BF16 with
// optional 2- or 3-span modulation:
//   row < split_row                   -> span A (scale_a, shift_a, prev_gate_a)
//   split_row <= row < split_row2     -> span B (scale_b, shift_b, prev_gate_b)
//   row >= split_row2 (if scale_c!=0) -> span C (scale_c, shift_c, prev_gate_c)
void layernorm_adaln_spans_bf16(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    __nv_bfloat16 *out_bf16, int rows, int hidden_dim, float eps,
    int split_row2 = -1, const __nv_bfloat16 *prev_gate_c = nullptr,
    const __nv_bfloat16 *scale_c = nullptr,
    const __nv_bfloat16 *shift_c = nullptr);

// Same as `layernorm_adaln_spans_bf16`, fused directly into dynamic activation
// quantization (`ActFormat::NVFP4`, `ActFormat::FP8`, or `ActFormat::INT8`).
void fused_layernorm_adaln_quant_spans(
    cudaStream_t stream, ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate_a,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *scale_a,
    const __nv_bfloat16 *shift_a, int split_row, const __nv_bfloat16 *scale_b,
    const __nv_bfloat16 *shift_b, QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row2 = -1,
    const __nv_bfloat16 *prev_gate_c = nullptr,
    const __nv_bfloat16 *scale_c = nullptr,
    const __nv_bfloat16 *shift_c = nullptr);

// Precompute FLUX.3 4D RoPE (cos, sin) [lat_h * lat_w + text_len, 64] FP32
// on GPU (axes [32,32,32,32], image first with row/col*image_rope_scale, then text on axis 3).
void build_flux3_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int lat_h, int lat_w, int text_len,
                             float theta, float image_rope_scale);

// Fill one 2D image/reference grid segment of FLUX.3 4D RoPE tables at offset:
//   coords = (0, row * image_rope_scale, col * image_rope_scale, l_index)
void build_flux3_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int lat_h, int lat_w,
                                    float l_index, float theta,
                                    float image_rope_scale);

// Fill text segment of FLUX.3 4D RoPE tables: coords = (0, 0, 0, tok_idx).
void build_flux3_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int text_len, float theta);

// Fill one 2D image/reference grid segment of Krea 2 3-axis RoPE tables:
//   coords = (index, row, col), axes [32, 48, 48].
void build_krea2_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int h_patches,
                                    int w_patches, float index, float theta);

// Fill text segment of Krea 2 3-axis RoPE tables: coords = (0, 0, 0) -> cos=1, sin=0.
void build_krea2_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int txt_len);

// Rectified Flow SDEdit initialization (ComfyUI CONST::noise_scaling):
//   latent[i] = sigma * noise[i] + (1.0F - sigma) * latent[i]
void flow_init_sdedit_f32(cudaStream_t stream, float *latent,
                          const float *noise, std::size_t count, float sigma);

// Device-parameterized flow-matching CFG Euler step reading `dt` from `d_dt_f32[0]`.
void flow_euler_cfg_step_ptr_f32(cudaStream_t stream, float *x,
                                 const float *v_cond, const float *v_uncond,
                                 std::size_t count, float cfg_scale,
                                 const float *d_dt_f32);

// Precompute 1D RoPE (cos, sin) [seq_len, head_dim/2] FP32 with right-padding
// mapped to position 1 for `tok >= valid_len` (Flux3 Qwen3-VL convention).
void build_1d_rope_tables_padded(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int seq_len, int valid_len,
                                 int head_dim, float theta);

// Sinusoidal timestep embedding reading scalar `timestep` (already scaled by 1000)
// from device memory (`d_timestep_f32[0]`) for static parameterized CUDA Graph reuse.
void flux_timestep_embed_ptr_bf16(cudaStream_t stream,
                                  const float *d_timestep_f32,
                                  __nv_bfloat16 *out_bf16, int dim);

// Device-parameterized flow-matching Euler step reading `dt` from `d_dt_f32[0]`.
void flow_euler_step_ptr_f32(cudaStream_t stream, float *x,
                             const float *model_out, std::size_t count,
                             const float *d_dt_f32);

// Broadcast vector add: out[c] = a[c] + b[c] (for `tvec + block.mod.lin`).
void vec_add_bf16(cudaStream_t stream, const __nv_bfloat16 *a,
                  const __nv_bfloat16 *b, __nv_bfloat16 *out,
                  std::size_t count);

// Weighted sum along axis 1: out[b, d] = sum_{k=0..n-1} x[b, k, d] * w[k].
void weighted_sum_axis1_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                             const __nv_bfloat16 *weights, __nv_bfloat16 *out,
                             int batch, int n, int dim);

// Krea 2 patchify [16, H, W] (NCHW FP32/BF16) -> [H/2 * W/2, 64] BF16,
// and unpatchify [H/2 * W/2, 64] BF16 -> [16, H, W] FP32.
void krea2_patchify_f32_to_bf16(cudaStream_t stream, const float *latent_nchw,
                                __nv_bfloat16 *tokens_bf16, int h, int w);

void krea2_unpatchify_bf16_to_f32(cudaStream_t stream,
                                  const __nv_bfloat16 *tokens_bf16,
                                  float *out_nchw, int h, int w);

// Flow-matching Euler step (in FP32 latent space):
// x[i] += (sigma_next - sigma) * v[i]  (or x0 formulation; ComfyUI FLUX/Krea2:
// denoised = x - sigma * model_out; d = (x - denoised)/sigma = model_out;
// x_next = x + (sigma_next - sigma) * model_out).
void flow_euler_step_f32(cudaStream_t stream, float *x, const float *model_out,
                         std::size_t count, float dt);

// Flow-matching CFG Euler step in FP32:
//   v = v_uncond + cfg_scale * (v_cond - v_uncond); x[i] += dt * v.
void flow_euler_cfg_step_f32(cudaStream_t stream, float *x,
                             const float *v_cond, const float *v_uncond,
                             std::size_t count, float cfg_scale, float dt);

// Deterministic Philox4x32-10 normal noise N(0, 1) -> FP32 [count].
void fill_seeded_normal_f32(cudaStream_t stream, float *output,
                            std::size_t count, std::uint64_t seed);

// Precompute Krea 2 3-axis RoPE (cos, sin) [total_tokens, 64] FP32 on GPU.
void build_krea2_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int txt_len, int h_patches,
                             int w_patches, float theta);

// Precompute 1D RoPE (cos, sin) [seq_len, 64] FP32 on GPU (for Qwen3-VL).
void build_1d_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                          int seq_len, int head_dim, float theta);

// Krea 2 sinusoidal timestep embedding (FLUX convention: cos then sin, max_period=10000).
void krea2_timestep_embed_bf16(cudaStream_t stream, float timestep,
                               __nv_bfloat16 *out_bf16, int dim);

// Precompute MOSS-Image 4D centered RoPE (cos, sin) [lat_h*lat_w + text_len, 64] FP32
// (axes [32,32,32,32] -> (r, f, h, w), image centered on h/w at f=text_len, text at f=0..text_len-1).
void build_moss_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len,
                            float theta = 10000.0F);

// Precompute MOSS-Image 4D centered RoPE segment for a single reference image
// [rh*rw, 64] FP32: coords = (r_index, 0, y - (rh-1)/2, x - (rw-1)/2).
void build_moss_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta = 10000.0F);

// Fused QKV split [tokens, 3*H] -> q[tokens, H], k[tokens, H], v[tokens, H]
// with per-head RMSNorm (head_dim=128) + SPLIT_HALF RoPE applied to Q and K.
void split_qkv_rmsnorm_rope_128_bf16(
    cudaStream_t stream, const __nv_bfloat16 *qkv_in,
    const __nv_bfloat16 *q_norm_w, const __nv_bfloat16 *k_norm_w,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    float eps);

// Elementwise SiTU activation on two separate [rows, ffn_dim] BF16 buffers:
//   out = (4 * tanh(gate / 4) * sigmoid(gate)) * (25 * tanh(hidden / 25))
void situ_split_bf16(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim);

// VP ER-SDE-Solver-3 step with fused CONST denoised + CFG velocity combination.
void er_sde_cfg_step_f32(cudaStream_t stream, float *x, const float *v_cond,
                         const float *v_uncond, float *old_denoised,
                         float *old_denoised_d, const float *noise,
                         std::size_t count, float sigma, float cfg_scale,
                         bool is_final, int stage_used, float c_x, float c_d0,
                         float c_d1, float inv_dl1, float c_d2,
                         float inv_dl2_half, float c_noise);

} // namespace mdit::gpu
