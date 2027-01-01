#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mdit::gpu {

// ============================================================================
// ConvRot (groupsize=256 normalized regular Hadamard H_256 = H_4^{\otimes 4}/16)
// + dynamic row-wise INT8 quantization & W8A8-INT8 Tensor Core GEMM (SM80+).
// ============================================================================

// Host-side CPU ConvRot256 in-place (for CPU-mmap INT8 embed_tokens lookup).
// `cols` must be a positive multiple of 256.
void convrot256_host_inplace(float *data, int rows, int cols);

// Standalone ConvRot256 + per-row dynamic INT8 quantization on BF16 [rows, cols].
// `cols` must be a positive multiple of 256 (<= 16384).
// If `padded_rows > rows`, rows [rows..padded_rows) are zero-filled.
void convrot256_quant_rows(cudaStream_t stream, const __nv_bfloat16 *x_bf16,
                              std::int8_t *out_i8, float *out_row_scales,
                              int rows, int cols, int padded_rows);

// Fused standard weighted RMSNorm (norm_w * rmsnorm(x)) + ConvRot256 +
// row-wise INT8 quantization (used by MiniMax H3 Video VAE / Sol-H3-VAE).
void fused_rmsnorm_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows);

// Fused weighted RMSNorm + AdaLN + ConvRot256 + row-wise INT8 quantization:
//   h = RMSNorm(x, norm_w, eps) * (1 + mod_scale) + mod_shift
//   out_i8, out_row_scales = quant_rowwise_i8(ConvRot256(h))
// Used by MOSSImage DiT blocks (standard RMSNorm, no +1 on norm_w).
void fused_rmsnorm_adaln_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_scale,
    const __nv_bfloat16 *mod_shift, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows);

// Fused SiTU activation on concatenated [rows, 2 * ffn_dim] ([hidden | gate])
// + ConvRot256 + row-wise INT8 quantization:
//   h = (4 * tanh(gate/4) * sigmoid(gate)) * (25 * tanh(hidden/25))
//   out_i8, out_row_scales = quant_rowwise_i8(ConvRot256(h))
void fused_situ_convrot256_quant(cudaStream_t stream,
                                    const __nv_bfloat16 *up_gate_bf16,
                                    std::int8_t *out_i8, float *out_row_scales,
                                    int rows, int ffn_dim, int padded_rows);

// Fused zero-centered RMSNorm ((1 + norm_w) * rmsnorm(x)) + ConvRot256 +
// row-wise INT8 quantization (used by Qwen3.5-9B).
void fused_rmsnorm_add1_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows);

// Fused split SwiGLU (silu(gate) * up) + ConvRot256 + row-wise INT8 quant
// (used by Qwen3.5-9B MLP down_proj).
void fused_swiglu_split_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *gate_bf16,
    const __nv_bfloat16 *up_bf16, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, int padded_rows);

// Fused concatenated SwiGLU (silu(gate) * up on [rows, 2*ffn_dim] [gate | up])
// + ConvRot256 + row-wise INT8 quant (used by MiniMax H3 DiT & Video VAE).
void fused_swiglu_concat_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *gate_up_bf16,
    std::int8_t *out_i8, float *out_row_scales, int rows, int ffn_dim,
    int padded_rows);

// Decode ComfyUI `asym_w4a8_int8` (group_size=16, 16-entry FP32 codebook,
// F8_E4M3 s_rel [N, K/16], nibble-packed int8 qdata [N, K/2]) -> INT8 [N, K].
void unpack_w4a8_asym_to_i8(cudaStream_t stream, const std::int8_t *qdata,
                            const std::uint8_t *s_rel_fp8,
                            const float *codebook16, std::int8_t *out_i8, int n,
                            int k);

// Fused multi-segment weighted RMSNorm + AdaLN + ConvRot256 + row-wise INT8 quant
// (MiniMax H3 DiT, `cols == 5376`). Segment index per global row `g = row_offset + r`:
//   if `row_mod_ids != nullptr`, `seg = row_mod_ids[g]` (0..4);
//   else `seg = (g < seg1) ? 0 : ((g < seg2) ? 1 : 2)`.
void fused_rmsnorm_adaln_3seg_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_5seg,
    std::int8_t *out_i8, float *out_row_scales, int rows, int cols, float eps,
    int seg1, int seg2, int sub_offset, int row_offset, int padded_rows,
    const std::uint8_t *row_mod_ids = nullptr);

// W8A8-INT8 Tensor Core GEMM with fused multi-segment gated residual add
// (MiniMax H3 DiT out_proj / fc2, `residual_io` updated in-place):
//   residual_io[r, c] += gemm_val * mod_5seg[seg * 6 * n + gate_offset + c]
void int8_gemm_3seg_gated_residual(
    cudaStream_t stream, const std::int8_t *a_i8, const float *a_scales,
    const std::int8_t *w_i8, const float *w_scales, __nv_bfloat16 *residual_io,
    const __nv_bfloat16 *mod_5seg, int seg1, int seg2, int gate_offset,
    int row_offset, int m, int n, int k,
    const std::uint8_t *row_mod_ids = nullptr);

// Three projections of the same quantized input, with separate outputs.
struct Int8Projection {
  const std::int8_t *weight;
  const float *scales;
  __nv_bfloat16 *out;
};

void int8_qkv(cudaStream_t stream, const std::int8_t *input,
              const float *scales, const Int8Projection (&qkv)[3], int m,
              int n, int k);

// [gate | up] -> BF16-rounded SwiGLU -> ConvRot256, width 12288.
void quant_swiglu_bf16_12288(cudaStream_t stream, const __nv_bfloat16 *gate_up,
                             std::int8_t *out, float *scales, int rows,
                             int padded_rows);

// W8A8-INT8 Tensor Core GEMM (m16n8k32.s8.s8.s32, SM80+):
//   out_bf16[m, n] = (A_i8[m,:] . W_i8[n,:]) * (a_scales[m] * w_scales[n])
//                    + (bias ? bias[n] : 0)
// If `residual != nullptr`:
//   out_bf16[m, n] = residual[m, n] + (res_gate ? res_gate[n] : 1) * val
// Supports in-place `out_bf16 == residual`.
// Requirements: K % 64 == 0, N % 16 == 0, A_i8 has at least padded rows.
void int8_gemm(cudaStream_t stream, const std::int8_t *a_i8,
                    const float *a_scales, const std::int8_t *w_i8,
                    const float *w_scales, const __nv_bfloat16 *bias,
                    const __nv_bfloat16 *residual,
                    const __nv_bfloat16 *res_gate, __nv_bfloat16 *out_bf16,
                    int m, int n, int k);

} // namespace mdit::gpu
