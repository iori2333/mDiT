#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace mdit::gpu {

// Qwen3.5-9B zero-centered RMSNorm: out = rmsnorm(x, eps) * (1 + weight).
void qwen35_rmsnorm_add1_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                              const __nv_bfloat16 *weight, __nv_bfloat16 *out,
                              int rows, int cols, float eps);

// Qwen3.5 GatedDeltaNet causal depthwise Conv1d (kernel_size=4) + SiLU.
// `in_qkv`:  [seq_len, conv_dim] BF16
// `weight`:  [conv_dim, 4] BF16 (PyTorch Conv1d [conv_dim, 1, 4], w[0] is t-3, w[3] is t)
// `out_qkv`: [seq_len, conv_dim] BF16
void qwen35_causal_conv1d_silu_bf16(cudaStream_t stream,
                                    const __nv_bfloat16 *in_qkv,
                                    const __nv_bfloat16 *weight,
                                    __nv_bfloat16 *out_qkv, int seq_len,
                                    int conv_dim);

// Qwen3.5 GatedDeltaNet exact recurrent prefill + fused RMSNormGated:
//   qkv_conv: [seq_len, 2*num_k_heads*D + num_v_heads*D] BF16 (post conv1d+silu)
//   a_in, b_in: [seq_len, num_v_heads] BF16
//   A_log: [num_v_heads] FP32, dt_bias: [num_v_heads] BF16
//   z_gate: [seq_len, num_v_heads * D] BF16
//   norm_w: [D] FP32 (standard RMSNorm weight, NOT +1)
//   out: [seq_len, num_v_heads * D] BF16
// Supports num_k_heads=16, num_v_heads=32, D=128.
void qwen35_gated_delta_rule_bf16(
    cudaStream_t stream, const __nv_bfloat16 *qkv_conv,
    const __nv_bfloat16 *a_in, const __nv_bfloat16 *b_in, const float *a_log,
    const __nv_bfloat16 *dt_bias, const __nv_bfloat16 *z_gate,
    const float *norm_w, __nv_bfloat16 *out, int seq_len, int num_k_heads,
    int num_v_heads, int head_dim, float eps,
    float *workspace_f32 = nullptr);

// Qwen3.5 GatedAttention (head_dim=256, partial split-half RoPE rotary_dim=64,
// GQA 16:4, zero-centered QK RMSNorm (1+w), causal mask, output * sigmoid(gate)):
//   qg: [seq_len, num_heads * 2 * head_dim] BF16 (per head: [q(256), gate(256)])
//   k:  [seq_len, num_kv_heads * head_dim] BF16 (overwritten in-place with normed+RoPE K)
//   v:  [seq_len, num_kv_heads * head_dim] BF16
//   q_norm, k_norm: [head_dim] BF16 (zero-centered -> 1 + w)
//   rope_cos, rope_sin: [seq_len, rotary_dim/2] FP32
//   out: [seq_len, num_heads * head_dim] BF16
void qwen35_gated_attention_d256_bf16(
    cudaStream_t stream, __nv_bfloat16 *qg, __nv_bfloat16 *k,
    const __nv_bfloat16 *v, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    __nv_bfloat16 *out, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, float eps);

} // namespace mdit::gpu
