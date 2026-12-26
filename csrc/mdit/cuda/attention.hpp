#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/nvfp4_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mdit::gpu {

enum class GateMode : int {
  NONE = 0,
  PER_ELEMENT = 1,
};

// Reusable workspace for arch-dispatched FlashAttention-2 KV storage:
// - SM89/SM120: FP8 K [B, H_kv, padded_kv, 128] + FP8 V_t + V_sc[B*H_kv, 128]
// - SM86:       INT8 K/V_t + packed [V_sc | K_mean | V_mean] in `v_sc` (3x128)
struct AttentionWorkspace {
  std::uint8_t *k_fp8 = nullptr;   // [batch * num_kv_heads * padded_kv * 128]
  float *k_sc = nullptr;           // [batch * num_kv_heads * num_kv_tiles]
  std::uint8_t *v_fp8_t = nullptr; // [batch * num_kv_heads * num_kv_tiles * 128 * 64]
  float *v_sc = nullptr;           // SM89/120: [B*H_kv, 128]; SM86: [3, B*H_kv, 128]

  static std::size_t k_fp8_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t padded_kv =
        static_cast<std::size_t>((kv_tokens + 63) / 64) * 64U;
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * padded_kv * 128U;
  }
  static std::size_t k_sc_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t tiles = static_cast<std::size_t>((kv_tokens + 63) / 64);
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * tiles * sizeof(float);
  }
  static std::size_t v_fp8_t_bytes(int batch, int kv_tokens, int num_kv_heads) {
    const std::size_t tiles = static_cast<std::size_t>((kv_tokens + 63) / 64);
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * tiles * 128U * 64U;
  }
  static std::size_t v_sc_bytes(int batch, int /*kv_tokens*/, int num_kv_heads,
                                GpuArch arch = GpuArch::SM120) {
    // SM89/SM120: per-KV-head per-channel V_sc [B*H_kv, 128].
    // SM86 SageAttention: packs V_sc + K_mean + V_mean (3x [B*H_kv, 128]).
    const std::size_t vecs = (arch == GpuArch::SM86) ? 3U : 1U;
    return vecs * static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * 128U * sizeof(float);
  }
};

// Pre-quantize only BF16 V when K was already fused into ws.k_fp8 / ws.k_sc.
void prequant_v_fp8(const __nv_bfloat16 *v_bf16, const AttentionWorkspace &ws,
                    int batch, int kv_tokens, int num_kv_heads,
                    cudaStream_t stream);

// FlashAttention-2 (D=128) producing BF16 output [batch, q_tokens, num_heads, 128].
// On SM89/SM120: if prequantized_kv == false, K/V are FP8-quantized into ws first.
// On SM86: if prequantized_kv == false and kv_tokens < 256, runs exact BF16->FP32
// FA2 directly on k_bf16/v_bf16; otherwise runs Full-INT8 SageAttention via ws.
void flash_attention_d128_bf16(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

// Arch-specific hooks (defined in arch/sm{86,89,120}/flash_attention.cu).
template <GpuArch Arch>
void prequant_kv_fp8_arch(const __nv_bfloat16 *k_bf16,
                          const __nv_bfloat16 *v_bf16,
                          const AttentionWorkspace &ws, int batch,
                          int kv_tokens, int num_kv_heads, cudaStream_t stream);

template <GpuArch Arch>
void prequant_v_fp8_arch(const __nv_bfloat16 *v_bf16,
                         const AttentionWorkspace &ws, int batch, int kv_tokens,
                         int num_kv_heads, cudaStream_t stream);

template <GpuArch Arch>
void flash_attention_d128_arch(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

// SM86 fused non-causal D=128 DiT self-attention (interleaved RoPE, kv >= 256):
// Fuses K RMSNorm+RoPE into SageAttention KV-stats (eliminating separate K RoPE
// + global K re-read) and fuses Q RMSNorm+RoPE into SageAttention Q prolog
// (eliminating separate Q RoPE + global Q write & re-read).
#if defined(MDIT_HAS_SM86) && MDIT_HAS_SM86
void flash_attention_d128_rope_sm86(
    const __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, GateMode gate_mode, cudaStream_t stream);
#else
inline void flash_attention_d128_rope_sm86(
    const __nv_bfloat16 *, __nv_bfloat16 *, const __nv_bfloat16 *,
    const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *,
    float, const __nv_bfloat16 *, __nv_bfloat16 *, const AttentionWorkspace &,
    int, int, int, int, int, GateMode, cudaStream_t) {}
#endif

// SM89 fused non-causal D=128 DiT self-attention (interleaved RoPE, prequantized KV):
// Fuses per-head Q RMSNorm + Interleaved RoPE directly into the SM89 FA2 Q prolog,
// eliminating the standalone `per_head_rmsnorm_rope_128_kernel` launch and global
// BF16 Q write/re-read round-trip.
#if defined(MDIT_HAS_SM89) && MDIT_HAS_SM89
void flash_attention_d128_rope_sm89(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *q_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, GateMode gate_mode, cudaStream_t stream);
#else
inline void flash_attention_d128_rope_sm89(
    const __nv_bfloat16 *, const __nv_bfloat16 *, const float *, const float *,
    float, const __nv_bfloat16 *, __nv_bfloat16 *, const AttentionWorkspace &,
    int, int, int, int, int, GateMode, cudaStream_t) {}
#endif

} // namespace mdit::gpu
