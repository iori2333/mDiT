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
  PER_HEAD = 1,
  PER_ELEMENT = 2,
};

// Reusable workspace for SM120 FP8-TC FlashAttention-2 prequantized KV.
struct AttentionWorkspace {
  std::uint8_t *k_fp8 = nullptr;   // [batch * num_kv_heads * padded_kv * 128]
  float *k_sc = nullptr;           // [batch * num_kv_heads * padded_kv]
  std::uint8_t *v_fp8_t = nullptr; // [batch * num_kv_heads * num_kv_tiles * 128 * 64]
  float *v_sc = nullptr;           // [batch * num_kv_heads * num_kv_tiles * 128]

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
  static std::size_t v_sc_bytes(int batch, int /*kv_tokens*/, int num_kv_heads) {
    // Per-KV-head per-channel FP8 V scale: [batch * num_kv_heads, 128] FP32.
    return static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(num_kv_heads) * 128U * sizeof(float);
  }
};

// Pre-quantize BF16 K and V into SM120 FA2 FP8 buffers (supports batch & GQA).
void prequant_kv_fp8(const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
                     const AttentionWorkspace &ws, int batch, int kv_tokens,
                     int num_kv_heads, cudaStream_t stream);

// Pre-quantize only BF16 V when K was already fused into ws.k_fp8 / ws.k_sc.
void prequant_v_fp8(const __nv_bfloat16 *v_bf16, const AttentionWorkspace &ws,
                    int batch, int kv_tokens, int num_kv_heads,
                    cudaStream_t stream);

// FlashAttention-2 (D=128) producing BF16 output [batch, q_tokens, num_heads, 128].
// If prequantized_kv == false, K/V are quantized from k_bf16/v_bf16 into ws first.
void flash_attention_d128_bf16(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

// FlashAttention-2 (D=128) with fused epilogue gate + NVFP4 quantization directly
// into QuantizedActivation buffers for the following W_o NVFP4 GEMM.
// Requires batch == 1 (or rows = batch * q_tokens packed consecutively).
void flash_attention_d128_nvfp4(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    std::uint8_t *out_packed, std::uint8_t *out_block_scales,
    float *out_row_scales, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream);

// Arch-specific hooks (defined in arch/sm120/flash_attention.cu).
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
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, std::uint8_t *out_packed,
    std::uint8_t *out_block_scales, float *out_row_scales,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, GateMode gate_mode, bool causal,
    bool fused_nvfp4_out, cudaStream_t stream);

} // namespace mdit::gpu
