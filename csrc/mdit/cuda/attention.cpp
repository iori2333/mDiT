#include "cuda/attention.hpp"
#include "cuda/runtime.hpp"

#include <stdexcept>

namespace mdit::gpu {

void prequant_kv_fp8(const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
                     const AttentionWorkspace &ws, int batch, int kv_tokens,
                     int num_kv_heads, cudaStream_t stream) {
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    prequant_kv_fp8_arch<Arch>(k_bf16, v_bf16, ws, batch, kv_tokens,
                               num_kv_heads, stream);
  });
}

void prequant_v_fp8(const __nv_bfloat16 *v_bf16, const AttentionWorkspace &ws,
                    int batch, int kv_tokens, int num_kv_heads,
                    cudaStream_t stream) {
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    prequant_v_fp8_arch<Arch>(v_bf16, ws, batch, kv_tokens, num_kv_heads,
                              stream);
  });
}

void flash_attention_d128_bf16(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument(
        "flash_attention_d128_bf16: num_heads must be a positive multiple of "
        "num_kv_heads");
  }
  if (!prequantized_kv) {
    prequant_kv_fp8(k_bf16, v_bf16, ws, batch, kv_tokens, num_kv_heads, stream);
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    flash_attention_d128_arch<Arch>(
        q_bf16, gate_logits, out_bf16, nullptr, nullptr, nullptr, ws, batch,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gate_mode, causal,
        /*fused_nvfp4_out=*/false, stream);
  });
}

void flash_attention_d128_nvfp4(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    std::uint8_t *out_packed, std::uint8_t *out_block_scales,
    float *out_row_scales, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0) {
    throw std::invalid_argument(
        "flash_attention_d128_nvfp4: num_heads must be a positive multiple of "
        "num_kv_heads");
  }
  if (!prequantized_kv) {
    prequant_kv_fp8(k_bf16, v_bf16, ws, batch, kv_tokens, num_kv_heads, stream);
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch Arch>() {
    flash_attention_d128_arch<Arch>(
        q_bf16, gate_logits, nullptr, out_packed, out_block_scales,
        out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads, num_kv_heads,
        gate_mode, causal, /*fused_nvfp4_out=*/true, stream);
  });
}

} // namespace mdit::gpu
