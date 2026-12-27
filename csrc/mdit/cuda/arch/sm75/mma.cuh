#pragma once

#include "cuda/mma_sm80.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace mdit::gpu::sm75 {

// SM 75 (Turing) signed INT8 Tensor Core MMA (INT32 accumulate):
// D[8x8] = A[8x16] * B[16x8] + C[8x8].
__device__ __forceinline__ void mma_m8n8k16_s8_s32(std::int32_t &d0,
                                                   std::int32_t &d1,
                                                   std::uint32_t a0,
                                                   std::uint32_t b0) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
               "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a0), "r"(b0));
}

// SM 75 (Turing) unsigned-A x signed-B INT8 Tensor Core MMA (INT32 accumulate):
// D[8x8] = A_u8[8x16] * B_s8[16x8] + C[8x8] (used by SageAttention P@V).
__device__ __forceinline__ void mma_m8n8k16_u8_s8_s32(std::int32_t &d0,
                                                      std::int32_t &d1,
                                                      std::uint32_t a0,
                                                      std::uint32_t b0) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
               "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a0), "r"(b0));
}

// Composite m16n8k32 signed INT8 MMA built from 4x m8n8k16 with identical
// ldmatrix.x4 fragment & accumulator register layout as SM80+ m16n8k32.
__device__ __forceinline__ void
mma_m16n8k32_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                    std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                    std::uint32_t b1) {
  mma_m8n8k16_s8_s32(d0, d1, a0, b0);
  mma_m8n8k16_s8_s32(d2, d3, a1, b0);
  mma_m8n8k16_s8_s32(d0, d1, a2, b1);
  mma_m8n8k16_s8_s32(d2, d3, a3, b1);
}

// Composite m16n8k32 unsigned-A x signed-B INT8 MMA built from 4x m8n8k16.
__device__ __forceinline__ void
mma_m16n8k32_u8_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                       std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                       std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                       std::uint32_t b1) {
  mma_m8n8k16_u8_s8_s32(d0, d1, a0, b0);
  mma_m8n8k16_u8_s8_s32(d2, d3, a1, b0);
  mma_m8n8k16_u8_s8_s32(d0, d1, a2, b1);
  mma_m8n8k16_u8_s8_s32(d2, d3, a3, b1);
}

// SM 75 (Turing) FP16 Tensor Core MMA (FP32 accumulate):
// D[16x8] = A[16x8] * B[8x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k8_f16_f32(float &d0, float &d1, float &d2, float &d3,
                    std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(b0));
}

// Composite m16n8k16 FP16->FP32 MMA built from 2x m16n8k8 with identical
// ldmatrix.x4 fragment & accumulator register layout as SM80+ m16n8k16.
__device__ __forceinline__ void
mma_m16n8k16_f16_f32(float &d0, float &d1, float &d2, float &d3,
                     std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                     std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, b0);
  mma_m16n8k8_f16_f32(d0, d1, d2, d3, a2, a3, b1);
}

// Bit-exact signed FP8 E4M3x2 -> FP16x2 scaled by 2^(-8). All 254 finite E4M3
// encodings (including +/-0.0 and subnormals) map directly to exact IEEE FP16
// values with pure bit ops (zero FP32 round-trip; epilogue multiplies by
// `w_scale * 256.0F` once).
__device__ __forceinline__ std::uint32_t
decode_e4m3_pair_to_f16x2_x2m8(std::uint16_t pair2) {
  const std::uint32_t b0 = static_cast<std::uint32_t>(pair2 & 0xFFU);
  const std::uint32_t b1 = static_cast<std::uint32_t>(pair2 >> 8);
  const std::uint32_t h0 = ((b0 & 0x80U) << 8) | ((b0 & 0x7FU) << 7);
  const std::uint32_t h1 = ((b1 & 0x80U) << 8) | ((b1 & 0x7FU) << 7);
  return h0 | (h1 << 16);
}

// Saturating BF16x2 -> FP16x2 conversion (clamped to +/-65504 to avoid +/-Inf).
__device__ __forceinline__ std::uint32_t
bf16x2_to_f16x2_sat(std::uint32_t bf2_bits) {
  const float2 f2 = __bfloat1622float2(
      *reinterpret_cast<const __nv_bfloat162 *>(&bf2_bits));
  const float a = fminf(65504.0F, fmaxf(-65504.0F, f2.x));
  const float b = fminf(65504.0F, fmaxf(-65504.0F, f2.y));
  const __half2 h2 = __floats2half2_rn(a, b);
  return *reinterpret_cast<const std::uint32_t *>(&h2);
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_sat(uint4 bf8) {
  return make_uint4(bf16x2_to_f16x2_sat(bf8.x), bf16x2_to_f16x2_sat(bf8.y),
                    bf16x2_to_f16x2_sat(bf8.z), bf16x2_to_f16x2_sat(bf8.w));
}

__device__ __forceinline__ uint4 ldg_128_pred(const void *ptr, bool in_bounds) {
  return in_bounds ? __ldg(reinterpret_cast<const uint4 *>(ptr))
                   : make_uint4(0U, 0U, 0U, 0U);
}

__device__ __forceinline__ void sts_128_addr(std::uint32_t smem_addr,
                                             uint4 val) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "r"(smem_addr), "r"(val.x), "r"(val.y), "r"(val.z),
                 "r"(val.w));
}

} // namespace mdit::gpu::sm75
