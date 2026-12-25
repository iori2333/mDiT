#pragma once

#include "cuda/mma_sm80.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace mdit::gpu {

// SM 80+ signed INT8 Tensor Core MMA (INT32 accumulate):
// D[16x8] = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                    std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                    std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// SM 80+ unsigned-A x signed-B INT8 Tensor Core MMA (INT32 accumulate):
// D[16x8] = A_u8[16x32] * B_s8[32x8] + C[16x8] (used by SM86 SageAttention P@V).
__device__ __forceinline__ void
mma_m16n8k32_u8_s8_s32(std::int32_t &d0, std::int32_t &d1, std::int32_t &d2,
                       std::int32_t &d3, std::uint32_t a0, std::uint32_t a1,
                       std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                       std::uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Bit-exact signed FP8 E4M3x2 -> BF16x2 scaled by 2^(-8) (all 254 finite E4M3
// encodings including +/-0.0 and subnormals map exactly without rounding error;
// multiply epilogue accumulator by `w_scale * 256.0F` once).
__device__ __forceinline__ std::uint32_t
decode_e4m3_pair_to_bf16x2_x2m8_sm86(std::uint16_t pair2) {
  const std::uint32_t b0 = static_cast<std::uint32_t>(pair2 & 0xFFU);
  const std::uint32_t b1 = static_cast<std::uint32_t>(pair2 >> 8);
  const std::uint32_t h0 = ((b0 & 0x80U) << 8) | ((b0 & 0x7FU) << 7);
  const std::uint32_t h1 = ((b1 & 0x80U) << 8) | ((b1 & 0x7FU) << 7);
  const std::uint32_t h2_bits = h0 | (h1 << 16);
  const __half2 h2 = *reinterpret_cast<const __half2 *>(&h2_bits);
  const float2 f2 = __half22float2(h2);
  const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f2.x, f2.y);
  return *reinterpret_cast<const std::uint32_t *>(&bf2);
}

} // namespace mdit::gpu
