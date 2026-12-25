#pragma once

#include "cuda/mma_sm80.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace mdit::gpu {

// Reorder 8 E2M1 nibbles within a uint32_t from sequential
//   [n7 n6 n5 n4 | n3 n2 n1 n0]
// into even/odd half-word pairs
//   [n7 n5 n3 n1 | n6 n4 n2 n0]
// so each f16x2 pair (n0,n1), (n2,n3), (n4,n5), (n6,n7) sits exactly 16 bits
// apart and unpacks into IEEE FP16 (`val * 2^-14`) with pure shift+mask ALU.
__device__ __forceinline__ std::uint32_t
repack_e2m1x8_for_sm89(std::uint32_t w) {
  return (w & 0x0000000FU) | ((w & 0x00000F00U) >> 4) |
         ((w & 0x000F0000U) >> 8) | ((w & 0x0F000000U) >> 12) |
         ((w & 0x000000F0U) << 12) | ((w & 0x0000F000U) << 8) |
         ((w & 0x00F00000U) << 4) | (w & 0xF0000000U);
}

// SM 89 (Ada) bit-exact software E2M1x2 -> FP16x2 conversion:
// Placing each 4-bit E2M1 nibble `[s][e1][e0][m0]` into FP16 bit 15 (`s`) and
// bits 11:9 (`e1 e0 m0`) yields exact IEEE FP16 `e2m1_val * 2^-14` for all 16
// encodings (including subnormal 0.5 and +/-0.0). Multiplying by 2^14
// (`0x74007400`) without FTZ recovers exact FP16 values in [-6.0, 6.0].
__device__ __forceinline__ __half2
cvt_e2m1x2_to_f16x2_sm89(std::uint8_t packed2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint32_t p = static_cast<std::uint32_t>(packed2);
  const std::uint32_t x = (p & 0x0FU) | ((p & 0xF0U) << 12);
  const std::uint32_t h_sub =
      ((x << 9) & 0x0E000E00U) | ((x << 12) & 0x80008000U);
  const std::uint32_t scale_2p14 = 0x74007400U;
  std::uint32_t out_u32;
  asm("mul.rn.f16x2 %0, %1, %2;\n"
      : "=r"(out_u32)
      : "r"(h_sub), "r"(scale_2p14));
  return *reinterpret_cast<const __half2 *>(&out_u32);
#else
  (void)packed2;
  __trap();
  return __half2{};
#endif
}

// SM 89 hardware FP16x2 -> FP8 E4M3x2 (satfinite) conversion (1 inst).
__device__ __forceinline__ std::uint16_t
cvt_f16x2_to_e4m3x2_sm89(__half2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const std::uint32_t in_u32 = *reinterpret_cast<const std::uint32_t *>(&val);
  std::uint16_t out_u16;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out_u16) : "r"(in_u32));
  return out_u16;
#else
  (void)val;
  __trap();
  return 0U;
#endif
}

// Single-word lane-interleaved SM 89 unpack:
// `w01` holds 8 E2M1 nibbles pre-permuted by `repack_e2m1x8_for_sm89` for one
// lane's k=0..15 (4 nibbles -> b0) and k=16..31 (4 nibbles -> b1).
// Extracts the matching pair of E4M3 scale bytes (`HALF=0` -> bytes 0,1;
// `HALF=1` -> bytes 2,3), folds the 2^14 factor into the two FP16 scales once
// (`e4m3 * 2^6 <= 28672 < 65504`, overflow-free), multiplies by bit-shifted
// `e2m1 * 2^-14` via non-FTZ `mul.rn.f16x2`, and emits two packed FP8x4 words
// with native SM 89 `cvt.rn.satfinite.e4m3x2.f16x2`.
template <int HALF>
__device__ __forceinline__ void decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89(
    std::uint32_t w01, std::uint32_t sc_word, std::uint32_t &b0,
    std::uint32_t &b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  std::uint32_t sc0_h;
  std::uint32_t sc1_h;
  if constexpr (HALF == 0) {
    sc0_h = (sc_word << 7) & 0x7F80U;
    sc1_h = (sc_word >> 1) & 0x7F80U;
  } else {
    sc0_h = (sc_word >> 9) & 0x7F80U;
    sc1_h = (sc_word >> 17) & 0x7F80U;
  }
  const std::uint32_t sc01_raw = sc0_h | (sc1_h << 16);
  const std::uint32_t scale_2p14 = 0x74007400U;

  std::uint32_t sc01_scaled;
  std::uint32_t sc0_h2;
  std::uint32_t sc1_h2;
  asm("mul.rn.f16x2 %0, %1, %2;\n"
      : "=r"(sc01_scaled)
      : "r"(sc01_raw), "r"(scale_2p14));
  asm("prmt.b32 %0, %2, %2, 0x1010;\n"
      "prmt.b32 %1, %2, %2, 0x3232;\n"
      : "=r"(sc0_h2), "=r"(sc1_h2)
      : "r"(sc01_scaled));

  const std::uint32_t h0 =
      ((w01 << 9) & 0x0E000E00U) | ((w01 << 12) & 0x80008000U);
  const std::uint32_t h1 =
      ((w01 << 5) & 0x0E000E00U) | ((w01 << 8) & 0x80008000U);
  const std::uint32_t h2 =
      ((w01 << 1) & 0x0E000E00U) | ((w01 << 4) & 0x80008000U);
  const std::uint32_t h3 = ((w01 >> 3) & 0x0E000E00U) | (w01 & 0x80008000U);

  asm("{\n"
      "  .reg .b32 m0, m1, m2, m3;\n"
      "  .reg .b16 e0, e1, e2, e3;\n"
      "  mul.rn.f16x2 m0, %2, %6;\n"
      "  mul.rn.f16x2 m1, %3, %6;\n"
      "  mul.rn.f16x2 m2, %4, %7;\n"
      "  mul.rn.f16x2 m3, %5, %7;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, m0;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e1, m1;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e2, m2;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e3, m3;\n"
      "  mov.b32 %0, {e0, e1};\n"
      "  mov.b32 %1, {e2, e3};\n"
      "}\n"
      : "=r"(b0), "=r"(b1)
      : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(sc0_h2), "r"(sc1_h2));
#else
  (void)w01;
  (void)sc_word;
  b0 = 0U;
  b1 = 0U;
  __trap();
#endif
}

// SM 89+ FP8 E4M3 Tensor Core MMA (FP32 accumulate):
// D[16x8] = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_e4m3_f32_sm89(float &d0, float &d1, float &d2, float &d3,
                           std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                           std::uint32_t a3, std::uint32_t b0,
                           std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

// SM 89+ FP8 E4M3 Tensor Core MMA (FP16 accumulate, 2x rate vs FP32):
// D[16x8] (2x half2) = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_e4m3_f16_sm89(std::uint32_t &d0, std::uint32_t &d1,
                           std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                           std::uint32_t a3, std::uint32_t b0,
                           std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
               "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
               : "+r"(d0), "+r"(d1)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

} // namespace mdit::gpu
