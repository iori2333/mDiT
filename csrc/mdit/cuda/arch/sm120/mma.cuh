#pragma once

#include "cuda/mma_sm80.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace mdit::gpu {

// SM 120a (Blackwell GeForce) hardware E2M1x2 -> FP16x2 conversion (1 inst).
__device__ __forceinline__ __half2 cvt_e2m1x2_to_f16x2(std::uint8_t packed2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  const std::uint16_t raw16 = static_cast<std::uint16_t>(packed2);
  std::uint32_t out_u32;
  asm("{\n"
      "  .reg .b8 tmp;\n"
      "  cvt.u8.u16 tmp, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, tmp;\n"
      "}\n"
      : "=r"(out_u32)
      : "h"(raw16));
  return *reinterpret_cast<const __half2 *>(&out_u32);
#else
  (void)packed2;
  __trap();
  return __half2{};
#endif
}

// SM 120a hardware FP16x2 -> FP8 E4M3x2 (satfinite) conversion (1 inst).
__device__ __forceinline__ std::uint16_t cvt_f16x2_to_e4m3x2(__half2 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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

// Decode non-negative FP8 E4M3 scale byte (0..126) divided by 8.0 into half2:
// shifting into FP16 bits [13:7] yields `e4m3 * 2^(-8)` exactly for normal and
// subnormal E4M3; multiplying by 32.0 (2^5) produces `e4m3 * 2^(-3) = e4m3 / 8`
// (range [0, 56.0], so `6.0 * scale_div8 <= 336.0 <= 448.0`, never overflowing
// FP8 E4M3).
__device__ __forceinline__ __half2
decode_e4m3_scale_div8_h2(std::uint32_t e4m3_byte) {
  const __half raw =
      __ushort_as_half(static_cast<std::uint16_t>(e4m3_byte << 7));
  const __half scaled = __hmul(raw, __ushort_as_half(0x5000U)); // 32.0 in FP16
  return __half2half2(scaled);
}

// Decode non-negative FP8 E4M3 scale byte (0..126) divided by 256.0 into half2:
// shifting into FP16 bits [13:7] yields `e4m3 * 2^(-8) = e4m3 / 256` directly
// with zero arithmetic (range [0, 1.75], so `6.0 * scale <= 10.5` and with
// `|A_fp8| <= 16.0`, every K=256 FP16 partial sum stays <= 43,008 < 65,504,
// guaranteeing overflow-free FP8->FP16 Tensor Core accumulation).
__device__ __forceinline__ __half2
decode_e4m3_scale_div256_h2(std::uint32_t e4m3_byte) {
  const __half raw =
      __ushort_as_half(static_cast<std::uint16_t>(e4m3_byte << 7));
  return __half2half2(raw);
}

// Single-word lane-interleaved SM 120a unpack:
// `w01` packs 4 bytes = {b0_lo, b0_hi, b1_lo, b1_hi} for one lane's
// k=0..15 (4 E2M1 nibbles -> b0) and k=16..31 (4 E2M1 nibbles -> b1).
// Extracts the matching pair of E4M3 scale bytes (`HALF=0` -> bytes 0,1;
// `HALF=1` -> bytes 2,3) divided by 256 via bit shift into FP16x2 and emits
// two packed FP8x4 registers with zero masking/PRMT overhead.
template <int HALF>
__device__ __forceinline__ void decode_e2m1x8_lane_interleaved_to_fp8x4x2(
    std::uint32_t w01, std::uint32_t sc_word, std::uint32_t &b0,
    std::uint32_t &b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t sc0_h;
  std::uint32_t sc1_h;
  if constexpr (HALF == 0) {
    sc0_h = (sc_word << 7) & 0x7F80U;
    sc1_h = (sc_word >> 1) & 0x7F80U;
  } else {
    sc0_h = (sc_word >> 9) & 0x7F80U;
    sc1_h = (sc_word >> 17) & 0x7F80U;
  }
  const std::uint32_t sc0_h2 = sc0_h | (sc0_h << 16);
  const std::uint32_t sc1_h2 = sc1_h | (sc1_h << 16);
  asm("{\n"
      "  .reg .b8 p0, p1, p2, p3;\n"
      "  .reg .b32 h0, h1, h2, h3;\n"
      "  .reg .b16 e0, e1, e2, e3;\n"
      "  mov.b32 {p0, p1, p2, p3}, %2;\n"
      "  cvt.rn.f16x2.e2m1x2 h0, p0;\n"
      "  cvt.rn.f16x2.e2m1x2 h1, p1;\n"
      "  cvt.rn.f16x2.e2m1x2 h2, p2;\n"
      "  cvt.rn.f16x2.e2m1x2 h3, p3;\n"
      "  mul.rn.f16x2 h0, h0, %3;\n"
      "  mul.rn.f16x2 h1, h1, %3;\n"
      "  mul.rn.f16x2 h2, h2, %4;\n"
      "  mul.rn.f16x2 h3, h3, %4;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;\n"
      "  cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;\n"
      "  mov.b32 %0, {e0, e1};\n"
      "  mov.b32 %1, {e2, e3};\n"
      "}\n"
      : "=r"(b0), "=r"(b1)
      : "r"(w01), "r"(sc0_h2), "r"(sc1_h2));
#else
  (void)w01;
  (void)sc_word;
  b0 = 0U;
  b1 = 0U;
  __trap();
#endif
}

// Unpack 4 E2M1 nibbles (low 16 bits of `packed4`) scaled by `scale_div8_h2`
// into 4 packed FP8 E4M3 bytes (`uint32_t`) using SM 120a hardware converters.
__device__ __forceinline__ std::uint32_t
decode_e2m1x4_scaled_to_fp8x4(std::uint32_t packed4, __half2 scale_div8_h2) {
  const __half2 h0 =
      __hmul2(cvt_e2m1x2_to_f16x2(static_cast<std::uint8_t>(packed4 & 0xFFU)),
              scale_div8_h2);
  const __half2 h1 = __hmul2(
      cvt_e2m1x2_to_f16x2(static_cast<std::uint8_t>((packed4 >> 8) & 0xFFU)),
      scale_div8_h2);
  const std::uint16_t lo = cvt_f16x2_to_e4m3x2(h0);
  const std::uint16_t hi = cvt_f16x2_to_e4m3x2(h1);
  return static_cast<std::uint32_t>(lo) |
         (static_cast<std::uint32_t>(hi) << 16);
}

// SM 89+/120 FP8 E4M3 Tensor Core MMA (FP32 accumulate):
// D[16x8] = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_e4m3_f32(float &d0, float &d1, float &d2, float &d3,
                      std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                      std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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

// SM 89+/120 FP8 E4M3 Tensor Core MMA (FP16 accumulate, 2x rate vs FP32):
// D[16x8] (2x half2) = A[16x32] * B[32x8] + C[16x8].
__device__ __forceinline__ void
mma_m16n8k32_e4m3_f16(std::uint32_t &d0, std::uint32_t &d1, std::uint32_t a0,
                      std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                      std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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

// SM 120a native block-scaled NVFP4 Tensor Core MMA (scale_vec::4X, block 16):
// D[16x8] = (A[16x64] * sfa[16x4]) * (B[64x8] * sfb[4x8]) + C[16x8].
//
// Scale factor lane mapping (verified on SM 120a hardware):
// - sfa (uint32_t = 4 UE4M3 scales for k=0..15, 16..31, 32..47, 48..63):
//     TID_A == 0: lane (group*4 + 0) holds row `group`, lane (group*4 + 1)
//                 holds row `group + 8`.
//     TID_A == 1: lane (group*4 + 2) holds row `group`, lane (group*4 + 3)
//                 holds row `group + 8`.
// - sfb (uint32_t = 4 UE4M3 scales for k=0..15, 16..31, 32..47, 48..63):
//     TID_B in {0, 1, 2, 3}: lane (group*4 + TID_B) holds col `group`.
template <int TID_A, int TID_B>
__device__ __forceinline__ void mma_m16n8k64_e2m1_ue4m3_f32(
    float &d0, float &d1, float &d2, float &d3, std::uint32_t a0,
    std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
    std::uint32_t b1, std::uint32_t sfa, std::uint32_t sfb) {
  static_assert(TID_A >= 0 && TID_A <= 1, "TID_A must be 0 or 1");
  static_assert(TID_B >= 0 && TID_B <= 3, "TID_B must be 0..3");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
               "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3}, %10, {0, %12}, %11, {0, %13};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                 "r"(sfb), "n"(TID_A), "n"(TID_B));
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
  (void)sfa;
  (void)sfb;
  __trap();
#endif
}

} // namespace mdit::gpu
