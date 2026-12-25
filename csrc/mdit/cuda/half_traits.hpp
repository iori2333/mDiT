#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace mdit::gpu {

// 16-bit floating-point storage / Tensor Core precision selection for VAE ops.
// Architectures with native BF16 TC (SM86 / SM89 / SM120) default to BF16;
// architectures without BF16 support can select FP16 via ArchTraits.
enum class HalfDType : std::uint8_t {
  BF16 = 0,
  FP16 = 1,
};

inline constexpr const char *half_dtype_name(HalfDType dtype) noexcept {
  return (dtype == HalfDType::FP16) ? "FP16" : "BF16";
}

// Host-side bit-exact IEEE round-to-nearest-even converters between FP32 and
// BF16 / FP16 (usable from pure C++ translation units without NVCC).
inline std::uint16_t float_to_bf16_bits(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
  }
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_bits_to_float(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0F;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline float f16_bits_to_float(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  std::uint32_t f = 0;
  if (exp == 0U) {
    if (mant == 0U) {
      f = sign;
    } else {
      const float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31U) {
    f = sign | 0x7F800000U | (mant << 13);
  } else {
    f = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

inline std::uint16_t float_to_f16_bits(float v) noexcept {
  constexpr float FP16_MAX = 65504.0F;
  if (std::isfinite(v)) {
    v = std::clamp(v, -FP16_MAX, FP16_MAX);
  }
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000U);
  const std::uint32_t abs_u = u & 0x7FFFFFFFU;
  if (abs_u > 0x7F800000U) {
    return static_cast<std::uint16_t>(sign | 0x7E00U); // qNaN
  }
  if (abs_u == 0x7F800000U) {
    return static_cast<std::uint16_t>(sign | 0x7C00U); // Inf
  }
  const int exp = static_cast<int>((abs_u >> 23) & 0xFFU) - 127;
  const std::uint32_t mant = abs_u & 0x007FFFFFU;
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7BFFU); // saturate +/-65504
  }
  if (exp >= -14) {
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t mant_round = mant + 0x00000FFFU + ((mant >> 13) & 1U);
    if (mant_round >= 0x00800000U) {
      const std::uint32_t next_exp = h_exp + 1U;
      if (next_exp >= 31U) {
        return static_cast<std::uint16_t>(sign | 0x7BFFU);
      }
      return static_cast<std::uint16_t>(sign | (next_exp << 10));
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10) |
                                      (mant_round >> 13));
  }
  if (exp >= -25) {
    const std::uint32_t sig = 0x00800000U | mant;
    const int shift = -14 - exp + 13; // 14..24
    const std::uint32_t half_ulp = 1U << (shift - 1);
    const std::uint32_t lsb = (sig >> shift) & 1U;
    const std::uint32_t rounded = (sig + half_ulp - 1U + lsb) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
  }
  return sign;
}

template <typename T> struct HalfTraits;

template <> struct HalfTraits<__nv_bfloat16> {
  using Elem = __nv_bfloat16;
  using Vec2 = __nv_bfloat162;
  static constexpr HalfDType DTYPE = HalfDType::BF16;
  static constexpr cudaDataType_t CUDA_DTYPE = CUDA_R_16BF;
  static constexpr const char *NAME = "BF16";

  static std::uint16_t host_from_float_bits(float v) noexcept {
    return float_to_bf16_bits(v);
  }
  static float host_to_float(std::uint16_t bits) noexcept {
    return bf16_bits_to_float(bits);
  }

#ifdef __CUDACC__
  __device__ __forceinline__ static float to_float(Elem x) {
    return __bfloat162float(x);
  }
  __device__ __forceinline__ static Elem from_float(float x) {
    return __float2bfloat16(x);
  }
  __device__ __forceinline__ static float2 to_float2(Vec2 v) {
    return __bfloat1622float2(v);
  }
  __device__ __forceinline__ static Vec2 from_float2(float a, float b) {
    return __floats2bfloat162_rn(a, b);
  }
  __device__ __forceinline__ static void
  mma_m16n8k16_f32(float &d0, float &d1, float &d2, float &d3, std::uint32_t a0,
                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                   std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
};

template <> struct HalfTraits<__half> {
  using Elem = __half;
  using Vec2 = __half2;
  static constexpr HalfDType DTYPE = HalfDType::FP16;
  static constexpr cudaDataType_t CUDA_DTYPE = CUDA_R_16F;
  static constexpr const char *NAME = "FP16";

  static std::uint16_t host_from_float_bits(float v) noexcept {
    return float_to_f16_bits(v);
  }
  static float host_to_float(std::uint16_t bits) noexcept {
    return f16_bits_to_float(bits);
  }

#ifdef __CUDACC__
  __device__ __forceinline__ static float to_float(Elem x) {
    return __half2float(x);
  }
  __device__ __forceinline__ static Elem from_float(float x) {
    const float clamped = fminf(65504.0F, fmaxf(-65504.0F, x));
    return __float2half_rn(clamped);
  }
  __device__ __forceinline__ static float2 to_float2(Vec2 v) {
    return __half22float2(v);
  }
  __device__ __forceinline__ static Vec2 from_float2(float a, float b) {
    const float ca = fminf(65504.0F, fmaxf(-65504.0F, a));
    const float cb = fminf(65504.0F, fmaxf(-65504.0F, b));
    return __floats2half2_rn(ca, cb);
  }
  __device__ __forceinline__ static void
  mma_m16n8k16_f32(float &d0, float &d1, float &d2, float &d3, std::uint32_t a0,
                   std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                   std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
#endif
};

template <typename Fn>
decltype(auto) dispatch_half_dtype(HalfDType dtype, Fn &&fn) {
  switch (dtype) {
  case HalfDType::BF16:
    return fn.template operator()<__nv_bfloat16>();
  case HalfDType::FP16:
    return fn.template operator()<__half>();
  }
  throw std::invalid_argument("Unsupported HalfDType.");
}

} // namespace mdit::gpu
