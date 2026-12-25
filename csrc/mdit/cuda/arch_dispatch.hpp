#pragma once

#include "cuda/half_traits.hpp"
#include "cuda/runtime.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mdit::gpu {

enum class GpuArch : std::uint16_t {
  SM86 = 86,
  SM89 = 89,
  SM120 = 120,
};

// Quantized activation format consumed by quantized linear GEMMs.
enum class ActFormat : std::uint8_t {
  INT8,  // SM86 W4A8: int8[M, K] + per-row float[M]
  FP8,   // SM89/120 W4A8: fp8_e4m3[M, K] + per-row float[M]
  NVFP4, // SM120 W4A4: u8[M, K/2] + ue4m3[M, K/16] + per-row float[M]
};

// NVFP4 execution mode selected per layer/arch (all consume standard on-disk
// NVFP4 checkpoints: packed E2M1 + block-16 FP8 E4M3 scales + FP32 scale_2).
enum class Nvfp4ActMode : std::uint8_t {
  W4A8, // SM86: W4A8-INT8 TC; SM89/SM120: W4A8-FP8 TC.
  W4A4, // SM120: native block-scaled FP4 TC (m16n8k64).
};

// Execution policy for F8_E4M3 checkpoints (e.g. Qwen3-VL fp8_scaled).
enum class Fp8LinearPolicy : std::uint8_t {
  W8A16_BF16, // SM86: bit-exact FP8->BF16 register unpack x BF16 TC (FP32 acc)
  W8A8_FP8,   // SM89/SM120: native FP8 E4M3 x FP8 E4M3 TC (FP32 acc)
};

// Compile-time single source of truth for each supported GPU architecture's
// canonical precision scheme across all recipes.
template <GpuArch ARCH> struct ArchTraits;

template <> struct ArchTraits<GpuArch::SM86> {
  static constexpr int CC_MAJOR = 8;
  static constexpr int CC_MINOR = 6;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr HalfDType VAE_HALF_DTYPE = HalfDType::BF16;
  static constexpr bool HAS_INT8_FASTPATH = true;
  static constexpr bool HAS_FP8_TC = false;
  static constexpr bool HAS_FP4_TC = false;
  static constexpr Nvfp4ActMode NVFP4_SMOOTH_MODE = Nvfp4ActMode::W4A8;
  static constexpr Nvfp4ActMode NVFP4_SENSITIVE_MODE = Nvfp4ActMode::W4A8;
  static constexpr ActFormat W4A8_ACT_FORMAT = ActFormat::INT8;
  static constexpr ActFormat NVFP4_SMOOTH_ACT_FORMAT = ActFormat::INT8;
  static constexpr Fp8LinearPolicy FP8_LINEAR_POLICY =
      Fp8LinearPolicy::W8A16_BF16;
};

template <> struct ArchTraits<GpuArch::SM89> {
  static constexpr int CC_MAJOR = 8;
  static constexpr int CC_MINOR = 9;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr HalfDType VAE_HALF_DTYPE = HalfDType::BF16;
  static constexpr bool HAS_INT8_FASTPATH = false;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = false;
  static constexpr Nvfp4ActMode NVFP4_SMOOTH_MODE = Nvfp4ActMode::W4A8;
  static constexpr Nvfp4ActMode NVFP4_SENSITIVE_MODE = Nvfp4ActMode::W4A8;
  static constexpr ActFormat W4A8_ACT_FORMAT = ActFormat::FP8;
  static constexpr ActFormat NVFP4_SMOOTH_ACT_FORMAT = ActFormat::FP8;
  static constexpr Fp8LinearPolicy FP8_LINEAR_POLICY =
      Fp8LinearPolicy::W8A8_FP8;
};

template <> struct ArchTraits<GpuArch::SM120> {
  static constexpr int CC_MAJOR = 12;
  static constexpr int CC_MINOR = 0;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr HalfDType VAE_HALF_DTYPE = HalfDType::BF16;
  static constexpr bool HAS_INT8_FASTPATH = false;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = true;
  static constexpr Nvfp4ActMode NVFP4_SMOOTH_MODE = Nvfp4ActMode::W4A4;
  static constexpr Nvfp4ActMode NVFP4_SENSITIVE_MODE = Nvfp4ActMode::W4A8;
  static constexpr ActFormat W4A8_ACT_FORMAT = ActFormat::FP8;
  static constexpr ActFormat NVFP4_SMOOTH_ACT_FORMAT = ActFormat::NVFP4;
  static constexpr Fp8LinearPolicy FP8_LINEAR_POLICY =
      Fp8LinearPolicy::W8A8_FP8;
};

struct ArchPrecisionPolicy {
  bool has_bf16_tc = true;
  HalfDType vae_half_dtype = HalfDType::BF16;
  bool has_fp4_tc = false;
  bool has_fp8_tc = false;
  Nvfp4ActMode nvfp4_smooth_mode = Nvfp4ActMode::W4A8;
  Nvfp4ActMode nvfp4_sensitive_mode = Nvfp4ActMode::W4A8;
  ActFormat nvfp4_smooth_act_fmt = ActFormat::FP8;
  ActFormat w4a8_act_fmt = ActFormat::FP8;
  Fp8LinearPolicy fp8_linear_policy = Fp8LinearPolicy::W8A8_FP8;
};

inline GpuArch gpu_arch_from_cc(int major, int minor) {
  const int cc = major * 10 + minor;
  switch (cc) {
  case 86:
    return GpuArch::SM86;
  case 89:
    return GpuArch::SM89;
  case 120:
    return GpuArch::SM120;
  default:
    throw std::runtime_error("Unsupported CUDA compute capability SM " +
                             std::to_string(cc) + ".");
  }
}

inline GpuArch query_device_arch(DeviceId device) {
  static constexpr std::size_t MAX_CACHED_DEVICES = 16;
  static std::array<std::atomic<std::uint16_t>, MAX_CACHED_DEVICES> cache{};

  const std::size_t idx = static_cast<std::size_t>(device);
  if (idx < MAX_CACHED_DEVICES) {
    const std::uint16_t cached = cache[idx].load(std::memory_order_relaxed);
    if (cached != 0U) {
      return static_cast<GpuArch>(cached);
    }
  }
  int major = 0;
  int minor = 0;
  check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    static_cast<int>(device)),
             "Query CUDA compute capability major");
  check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                    static_cast<int>(device)),
             "Query CUDA compute capability minor");
  const GpuArch arch = gpu_arch_from_cc(major, minor);
  if (idx < MAX_CACHED_DEVICES) {
    cache[idx].store(static_cast<std::uint16_t>(arch),
                     std::memory_order_relaxed);
  }
  return arch;
}

inline GpuArch current_device_arch() {
  int dev = 0;
  check_cuda(cudaGetDevice(&dev), "Query current CUDA device for arch");
  return query_device_arch(static_cast<DeviceId>(dev));
}

// Dispatch `fn.template operator()<ARCH>()` across compiled CUDA architecture
// specializations (`csrc/cuda/arch/smXX/`).
template <typename Fn> decltype(auto) dispatch_gpu_arch(GpuArch arch, Fn &&fn) {
  switch (arch) {
#if defined(MDIT_HAS_SM86) && MDIT_HAS_SM86
  case GpuArch::SM86:
    return fn.template operator()<GpuArch::SM86>();
#endif
#if defined(MDIT_HAS_SM89) && MDIT_HAS_SM89
  case GpuArch::SM89:
    return fn.template operator()<GpuArch::SM89>();
#endif
#if defined(MDIT_HAS_SM120) && MDIT_HAS_SM120
  case GpuArch::SM120:
    return fn.template operator()<GpuArch::SM120>();
#endif
  default:
    throw std::runtime_error("No compiled CUDA kernel specialization for SM " +
                             std::to_string(static_cast<int>(arch)) + ".");
  }
}

// Dispatch INT8 Tensor Core kernels only on SM 86 (`HAS_INT8_FASTPATH`).
// SM 89 / SM 120 use NVFP4 (W4A8-FP8 / native W4A4) and do not need INT8
// specializations.
template <typename Fn>
decltype(auto) dispatch_int8_arch(GpuArch arch, Fn &&fn) {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> decltype(auto) {
    if constexpr (ArchTraits<ARCH>::HAS_INT8_FASTPATH) {
      return fn.template operator()<ARCH>();
    } else {
      throw std::runtime_error(
          "INT8 Tensor Core path is restricted to SM 86; use NVFP4 on SM " +
          std::to_string(static_cast<int>(ARCH)) + ".");
    }
  });
}

inline ArchPrecisionPolicy arch_precision_policy(GpuArch arch) {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> ArchPrecisionPolicy {
    using T = ArchTraits<ARCH>;
    return ArchPrecisionPolicy{
        T::HAS_BF16_TC,
        T::VAE_HALF_DTYPE,
        T::HAS_FP4_TC,
        T::HAS_FP8_TC,
        T::NVFP4_SMOOTH_MODE,
        T::NVFP4_SENSITIVE_MODE,
        T::NVFP4_SMOOTH_ACT_FORMAT,
        T::W4A8_ACT_FORMAT,
        T::FP8_LINEAR_POLICY,
    };
  });
}

} // namespace mdit::gpu
