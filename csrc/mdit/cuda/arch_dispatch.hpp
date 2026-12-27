#pragma once

#include "cuda/dtype_dispatch.hpp"
#include "cuda/runtime.hpp"
#include "types.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mdit::gpu {

enum class GpuArch : std::uint16_t {
  SM75 = 75,
  SM86 = 86,
  SM89 = 89,
  SM120 = 120,
};

// Execution mode for NVFP4 checkpoints (packed E2M1 + block-16 E4M3 + scale_2).
enum class Nvfp4LinearMode : std::uint8_t {
  W4A8, // SM75/SM86: W4A8-INT8 TC; SM89/SM120: W4A8-FP8 TC.
  W4A4, // SM120: native block-scaled FP4 TC (m16n8k64).
};

// Execution mode for FP8 E4M3 checkpoints (e.g. Qwen3-VL fp8_scaled).
enum class Fp8LinearMode : std::uint8_t {
  W8A16, // SM75: FP8->FP16 TC; SM86: FP8->BF16 TC (FP32 acc).
  W8A8,  // SM89/SM120: native FP8 E4M3 x FP8 E4M3 TC (FP32 acc).
};

// Minimal hardware capabilities per compiled GPU architecture; all higher-level
// linear/activation policies are derived in one place by `arch_precision_policy`.
template <GpuArch ARCH> struct ArchTraits;

template <> struct ArchTraits<GpuArch::SM75> {
  static constexpr bool HAS_SM80_MMA = false;
  static constexpr bool HAS_BF16_TC = false;
  static constexpr bool HAS_FP8_TC = false;
  static constexpr bool HAS_FP4_TC = false;
};

template <> struct ArchTraits<GpuArch::SM86> {
  static constexpr bool HAS_SM80_MMA = true;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr bool HAS_FP8_TC = false;
  static constexpr bool HAS_FP4_TC = false;
};

template <> struct ArchTraits<GpuArch::SM89> {
  static constexpr bool HAS_SM80_MMA = true;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = false;
};

template <> struct ArchTraits<GpuArch::SM120> {
  static constexpr bool HAS_SM80_MMA = true;
  static constexpr bool HAS_BF16_TC = true;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = true;
};

struct ArchPrecisionPolicy {
  bool supports_bf16 = true;
  Nvfp4LinearMode nvfp4_smooth_mode = Nvfp4LinearMode::W4A8;
  Fp8LinearMode fp8_linear_mode = Fp8LinearMode::W8A8;
  ActFormat nvfp4_smooth_act_fmt = ActFormat::FP8;
  ActFormat w4a8_act_fmt = ActFormat::FP8;

  // True when smooth layers use native W4A4 while sensitive/LoRA layers stay W4A8.
  bool is_hybrid_w4a4() const noexcept {
    return nvfp4_smooth_mode == Nvfp4LinearMode::W4A4;
  }

  // Use BF16 when supported by the architecture and checkpoint weights are not
  // natively FP16; otherwise use FP16.
  HalfDType select_vae_dtype(TensorDType weight_dtype) const noexcept {
    return (supports_bf16 && weight_dtype != TensorDType::F16)
               ? HalfDType::BF16
               : HalfDType::FP16;
  }
};

inline GpuArch gpu_arch_from_cc(int major, int minor) {
  const int cc = major * 10 + minor;
  switch (cc) {
  case 75:
    return GpuArch::SM75;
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
// specializations (`csrc/mdit/cuda/arch/smXX/`).
template <typename Fn> decltype(auto) dispatch_gpu_arch(GpuArch arch, Fn &&fn) {
  switch (arch) {
#if defined(MDIT_HAS_SM75) && MDIT_HAS_SM75
  case GpuArch::SM75:
    return fn.template operator()<GpuArch::SM75>();
#endif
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

inline ArchPrecisionPolicy arch_precision_policy(GpuArch arch) {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> ArchPrecisionPolicy {
    using T = ArchTraits<ARCH>;
    const ActFormat w4a8_fmt =
        T::HAS_FP8_TC ? ActFormat::FP8 : ActFormat::INT8;
    const Nvfp4LinearMode smooth_mode =
        T::HAS_FP4_TC ? Nvfp4LinearMode::W4A4 : Nvfp4LinearMode::W4A8;
    const ActFormat smooth_fmt =
        T::HAS_FP4_TC ? ActFormat::NVFP4 : w4a8_fmt;
    const Fp8LinearMode fp8_mode =
        T::HAS_FP8_TC ? Fp8LinearMode::W8A8 : Fp8LinearMode::W8A16;
    return ArchPrecisionPolicy{
        T::HAS_BF16_TC,
        smooth_mode,
        fp8_mode,
        smooth_fmt,
        w4a8_fmt,
    };
  });
}

} // namespace mdit::gpu
