#pragma once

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

template <GpuArch ARCH> struct ArchTraits;

template <> struct ArchTraits<GpuArch::SM86> {
  static constexpr int CC_MAJOR = 8;
  static constexpr int CC_MINOR = 6;
  static constexpr bool HAS_INT8_FASTPATH = true;
  static constexpr bool HAS_FP8_TC = false;
  static constexpr bool HAS_FP4_TC = false;
};

template <> struct ArchTraits<GpuArch::SM89> {
  static constexpr int CC_MAJOR = 8;
  static constexpr int CC_MINOR = 9;
  static constexpr bool HAS_INT8_FASTPATH = false;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = false;
};

template <> struct ArchTraits<GpuArch::SM120> {
  static constexpr int CC_MAJOR = 12;
  static constexpr int CC_MINOR = 0;
  static constexpr bool HAS_INT8_FASTPATH = false;
  static constexpr bool HAS_FP8_TC = true;
  static constexpr bool HAS_FP4_TC = true;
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

} // namespace mdit::gpu
