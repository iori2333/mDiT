#include "cuda/nvfp4_linear.hpp"

#include "cuda/nvfp4.hpp"
#include "cuda/runtime.hpp"

#include <stdexcept>

namespace mdit::gpu {

ActFormat nvfp4_act_format(GpuArch arch, Nvfp4ActMode mode) {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> ActFormat {
    return Nvfp4ArchOps<ARCH>::act_format(mode);
  });
}

Nvfp4PreparedWeight
prepare_nvfp4_weight(DeviceId device, cudaStream_t stream, Nvfp4ActMode mode,
                     DeviceBuffer<std::uint8_t> &packed,
                     DeviceBuffer<std::uint8_t> &scales_e4m3, float scale_2,
                     int in_features, int out_features) {
  if (in_features <= 0 || out_features <= 0 ||
      (in_features % NVFP4_BLOCK_SIZE) != 0 ||
      (out_features % NVFP4_BLOCK_SIZE) != 0) {
    throw std::invalid_argument(
        "prepare_nvfp4_weight requires positive dims and in/out_features % 16 "
        "== 0.");
  }
  return dispatch_gpu_arch(
      query_device_arch(device), [&]<GpuArch ARCH>() -> Nvfp4PreparedWeight {
        return Nvfp4ArchOps<ARCH>::prepare_weight(device, stream, mode, packed,
                                                  scales_e4m3, scale_2,
                                                  in_features, out_features);
      });
}

} // namespace mdit::gpu
