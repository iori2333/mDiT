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

bool nvfp4_supports_fused_ffn_gelu(GpuArch arch, Nvfp4ActMode mode) noexcept {
  return dispatch_gpu_arch(arch, [&]<GpuArch ARCH>() -> bool {
    return Nvfp4ArchOps<ARCH>::supports_fused_ffn_gelu(mode);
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

void nvfp4_linear(cudaStream_t stream, const __nv_bfloat16 *input,
                  Nvfp4LinearWeightsView weights, __nv_bfloat16 *output,
                  int rows, int in_features, int out_features) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0 ||
      (in_features % NVFP4_BLOCK_SIZE) != 0 ||
      (out_features % NVFP4_BLOCK_SIZE) != 0) {
    throw std::invalid_argument(
        "nvfp4_linear requires positive dims and in/out_features % 16 == 0.");
  }

  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch ARCH>() {
    Nvfp4ArchOps<ARCH>::linear_w4a16(stream, input, weights, output, rows,
                                     in_features, out_features);
  });
}

} // namespace mdit::gpu
