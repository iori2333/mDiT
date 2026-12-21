#pragma once

#include "cuda/buffer.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mdit::models {

class Wan21VAE {
public:
  Wan21VAE(DeviceId dev, cudaStream_t stream,
           const std::string &safetensors_path);
  ~Wan21VAE() = default;

  Wan21VAE(const Wan21VAE &) = delete;
  Wan21VAE &operator=(const Wan21VAE &) = delete;

  // Decode latent [16, lat_h, lat_w] FP32 on GPU using tiled 2D NHWC decoding
  // (spatial factor 8 -> [lat_h*8, lat_w*8, 3] RGB uint8 on host).
  std::vector<std::uint8_t> decode_tiled_to_rgb_u8(
      cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
      int lat_h, int lat_w, int tile_size = 64, int overlap = 8,
      const std::function<bool()> &is_cancelled = nullptr) const;

  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct Conv2dWeights {
    gpu::DeviceBuffer<__nv_bfloat16> w_ohwi; // [out_c, 9, in_c] or [out_c, in_c]
    gpu::DeviceBuffer<__nv_bfloat16> bias;   // [out_c]
    int in_c = 0;
    int out_c = 0;
  };

  struct ResBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> gamma0;
    Conv2dWeights conv0;
    gpu::DeviceBuffer<__nv_bfloat16> gamma1;
    Conv2dWeights conv1;
    bool has_shortcut = false;
    Conv2dWeights shortcut; // 1x1 conv
  };

  struct MidAttnWeights {
    gpu::DeviceBuffer<__nv_bfloat16> gamma;
    Conv2dWeights to_qkv; // 1x1: 384 -> 1152
    Conv2dWeights proj;   // 1x1: 384 -> 384
  };

  void decode_tile(cublasHandle_t blas, cudaStream_t stream,
                   const __nv_bfloat16 *tile_in_nhwc, int th, int tw,
                   __nv_bfloat16 *buf_a, __nv_bfloat16 *buf_b,
                   __nv_bfloat16 *buf_c, __nv_bfloat16 *attn_scores,
                   __nv_bfloat16 *tile_rgb_out) const;

  void run_resblock(cublasHandle_t blas, cudaStream_t stream,
                    const ResBlockWeights &rb, const __nv_bfloat16 *in,
                    __nv_bfloat16 *out, __nv_bfloat16 *tmp0,
                    __nv_bfloat16 *tmp1, int h, int w) const;

  DeviceId dev_;
  Conv2dWeights conv2_;         // 1x1: 16 -> 16
  Conv2dWeights decoder_conv1_; // 3x3: 16 -> 384
  ResBlockWeights mid0_;        // 384 -> 384
  MidAttnWeights mid1_;         // 384 attn
  ResBlockWeights mid2_;        // 384 -> 384

  // upsamples[0..14]:
  // 0,1,2: Res(384->384); 3: Up+Conv(384->192);
  // 4: Res(192->384 w/ shortcut), 5,6: Res(384->384); 7: Up+Conv(384->192);
  // 8,9,10: Res(192->192); 11: Up+Conv(192->96);
  // 12,13,14: Res(96->96).
  std::array<ResBlockWeights, 12> up_res_;
  std::array<Conv2dWeights, 3> up_conv_;

  gpu::DeviceBuffer<__nv_bfloat16> head_gamma_; // 96
  Conv2dWeights head_conv_;                     // 3x3: 96 -> 3

  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
