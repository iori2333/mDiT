#pragma once

#include "cuda/buffer.hpp"
#include "cuda/half_traits.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace mdit::models {

class Wan21VAE {
public:
  Wan21VAE(DeviceId dev, cudaStream_t stream,
           const std::string &safetensors_path,
           std::optional<gpu::HalfDType> dtype_override = std::nullopt,
           bool load_encoder = false);
  ~Wan21VAE() = default;

  Wan21VAE(const Wan21VAE &) = delete;
  Wan21VAE &operator=(const Wan21VAE &) = delete;

  // Decode latent [16, lat_h, lat_w] FP32 on GPU using tiled 2D NHWC decoding
  // (spatial factor 8 -> [lat_h*8, lat_w*8, 3] RGB uint8 on host).
  std::vector<std::uint8_t> decode_tiled_to_rgb_u8(
      cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
      int lat_h, int lat_w, int tile_size = 64, int overlap = 8,
      const std::function<bool()> &is_cancelled = nullptr) const;

  // Encode host RGB uint8 [height, width, 3] (divisible by 8) to normalized
  // Wan2.1 latent [16, height/8, width/8] FP32 on GPU using tiled 2D NHWC encode.
  // Requires `load_encoder = true` at construction time.
  gpu::DeviceBuffer<float> encode_tiled_from_rgb_u8(
      cublasHandle_t blas, cudaStream_t stream,
      const std::uint8_t *host_rgb_u8, int height, int width,
      int tile_size = 128, int overlap = 8,
      const std::function<bool()> &is_cancelled = nullptr) const;

  gpu::HalfDType dtype() const noexcept { return dtype_; }
  bool has_encoder() const noexcept { return has_encoder_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct Conv2dWeights {
    gpu::DeviceBuffer<std::uint16_t> w_ohwi; // [out_c, 9, in_c] or [out_c, in_c]
    gpu::DeviceBuffer<std::uint16_t> bias;   // [out_c]
    int in_c = 0;
    int out_c = 0;
  };

  struct ResBlockWeights {
    gpu::DeviceBuffer<std::uint16_t> gamma0;
    Conv2dWeights conv0;
    gpu::DeviceBuffer<std::uint16_t> gamma1;
    Conv2dWeights conv1;
    bool has_shortcut = false;
    Conv2dWeights shortcut; // 1x1 conv
  };

  struct MidAttnWeights {
    gpu::DeviceBuffer<std::uint16_t> gamma;
    Conv2dWeights to_qkv; // 1x1: 384 -> 1152
    Conv2dWeights proj;   // 1x1: 384 -> 384
  };

  template <typename HalfT>
  void decode_tile(cublasHandle_t blas, cudaStream_t stream,
                   const HalfT *tile_in_nhwc, int th, int tw, HalfT *buf_a,
                   HalfT *buf_b, HalfT *buf_c, HalfT *attn_scores,
                   HalfT *tile_rgb_out) const;

  template <typename HalfT>
  void run_resblock(cublasHandle_t blas, cudaStream_t stream,
                    const ResBlockWeights &rb, const HalfT *in, HalfT *out,
                    HalfT *tmp0, HalfT *tmp1, int h, int w) const;

  template <typename HalfT>
  std::vector<std::uint8_t> decode_tiled_impl(
      cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
      int lat_h, int lat_w, int tile_size, int overlap,
      const std::function<bool()> &is_cancelled) const;

  template <typename HalfT>
  void encode_tile(cublasHandle_t blas, cudaStream_t stream,
                   const HalfT *tile_rgb_nhwc, int th, int tw, HalfT *buf_a,
                   HalfT *buf_b, HalfT *buf_c, HalfT *attn_scores,
                   HalfT *tile_mu_out) const;

  template <typename HalfT>
  gpu::DeviceBuffer<float> encode_tiled_impl(
      cublasHandle_t blas, cudaStream_t stream,
      const std::uint8_t *host_rgb_u8, int height, int width, int tile_size,
      int overlap, const std::function<bool()> &is_cancelled) const;

  DeviceId dev_;
  gpu::HalfDType dtype_ = gpu::HalfDType::BF16;
  bool has_encoder_ = false;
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

  gpu::DeviceBuffer<std::uint16_t> head_gamma_; // 96
  Conv2dWeights head_conv_;                     // 3x3: 96 -> 3

  // Optional encoder weights (loaded when load_encoder == true):
  // downsamples[0..10]:
  // 0,1: Res(96->96); 2: Down2x(96->96);
  // 3: Res(96->192 w/ shortcut), 4: Res(192->192); 5: Down2x(192->192);
  // 6: Res(192->384 w/ shortcut), 7: Res(384->384); 8: Down2x(384->384);
  // 9,10: Res(384->384).
  Conv2dWeights enc_conv1_; // 3x3: 3 -> 96
  std::array<ResBlockWeights, 8> enc_down_res_;
  std::array<Conv2dWeights, 3> enc_down_conv_;
  ResBlockWeights enc_mid0_; // 384 -> 384
  MidAttnWeights enc_mid1_;  // 384 attn
  ResBlockWeights enc_mid2_; // 384 -> 384
  gpu::DeviceBuffer<std::uint16_t> enc_head_gamma_; // 384
  Conv2dWeights enc_head_conv_;                     // 3x3: 384 -> 32
  Conv2dWeights conv1_;                             // 1x1: 32 -> 32

  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
