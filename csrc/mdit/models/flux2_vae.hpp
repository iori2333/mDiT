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

// FLUX.2 Decoder VAE (AutoencoderKLFlux2):
//   Input latent: [128, H/16, W/16] FP32
//   1) BatchNorm denormalization + 2x2 unpatchify -> [32, H/8, W/8]
//   2) post_quant_conv (32 -> 32, 1x1)
//   3) Tiled 2D NHWC Half (BF16/FP16) decoder -> [H, W, 3] RGB8
class Flux2VAE {
public:
  Flux2VAE(DeviceId dev, cudaStream_t stream,
           const std::string &safetensors_path, float bn_eps = 1.0e-4F,
           std::optional<gpu::HalfDType> dtype_override = std::nullopt,
           bool load_encoder = false);
  ~Flux2VAE() = default;

  Flux2VAE(const Flux2VAE &) = delete;
  Flux2VAE &operator=(const Flux2VAE &) = delete;

  // Decode latent [128, lat_h, lat_w] FP32 (where lat_h = height/16, lat_w = width/16)
  // to [height, width, 3] RGB uint8 on host.
  // `tile_size` and `overlap` are in the unpatchified (H/8, W/8) spatial grid.
  std::vector<std::uint8_t> decode_tiled_to_rgb_u8(
      cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
      int lat_h, int lat_w, int tile_size = 64, int overlap = 8,
      const std::function<bool()> &is_cancelled = nullptr) const;

  // Encode host RGB uint8 [height, width, 3] (divisible by 16) to patchified
  // and BatchNorm-normalized FLUX.2 latent [128, height/16, width/16] FP32 on GPU.
  // `tile_size` and `overlap` are in the (H/8, W/8) unpatchified spatial grid.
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
    gpu::DeviceBuffer<std::uint16_t> norm1_w, norm1_b;
    Conv2dWeights conv1;
    gpu::DeviceBuffer<std::uint16_t> norm2_w, norm2_b;
    Conv2dWeights conv2;
    bool has_shortcut = false;
    Conv2dWeights shortcut; // 1x1 conv
  };

  struct MidAttnWeights {
    gpu::DeviceBuffer<std::uint16_t> norm_w, norm_b;
    Conv2dWeights to_qkv; // concatenated [3*mid_ch, mid_ch] + bias [3*mid_ch]
    Conv2dWeights to_out; // [mid_ch, mid_ch] + bias [mid_ch]
  };

  template <typename HalfT>
  void run_resblock(cublasHandle_t blas, cudaStream_t stream,
                    const ResBlockWeights &rb, const HalfT *in, HalfT *out,
                    HalfT *tmp0, HalfT *tmp1, float *gn_stats, int h,
                    int w) const;

  template <typename HalfT>
  void decode_tile(cublasHandle_t blas, cudaStream_t stream,
                   const HalfT *tile_in_nhwc, int th, int tw, HalfT *buf_a,
                   HalfT *buf_b, HalfT *buf_c, HalfT *attn_scores,
                   float *gn_stats, HalfT *tile_rgb_out) const;

  template <typename HalfT>
  std::vector<std::uint8_t> decode_tiled_impl(
      cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
      int lat_h, int lat_w, int tile_size, int overlap,
      const std::function<bool()> &is_cancelled) const;

  template <typename HalfT>
  void encode_tile(cublasHandle_t blas, cudaStream_t stream,
                   const HalfT *tile_rgb_nhwc, int th, int tw, HalfT *buf_a,
                   HalfT *buf_b, HalfT *buf_c, HalfT *attn_scores,
                   float *gn_stats, HalfT *tile_mu_out) const;

  template <typename HalfT>
  gpu::DeviceBuffer<float> encode_tiled_impl(
      cublasHandle_t blas, cudaStream_t stream,
      const std::uint8_t *host_rgb_u8, int height, int width, int tile_size,
      int overlap, const std::function<bool()> &is_cancelled) const;

  DeviceId dev_;
  gpu::HalfDType dtype_ = gpu::HalfDType::BF16;
  bool has_encoder_ = false;
  float bn_eps_ = 1.0e-4F;

  // Channels detected from checkpoint weights:
  //   FLUX.2 full VAE:          [512, 512, 256, 128]
  //   FLUX.2 small decoder VAE: [384, 384, 192, 96]
  int mid_ch_ = 512;
  int out_ch_ = 128;
  int enc_mid_ch_ = 512;

  gpu::DeviceBuffer<float> bn_mean_; // [128] FP32
  gpu::DeviceBuffer<float> bn_var_;  // [128] FP32
  Conv2dWeights post_quant_conv_;    // 1x1: 32 -> 32
  Conv2dWeights conv_in_;            // 3x3: 32 -> mid_ch

  ResBlockWeights mid_res0_;         // mid_ch -> mid_ch
  MidAttnWeights mid_attn_;          // mid_ch 1-head attn
  ResBlockWeights mid_res1_;         // mid_ch -> mid_ch

  // 4 up_blocks, each with 3 resnets; blocks 0,1,2 have a 2x upsampler conv3x3
  std::array<std::array<ResBlockWeights, 3>, 4> up_res_;
  std::array<Conv2dWeights, 3> up_conv_;

  gpu::DeviceBuffer<std::uint16_t> conv_norm_out_w_, conv_norm_out_b_; // out_ch
  Conv2dWeights conv_out_; // 3x3: out_ch -> 3

  // Optional encoder weights (loaded when load_encoder == true)
  Conv2dWeights enc_conv_in_; // 3x3: 3 -> 128
  std::array<std::array<ResBlockWeights, 2>, 4> enc_down_res_;
  std::array<Conv2dWeights, 3> enc_down_conv_; // stride-2 asym conv3x3
  ResBlockWeights enc_mid_res0_;
  MidAttnWeights enc_mid_attn_;
  ResBlockWeights enc_mid_res1_;
  gpu::DeviceBuffer<std::uint16_t> enc_norm_out_w_, enc_norm_out_b_;
  Conv2dWeights enc_conv_out_; // 3x3: enc_mid_ch -> 64
  Conv2dWeights quant_conv_;   // 1x1: 64 -> 64

  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
