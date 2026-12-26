#pragma once

#include "mdit-recipes/flux3_klein/t2i.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::flux3_klein {

struct ImageInput {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb_u8; // [height, width, 3]
};

struct I2IRequest {
  std::vector<std::int32_t> token_ids; // right-padded to multiple of 80 with 151643
  int valid_len = 0;

  // 1..10 reference images encoded via FLUX.2 VAE -> image_cond stream.
  std::vector<ImageInput> ref_images;
  // Optional SDEdit source image resized to (width, height) when denoise < 1.0.
  ImageInput init_image;
  bool reuse_first_ref_as_init = false;

  int width = 1024;
  int height = 1024;
  int steps = 16;
  float alpha = 16.0F;
  float denoise = 1.0F; // 1.0 = official BFL native edit; <1.0 = add SDEdit blend
  std::uint64_t seed = 42ULL;

  int vae_tile_size = 128;
  int vae_tile_overlap = 16;
  bool use_cuda_graph = true;
};

struct I2ITimings {
  double load_vae_ms = 0.0;
  double vae_encode_ms = 0.0;
  double load_text_ms = 0.0;
  double encode_text_ms = 0.0;
  double load_dit_ms = 0.0;
  double prepare_cond_ms = 0.0;
  double graph_capture_ms = 0.0;
  double denoise_ms = 0.0;
  double vae_decode_ms = 0.0;
  double total_ms = 0.0;
};

struct I2IResult {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb_u8; // [height, width, 3]
  I2ITimings timings;
};

// Compute exact ComfyUI ModelSamplingFlux(shift=ln(alpha)) sigmas sliced for denoise in (0, 1].
std::vector<float> compute_flux3_sigmas_denoise(int steps, float alpha,
                                                float denoise);

class I2IRecipe {
public:
  I2IRecipe(DeviceId dev, T2IRecipeConfig config);
  ~I2IRecipe() = default;

  I2IRecipe(const I2IRecipe &) = delete;
  I2IRecipe &operator=(const I2IRecipe &) = delete;

  I2IResult generate(const I2IRequest &req,
                     const ProgressCallback &on_progress = nullptr,
                     const CancelCheck &is_cancelled = nullptr);

  const T2IRecipeConfig &config() const { return cfg_; }
  double startup_load_ms() const { return startup_load_ms_; }

private:
  DeviceId dev_;
  T2IRecipeConfig cfg_;
  gpu::Stream stream_;
  gpu::CublasHandle blas_;

  std::unique_ptr<models::Qwen3VLEncoder> qwen_;
  std::unique_ptr<models::Flux3DiT> dit_;
  std::unique_ptr<models::Flux2VAE> vae_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::flux3_klein
