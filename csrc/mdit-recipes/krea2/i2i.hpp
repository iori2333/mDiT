#pragma once

#include "mdit-recipes/krea2/t2i.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::krea2 {

enum class I2IMode : int {
  SDEDIT = 0,    // Encode source image -> mix noise at denoise strength -> denoise
  REFERENCE = 1, // Native index_timestep_zero reference latent conditioning (+ optional SDEdit)
};

struct ImageInput {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb_u8; // [height, width, 3]
};

struct I2IRequest {
  std::vector<std::int32_t> positive_token_ids;
  int positive_strip_prefix = 0;

  std::vector<std::int32_t> negative_token_ids;
  int negative_strip_prefix = 0;

  I2IMode mode = I2IMode::SDEDIT;
  // Source image resized to (width, height) for SDEdit init (when denoise < 1.0).
  ImageInput init_image;
  // 1..N reference images for REFERENCE mode (index_timestep_zero).
  std::vector<ImageInput> ref_images;
  // When true and denoise < 1.0 and mode == REFERENCE, reuse ref_images[0]
  // encoded latent directly as init_latent without encoding twice.
  bool reuse_first_ref_as_init = false;

  int width = 1024;
  int height = 1024;
  int steps = 8;
  float denoise = 0.75F;
  float cfg_scale = 1.0F;
  float shift = 1.15F;
  std::uint64_t seed = 42ULL;

  int vae_tile_size = 64;
  int vae_tile_overlap = 8;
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

// Compute ComfyUI ModelSamplingFlux + simple_scheduler sigmas sliced for denoise in (0, 1].
std::vector<float> compute_flux_simple_sigmas_denoise(int steps, float shift,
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
  std::unique_ptr<models::Krea2DiT> dit_;
  std::unique_ptr<models::Wan21VAE> vae_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::krea2
