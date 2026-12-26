#pragma once

#include "mdit-recipes/moss_image/t2i.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::moss_image {

enum class I2IMode : int {
  EDIT = 0,   // Official Moss-Image-Edit (t=0 ref_kv cache + edit LoRA + optional SDEdit)
  SDEDIT = 1, // Zero-LoRA Rectified Flow SDEdit repaint (FLUX.2 VAE encode -> noise mix -> denoise)
};

struct ImageInput {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb_u8; // [height, width, 3]
};

struct I2IRequest {
  std::vector<std::int32_t> pos_token_ids;
  std::vector<std::int32_t> neg_token_ids;

  I2IMode mode = I2IMode::EDIT;
  // 1..4 reference images for EDIT mode (scaled to ref_megapixels, aligned to 16).
  std::vector<ImageInput> ref_images;
  // Init image at (width, height) when denoise < 1.0 and !reuse_first_ref_as_init.
  ImageInput init_image;
  // When true and denoise < 1.0 and mode == EDIT, reuse ref_images[0] latent as init_latent.
  bool reuse_first_ref_as_init = false;

  int width = 1024;
  int height = 1024;
  int steps = 30;
  float denoise = 1.0F;
  float cfg_scale = 4.0F;
  float shift = 5.0F;
  SamplerType sampler = SamplerType::EULER;
  SchedulerType scheduler = SchedulerType::NORMAL;
  int slg_layer = 22;
  float slg_start_percent = 0.0F;
  float slg_end_percent = 1.0F;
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
  double preprocess_refs_ms = 0.0;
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

  std::unique_ptr<models::Qwen35Encoder> qwen_;
  std::unique_ptr<models::MossImageDiT> dit_;
  std::unique_ptr<models::Flux2VAE> vae_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::moss_image
