#pragma once

#include "cuda/runtime.hpp"
#include "models/flux2_vae.hpp"
#include "models/moss_dit.hpp"
#include "models/qwen35.hpp"
#include "types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::moss_image {

enum class ResidencyMode : int {
  STAGE_PARTITIONED = 0, // Lowest peak VRAM (~5.6 GB); reloads each stage per request
  DIT_RESIDENT = 1,      // Keeps DiT+VAE resident (~5.8 GB); reloads Qwen3.5 per request
  ALL_RESIDENT = 2,      // Keeps Qwen3.5+DiT+VAE resident (~10.5 GB); 0 ms reload
};

enum class SamplerType : int {
  ER_SDE = 0, // VP ER-SDE-Solver-3 (ComfyUI MOSS-Image default for 25 steps)
  EULER = 1,  // Deterministic rectified-flow Euler (OpenMOSS / Edit default)
};

enum class SchedulerType : int {
  SIMPLE = 0, // ComfyUI simple_scheduler on ModelSamplingDiscreteFlow
  NORMAL = 1, // ComfyUI normal_scheduler (official Moss-Image-Edit default)
};

struct T2IRecipeConfig {
  std::string qwen35_path;
  std::string dit_path;
  std::string vae_path;
  std::vector<models::LoraSpec> loras;
  ResidencyMode residency = ResidencyMode::DIT_RESIDENT;
};

struct T2IRequest {
  std::vector<std::int32_t> pos_token_ids;
  std::vector<std::int32_t> neg_token_ids;

  int width = 1024;
  int height = 1024;
  int steps = 25;
  float cfg_scale = 2.5F;
  float shift = 5.0F;
  SamplerType sampler = SamplerType::ER_SDE;
  int slg_layer = -1; // -1 disables SLG; official ComfyUI value is 22
  float slg_start_percent = 0.0F;
  float slg_end_percent = 0.5F;
  std::uint64_t seed = 42ULL;

  int vae_tile_size = 128;
  int vae_tile_overlap = 16;
  bool use_cuda_graph = true;
};

struct ProgressEvent {
  std::string stage; // "text_encode" | "prepare_cond" | "denoise" | "vae_decode"
  int step = 0;
  int total_steps = 0;
  double step_ms = 0.0;
  double elapsed_ms = 0.0;
  double progress = 0.0; // [0.0, 1.0]
};

using ProgressCallback = std::function<void(const ProgressEvent &)>;
using CancelCheck = std::function<bool()>;

struct T2ITimings {
  double load_text_ms = 0.0;
  double encode_text_ms = 0.0;
  double load_dit_ms = 0.0;
  double prepare_cond_ms = 0.0;
  double graph_capture_ms = 0.0;
  double denoise_ms = 0.0;
  double load_vae_ms = 0.0;
  double vae_decode_ms = 0.0;
  double total_ms = 0.0;
};

struct T2IResult {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb_u8; // [height, width, 3]
  T2ITimings timings;
};

// Compute exact ComfyUI ModelSamplingDiscreteFlow(shift, timesteps=1000) +
// simple_scheduler sigmas (length steps + 1, ending in 0.0).
std::vector<float> compute_moss_sigmas(int steps, float shift = 5.0F);

// Compute exact ComfyUI ModelSamplingDiscreteFlow(shift, timesteps=1000) sigmas
// for either `simple` or `normal` scheduler, sliced for denoise in (0, 1].
std::vector<float> compute_moss_sigmas_denoise(int steps, float shift,
                                               SchedulerType scheduler,
                                               float denoise);

class T2IRecipe {
public:
  T2IRecipe(DeviceId dev, T2IRecipeConfig config);
  ~T2IRecipe() = default;

  T2IRecipe(const T2IRecipe &) = delete;
  T2IRecipe &operator=(const T2IRecipe &) = delete;

  T2IResult generate(const T2IRequest &req,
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
