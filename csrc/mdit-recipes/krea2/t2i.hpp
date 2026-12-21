#pragma once

#include "cuda/runtime.hpp"
#include "models/krea2_dit.hpp"
#include "models/qwen3vl.hpp"
#include "models/wan_vae.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::krea2 {

enum class ResidencyMode : int {
  STAGE_PARTITIONED = 0, // Lowest peak VRAM (~9.4 GB); reloads each stage per request
  DIT_RESIDENT = 1,      // Keeps DiT(+LoRAs)+VAE resident (~9.6 GB peak); ideal for 16 GB API server
  ALL_RESIDENT = 2,      // Keeps Qwen3-VL+DiT(+LoRAs)+VAE resident (~11.7 GB peak); 0 ms reload
};

// Fixed model topology & weights loaded once when constructing the recipe.
struct T2IRecipeConfig {
  std::string qwen3vl_path;
  std::string dit_path;
  std::string vae_path;
  std::vector<models::LoraSpec> loras;
  ResidencyMode residency = ResidencyMode::DIT_RESIDENT;
};

// Per-generation request parameters (packed as a single request struct).
struct T2IRequest {
  std::vector<std::int32_t> positive_token_ids;
  int positive_strip_prefix = 0;

  std::vector<std::int32_t> negative_token_ids;
  int negative_strip_prefix = 0;

  int width = 3840;
  int height = 2160;
  int steps = 8;
  float cfg_scale = 1.0F;
  float shift = 1.15F;
  std::uint64_t seed = 234882ULL;

  int vae_tile_size = 64;
  int vae_tile_overlap = 8;
  bool use_cuda_graph = true;
};

struct ProgressEvent {
  std::string stage;   // "text_encode" | "prepare_cond" | "denoise" | "vae_decode"
  int step = 0;        // 1..total_steps during denoise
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

// Compute exact ComfyUI ModelSamplingFlux + simple_scheduler sigmas (length steps+1).
std::vector<float> compute_flux_simple_sigmas(int steps, float shift = 1.15F);

// Stateful Krea 2 T2I recipe: fixes the model pipeline and loaded weights/LoRAs,
// serving arbitrary per-request prompts (positive/negative), resolution, CFG,
// steps, and seed with live progress callbacks.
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

  std::unique_ptr<models::Qwen3VLEncoder> qwen_;
  std::unique_ptr<models::Krea2DiT> dit_;
  std::unique_ptr<models::Wan21VAE> vae_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::krea2
