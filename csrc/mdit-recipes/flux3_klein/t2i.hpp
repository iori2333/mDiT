#pragma once

#include "cuda/runtime.hpp"
#include "models/flux2_vae.hpp"
#include "models/flux3_dit.hpp"
#include "models/qwen3vl.hpp"
#include "types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::flux3_klein {

enum class ResidencyMode : int {
  STAGE_PARTITIONED = 0, // Lowest peak VRAM (~5.6 GB); reloads each stage per request
  DIT_RESIDENT = 1,      // Keeps DiT+VAE resident (~5.9 GB); ideal for 16 GB API server
  ALL_RESIDENT = 2,      // Keeps Qwen3-VL+DiT+VAE resident (~10.5 GB); 0 ms reload
};

struct T2IRecipeConfig {
  std::string qwen3vl_path;
  std::string dit_path;
  std::string vae_path;
  ResidencyMode residency = ResidencyMode::DIT_RESIDENT;
};

struct T2IRequest {
  std::vector<std::int32_t> token_ids; // right-padded to multiple of 80 with 151643
  int valid_len = 0;                   // unpadded token count (for Qwen3-VL attention mask & pos_ids)

  int width = 1024;
  int height = 1024;
  int steps = 16;
  float alpha = 16.0F; // timestep shift alpha (mu = ln(alpha); default 16.0, reference 6.93)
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

// Compute exact ComfyUI ModelSamplingFlux(shift=ln(alpha)) + simple_scheduler sigmas (length steps+1).
std::vector<float> compute_flux3_sigmas(int steps, float alpha = 16.0F);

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
  std::unique_ptr<models::Flux3DiT> dit_;
  std::unique_ptr<models::Flux2VAE> vae_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::flux3_klein
