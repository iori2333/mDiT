#pragma once

#include "cuda/runtime.hpp"
#include "models/minimax_h3/audio_vae.hpp"
#include "models/minimax_h3/dit.hpp"
#include "models/minimax_h3/upscaler.hpp"
#include "models/minimax_h3/video_vae.hpp"
#include "models/prompt_cache.hpp"
#include "models/qwen3vl/qwen3vl.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mdit::recipes::minimax_h3 {

enum class ResidencyMode : int {
  STAGE_PARTITIONED = 0, // Lowest peak VRAM (<= 14 GB on 16 GB GPU); loads/frees each stage
  DIT_RESIDENT = 1,      // Keeps DiT resident across requests (24 GB+ GPUs)
};

struct T2VRecipeConfig {
  std::string qwen3vl_path;
  std::string dit_path;
  std::string video_vae_path;
  std::string audio_vae_path;
  std::string latent_upscaler_path; // Optional: enables Stage 2.5 3D latent upscale
  std::vector<models::LoraSpec> loras;
  ResidencyMode residency = ResidencyMode::STAGE_PARTITIONED;
};

struct RefBlockRequest {
  int kind = 0; // 0 = IMAGE, 1 = AUDIO, 2 = VIDEO, 3 = VIDEO_AUDIO
  int width = 0;
  int height = 0;
  int frames = 0; // 1 for IMAGE, 17k+5 for VIDEO/VIDEO_AUDIO, 0 for AUDIO
  std::vector<std::uint8_t> rgb8;   // [frames, height, width, 3]
  std::vector<float> audio_pcm_f32; // interleaved 32 kHz stereo PCM
};

struct GuideRequest {
  int frame_idx = 0; // negative counts from end of aligned_frames
  int frames = 0;    // 0 if audio-only, 1 for image, 17k+5 for guide clip
  std::vector<std::uint8_t> rgb8;    // [frames, base_h, base_w, 3]
  std::vector<std::uint8_t> p2_rgb8; // optional [frames, final_h, final_w, 3]
  std::vector<float> audio_pcm_f32;  // optional interleaved 32 kHz stereo PCM
};

struct T2VRequest {
  std::vector<std::int32_t> token_ids;
  int width = 832;
  int height = 480;
  int frames = 39; // Snapped up to 17k + 5 (5, 22, 39, 56, ..., 124, ...)
  int steps = 20;
  float shift_video = 12.0F;
  float shift_audio = 3.0F;
  std::string sampler = "res_multistep"; // "res_multistep" | "euler"
  float upscale_factor = 1.0F;           // [1.0, 2.0]; > 1.0 activates 3D latent upscaler
  bool upscale_refine = true;            // When upscaling, run Pass-2 SplitSigmas refine
  float upscale_refine_ratio = 0.5F;     // Fraction of tail sigmas denoised in Pass 2
  std::uint64_t seed = 42ULL;
  std::vector<std::uint64_t> seeds;
  // Optional FL2VA start/end keyframes (packed RGB8 at base [height, width, 3],
  // and optionally at Pass-2 upscaled [final_h, final_w, 3] when upscaling).
  std::vector<std::uint8_t> first_frame_rgb8;
  std::vector<std::uint8_t> first_frame_p2_rgb8;
  std::vector<std::uint8_t> last_frame_rgb8;
  std::vector<std::uint8_t> last_frame_p2_rgb8;
  // Optional Ref2VA multimodal reference blocks & arbitrary AddGuide anchors.
  std::vector<RefBlockRequest> ref_blocks;
  std::vector<GuideRequest> guides;
};

struct ProgressEvent {
  std::string stage; // "text_encode" | "prepare_cond" | "denoise" | "latent_upscale" | "refine" | "vae_decode" | "audio_decode"
  int step = 0;
  int total_steps = 0;
  double step_ms = 0.0;
  double elapsed_ms = 0.0;
  double progress = 0.0;
  int video_index = 0;
  int batch_size = 1;
};

using ProgressCallback = std::function<void(const ProgressEvent &)>;
using CancelCheck = std::function<bool()>;
using VideoCallback = std::function<void(
    int video_index, std::uint64_t seed, int width, int height, int frames,
    int fps, int audio_sample_rate, int audio_channels,
    std::vector<std::uint8_t> &&rgb_u8, std::vector<float> &&audio_pcm_f32)>;

struct T2VTimings {
  double load_text_ms = 0.0;
  double encode_text_ms = 0.0;
  double encode_keyframe_ms = 0.0;
  double load_dit_ms = 0.0;
  double prepare_cond_ms = 0.0;
  double denoise_ms = 0.0;
  double load_upscaler_ms = 0.0;
  double upscale_ms = 0.0;
  double pass2_denoise_ms = 0.0;
  double load_video_vae_ms = 0.0;
  double video_vae_decode_ms = 0.0;
  double load_audio_vae_ms = 0.0;
  double audio_vae_decode_ms = 0.0;
  double total_ms = 0.0;
  int dit_resident_blocks = 0;
};

struct T2VResult {
  int width = 0;
  int height = 0;
  int frames = 0;
  int fps = 24;
  int audio_sample_rate = 32000;
  int audio_channels = 2;
  T2VTimings timings;
};

// Snap frame count up to MiniMax H3's 17k + 5 grid (min 5).
int align_frame_count(int n);
int video_latent_t_for_frames(int aligned_frames);
int audio_latent_t_for_frames(int aligned_frames);

// Compute shifted flow schedule sigmas (length steps + 1, from 1.0 down to 0.0).
std::vector<float> compute_shifted_sigmas(int steps, float shift);

class T2VRecipe {
public:
  T2VRecipe(DeviceId dev, T2VRecipeConfig config);
  T2VRecipe(std::vector<DeviceId> devices, T2VRecipeConfig config);
  ~T2VRecipe();

  T2VRecipe(const T2VRecipe &) = delete;
  T2VRecipe &operator=(const T2VRecipe &) = delete;

  T2VResult generate(const T2VRequest &req,
                     const ProgressCallback &on_progress = nullptr,
                     const CancelCheck &is_cancelled = nullptr,
                     const VideoCallback &on_video = nullptr);

  // Thread-safe concurrent entry point for Multi-GPU Pipeline Parallelism.
  T2VResult generate_pp(const T2VRequest &req,
                        const ProgressCallback &on_progress = nullptr,
                        const CancelCheck &is_cancelled = nullptr,
                        const VideoCallback &on_video = nullptr) const;

  const T2VRecipeConfig &config() const { return cfg_; }
  double startup_load_ms() const { return startup_load_ms_; }
  DeviceId device() const noexcept { return dev_; }
  const std::vector<DeviceId> &devices() const noexcept { return devices_; }
  bool is_pp() const noexcept { return pp_ != nullptr; }
  cudaStream_t stream() const noexcept { return stream_.get(); }

private:
  struct PpEngine;

  DeviceId dev_;
  std::vector<DeviceId> devices_;
  T2VRecipeConfig cfg_;
  gpu::Stream stream_;
  gpu::CublasHandle blas_;

  std::unique_ptr<models::minimax_h3::DiT> dit_;
  std::unique_ptr<PpEngine> pp_;
  models::HostPromptCache prompt_cache_;
  double startup_load_ms_ = 0.0;
};

} // namespace mdit::recipes::minimax_h3
