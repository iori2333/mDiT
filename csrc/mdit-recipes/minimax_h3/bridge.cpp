#include "mdit-recipes/minimax_h3/bridge.hpp"

#include "cuda/runtime.hpp"
#include "mdit-recipes/minimax_h3/t2v.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mdit::ffi::minimax_h3 {
namespace {

mdit::recipes::minimax_h3::ResidencyMode parse_residency_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::minimax_h3::ResidencyMode::STAGE_PARTITIONED;
  case 1:
    return mdit::recipes::minimax_h3::ResidencyMode::DIT_RESIDENT;
  default:
    throw std::invalid_argument("Invalid MiniMax H3 residency mode integer");
  }
}

mdit::recipes::minimax_h3::T2VRequest
convert_request(const T2VRequestFfi &req_ffi) {
  mdit::recipes::minimax_h3::T2VRequest req;
  req.token_ids.assign(req_ffi.token_ids.begin(), req_ffi.token_ids.end());
  req.width = req_ffi.width;
  req.height = req_ffi.height;
  req.frames = req_ffi.frames;
  req.steps = req_ffi.steps;
  req.shift_video = req_ffi.shift_video;
  req.shift_audio = req_ffi.shift_audio;
  req.sampler.assign(req_ffi.sampler.data(), req_ffi.sampler.size());
  req.upscale_factor = req_ffi.upscale_factor;
  req.upscale_refine = req_ffi.upscale_refine;
  req.upscale_refine_ratio = req_ffi.upscale_refine_ratio;
  req.seed = req_ffi.seed;
  req.seeds.assign(req_ffi.seeds.begin(), req_ffi.seeds.end());
  req.first_frame_rgb8.assign(req_ffi.first_frame_rgb8.begin(),
                              req_ffi.first_frame_rgb8.end());
  req.first_frame_p2_rgb8.assign(req_ffi.first_frame_p2_rgb8.begin(),
                                 req_ffi.first_frame_p2_rgb8.end());
  req.last_frame_rgb8.assign(req_ffi.last_frame_rgb8.begin(),
                             req_ffi.last_frame_rgb8.end());
  req.last_frame_p2_rgb8.assign(req_ffi.last_frame_p2_rgb8.begin(),
                                req_ffi.last_frame_p2_rgb8.end());
  req.ref_blocks.reserve(req_ffi.ref_blocks.size());
  for (const auto &rb : req_ffi.ref_blocks) {
    mdit::recipes::minimax_h3::RefBlockRequest dst;
    dst.kind = rb.kind;
    dst.width = rb.width;
    dst.height = rb.height;
    dst.frames = rb.frames;
    dst.rgb8.assign(rb.rgb8.begin(), rb.rgb8.end());
    dst.audio_pcm_f32.assign(rb.audio_pcm_f32.begin(), rb.audio_pcm_f32.end());
    req.ref_blocks.push_back(std::move(dst));
  }
  req.guides.reserve(req_ffi.guides.size());
  for (const auto &g : req_ffi.guides) {
    mdit::recipes::minimax_h3::GuideRequest dst;
    dst.frame_idx = g.frame_idx;
    dst.frames = g.frames;
    dst.rgb8.assign(g.rgb8.begin(), g.rgb8.end());
    dst.p2_rgb8.assign(g.p2_rgb8.begin(), g.p2_rgb8.end());
    dst.audio_pcm_f32.assign(g.audio_pcm_f32.begin(), g.audio_pcm_f32.end());
    req.guides.push_back(std::move(dst));
  }
  return req;
}

T2VResultFfi
convert_result(const mdit::recipes::minimax_h3::T2VResult &res) {
  T2VResultFfi out;
  out.width = res.width;
  out.height = res.height;
  out.frames = res.frames;
  out.fps = res.fps;
  out.audio_sample_rate = res.audio_sample_rate;
  out.audio_channels = res.audio_channels;
  out.timings.load_text_ms = res.timings.load_text_ms;
  out.timings.encode_text_ms = res.timings.encode_text_ms;
  out.timings.encode_keyframe_ms = res.timings.encode_keyframe_ms;
  out.timings.load_dit_ms = res.timings.load_dit_ms;
  out.timings.prepare_cond_ms = res.timings.prepare_cond_ms;
  out.timings.denoise_ms = res.timings.denoise_ms;
  out.timings.load_upscaler_ms = res.timings.load_upscaler_ms;
  out.timings.upscale_ms = res.timings.upscale_ms;
  out.timings.pass2_denoise_ms = res.timings.pass2_denoise_ms;
  out.timings.load_video_vae_ms = res.timings.load_video_vae_ms;
  out.timings.video_vae_decode_ms = res.timings.video_vae_decode_ms;
  out.timings.load_audio_vae_ms = res.timings.load_audio_vae_ms;
  out.timings.audio_vae_decode_ms = res.timings.audio_vae_decode_ms;
  out.timings.total_ms = res.timings.total_ms;
  out.timings.dit_resident_blocks = res.timings.dit_resident_blocks;
  return out;
}

} // namespace

MiniMaxH3T2VHandle::MiniMaxH3T2VHandle(
    std::unique_ptr<mdit::recipes::minimax_h3::T2VRecipe> inner)
    : inner_(std::move(inner)) {}

MiniMaxH3T2VHandle::~MiniMaxH3T2VHandle() = default;

double MiniMaxH3T2VHandle::startup_load_ms() const {
  return inner_->startup_load_ms();
}

T2VResultFfi MiniMaxH3T2VHandle::generate(const T2VRequestFfi &req_ffi,
                                          ProgressSink &sink) {
  auto req = convert_request(req_ffi);
  auto on_progress =
      [&sink](const mdit::recipes::minimax_h3::ProgressEvent &ev) {
        emit_progress(sink, rust::Str(ev.stage.data(), ev.stage.size()),
                      ev.step, ev.total_steps, ev.step_ms, ev.elapsed_ms,
                      ev.progress, ev.video_index, ev.batch_size);
      };
  auto on_cancel = [&sink]() -> bool { return is_cancelled(sink); };
  auto on_video = [&sink](int video_index, std::uint64_t seed, int width,
                          int height, int frames, int fps,
                          int audio_sample_rate, int audio_channels,
                          std::vector<std::uint8_t> &&rgb_u8,
                          std::vector<float> &&audio_pcm_f32) {
    emit_video(
        sink, video_index, seed, width, height, frames, fps, audio_sample_rate,
        audio_channels,
        rust::Slice<const std::uint8_t>(rgb_u8.data(), rgb_u8.size()),
        rust::Slice<const float>(audio_pcm_f32.data(), audio_pcm_f32.size()));
  };

  return convert_result(inner_->generate(req, on_progress, on_cancel, on_video));
}

T2VResultFfi MiniMaxH3T2VHandle::generate_pp(const T2VRequestFfi &req_ffi,
                                             ProgressSink &sink) const {
  auto req = convert_request(req_ffi);
  auto on_progress =
      [&sink](const mdit::recipes::minimax_h3::ProgressEvent &ev) {
        emit_progress(sink, rust::Str(ev.stage.data(), ev.stage.size()),
                      ev.step, ev.total_steps, ev.step_ms, ev.elapsed_ms,
                      ev.progress, ev.video_index, ev.batch_size);
      };
  auto on_cancel = [&sink]() -> bool { return is_cancelled(sink); };
  auto on_video = [&sink](int video_index, std::uint64_t seed, int width,
                          int height, int frames, int fps,
                          int audio_sample_rate, int audio_channels,
                          std::vector<std::uint8_t> &&rgb_u8,
                          std::vector<float> &&audio_pcm_f32) {
    emit_video(
        sink, video_index, seed, width, height, frames, fps, audio_sample_rate,
        audio_channels,
        rust::Slice<const std::uint8_t>(rgb_u8.data(), rgb_u8.size()),
        rust::Slice<const float>(audio_pcm_f32.data(), audio_pcm_f32.size()));
  };

  return convert_result(
      inner_->generate_pp(req, on_progress, on_cancel, on_video));
}

std::unique_ptr<MiniMaxH3T2VHandle>
create_minimax_h3_t2v(std::int32_t device_id, rust::Str qwen3vl_path,
                      rust::Str dit_path, rust::Str video_vae_path,
                      rust::Str audio_vae_path,
                      rust::Str latent_upscaler_path,
                      rust::Slice<const LoraSpecFfi> loras,
                      std::int32_t residency) {
  mdit::recipes::minimax_h3::T2VRecipeConfig cfg;
  cfg.qwen3vl_path.assign(qwen3vl_path.data(), qwen3vl_path.size());
  cfg.dit_path.assign(dit_path.data(), dit_path.size());
  cfg.video_vae_path.assign(video_vae_path.data(), video_vae_path.size());
  cfg.audio_vae_path.assign(audio_vae_path.data(), audio_vae_path.size());
  cfg.latent_upscaler_path.assign(latent_upscaler_path.data(),
                                  latent_upscaler_path.size());
  cfg.residency = parse_residency_i32(residency);
  cfg.loras.reserve(loras.size());
  for (const auto &l : loras) {
    cfg.loras.push_back(mdit::models::LoraSpec{
        std::string(l.path.data(), l.path.size()), l.strength});
  }
  auto inner = std::make_unique<mdit::recipes::minimax_h3::T2VRecipe>(
      mdit::gpu::device_from_ordinal(device_id), std::move(cfg));
  return std::make_unique<MiniMaxH3T2VHandle>(std::move(inner));
}

std::unique_ptr<MiniMaxH3T2VHandle>
create_minimax_h3_t2v_pp(rust::Slice<const std::int32_t> device_ids,
                         rust::Str qwen3vl_path, rust::Str dit_path,
                         rust::Str video_vae_path, rust::Str audio_vae_path,
                         rust::Str latent_upscaler_path,
                         rust::Slice<const LoraSpecFfi> loras,
                         std::int32_t residency) {
  std::vector<mdit::DeviceId> devs;
  devs.reserve(device_ids.size());
  for (std::int32_t id : device_ids) {
    devs.push_back(mdit::gpu::device_from_ordinal(id));
  }
  mdit::recipes::minimax_h3::T2VRecipeConfig cfg;
  cfg.qwen3vl_path.assign(qwen3vl_path.data(), qwen3vl_path.size());
  cfg.dit_path.assign(dit_path.data(), dit_path.size());
  cfg.video_vae_path.assign(video_vae_path.data(), video_vae_path.size());
  cfg.audio_vae_path.assign(audio_vae_path.data(), audio_vae_path.size());
  cfg.latent_upscaler_path.assign(latent_upscaler_path.data(),
                                  latent_upscaler_path.size());
  cfg.residency = parse_residency_i32(residency);
  cfg.loras.reserve(loras.size());
  for (const auto &l : loras) {
    cfg.loras.push_back(mdit::models::LoraSpec{
        std::string(l.path.data(), l.path.size()), l.strength});
  }
  auto inner = std::make_unique<mdit::recipes::minimax_h3::T2VRecipe>(
      std::move(devs), std::move(cfg));
  return std::make_unique<MiniMaxH3T2VHandle>(std::move(inner));
}

} // namespace mdit::ffi::minimax_h3
