#include "mdit-recipes/moss_image/bridge.hpp"

#include "cuda/runtime.hpp"
#include "mdit-recipes/moss_image/i2i.hpp"
#include "mdit-recipes/moss_image/t2i.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mdit::ffi::moss_image {
namespace {

mdit::recipes::moss_image::ResidencyMode parse_residency_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::moss_image::ResidencyMode::STAGE_PARTITIONED;
  case 1:
    return mdit::recipes::moss_image::ResidencyMode::DIT_RESIDENT;
  case 2:
    return mdit::recipes::moss_image::ResidencyMode::ALL_RESIDENT;
  default:
    throw std::invalid_argument("Invalid residency mode integer");
  }
}

mdit::recipes::moss_image::SamplerType parse_sampler_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::moss_image::SamplerType::ER_SDE;
  case 1:
    return mdit::recipes::moss_image::SamplerType::EULER;
  default:
    throw std::invalid_argument("Invalid MOSS-Image sampler integer");
  }
}

mdit::recipes::moss_image::SchedulerType parse_scheduler_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::moss_image::SchedulerType::SIMPLE;
  case 1:
    return mdit::recipes::moss_image::SchedulerType::NORMAL;
  default:
    throw std::invalid_argument("Invalid MOSS-Image scheduler integer");
  }
}

mdit::recipes::moss_image::I2IMode parse_i2i_mode_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::moss_image::I2IMode::EDIT;
  case 1:
    return mdit::recipes::moss_image::I2IMode::SDEDIT;
  default:
    throw std::invalid_argument("Invalid MOSS-Image I2I mode integer");
  }
}

mdit::recipes::moss_image::ImageInput
convert_image_input(const ImageInputFfi &src) {
  mdit::recipes::moss_image::ImageInput out;
  out.width = src.width;
  out.height = src.height;
  out.rgb_u8.assign(src.rgb_u8.begin(), src.rgb_u8.end());
  return out;
}

auto make_progress_cb(ProgressSink &sink) {
  return [&sink](const mdit::recipes::moss_image::ProgressEvent &ev) {
    emit_progress(sink, rust::Str(ev.stage.data(), ev.stage.size()), ev.step,
                  ev.total_steps, ev.step_ms, ev.elapsed_ms, ev.progress);
  };
}

auto make_cancel_cb(ProgressSink &sink) {
  return [&sink]() -> bool { return is_cancelled(sink); };
}

} // namespace

MossImageT2IHandle::MossImageT2IHandle(
    std::unique_ptr<mdit::recipes::moss_image::T2IRecipe> inner)
    : inner_(std::move(inner)) {}

MossImageT2IHandle::~MossImageT2IHandle() = default;

double MossImageT2IHandle::startup_load_ms() const {
  return inner_->startup_load_ms();
}

T2IResultFfi MossImageT2IHandle::generate(const T2IRequestFfi &req_ffi,
                                          ProgressSink &sink) {
  mdit::recipes::moss_image::T2IRequest req;
  req.pos_token_ids.assign(req_ffi.pos_token_ids.begin(),
                           req_ffi.pos_token_ids.end());
  req.neg_token_ids.assign(req_ffi.neg_token_ids.begin(),
                           req_ffi.neg_token_ids.end());
  req.width = req_ffi.width;
  req.height = req_ffi.height;
  req.steps = req_ffi.steps;
  req.cfg_scale = req_ffi.cfg_scale;
  req.shift = req_ffi.shift;
  req.sampler = parse_sampler_i32(req_ffi.sampler);
  req.slg_layer = req_ffi.slg_layer;
  req.slg_start_percent = req_ffi.slg_start_percent;
  req.slg_end_percent = req_ffi.slg_end_percent;
  req.seed = req_ffi.seed;
  req.vae_tile_size = req_ffi.vae_tile_size;
  req.vae_tile_overlap = req_ffi.vae_tile_overlap;
  req.use_cuda_graph = req_ffi.use_cuda_graph;

  const auto res =
      inner_->generate(req, make_progress_cb(sink), make_cancel_cb(sink));

  T2IResultFfi out;
  out.width = res.width;
  out.height = res.height;
  extend_bytes(out.rgb_u8,
               rust::Slice<const std::uint8_t>(res.rgb_u8.data(),
                                               res.rgb_u8.size()));
  out.timings.load_text_ms = res.timings.load_text_ms;
  out.timings.encode_text_ms = res.timings.encode_text_ms;
  out.timings.load_dit_ms = res.timings.load_dit_ms;
  out.timings.prepare_cond_ms = res.timings.prepare_cond_ms;
  out.timings.graph_capture_ms = res.timings.graph_capture_ms;
  out.timings.denoise_ms = res.timings.denoise_ms;
  out.timings.load_vae_ms = res.timings.load_vae_ms;
  out.timings.vae_decode_ms = res.timings.vae_decode_ms;
  out.timings.total_ms = res.timings.total_ms;
  return out;
}

MossImageI2IHandle::MossImageI2IHandle(
    std::unique_ptr<mdit::recipes::moss_image::I2IRecipe> inner)
    : inner_(std::move(inner)) {}

MossImageI2IHandle::~MossImageI2IHandle() = default;

double MossImageI2IHandle::startup_load_ms() const {
  return inner_->startup_load_ms();
}

I2IResultFfi MossImageI2IHandle::generate(const I2IRequestFfi &req_ffi,
                                          ProgressSink &sink) {
  mdit::recipes::moss_image::I2IRequest req;
  req.pos_token_ids.assign(req_ffi.pos_token_ids.begin(),
                           req_ffi.pos_token_ids.end());
  req.neg_token_ids.assign(req_ffi.neg_token_ids.begin(),
                           req_ffi.neg_token_ids.end());
  req.mode = parse_i2i_mode_i32(req_ffi.mode);
  req.ref_images.reserve(req_ffi.ref_images.size());
  for (const auto &ri : req_ffi.ref_images) {
    req.ref_images.push_back(convert_image_input(ri));
  }
  req.init_image = convert_image_input(req_ffi.init_image);
  req.reuse_first_ref_as_init = req_ffi.reuse_first_ref_as_init;
  req.width = req_ffi.width;
  req.height = req_ffi.height;
  req.steps = req_ffi.steps;
  req.denoise = req_ffi.denoise;
  req.cfg_scale = req_ffi.cfg_scale;
  req.shift = req_ffi.shift;
  req.sampler = parse_sampler_i32(req_ffi.sampler);
  req.scheduler = parse_scheduler_i32(req_ffi.scheduler);
  req.slg_layer = req_ffi.slg_layer;
  req.slg_start_percent = req_ffi.slg_start_percent;
  req.slg_end_percent = req_ffi.slg_end_percent;
  req.seed = req_ffi.seed;
  req.vae_tile_size = req_ffi.vae_tile_size;
  req.vae_tile_overlap = req_ffi.vae_tile_overlap;
  req.use_cuda_graph = req_ffi.use_cuda_graph;

  const auto res =
      inner_->generate(req, make_progress_cb(sink), make_cancel_cb(sink));

  I2IResultFfi out;
  out.width = res.width;
  out.height = res.height;
  extend_bytes(out.rgb_u8,
               rust::Slice<const std::uint8_t>(res.rgb_u8.data(),
                                               res.rgb_u8.size()));
  out.timings.load_vae_ms = res.timings.load_vae_ms;
  out.timings.vae_encode_ms = res.timings.vae_encode_ms;
  out.timings.load_text_ms = res.timings.load_text_ms;
  out.timings.encode_text_ms = res.timings.encode_text_ms;
  out.timings.load_dit_ms = res.timings.load_dit_ms;
  out.timings.prepare_cond_ms = res.timings.prepare_cond_ms;
  out.timings.preprocess_refs_ms = res.timings.preprocess_refs_ms;
  out.timings.graph_capture_ms = res.timings.graph_capture_ms;
  out.timings.denoise_ms = res.timings.denoise_ms;
  out.timings.vae_decode_ms = res.timings.vae_decode_ms;
  out.timings.total_ms = res.timings.total_ms;
  return out;
}

std::unique_ptr<MossImageT2IHandle>
create_moss_image_t2i(std::int32_t device_id, rust::Str qwen35_path,
                      rust::Str dit_path, rust::Str vae_path,
                      std::int32_t residency) {
  mdit::recipes::moss_image::T2IRecipeConfig cfg;
  cfg.qwen35_path.assign(qwen35_path.data(), qwen35_path.size());
  cfg.dit_path.assign(dit_path.data(), dit_path.size());
  cfg.vae_path.assign(vae_path.data(), vae_path.size());
  cfg.residency = parse_residency_i32(residency);
  auto inner = std::make_unique<mdit::recipes::moss_image::T2IRecipe>(
      mdit::gpu::device_from_ordinal(device_id), std::move(cfg));
  return std::make_unique<MossImageT2IHandle>(std::move(inner));
}

std::unique_ptr<MossImageI2IHandle>
create_moss_image_i2i(std::int32_t device_id, rust::Str qwen35_path,
                      rust::Str dit_path, rust::Str vae_path,
                      rust::Slice<const LoraSpecFfi> loras,
                      std::int32_t residency) {
  mdit::recipes::moss_image::T2IRecipeConfig cfg;
  cfg.qwen35_path.assign(qwen35_path.data(), qwen35_path.size());
  cfg.dit_path.assign(dit_path.data(), dit_path.size());
  cfg.vae_path.assign(vae_path.data(), vae_path.size());
  cfg.loras.reserve(loras.size());
  for (const auto &l : loras) {
    cfg.loras.push_back(mdit::models::LoraSpec{
        std::string(l.path.data(), l.path.size()), l.strength});
  }
  cfg.residency = parse_residency_i32(residency);
  auto inner = std::make_unique<mdit::recipes::moss_image::I2IRecipe>(
      mdit::gpu::device_from_ordinal(device_id), std::move(cfg));
  return std::make_unique<MossImageI2IHandle>(std::move(inner));
}

} // namespace mdit::ffi::moss_image
