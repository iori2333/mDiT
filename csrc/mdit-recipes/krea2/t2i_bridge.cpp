#include "mdit-recipes/krea2/t2i_bridge.hpp"

#include "cuda/runtime.hpp"
#include "mdit-recipes/krea2/t2i.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mdit::ffi::krea2 {

namespace {

mdit::recipes::krea2::ResidencyMode parse_residency_i32(std::int32_t v) {
  switch (v) {
  case 0:
    return mdit::recipes::krea2::ResidencyMode::STAGE_PARTITIONED;
  case 1:
    return mdit::recipes::krea2::ResidencyMode::DIT_RESIDENT;
  case 2:
    return mdit::recipes::krea2::ResidencyMode::ALL_RESIDENT;
  default:
    throw std::invalid_argument("Invalid residency mode integer");
  }
}

} // namespace

Krea2T2IHandle::Krea2T2IHandle(
    std::unique_ptr<mdit::recipes::krea2::T2IRecipe> inner)
    : inner_(std::move(inner)) {}

Krea2T2IHandle::~Krea2T2IHandle() = default;

double Krea2T2IHandle::startup_load_ms() const {
  return inner_->startup_load_ms();
}

T2IResultFfi Krea2T2IHandle::generate(const T2IRequestFfi &req_ffi,
                                      ProgressSink &sink) {
  mdit::recipes::krea2::T2IRequest req;
  req.positive_token_ids.assign(req_ffi.positive_token_ids.begin(),
                                req_ffi.positive_token_ids.end());
  req.positive_strip_prefix = req_ffi.positive_strip_prefix;
  req.negative_token_ids.assign(req_ffi.negative_token_ids.begin(),
                                req_ffi.negative_token_ids.end());
  req.negative_strip_prefix = req_ffi.negative_strip_prefix;
  req.width = req_ffi.width;
  req.height = req_ffi.height;
  req.steps = req_ffi.steps;
  req.cfg_scale = req_ffi.cfg_scale;
  req.shift = req_ffi.shift;
  req.seed = req_ffi.seed;
  req.vae_tile_size = req_ffi.vae_tile_size;
  req.vae_tile_overlap = req_ffi.vae_tile_overlap;
  req.use_cuda_graph = req_ffi.use_cuda_graph;

  auto cb = [&sink](const mdit::recipes::krea2::ProgressEvent &ev) {
    emit_progress(sink, rust::Str(ev.stage.data(), ev.stage.size()), ev.step,
                  ev.total_steps, ev.step_ms, ev.elapsed_ms, ev.progress);
  };
  auto cancel_cb = [&sink]() -> bool { return is_cancelled(sink); };

  const auto res = inner_->generate(req, cb, cancel_cb);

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

std::unique_ptr<Krea2T2IHandle>
create_krea2_t2i(std::int32_t device_id, rust::Str qwen3vl_path,
                 rust::Str dit_path, rust::Str vae_path,
                 rust::Slice<const LoraSpecFfi> loras,
                 std::int32_t residency) {
  mdit::recipes::krea2::T2IRecipeConfig cfg;
  cfg.qwen3vl_path.assign(qwen3vl_path.data(), qwen3vl_path.size());
  cfg.dit_path.assign(dit_path.data(), dit_path.size());
  cfg.vae_path.assign(vae_path.data(), vae_path.size());
  cfg.residency = parse_residency_i32(residency);
  cfg.loras.reserve(loras.size());
  for (const auto &l : loras) {
    cfg.loras.push_back(mdit::models::LoraSpec{
        std::string(l.path.data(), l.path.size()), l.strength});
  }
  auto inner = std::make_unique<mdit::recipes::krea2::T2IRecipe>(
      mdit::gpu::device_from_ordinal(device_id), std::move(cfg));
  return std::make_unique<Krea2T2IHandle>(std::move(inner));
}

} // namespace mdit::ffi::krea2
