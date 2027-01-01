#pragma once

namespace mdit::ffi::minimax_h3 {
class MiniMaxH3T2VHandle;
} // namespace mdit::ffi::minimax_h3

#include "mdit/src/ffi/minimax_h3.rs.h"
#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace mdit::recipes::minimax_h3 {
class T2VRecipe;
} // namespace mdit::recipes::minimax_h3

namespace mdit::ffi::minimax_h3 {

class MiniMaxH3T2VHandle {
public:
  explicit MiniMaxH3T2VHandle(
      std::unique_ptr<mdit::recipes::minimax_h3::T2VRecipe> inner);
  ~MiniMaxH3T2VHandle();

  double startup_load_ms() const;
  T2VResultFfi generate(const T2VRequestFfi &req, ProgressSink &sink);
  T2VResultFfi generate_pp(const T2VRequestFfi &req, ProgressSink &sink) const;

private:
  std::unique_ptr<mdit::recipes::minimax_h3::T2VRecipe> inner_;
};

std::unique_ptr<MiniMaxH3T2VHandle>
create_minimax_h3_t2v(std::int32_t device_id, rust::Str qwen3vl_path,
                      rust::Str dit_path, rust::Str video_vae_path,
                      rust::Str audio_vae_path,
                      rust::Str latent_upscaler_path,
                      rust::Slice<const LoraSpecFfi> loras,
                      std::int32_t residency);

std::unique_ptr<MiniMaxH3T2VHandle>
create_minimax_h3_t2v_pp(rust::Slice<const std::int32_t> device_ids,
                         rust::Str qwen3vl_path, rust::Str dit_path,
                         rust::Str video_vae_path, rust::Str audio_vae_path,
                         rust::Str latent_upscaler_path,
                         rust::Slice<const LoraSpecFfi> loras,
                         std::int32_t residency);

} // namespace mdit::ffi::minimax_h3
