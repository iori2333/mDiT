#pragma once

namespace mdit::ffi::krea2 {
class Krea2T2IHandle;
}

#include "mdit/src/ffi/krea2_t2i.rs.h"
#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace mdit::recipes::krea2 {
class T2IRecipe;
}

namespace mdit::ffi::krea2 {

class Krea2T2IHandle {
public:
  explicit Krea2T2IHandle(
      std::unique_ptr<mdit::recipes::krea2::T2IRecipe> inner);
  ~Krea2T2IHandle();

  double startup_load_ms() const;
  T2IResultFfi generate(const T2IRequestFfi &req, ProgressSink &sink);

private:
  std::unique_ptr<mdit::recipes::krea2::T2IRecipe> inner_;
};

std::unique_ptr<Krea2T2IHandle>
create_krea2_t2i(std::int32_t device_id, rust::Str qwen3vl_path,
                 rust::Str dit_path, rust::Str vae_path,
                 rust::Slice<const LoraSpecFfi> loras,
                 std::int32_t residency);

} // namespace mdit::ffi::krea2
