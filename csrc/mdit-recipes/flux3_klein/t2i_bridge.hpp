#pragma once

namespace mdit::ffi::flux3_klein {
class Flux3KleinT2IHandle;
}

#include "mdit/src/ffi/flux3_klein_t2i.rs.h"
#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace mdit::recipes::flux3_klein {
class T2IRecipe;
}

namespace mdit::ffi::flux3_klein {

class Flux3KleinT2IHandle {
public:
  explicit Flux3KleinT2IHandle(
      std::unique_ptr<mdit::recipes::flux3_klein::T2IRecipe> inner);
  ~Flux3KleinT2IHandle();

  double startup_load_ms() const;
  T2IResultFfi generate(const T2IRequestFfi &req, ProgressSink &sink);

private:
  std::unique_ptr<mdit::recipes::flux3_klein::T2IRecipe> inner_;
};

std::unique_ptr<Flux3KleinT2IHandle>
create_flux3_klein_t2i(std::int32_t device_id, rust::Str qwen3vl_path,
                       rust::Str dit_path, rust::Str vae_path,
                       std::int32_t residency);

} // namespace mdit::ffi::flux3_klein
