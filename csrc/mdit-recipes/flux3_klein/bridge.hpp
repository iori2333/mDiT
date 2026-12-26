#pragma once

namespace mdit::ffi::flux3_klein {
class Flux3KleinT2IHandle;
class Flux3KleinI2IHandle;
} // namespace mdit::ffi::flux3_klein

#include "mdit/src/ffi/flux3_klein.rs.h"
#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace mdit::recipes::flux3_klein {
class T2IRecipe;
class I2IRecipe;
} // namespace mdit::recipes::flux3_klein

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

class Flux3KleinI2IHandle {
public:
  explicit Flux3KleinI2IHandle(
      std::unique_ptr<mdit::recipes::flux3_klein::I2IRecipe> inner);
  ~Flux3KleinI2IHandle();

  double startup_load_ms() const;
  I2IResultFfi generate(const I2IRequestFfi &req, ProgressSink &sink);

private:
  std::unique_ptr<mdit::recipes::flux3_klein::I2IRecipe> inner_;
};

std::unique_ptr<Flux3KleinT2IHandle>
create_flux3_klein_t2i(std::int32_t device_id, rust::Str qwen3vl_path,
                       rust::Str dit_path, rust::Str vae_path,
                       std::int32_t residency);

std::unique_ptr<Flux3KleinI2IHandle>
create_flux3_klein_i2i(std::int32_t device_id, rust::Str qwen3vl_path,
                       rust::Str dit_path, rust::Str vae_path,
                       std::int32_t residency);

} // namespace mdit::ffi::flux3_klein
