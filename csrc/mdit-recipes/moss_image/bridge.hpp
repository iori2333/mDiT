#pragma once

namespace mdit::ffi::moss_image {
class MossImageT2IHandle;
class MossImageI2IHandle;
} // namespace mdit::ffi::moss_image

#include "mdit/src/ffi/moss_image.rs.h"
#include "rust/cxx.h"

#include <cstdint>
#include <memory>

namespace mdit::recipes::moss_image {
class T2IRecipe;
class I2IRecipe;
} // namespace mdit::recipes::moss_image

namespace mdit::ffi::moss_image {

class MossImageT2IHandle {
public:
  explicit MossImageT2IHandle(
      std::unique_ptr<mdit::recipes::moss_image::T2IRecipe> inner);
  ~MossImageT2IHandle();

  double startup_load_ms() const;
  T2IResultFfi generate(const T2IRequestFfi &req, ProgressSink &sink);

private:
  std::unique_ptr<mdit::recipes::moss_image::T2IRecipe> inner_;
};

class MossImageI2IHandle {
public:
  explicit MossImageI2IHandle(
      std::unique_ptr<mdit::recipes::moss_image::I2IRecipe> inner);
  ~MossImageI2IHandle();

  double startup_load_ms() const;
  I2IResultFfi generate(const I2IRequestFfi &req, ProgressSink &sink);

private:
  std::unique_ptr<mdit::recipes::moss_image::I2IRecipe> inner_;
};

std::unique_ptr<MossImageT2IHandle>
create_moss_image_t2i(std::int32_t device_id, rust::Str qwen35_path,
                      rust::Str dit_path, rust::Str vae_path,
                      std::int32_t residency);

std::unique_ptr<MossImageI2IHandle>
create_moss_image_i2i(std::int32_t device_id, rust::Str qwen35_path,
                      rust::Str dit_path, rust::Str vae_path,
                      rust::Slice<const LoraSpecFfi> loras,
                      std::int32_t residency);

} // namespace mdit::ffi::moss_image
