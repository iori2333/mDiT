#pragma once
#include "rust/cxx.h"
#include "models/qwen21/session.hpp"
#include <cstdint>
namespace mdit::models::qwen21 {
struct Params;
struct Sink;
void infer(Session &, const Params &, rust::Slice<const uint8_t>, rust::Slice<uint8_t>,
           Sink &);
} // namespace mdit::models::qwen21
