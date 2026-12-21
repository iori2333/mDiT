#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit {

class CancelledError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

using DeviceId = std::uint8_t;

enum class WeightDType : std::uint8_t {
  I8,
  U8,
  F8_E4M3,
  F16,
  BF16,
  F32,
  BOOL,
};

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0F;
};

} // namespace mdit
