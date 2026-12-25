#pragma once

#include <cstddef>

namespace mdit::gpu {

constexpr std::size_t align_up_256(std::size_t bytes) noexcept {
  return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

} // namespace mdit::gpu
