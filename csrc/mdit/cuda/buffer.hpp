#pragma once

#include "types.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {

constexpr std::size_t align_up_256(std::size_t bytes) noexcept {
  return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

struct BufferView {
  DeviceId device;
  void *data;
  std::size_t bytes;
  cudaEvent_t ready;
};

// Bump/offset slicer over a single preallocated GPU workspace so every tensor
// receives a stable 256-byte-aligned device address suitable for CUDA Graphs.
class StaticArenaView {
public:
  StaticArenaView() noexcept = default;
  StaticArenaView(std::byte *base, std::size_t capacity) noexcept
      : base_(base), capacity_(capacity), offset_(0) {}

  void reset() noexcept { offset_ = 0; }
  std::size_t used_bytes() const noexcept { return offset_; }
  std::size_t capacity_bytes() const noexcept { return capacity_; }

  std::byte *alloc_bytes(std::size_t bytes) {
    const std::size_t aligned = align_up_256(bytes);
    if (offset_ + aligned > capacity_) {
      throw std::runtime_error("StaticArenaView capacity exceeded.");
    }
    std::byte *ptr = base_ + offset_;
    offset_ += aligned;
    return ptr;
  }

  template <typename T> T *alloc(std::size_t count) {
    return reinterpret_cast<T *>(alloc_bytes(count * sizeof(T)));
  }

private:
  std::byte *base_ = nullptr;
  std::size_t capacity_ = 0;
  std::size_t offset_ = 0;
};

} // namespace mdit::gpu
