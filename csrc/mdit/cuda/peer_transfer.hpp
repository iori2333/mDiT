#pragma once

#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <mutex>

namespace mdit::gpu {

// Pure CUDA Runtime asynchronous device-to-device activation transfer (zero NCCL).
// Automatically uses direct Peer-to-Peer (`cudaMemcpyPeerAsync`) when topology
// supports it (NVLink / same PCIe switch), and transparently falls back to
// double-buffered pinned host staging (`src_copy_stream` D2H -> cross-device
// Event -> `dst_copy_stream` H2D) on consumer PHB PCIe topologies.
class PeerTransfer {
public:
  PeerTransfer(DeviceId src_dev, DeviceId dst_dev)
      : src_dev_(src_dev), dst_dev_(dst_dev), src_copy_stream_(src_dev),
        dst_copy_stream_(dst_dev), src_ready_(src_dev),
        d2h_done_{Event(src_dev), Event(src_dev)},
        h2d_done_{Event(dst_dev), Event(dst_dev)} {
    if (src_dev_ == dst_dev_) {
      p2p_enabled_ = true;
      return;
    }
    int can_access = 0;
    const cudaError_t q = cudaDeviceCanAccessPeer(
        &can_access, static_cast<int>(dst_dev_), static_cast<int>(src_dev_));
    if (q == cudaSuccess && can_access != 0) {
      DeviceGuard g(dst_dev_);
      const cudaError_t en =
          cudaDeviceEnablePeerAccess(static_cast<int>(src_dev_), 0);
      if (en == cudaSuccess) {
        p2p_enabled_ = true;
      } else if (en == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
        p2p_enabled_ = true;
      } else {
        (void)cudaGetLastError();
        p2p_enabled_ = false;
      }
    } else if (q != cudaSuccess) {
      (void)cudaGetLastError();
    }
  }

  ~PeerTransfer() {
    for (int s = 0; s < 2; ++s) {
      if (!slot_used_[s]) {
        continue;
      }
      if (!p2p_enabled_) {
        DeviceGuard gs(src_dev_);
        (void)cudaEventSynchronize(d2h_done_[s].get());
      }
      {
        DeviceGuard gd(dst_dev_);
        (void)cudaEventSynchronize(h2d_done_[s].get());
      }
    }
  }

  PeerTransfer(const PeerTransfer &) = delete;
  PeerTransfer &operator=(const PeerTransfer &) = delete;

  bool p2p_enabled() const noexcept { return p2p_enabled_; }
  DeviceId src_device() const noexcept { return src_dev_; }
  DeviceId dst_device() const noexcept { return dst_dev_; }

  // Enqueue an asynchronous cross-device transfer:
  //   - Ordered after `src_compute_stream` (if non-null) finishes writing `src_ptr`.
  //   - Records `dst_ready_event` (optional, must belong to `dst_dev_`) once `dst_ptr`
  //     is completely populated on `dst_dev_`.
  //   - Orders `dst_compute_stream` (optional) after `dst_ptr` is ready.
  //   - When `order_src_after_read` is true and `src_compute_stream` is non-null,
  //     orders future work on `src_compute_stream` after `src_ptr` has been read
  //     so callers can immediately reuse `src_ptr` without host blocking.
  void copy_async(const void *src_ptr, cudaStream_t src_compute_stream,
                  void *dst_ptr, cudaStream_t dst_compute_stream,
                  cudaEvent_t dst_ready_event, std::size_t nbytes,
                  bool order_src_after_read = true) {
    if (nbytes == 0U) {
      if (dst_ready_event != nullptr) {
        DeviceGuard gd(dst_dev_);
        check_cuda(cudaEventRecord(dst_ready_event, dst_copy_stream_.get()),
                   "PeerTransfer record empty dst_ready");
      }
      return;
    }

    std::lock_guard<std::mutex> lock(mu_);

    if (src_dev_ == dst_dev_) {
      DeviceGuard g(src_dev_);
      cudaStream_t st =
          (src_compute_stream != nullptr) ? src_compute_stream : src_copy_stream_.get();
      check_cuda(cudaMemcpyAsync(dst_ptr, src_ptr, nbytes,
                                 cudaMemcpyDeviceToDevice, st),
                 "PeerTransfer same-device D2D");
      if (dst_ready_event != nullptr) {
        check_cuda(cudaEventRecord(dst_ready_event, st),
                   "PeerTransfer same-device record ready");
      }
      if (dst_compute_stream != nullptr && dst_compute_stream != st) {
        const int s = cursor_;
        cursor_ ^= 1;
        h2d_done_[s].record(st);
        slot_used_[s] = true;
        check_cuda(cudaStreamWaitEvent(dst_compute_stream, h2d_done_[s].get(), 0),
                   "PeerTransfer same-device wait");
      }
      return;
    }

    const int s = cursor_;
    cursor_ ^= 1;

    if (p2p_enabled_) {
      if (src_compute_stream != nullptr) {
        DeviceGuard gs(src_dev_);
        src_ready_.record(src_compute_stream);
      }
      {
        DeviceGuard gd(dst_dev_);
        if (src_compute_stream != nullptr) {
          check_cuda(
              cudaStreamWaitEvent(dst_copy_stream_.get(), src_ready_.get(), 0),
              "PeerTransfer P2P wait src_ready");
        }
        check_cuda(cudaMemcpyPeerAsync(dst_ptr, static_cast<int>(dst_dev_),
                                       src_ptr, static_cast<int>(src_dev_),
                                       nbytes, dst_copy_stream_.get()),
                   "PeerTransfer cudaMemcpyPeerAsync");
        h2d_done_[s].record(dst_copy_stream_.get());
        slot_used_[s] = true;
        if (dst_ready_event != nullptr) {
          check_cuda(cudaEventRecord(dst_ready_event, dst_copy_stream_.get()),
                     "PeerTransfer P2P record dst_ready");
        }
        if (dst_compute_stream != nullptr) {
          check_cuda(
              cudaStreamWaitEvent(dst_compute_stream, h2d_done_[s].get(), 0),
              "PeerTransfer P2P wait dst_compute");
        }
      }
      if (order_src_after_read && src_compute_stream != nullptr) {
        DeviceGuard gs(src_dev_);
        check_cuda(
            cudaStreamWaitEvent(src_compute_stream, h2d_done_[s].get(), 0),
            "PeerTransfer P2P order src_compute after read");
      }
      return;
    }

    // Fallback: double-buffered pinned host staging (PHB PCIe without P2P).
    if (slot_used_[s]) {
      DeviceGuard gd(dst_dev_);
      h2d_done_[s].synchronize();
    }
    if (staging_[s].size() < nbytes) {
      const std::size_t alloc_bytes = (nbytes + 4095U) & ~static_cast<std::size_t>(4095U);
      staging_[s] = PinnedBuffer<std::byte>(alloc_bytes);
    }

    {
      DeviceGuard gs(src_dev_);
      if (src_compute_stream != nullptr) {
        src_ready_.record(src_compute_stream);
        check_cuda(
            cudaStreamWaitEvent(src_copy_stream_.get(), src_ready_.get(), 0),
            "PeerTransfer staging wait src_ready");
      }
      check_cuda(cudaMemcpyAsync(staging_[s].data(), src_ptr, nbytes,
                                 cudaMemcpyDeviceToHost,
                                 src_copy_stream_.get()),
                 "PeerTransfer staging D2H");
      d2h_done_[s].record(src_copy_stream_.get());
      if (order_src_after_read && src_compute_stream != nullptr) {
        check_cuda(
            cudaStreamWaitEvent(src_compute_stream, d2h_done_[s].get(), 0),
            "PeerTransfer staging order src_compute after D2H");
      }
    }

    {
      DeviceGuard gd(dst_dev_);
      check_cuda(
          cudaStreamWaitEvent(dst_copy_stream_.get(), d2h_done_[s].get(), 0),
          "PeerTransfer staging wait d2h_done on dst");
      check_cuda(cudaMemcpyAsync(dst_ptr, staging_[s].data(), nbytes,
                                 cudaMemcpyHostToDevice,
                                 dst_copy_stream_.get()),
                 "PeerTransfer staging H2D");
      h2d_done_[s].record(dst_copy_stream_.get());
      slot_used_[s] = true;
      if (dst_ready_event != nullptr) {
        check_cuda(cudaEventRecord(dst_ready_event, dst_copy_stream_.get()),
                   "PeerTransfer staging record dst_ready");
      }
      if (dst_compute_stream != nullptr) {
        check_cuda(
            cudaStreamWaitEvent(dst_compute_stream, h2d_done_[s].get(), 0),
            "PeerTransfer staging wait dst_compute");
      }
    }
  }

  void copy_sync(const void *src_ptr, cudaStream_t src_stream, void *dst_ptr,
                 std::size_t nbytes) {
    if (nbytes == 0U) {
      return;
    }
    copy_async(src_ptr, src_stream, dst_ptr, nullptr, nullptr, nbytes, false);
    DeviceGuard gd(dst_dev_);
    dst_copy_stream_.synchronize();
  }

private:
  DeviceId src_dev_;
  DeviceId dst_dev_;
  bool p2p_enabled_ = false;
  std::mutex mu_;
  std::array<PinnedBuffer<std::byte>, 2> staging_;
  Stream src_copy_stream_;
  Stream dst_copy_stream_;
  Event src_ready_;
  std::array<Event, 2> d2h_done_;
  std::array<Event, 2> h2d_done_;
  std::array<bool, 2> slot_used_{false, false};
  int cursor_ = 0;
};

} // namespace mdit::gpu
