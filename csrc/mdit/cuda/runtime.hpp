#pragma once

#include "cuda/buffer.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace mdit::gpu {

inline int cuda_device_count() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("Query CUDA device count: ") +
                             cudaGetErrorString(status));
  }
  return count;
}

inline DeviceId device_from_ordinal(int ordinal) {
  if (ordinal < 0 || ordinal > 255) {
    throw std::invalid_argument("Device ordinal must be between 0 and 255.");
  }
  return static_cast<DeviceId>(ordinal);
}

inline void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

inline void check_cuda(cudaError_t status, const std::string &operation) {
  check_cuda(status, operation.c_str());
}

inline void check_cublas(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cublasGetStatusString(status));
  }
}

class DeviceGuard {
public:
  explicit DeviceGuard(DeviceId device) : previous_(0), active_(false) {
    const int target = static_cast<int>(device);
    check_cuda(cudaGetDevice(&previous_), "Query current CUDA device");
    if (previous_ != target) {
      check_cuda(cudaSetDevice(target), "Set CUDA device");
      active_ = true;
    }
  }

  ~DeviceGuard() {
    if (active_) {
      (void)cudaSetDevice(previous_);
    }
  }

  DeviceGuard(const DeviceGuard &) = delete;
  DeviceGuard &operator=(const DeviceGuard &) = delete;

private:
  int previous_;
  bool active_;
};

template <typename T> class DeviceBuffer {
public:
  DeviceBuffer() noexcept : device_(0), data_(nullptr), count_(0) {}

  DeviceBuffer(DeviceId device, std::size_t count)
      : device_(device), data_(nullptr), count_(count) {
    if (count_ > 0) {
      DeviceGuard guard(device_);
      check_cuda(cudaMalloc(reinterpret_cast<void **>(&data_), bytes()),
                 "Allocate device buffer");
    }
  }

  ~DeviceBuffer() { reset(); }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  DeviceBuffer(DeviceBuffer &&other) noexcept
      : device_(other.device_), data_(other.data_), count_(other.count_) {
    other.data_ = nullptr;
    other.count_ = 0;
  }

  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      device_ = other.device_;
      data_ = other.data_;
      count_ = other.count_;
      other.data_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  void reset() noexcept {
    if (data_ != nullptr) {
      int previous = 0;
      const bool have_prev = cudaGetDevice(&previous) == cudaSuccess;
      const int target = static_cast<int>(device_);
      if (have_prev && previous != target) {
        (void)cudaSetDevice(target);
      }
      (void)cudaFree(data_);
      if (have_prev && previous != target) {
        (void)cudaSetDevice(previous);
      }
      data_ = nullptr;
      count_ = 0;
    }
  }

  DeviceId device() const noexcept { return device_; }
  T *data() noexcept { return data_; }
  const T *data() const noexcept { return data_; }
  std::size_t size() const noexcept { return count_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool empty() const noexcept { return count_ == 0; }

  BufferView view(cudaEvent_t ready = nullptr) noexcept {
    return BufferView{device_, data_, bytes(), ready};
  }

private:
  DeviceId device_;
  T *data_;
  std::size_t count_;
};

template <typename T> class PinnedBuffer {
public:
  PinnedBuffer() noexcept : data_(nullptr), count_(0) {}

  explicit PinnedBuffer(std::size_t count) : data_(nullptr), count_(count) {
    if (count_ > 0) {
      check_cuda(cudaMallocHost(reinterpret_cast<void **>(&data_), bytes()),
                 "Allocate pinned host buffer");
    }
  }

  ~PinnedBuffer() { reset(); }

  PinnedBuffer(const PinnedBuffer &) = delete;
  PinnedBuffer &operator=(const PinnedBuffer &) = delete;

  PinnedBuffer(PinnedBuffer &&other) noexcept
      : data_(other.data_), count_(other.count_) {
    other.data_ = nullptr;
    other.count_ = 0;
  }

  PinnedBuffer &operator=(PinnedBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      data_ = other.data_;
      count_ = other.count_;
      other.data_ = nullptr;
      other.count_ = 0;
    }
    return *this;
  }

  void reset() noexcept {
    if (data_ != nullptr) {
      (void)cudaFreeHost(data_);
      data_ = nullptr;
      count_ = 0;
    }
  }

  T *data() noexcept { return data_; }
  const T *data() const noexcept { return data_; }
  std::size_t size() const noexcept { return count_; }
  std::size_t bytes() const noexcept { return count_ * sizeof(T); }
  bool empty() const noexcept { return count_ == 0; }

private:
  T *data_;
  std::size_t count_;
};

class Event {
public:
  Event() noexcept : device_(0), event_(nullptr) {}

  explicit Event(DeviceId device, unsigned int flags = cudaEventDisableTiming)
      : device_(device), event_(nullptr) {
    DeviceGuard guard(device_);
    check_cuda(cudaEventCreateWithFlags(&event_, flags), "Create CUDA event");
  }

  ~Event() { reset(); }

  Event(const Event &) = delete;
  Event &operator=(const Event &) = delete;

  Event(Event &&other) noexcept : device_(other.device_), event_(other.event_) {
    other.event_ = nullptr;
  }

  Event &operator=(Event &&other) noexcept {
    if (this != &other) {
      reset();
      device_ = other.device_;
      event_ = other.event_;
      other.event_ = nullptr;
    }
    return *this;
  }

  void reset() noexcept {
    if (event_ != nullptr) {
      (void)cudaEventDestroy(event_);
      event_ = nullptr;
    }
  }

  void record(cudaStream_t stream) const {
    check_cuda(cudaEventRecord(event_, stream), "Record CUDA event");
  }

  void synchronize() const {
    check_cuda(cudaEventSynchronize(event_), "Synchronize CUDA event");
  }

  bool ready() const {
    const cudaError_t status = cudaEventQuery(event_);
    if (status == cudaSuccess) {
      return true;
    }
    if (status == cudaErrorNotReady) {
      return false;
    }
    check_cuda(status, "Query CUDA event");
    return false;
  }

  float elapsed_ms_since(const Event &start) const {
    float ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&ms, start.event_, event_),
               "Measure CUDA event elapsed time");
    return ms;
  }

  DeviceId device() const noexcept { return device_; }
  cudaEvent_t get() const noexcept { return event_; }
  explicit operator bool() const noexcept { return event_ != nullptr; }

private:
  DeviceId device_;
  cudaEvent_t event_;
};

class Stream {
public:
  Stream() noexcept : device_(0), stream_(nullptr) {}

  explicit Stream(DeviceId device) : device_(device), stream_(nullptr) {
    DeviceGuard guard(device_);
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "Create CUDA stream");
  }

  ~Stream() { reset(); }

  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;

  Stream(Stream &&other) noexcept
      : device_(other.device_), stream_(other.stream_) {
    other.stream_ = nullptr;
  }

  Stream &operator=(Stream &&other) noexcept {
    if (this != &other) {
      reset();
      device_ = other.device_;
      stream_ = other.stream_;
      other.stream_ = nullptr;
    }
    return *this;
  }

  void reset() noexcept {
    if (stream_ != nullptr) {
      (void)cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  void wait_event(cudaEvent_t event) const {
    check_cuda(cudaStreamWaitEvent(stream_, event, 0), "Wait on CUDA event");
  }

  void synchronize() const {
    check_cuda(cudaStreamSynchronize(stream_), "Synchronize CUDA stream");
  }

  DeviceId device() const noexcept { return device_; }
  cudaStream_t get() const noexcept { return stream_; }
  explicit operator bool() const noexcept { return stream_ != nullptr; }

private:
  DeviceId device_;
  cudaStream_t stream_;
};

class CublasHandle {
public:
  CublasHandle() noexcept : device_(0), handle_(nullptr) {}

  explicit CublasHandle(DeviceId device) : device_(device), handle_(nullptr) {
    DeviceGuard guard(device_);
    check_cublas(cublasCreate(&handle_), "Create cuBLAS handle");
    check_cublas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST),
                 "Set cuBLAS pointer mode");
  }

  ~CublasHandle() { reset(); }

  CublasHandle(const CublasHandle &) = delete;
  CublasHandle &operator=(const CublasHandle &) = delete;

  CublasHandle(CublasHandle &&other) noexcept
      : device_(other.device_), handle_(other.handle_) {
    other.handle_ = nullptr;
  }

  CublasHandle &operator=(CublasHandle &&other) noexcept {
    if (this != &other) {
      reset();
      device_ = other.device_;
      handle_ = other.handle_;
      other.handle_ = nullptr;
    }
    return *this;
  }

  void reset() noexcept {
    if (handle_ != nullptr) {
      (void)cublasDestroy(handle_);
      handle_ = nullptr;
    }
  }

  void set_stream(cudaStream_t stream) const {
    check_cublas(cublasSetStream(handle_, stream),
                 "Bind cuBLAS handle to stream");
  }

  DeviceId device() const noexcept { return device_; }
  cublasHandle_t get() const noexcept { return handle_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

private:
  DeviceId device_;
  cublasHandle_t handle_;
};

class GraphExec {
public:
  GraphExec() noexcept : device_(0), exec_(nullptr) {}

  ~GraphExec() { reset(); }

  GraphExec(const GraphExec &) = delete;
  GraphExec &operator=(const GraphExec &) = delete;

  GraphExec(GraphExec &&other) noexcept
      : device_(other.device_), exec_(other.exec_) {
    other.exec_ = nullptr;
  }

  GraphExec &operator=(GraphExec &&other) noexcept {
    if (this != &other) {
      reset();
      device_ = other.device_;
      exec_ = other.exec_;
      other.exec_ = nullptr;
    }
    return *this;
  }

  template <typename Fn>
  static GraphExec capture(const Stream &stream, Fn &&record_work) {
    DeviceGuard guard(stream.device());
    check_cuda(
        cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal),
        "Begin CUDA graph capture");
    cudaGraph_t graph = nullptr;
    try {
      record_work();
    } catch (...) {
      (void)cudaStreamEndCapture(stream.get(), &graph);
      if (graph != nullptr) {
        (void)cudaGraphDestroy(graph);
      }
      throw;
    }
    check_cuda(cudaStreamEndCapture(stream.get(), &graph),
               "End CUDA graph capture");

    cudaGraphExec_t exec = nullptr;
    const cudaError_t status = cudaGraphInstantiate(&exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    check_cuda(status, "Instantiate CUDA graph");

    GraphExec result;
    result.device_ = stream.device();
    result.exec_ = exec;
    return result;
  }

  void launch(const Stream &stream) const {
    check_cuda(cudaGraphLaunch(exec_, stream.get()), "Launch CUDA graph");
  }

  void reset() noexcept {
    if (exec_ != nullptr) {
      (void)cudaGraphExecDestroy(exec_);
      exec_ = nullptr;
    }
  }

  DeviceId device() const noexcept { return device_; }
  explicit operator bool() const noexcept { return exec_ != nullptr; }

private:
  DeviceId device_;
  cudaGraphExec_t exec_;
};

} // namespace mdit::gpu
