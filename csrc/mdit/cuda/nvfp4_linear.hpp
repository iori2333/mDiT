#pragma once

#include "cuda/arch_dispatch.hpp"
#include "cuda/buffer.hpp"
#include "cuda/dit_ops.hpp"
#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace mdit::gpu {

// NVFP4 execution mode (`Nvfp4ActMode`) is declared in `cuda/arch_dispatch.hpp`.

// Opaque architecture-owned prepared NVFP4 weight handle.
// Concrete storage layouts stay private to each `arch/smXX/` translation unit
// (e.g. SM86 privately owns its W4A8 repacked buffers; SM120 can zero-copy move
// raw packed/scales or swizzle scales only). No vtable or runtime dispatch.
class Nvfp4PreparedWeight {
public:
  Nvfp4PreparedWeight() = default;
  ~Nvfp4PreparedWeight() { reset(); }

  Nvfp4PreparedWeight(const Nvfp4PreparedWeight &) = delete;
  Nvfp4PreparedWeight &operator=(const Nvfp4PreparedWeight &) = delete;

  Nvfp4PreparedWeight(Nvfp4PreparedWeight &&other) noexcept
      : payload_(other.payload_), deleter_(other.deleter_),
        bytes_(other.bytes_) {
    other.payload_ = nullptr;
    other.deleter_ = nullptr;
    other.bytes_ = 0;
  }

  Nvfp4PreparedWeight &operator=(Nvfp4PreparedWeight &&other) noexcept {
    if (this != &other) {
      reset();
      payload_ = other.payload_;
      deleter_ = other.deleter_;
      bytes_ = other.bytes_;
      other.payload_ = nullptr;
      other.deleter_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  template <typename T>
  static Nvfp4PreparedWeight make(std::unique_ptr<T> ptr,
                                  std::size_t bytes) noexcept {
    return Nvfp4PreparedWeight(
        ptr.release(), [](void *raw) noexcept { delete static_cast<T *>(raw); },
        bytes);
  }

  void reset() noexcept {
    if (payload_ != nullptr && deleter_ != nullptr) {
      deleter_(payload_);
    }
    payload_ = nullptr;
    deleter_ = nullptr;
    bytes_ = 0;
  }

  const void *payload() const noexcept { return payload_; }
  std::size_t allocated_bytes() const noexcept { return bytes_; }
  bool empty() const noexcept { return payload_ == nullptr; }

private:
  Nvfp4PreparedWeight(void *payload, void (*deleter)(void *) noexcept,
                      std::size_t bytes) noexcept
      : payload_(payload), deleter_(deleter), bytes_(bytes) {}

  void *payload_ = nullptr;
  void (*deleter_)(void *) noexcept = nullptr;
  std::size_t bytes_ = 0;
};

// Compile-time architecture-specialized NVFP4 Tensor Core GEMM & weight-prep
// interface (`arch/smXX/`). Activation quantizers and fused Norm/Act bridges
// live in `dit_ops.{hpp,cu}` parameterized by `ActFormat`.
template <GpuArch ARCH> struct Nvfp4ArchOps {
  // Validates `mode` on `ARCH` and returns the required `ActFormat`.
  static ActFormat act_format(Nvfp4ActMode mode);

  // Consumes raw checkpoint buffers (`packed`, `scales_e4m3`) by either
  // zero-copy moving them (e.g. SM120) or repacking into a private arch layout
  // and releasing the raw buffers immediately so load VRAM stays flat (SM86).
  static Nvfp4PreparedWeight
  prepare_weight(DeviceId device, cudaStream_t stream, Nvfp4ActMode mode,
                 DeviceBuffer<std::uint8_t> &packed,
                 DeviceBuffer<std::uint8_t> &scales_e4m3, float scale_2,
                 int in_features, int out_features);

  // Prequantized NVFP4 GEMM consuming `x_act` and arch-prepared weights.
  static void linear_prequantized(cudaStream_t stream, Nvfp4ActMode mode,
                                  QuantizedActView x_act,
                                  const Nvfp4PreparedWeight &weights,
                                  const __nv_bfloat16 *bias,
                                  __nv_bfloat16 *output, int rows,
                                  int in_features, int out_features);

  // Prequantized NVFP4 GEMM accumulating in-place: output += X_act @ W^T.
  static void linear_prequantized_add(cudaStream_t stream, Nvfp4ActMode mode,
                                      QuantizedActView x_act,
                                      const Nvfp4PreparedWeight &weights,
                                      __nv_bfloat16 *output, int rows,
                                      int in_features, int out_features);

  // Fused Base + LoRA-B NVFP4 GEMM: output = X_act @ W^T + H_act @ B^T
  // in a single kernel launch (writes output to HBM once, zero RMW traffic!).
  static void linear_prequantized_with_lora(
      cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
      const Nvfp4PreparedWeight &weights, QuantizedActView h_act,
      const Nvfp4PreparedWeight &lora_b, int lora_rank, __nv_bfloat16 *output,
      int rows, int in_features, int out_features);

  // Optional fused Gate+Up NVFP4 GEMM + SwiGLU activation writing BF16
  // `[rows, mlp_dim]` + precomputed per-row FP8 scales (`row_scales[rows]`).
  // Returns true if executed by the arch backend, false to fall back to
  // unfused `linear_prequantized` + `fused_swiglu_quant`.
  static bool linear_prequantized_swiglu(
      cudaStream_t /*stream*/, Nvfp4ActMode /*mode*/,
      QuantizedActView /*x_act*/, const Nvfp4PreparedWeight & /*weights*/,
      __nv_bfloat16 * /*mlp_act_bf16*/, float * /*out_row_scales*/,
      int /*rows*/, int /*in_features*/, int /*mlp_dim*/) {
    return false;
  }

  // Optional split-weight variant (separate `w_gate` and `w_up` matrices).
  static bool linear_prequantized_swiglu_split(
      cudaStream_t /*stream*/, Nvfp4ActMode /*mode*/,
      QuantizedActView /*x_act*/, const Nvfp4PreparedWeight & /*w_gate*/,
      const Nvfp4PreparedWeight & /*w_up*/, __nv_bfloat16 * /*mlp_act_bf16*/,
      float * /*out_row_scales*/, int /*rows*/, int /*in_features*/,
      int /*mlp_dim*/) {
    return false;
  }

  // Direct W8A8 FP8 E4M3 x FP8 E4M3 -> FP32 acc -> BF16 GEMM (SM89/SM120).
  static void linear_fp8_w8a8(cudaStream_t stream, const std::uint8_t *x_fp8,
                              const float *x_row_scales,
                              const std::uint8_t *w_fp8, float w_scale,
                              __nv_bfloat16 *output, int rows, int in_features,
                              int out_features);

  // Direct W8A16 FP8 E4M3 (register unpack to BF16) x BF16 -> FP32 acc -> BF16
  // GEMM (SM86 path for fp8_scaled checkpoints such as Qwen3-VL-4B).
  static void linear_fp8_w8a16(cudaStream_t stream, const __nv_bfloat16 *x_bf16,
                               const std::uint8_t *w_fp8, float w_scale,
                               __nv_bfloat16 *output, int rows, int in_features,
                               int out_features);
};

#if defined(MDIT_HAS_SM89) && MDIT_HAS_SM89
template <>
bool Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_swiglu(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, __nv_bfloat16 *mlp_act_bf16,
    float *out_row_scales, int rows, int in_features, int mlp_dim);

template <>
bool Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_swiglu_split(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &w_gate, const Nvfp4PreparedWeight &w_up,
    __nv_bfloat16 *mlp_act_bf16, float *out_row_scales, int rows,
    int in_features, int mlp_dim);
#endif

// Runtime-dispatched wrappers (used outside hot block loops).
ActFormat nvfp4_act_format(GpuArch arch, Nvfp4ActMode mode);

Nvfp4PreparedWeight
prepare_nvfp4_weight(DeviceId device, cudaStream_t stream, Nvfp4ActMode mode,
                     DeviceBuffer<std::uint8_t> &packed,
                     DeviceBuffer<std::uint8_t> &scales_e4m3, float scale_2,
                     int in_features, int out_features);

} // namespace mdit::gpu
