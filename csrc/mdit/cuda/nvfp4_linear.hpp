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

// NVFP4 execution mode selected at runtime (both consume standard on-disk NVFP4
// checkpoints: packed E2M1 + block-16 FP8 E4M3 scales + FP32 scale_2).
enum class Nvfp4ActMode : std::uint8_t {
  W4A8, // SM86: W4A8-INT8 TC; SM89/SM120: W4A8-FP8 TC.
  W4A4, // SM120: native block-scaled FP4 TC (m16n8k64).
};

struct Nvfp4LinearWeightsView {
  const std::uint8_t *packed;      // [output_features, input_features / 2]
  const std::uint8_t *scales_e4m3; // [output_features, input_features / 16]
  float scale_2;                   // per-tensor FP32 global scale
  const __nv_bfloat16 *bias;       // [output_features], optional
};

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
// interface (`arch/smXX/`). Activation quantizers and fused Norm/GELU bridges
// live in `ltx_ops.{hpp,cu}` parameterized by `ActFormat`.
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

  // W4A16 BF16 Tensor Core GEMM directly from standard NVFP4 weights (used for
  // one-shot prompt K/V precomputation at initialization).
  static void linear_w4a16(cudaStream_t stream, const __nv_bfloat16 *input,
                           Nvfp4LinearWeightsView weights,
                           __nv_bfloat16 *output, int rows, int in_features,
                           int out_features);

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

  // Direct W8A8 FP8 E4M3 x FP8 E4M3 -> FP32 acc -> BF16 GEMM (row-major W[N,K]).
  static void linear_fp8_w8a8(cudaStream_t stream, const std::uint8_t *x_fp8,
                              const float *x_row_scales,
                              const std::uint8_t *w_fp8, float w_scale,
                              __nv_bfloat16 *output, int rows, int in_features,
                              int out_features);

  // Whether `ARCH` supports fusing `bias + GELU_tanh + activation quantization`
  // into the FFN up-projection GEMM epilogue for `mode`.
  static bool supports_fused_ffn_gelu(Nvfp4ActMode mode) noexcept;

  // Fused FFN up-projection: Y_act = quantize(gelu_tanh(X_act * W^T + bias)).
  // Eliminates materializing the [rows, 16384] BF16 intermediate in DRAM.
  static void linear_prequantized_gelu_quant(
      cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
      const Nvfp4PreparedWeight &weights, const __nv_bfloat16 *bias,
      QuantizedActView y_act, int rows, int in_features, int out_features);

  // Whether `ARCH` supports fusing self-attention V transpose + per-channel
  // FP8 quantization (`V_fp8_t` + `V_sc`) directly into the `to_v` GEMM.
  static bool supports_fused_v_fp8(Nvfp4ActMode mode) noexcept;

  static void linear_prequantized_v_fp8_t(
      cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
      const Nvfp4PreparedWeight &weights, const __nv_bfloat16 *bias,
      std::uint8_t *v_fp8_t, float *v_sc, int rows, int in_features,
      int out_features);
};

// Runtime-dispatched wrappers (used outside hot block loops).
ActFormat nvfp4_act_format(GpuArch arch, Nvfp4ActMode mode);
bool nvfp4_supports_fused_ffn_gelu(GpuArch arch, Nvfp4ActMode mode) noexcept;

Nvfp4PreparedWeight
prepare_nvfp4_weight(DeviceId device, cudaStream_t stream, Nvfp4ActMode mode,
                     DeviceBuffer<std::uint8_t> &packed,
                     DeviceBuffer<std::uint8_t> &scales_e4m3, float scale_2,
                     int in_features, int out_features);

// Computes Y[rows, out_features] = X[rows, in_features] @ W^T + bias
// directly from packed NVFP4 weights via W4A16 Tensor Cores.
// Requires out_features % 16 == 0 and in_features % 16 == 0.
void nvfp4_linear(cudaStream_t stream, const __nv_bfloat16 *input,
                  Nvfp4LinearWeightsView weights, __nv_bfloat16 *output,
                  int rows, int in_features, int out_features);

// W8A8 FP8 E4M3 linear: Y[rows, out] = (X_fp8 * x_row_scales) @ (W_fp8 * w_scale)^T.
void fp8_w8a8_linear(cudaStream_t stream, const std::uint8_t *x_fp8,
                     const float *x_row_scales, const std::uint8_t *w_fp8,
                     float w_scale, __nv_bfloat16 *output, int rows,
                     int in_features, int out_features);

} // namespace mdit::gpu
