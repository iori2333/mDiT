#pragma once

#include "cuda/half_traits.hpp"
#include "cuda/nvfp4.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace mdit::models {

enum class TensorDType {
  BF16,
  F16,
  F32,
  F64,
  U8,
  I8,
  I32,
  I64,
  F8_E4M3,
  F8_E5M2,
  UNKNOWN,
};

struct TensorMeta {
  TensorDType dtype = TensorDType::UNKNOWN;
  std::vector<std::int64_t> shape;
  std::size_t data_offset = 0; // byte offset relative to start of data section
  std::size_t nbytes = 0;
};

// Zero-copy mmap reader for standard SafeTensors files.
class SafeTensorsFile {
public:
  explicit SafeTensorsFile(const std::string &path);
  ~SafeTensorsFile();

  SafeTensorsFile(const SafeTensorsFile &) = delete;
  SafeTensorsFile &operator=(const SafeTensorsFile &) = delete;
  SafeTensorsFile(SafeTensorsFile &&other) noexcept;
  SafeTensorsFile &operator=(SafeTensorsFile &&other) noexcept;

  const std::string &path() const { return path_; }
  bool has(const std::string &name) const;
  const TensorMeta &meta(const std::string &name) const;
  std::span<const std::byte> data(const std::string &name) const;
  std::vector<std::string> keys() const;
  const std::unordered_map<std::string, std::string> &metadata() const {
    return metadata_;
  }

  float read_scalar_f32(const std::string &name) const;

private:
  void close() noexcept;
  void parse_header(const char *json, std::size_t len);

  std::string path_;
  const std::byte *mapped_ = nullptr;
  std::size_t file_size_ = 0;
  std::size_t data_base_ = 0;
#ifdef _WIN32
  void *file_handle_ = nullptr;
  void *map_handle_ = nullptr;
#else
  int fd_ = -1;
#endif
  std::unordered_map<std::string, TensorMeta> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

struct LoraSpec {
  std::string path;
  float strength = 1.0F;
};

struct LoraEntry {
  const SafeTensorsFile *file = nullptr;
  std::string a_key;
  std::string b_key;
  WeightDType dtype = WeightDType::BF16;
  int rank = 0;
  float scale = 1.0F;
};

// Inverted index of 0..N LoRAs mapped to canonical base weight keys.
class LoraIndex {
public:
  LoraIndex() = default;
  explicit LoraIndex(const std::vector<LoraSpec> &specs);

  bool empty() const { return entries_.empty(); }

  const std::vector<LoraEntry> *find(const std::string &canonical_key) const;

  // Normalize ComfyUI or Diffusers Krea2 LoRA base key to canonical
  // krea2_turbo_nvfp4 base key (without ".weight").
  static std::string normalize_krea2_key(const std::string &raw_base);

private:
  std::vector<std::unique_ptr<SafeTensorsFile>> files_;
  std::unordered_map<std::string, std::vector<LoraEntry>> entries_;
};

// Reusable scratch for weight loading + LoRA assembly (discarded after load).
struct WeightLoadScratch {
  gpu::DeviceBuffer<float> f32_w;
  gpu::DeviceBuffer<float> f32_lora_a;
  gpu::DeviceBuffer<float> d_scale_2;
  gpu::DeviceBuffer<double> d_sum_sq;
  gpu::DeviceBuffer<std::uint8_t> u8_tmp;
  gpu::DeviceBuffer<std::uint8_t> lora_buf;
  gpu::PinnedBuffer<std::byte> pinned_h2d;
  gpu::PinnedBuffer<float> pinned_scale_2;
  std::unique_ptr<gpu::Event> pinned_dma_done;
};

// Load a BF16/F16/F32 tensor from SafeTensors onto GPU as BF16.
gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_tensor(DeviceId dev, cudaStream_t stream, const SafeTensorsFile &st,
                 const std::string &key);

// Read a BF16/F16/F32 tensor from SafeTensors into host uint16 storage encoded
// as `dtype` (BF16 or FP16).
std::vector<std::uint16_t> read_tensor_as_half_u16(const SafeTensorsFile &st,
                                                   const std::string &key,
                                                   gpu::HalfDType dtype);

// Load a BF16/F16/F32 tensor from SafeTensors onto GPU as `dtype` (BF16/FP16).
gpu::DeviceBuffer<std::uint16_t>
load_half_tensor_u16(DeviceId dev, cudaStream_t stream,
                     const SafeTensorsFile &st, const std::string &key,
                     gpu::HalfDType dtype);

// Load a 2D BF16 linear weight [out, in] and merge any matching LoRAs on GPU.
gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_linear_with_loras(DeviceId dev, cublasHandle_t blas,
                            cudaStream_t stream, const SafeTensorsFile &st,
                            const std::string &base_key,
                            const LoraIndex *loras,
                            WeightLoadScratch &scratch);

// Load a ComfyUI NVFP4 linear layer (base_key + ".weight", ".weight_scale",
// ".weight_scale_2"), merge any matching LoRAs on GPU, and prepare into
// arch-specific optimal MMA layout.
gpu::Nvfp4PreparedWeight
load_nvfp4_linear(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                  const SafeTensorsFile &st, const std::string &base_key,
                  const LoraIndex *loras, gpu::Nvfp4ActMode act_mode,
                  WeightLoadScratch &scratch);

// Independent W4A8 NVFP4 LoRA bypass for a single projection:
//   y += (x_fp8 @ A_nvfp4^T)_fp8 @ B_nvfp4^T
struct Nvfp4LoraLayer {
  gpu::Nvfp4PreparedWeight a; // [padded_rank, in_features] W4A8
  gpu::Nvfp4PreparedWeight b; // [out_features, padded_rank] W4A8
  int padded_rank = 0;        // multiple of 64 (0 if inactive)

  bool empty() const noexcept { return padded_rank == 0; }
  std::size_t allocated_bytes() const noexcept {
    return a.allocated_bytes() + b.allocated_bytes();
  }
};

// Fused-A independent W4A8 NVFP4 LoRA bypass for N projections sharing one
// input x_fp8 (e.g. Q/K/V/Gate with N=4, or mlp.gate/up with N=2).
template <std::size_t N> struct Nvfp4LoraGroup {
  gpu::Nvfp4PreparedWeight a_fused;            // [N * padded_rank, in_features] W4A8
  std::array<gpu::Nvfp4PreparedWeight, N> b;   // each [out_i, padded_rank] W4A8
  std::array<bool, N> active{};
  int padded_rank = 0;                         // per-target rank, multiple of 64

  bool empty() const noexcept { return padded_rank == 0; }
  std::size_t allocated_bytes() const noexcept {
    std::size_t bytes = a_fused.allocated_bytes();
    for (const auto &bw : b) {
      bytes += bw.allocated_bytes();
    }
    return bytes;
  }
};

Nvfp4LoraLayer load_nvfp4_lora_layer(DeviceId dev, cudaStream_t stream,
                                     const std::string &base_key,
                                     int in_features, int out_features,
                                     gpu::Nvfp4ActMode b_mode,
                                     const LoraIndex *loras,
                                     WeightLoadScratch &scratch);

Nvfp4LoraGroup<2>
load_nvfp4_lora_group2(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 2> &base_keys,
                       int in_features, const std::array<int, 2> &out_features,
                       const std::array<gpu::Nvfp4ActMode, 2> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch);

Nvfp4LoraGroup<4>
load_nvfp4_lora_group4(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 4> &base_keys,
                       int in_features, const std::array<int, 4> &out_features,
                       const std::array<gpu::Nvfp4ActMode, 4> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch);

// Direct pinned-DMA upload of a raw F8_E4M3 2D weight [out, in] + scalar scale.
struct Fp8LinearWeight {
  gpu::DeviceBuffer<std::uint8_t> weight; // [out_features, in_features] F8_E4M3
  float scale = 1.0F;
  std::size_t allocated_bytes() const noexcept { return weight.bytes(); }
};

Fp8LinearWeight load_fp8_linear(DeviceId dev, cudaStream_t stream,
                                const SafeTensorsFile &st,
                                const std::string &base_key,
                                WeightLoadScratch &scratch);

} // namespace mdit::models
