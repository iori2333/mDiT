#pragma once

#include "cuda/nvfp4.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
  std::size_t num_loras() const { return files_.size(); }
  std::size_t matched_weight_count() const { return entries_.size(); }

  const std::vector<LoraEntry> *find(const std::string &canonical_key) const;

  // Normalize ComfyUI or Diffusers Krea2 LoRA base key to canonical
  // krea2_turbo_nvfp4 base key (without ".weight").
  static std::string normalize_krea2_key(const std::string &raw_base);

private:
  std::vector<std::unique_ptr<SafeTensorsFile>> files_;
  std::unordered_map<std::string, std::vector<LoraEntry>> entries_;
};

// Reusable scratch for weight loading + LoRA merging (discarded after load).
struct WeightLoadScratch {
  gpu::DeviceBuffer<float> f32_w;
  gpu::DeviceBuffer<float> d_scale_2;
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

// Load and row-concatenate two NVFP4 linear layers (e.g. mlp.gate + mlp.up ->
// W_gate_up [out0 + out1, in]) with joint scale_2 and optional LoRA merging.
gpu::Nvfp4PreparedWeight
load_nvfp4_concat2_linear(DeviceId dev, cublasHandle_t blas,
                          cudaStream_t stream, const SafeTensorsFile &st,
                          const std::string &base_key0,
                          const std::string &base_key1, const LoraIndex *loras,
                          gpu::Nvfp4ActMode act_mode,
                          WeightLoadScratch &scratch);

} // namespace mdit::models
