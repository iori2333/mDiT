#pragma once

#include "cuda/buffer.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mdit::models {

struct Qwen3VLConfig {
  int vocab_size = 151936;
  int hidden_size = 2560;
  int intermediate_size = 9728;
  int num_layers_to_run = 35; // Layers 0..34 produce all 12 Krea2 taps [2..35]
  int num_heads = 32;
  int num_kv_heads = 8;
  int head_dim = 128;
  float rms_norm_eps = 1.0e-6F;
  float rope_theta = 5000000.0F;
  std::vector<int> tap_layers = {2,  5,  8,  11, 14, 17,
                                 20, 23, 26, 29, 32, 35};
};

class Qwen3VLEncoder {
public:
  Qwen3VLEncoder(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                 const std::string &safetensors_path,
                 Qwen3VLConfig cfg = Qwen3VLConfig{});
  ~Qwen3VLEncoder() = default;

  Qwen3VLEncoder(const Qwen3VLEncoder &) = delete;
  Qwen3VLEncoder &operator=(const Qwen3VLEncoder &) = delete;

  // Encode token_ids [seq_len], strip first `strip_prefix` tokens, and return
  // [out_len, tap_layers.size(), 2560] BF16 stacked hidden states on GPU.
  // When `valid_len >= 0 && valid_len < seq_len`, tokens `[valid_len..seq_len)`
  // use RoPE position 1 and are masked out as attention keys (Flux3 convention).
  gpu::DeviceBuffer<__nv_bfloat16>
  encode(cudaStream_t stream, std::span<const std::int32_t> token_ids,
         int strip_prefix, int valid_len = -1);

  const Qwen3VLConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct LayerWeights {
    gpu::DeviceBuffer<__nv_bfloat16> input_ln;
    gpu::DeviceBuffer<__nv_bfloat16> post_attn_ln;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    // W8A8 FP8 weights (preferred, directly from qwen3vl_4b_fp8_scaled)
    Fp8LinearWeight fp8_q;
    Fp8LinearWeight fp8_k;
    Fp8LinearWeight fp8_v;
    Fp8LinearWeight fp8_o;
    Fp8LinearWeight fp8_gate;
    Fp8LinearWeight fp8_up;
    Fp8LinearWeight fp8_down;
    // W4A8 NVFP4 fallback weights (when loading an NVFP4 checkpoint)
    gpu::Nvfp4PreparedWeight w_q;
    gpu::Nvfp4PreparedWeight w_k;
    gpu::Nvfp4PreparedWeight w_v;
    gpu::Nvfp4PreparedWeight w_o;
    gpu::Nvfp4PreparedWeight w_gate_up;
    gpu::Nvfp4PreparedWeight w_down;
  };

  DeviceId dev_;
  Qwen3VLConfig cfg_;
  SafeTensorsFile st_; // kept open for CPU-mmap embed_tokens lookup
  bool use_fp8_w8a8_ = false;
  std::vector<LayerWeights> layers_;
  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
