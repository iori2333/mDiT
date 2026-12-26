#pragma once

#include "cuda/buffer.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace mdit::models {

struct Qwen35Config {
  int vocab_size = 248320;
  int hidden_size = 4096;
  int intermediate_size = 12288;
  int num_layers = 32;
  // Full GatedAttention layers (layer % 4 == 3)
  int num_heads = 16;
  int num_kv_heads = 4;
  int head_dim = 256;
  int rotary_dim = 64; // partial_rotary_factor = 0.25
  // Linear GatedDeltaNet layers (layer % 4 != 3)
  int linear_num_k_heads = 16;
  int linear_num_v_heads = 32;
  int linear_head_dim = 128;
  int conv_kernel_size = 4;
  float rms_norm_eps = 1.0e-6F;
  float rope_theta = 10000000.0F;
};

class Qwen35Encoder {
public:
  Qwen35Encoder(DeviceId dev, cudaStream_t stream,
                const std::string &safetensors_path,
                Qwen35Config cfg = Qwen35Config{});
  ~Qwen35Encoder() = default;

  Qwen35Encoder(const Qwen35Encoder &) = delete;
  Qwen35Encoder &operator=(const Qwen35Encoder &) = delete;

  // Encode token_ids [seq_len] and return final normed hidden states
  // [seq_len, 4096] BF16 on GPU (MOSS-Image conditioning: layer="last").
  gpu::DeviceBuffer<__nv_bfloat16>
  encode(cublasHandle_t blas, cudaStream_t stream,
         std::span<const std::int32_t> token_ids);

  const Qwen35Config &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct QuantLinear {
    bool is_w4a8 = false;
    int n = 0;
    int k = 0;
    gpu::DeviceBuffer<std::int8_t> qdata;    // W4A8: [n, k/2], INT8: [n, k]
    gpu::DeviceBuffer<std::uint8_t> s_rel;   // W4A8 only: F8_E4M3 [n, k/16]
    gpu::DeviceBuffer<float> s_channel;      // F32 [n]
    gpu::DeviceBuffer<float> codebook;       // W4A8 only: F32 [16]

    std::size_t allocated_bytes() const noexcept {
      return qdata.bytes() + s_rel.bytes() + s_channel.bytes() +
             codebook.bytes();
    }
  };

  struct LayerWeights {
    bool is_full_attn = false;
    gpu::DeviceBuffer<__nv_bfloat16> input_ln;
    gpu::DeviceBuffer<__nv_bfloat16> post_attn_ln;

    // Linear GatedDeltaNet (24 layers)
    QuantLinear in_proj_qkv; // [8192, 4096]
    QuantLinear in_proj_z;   // [4096, 4096]
    QuantLinear out_proj;    // [4096, 4096]
    gpu::DeviceBuffer<__nv_bfloat16> in_proj_a; // [32, 4096]
    gpu::DeviceBuffer<__nv_bfloat16> in_proj_b; // [32, 4096]
    gpu::DeviceBuffer<__nv_bfloat16> conv1d_w;  // [8192, 4]
    gpu::DeviceBuffer<float> a_log;             // [32]
    gpu::DeviceBuffer<__nv_bfloat16> dt_bias;   // [32]
    gpu::DeviceBuffer<float> delta_norm;        // [128] (standard RMSNorm, NOT +1)

    // Full GatedAttention (8 layers)
    QuantLinear q_proj; // [8192, 4096] -> [16 heads x (256 Q + 256 gate)]
    QuantLinear k_proj; // [1024, 4096]
    QuantLinear v_proj; // [1024, 4096]
    QuantLinear o_proj; // [4096, 4096]
    gpu::DeviceBuffer<__nv_bfloat16> q_norm; // [256] (zero-centered: 1 + w)
    gpu::DeviceBuffer<__nv_bfloat16> k_norm; // [256] (zero-centered: 1 + w)

    // SwiGLU MLP (all 32 layers)
    QuantLinear gate_proj; // [12288, 4096]
    QuantLinear up_proj;   // [12288, 4096]
    QuantLinear down_proj; // [4096, 12288]
  };

  QuantLinear load_quant_linear(cudaStream_t stream, const std::string &prefix);

  DeviceId dev_;
  Qwen35Config cfg_;
  SafeTensorsFile st_; // kept open for CPU-mmap embed_tokens lookup
  std::vector<LayerWeights> layers_;
  gpu::DeviceBuffer<__nv_bfloat16> final_norm_; // [4096] (zero-centered: 1 + w)
  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
