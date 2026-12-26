#pragma once

#include "cuda/attention.hpp"
#include "cuda/buffer.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mdit::models {

struct MossDiTConfig {
  int dim = 3072;
  int ffn_dim = 8192;
  int num_heads = 24;
  int head_dim = 128;
  int num_layers = 42;
  int text_dim = 4096;
  int latent_channels = 128;
  float rope_theta = 10000.0F;
  float norm_eps = 1.0e-6F;
};

// Precomputed per-prompt conditioning (text_embedder output + 4D split-half RoPE).
struct MossConditioning {
  int txt_len = 0;
  int lat_h = 0;
  int lat_w = 0;
  gpu::DeviceBuffer<__nv_bfloat16> txt_emb; // [txt_len, 3072]
  gpu::DeviceBuffer<float> rope_cos;        // [lat_h*lat_w + txt_len, 64]
  gpu::DeviceBuffer<float> rope_sin;        // [lat_h*lat_w + txt_len, 64]
};

// Non-owning view of one FLUX.2-encoded reference latent [128, lat_h, lat_w] FP32.
struct MossRefLatentView {
  const float *data_nchw_f32 = nullptr;
  int lat_h = 0;
  int lat_w = 0;
};

// Precomputed t=0 per-layer post-norm/post-RoPE K and V for 1..N reference images.
// Shared across both conditional and unconditional CFG passes and all denoising steps.
struct MossRefKV {
  int ref_tokens = 0;
  int num_layers = 0;
  int dim = 0;
  gpu::DeviceBuffer<__nv_bfloat16> k; // [num_layers, ref_tokens, dim]
  gpu::DeviceBuffer<__nv_bfloat16> v; // [num_layers, ref_tokens, dim]

  const __nv_bfloat16 *k_layer(int layer) const noexcept {
    return k.data() + static_cast<std::size_t>(layer) *
                          static_cast<std::size_t>(ref_tokens) *
                          static_cast<std::size_t>(dim);
  }
  const __nv_bfloat16 *v_layer(int layer) const noexcept {
    return v.data() + static_cast<std::size_t>(layer) *
                          static_cast<std::size_t>(ref_tokens) *
                          static_cast<std::size_t>(dim);
  }
  __nv_bfloat16 *k_layer_mut(int layer) noexcept {
    return k.data() + static_cast<std::size_t>(layer) *
                          static_cast<std::size_t>(ref_tokens) *
                          static_cast<std::size_t>(dim);
  }
  __nv_bfloat16 *v_layer_mut(int layer) noexcept {
    return v.data() + static_cast<std::size_t>(layer) *
                          static_cast<std::size_t>(ref_tokens) *
                          static_cast<std::size_t>(dim);
  }
  std::size_t allocated_bytes() const noexcept { return k.bytes() + v.bytes(); }
};

// Static pre-allocated workspace for MOSS-Image DiT denoising loop (CUDA Graph safe).
struct MossDiTWorkspace {
  int max_img_tokens = 0;
  int max_total_tokens = 0;
  int padded_total_tokens = 0;
  int max_ref_tokens = 0;
  int max_kv_tokens = 0;

  gpu::DeviceBuffer<__nv_bfloat16> joint;    // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> attn_out; // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> lat_io;   // [max_img_tokens, 128]

  // Quantized ConvRot256 INT8 activation scratch (shared by dim=3072 and ffn_dim=8192)
  gpu::DeviceBuffer<std::int8_t> act_i8;     // [padded_total_tokens, 8192]
  gpu::DeviceBuffer<float> act_scales;       // [padded_total_tokens]

  // Aliased phase scratch:
  //   Attention phase: q_buf [max_total_tokens, D], k_buf & v_buf [max_kv_tokens, D],
  //                    + max(qkv_buf [max_total_tokens, 3*D], AttentionWorkspace(max_kv_tokens))
  //   MLP phase:       up_gate_buf [max_total_tokens, 16384]
  gpu::DeviceBuffer<std::byte> shared_scratch;

  __nv_bfloat16 *q_buf = nullptr;
  __nv_bfloat16 *k_buf = nullptr;
  __nv_bfloat16 *v_buf = nullptr;
  __nv_bfloat16 *qkv_buf = nullptr;
  std::uint8_t *k_fp8 = nullptr;
  float *k_sc = nullptr;
  std::uint8_t *v_fp8_t = nullptr;
  float *v_sc = nullptr;

  __nv_bfloat16 *up_gate_buf = nullptr;

  // Timestep & shared modulation buffers (tiny, fixed size)
  gpu::DeviceBuffer<__nv_bfloat16> t_emb;    // [256]
  gpu::DeviceBuffer<__nv_bfloat16> t_hidden; // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec;      // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> mod6;     // [18432] = 6 x 3072
  gpu::DeviceBuffer<__nv_bfloat16> head_mod; // [6144]  = 2 x 3072

  std::size_t total_bytes = 0;

  gpu::AttentionWorkspace attn_ws() const {
    return {k_fp8, k_sc, v_fp8_t, v_sc};
  }
};

class MossImageDiT {
public:
  MossImageDiT(DeviceId dev, cudaStream_t stream,
               const std::string &safetensors_path,
               MossDiTConfig cfg = MossDiTConfig{},
               cublasHandle_t blas = nullptr,
               const std::vector<LoraSpec> &loras = {});
  ~MossImageDiT() = default;

  MossImageDiT(const MossImageDiT &) = delete;
  MossImageDiT &operator=(const MossImageDiT &) = delete;

  MossDiTWorkspace allocate_workspace(int max_txt_len, int lat_h, int lat_w,
                                      int max_ref_tokens = 0) const;

  // Precompute 4D split-half RoPE and run text_embedder (proj + 2 BF16 TextBlocks)
  // once per prompt (independent of timestep and noisy latent).
  MossConditioning prepare_conditioning(cublasHandle_t blas,
                                        cudaStream_t stream,
                                        const __nv_bfloat16 *qwen_hidden,
                                        int txt_len, int lat_h,
                                        int lat_w) const;

  // Precompute t=0 per-layer reference K/V cache once per request
  // (Moss-Image-Edit `index_timestep_zero_text_start` contract).
  MossRefKV preprocess_refs(cublasHandle_t blas, cudaStream_t stream,
                            const std::vector<MossRefLatentView> &refs) const;

  // Single denoising forward pass (100% CUDA Graph safe):
  //   d_timestep_x1000[0] = sigma * 1000.0F
  //   skip_layer >= 0 skips that single-stream block (for SkipLayerGuidance).
  //   ref_kv != nullptr appends precomputed reference K/V in every layer's attention.
  void forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                        const float *latent_in_f32,
                        const float *d_timestep_x1000,
                        const MossConditioning &cond, MossDiTWorkspace &ws,
                        float *velocity_out_f32, int skip_layer = -1,
                        const MossRefKV *ref_kv = nullptr) const;

  const MossDiTConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }
  std::size_t merged_lora_patches() const { return merged_lora_patches_; }

private:
  struct Int8ConvRotLinear {
    int n = 0;
    int k = 0;
    gpu::DeviceBuffer<std::int8_t> weight; // [n, k]
    gpu::DeviceBuffer<float> scale;        // [n]
    std::size_t allocated_bytes() const noexcept {
      return weight.bytes() + scale.bytes();
    }
  };

  struct TextBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm1;
    gpu::DeviceBuffer<__nv_bfloat16> norm2;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    gpu::DeviceBuffer<__nv_bfloat16> qkv_w;
    gpu::DeviceBuffer<__nv_bfloat16> qkv_b;
    gpu::DeviceBuffer<__nv_bfloat16> proj_w;
    gpu::DeviceBuffer<__nv_bfloat16> proj_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_up_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_gate_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_gate_b;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_down_w;
    gpu::DeviceBuffer<__nv_bfloat16> ffn_down_b;
  };

  struct DiTBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm1;
    gpu::DeviceBuffer<__nv_bfloat16> norm2;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    Int8ConvRotLinear qkv;         // [9216, 3072]
    Int8ConvRotLinear o;           // [3072, 3072]
    Int8ConvRotLinear ffn_up_gate; // [16384, 3072]
    Int8ConvRotLinear ffn_down;    // [3072, 8192]
  };

  MossDiTWorkspace allocate_workspace_tokens(int max_total_tokens,
                                             int max_img_tokens,
                                             int max_ref_tokens) const;

  DeviceId dev_;
  MossDiTConfig cfg_;
  gpu::GpuArch arch_;
  std::size_t total_weight_bytes_ = 0;
  std::size_t merged_lora_patches_ = 0;

  // Non-layer BF16 projections & modulations
  gpu::DeviceBuffer<__nv_bfloat16> video_embedder_w_;
  gpu::DeviceBuffer<__nv_bfloat16> video_embedder_b_;
  gpu::DeviceBuffer<__nv_bfloat16> text_proj_w_;
  gpu::DeviceBuffer<__nv_bfloat16> text_proj_b_;
  TextBlockWeights text_blocks_[2];

  gpu::DeviceBuffer<__nv_bfloat16> time_emb_w0_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_b0_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_w2_;
  gpu::DeviceBuffer<__nv_bfloat16> time_emb_b2_;
  gpu::DeviceBuffer<__nv_bfloat16> shared_mod_w_;
  gpu::DeviceBuffer<__nv_bfloat16> shared_mod_b_;
  gpu::DeviceBuffer<__nv_bfloat16> head_mod_w_;
  gpu::DeviceBuffer<__nv_bfloat16> head_mod_b_;
  gpu::DeviceBuffer<__nv_bfloat16> final_norm_w_;
  gpu::DeviceBuffer<__nv_bfloat16> final_linear_w_;

  std::vector<DiTBlockWeights> layers_;
};

} // namespace mdit::models
