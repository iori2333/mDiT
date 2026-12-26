#pragma once

#include "cuda/attention.hpp"
#include "cuda/buffer.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <vector>

namespace mdit::models {

struct Flux3DiTConfig {
  int hidden_size = 3072;
  int num_heads = 24;
  int head_dim = 128;
  int in_channels = 128;
  int txt_in_dim = 20480;     // 8 Qwen3-VL taps * 2560
  int mlp_hidden_dim = 9216;  // mlp_ratio = 3.0
  int depth = 5;              // early mode blocks (image, image_cond & txt)
  int depth_single_blocks = 28;
  bool flow_map = true;
  bool load_image_cond = false; // enable image_cond early blocks for I2I/edit
  float rope_theta = 10000.0F;
  float image_rope_scale = 0.5F;
  float norm_eps = 1.0e-6F;
};

struct Flux3RefLatentView {
  const float *data_nchw_f32 = nullptr; // [128, lat_h, lat_w] on GPU
  int lat_h = 0;
  int lat_w = 0;
};

// Precomputed per-prompt conditioning (txt_in + optional emb_in.image_cond + 4D RoPE).
struct Flux3Conditioning {
  int txt_len = 0;
  int lat_h = 0;
  int lat_w = 0;
  int ref_tokens = 0;
  gpu::DeviceBuffer<__nv_bfloat16> txt_emb; // [txt_len, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> ref_emb; // [ref_tokens, 3072] (empty for T2I)
  gpu::DeviceBuffer<float> rope_cos;        // [img_tokens + ref_tokens + txt_len, 64]
  gpu::DeviceBuffer<float> rope_sin;        // [img_tokens + ref_tokens + txt_len, 64]
};

// Static pre-allocated workspace for FLUX.3 denoising loop (CUDA Graph safe).
struct Flux3DiTWorkspace {
  int max_txt_len = 0;
  int max_img_tokens = 0;
  int max_total_tokens = 0;

  // Main joint sequence [image (0..img_tokens), text (img_tokens..total)]
  gpu::DeviceBuffer<__nv_bfloat16> joint;        // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> out_buf;      // [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> x_mod_bf16;   // [max_total_tokens, 3072] (BF16 blocks + final_layer)
  gpu::DeviceBuffer<__nv_bfloat16> attn_out_bf16;// [max_total_tokens, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> lat_io;       // [max_img_tokens, 128]

  // Aliased phase scratch: holds (q, k, v, FP8 KV) during attention OR
  // (mlp_in_bf16, mlp_act_bf16) during MLP.
  gpu::DeviceBuffer<std::byte> shared_scratch;

  // Non-owning views into shared_scratch (attention phase)
  __nv_bfloat16 *q_buf = nullptr;
  __nv_bfloat16 *k_buf = nullptr;
  __nv_bfloat16 *v_buf = nullptr;
  std::uint8_t *k_fp8 = nullptr;
  float *k_sc = nullptr;
  std::uint8_t *v_fp8_t = nullptr;
  float *v_sc = nullptr;

  // Non-owning views into shared_scratch (MLP phase)
  __nv_bfloat16 *mlp_in_bf16 = nullptr;  // [max_total_tokens, 18432]
  __nv_bfloat16 *mlp_act_bf16 = nullptr; // [max_total_tokens, 9216] (BF16 blocks)

  // Quantized activation scratch for NVFP4 blocks
  gpu::QuantizedActScratch act_hidden;   // [max_total_tokens, 3072] NVFP4 (SM120) / FP8 (SM89) / INT8 (SM86)
  gpu::QuantizedActScratch act_out_attn; // [max_total_tokens, 3072] FP8 (SM89/120) / INT8 (SM86)
  gpu::QuantizedActScratch act_out_mlp;  // [max_total_tokens, 9216] FP8 (SM89/120) / INT8 (SM86)

  // Timestep & modulation vectors (all tiny, fixed size)
  gpu::DeviceBuffer<__nv_bfloat16> t_emb;          // [256]
  gpu::DeviceBuffer<__nv_bfloat16> t_hidden;       // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec_img;        // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec_zero;       // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec_target;     // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> vec_silu;       // [3072]
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_img;   // [9216] (shift, scale, gate)
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_cond;  // [9216]
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_txt;   // [9216]
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_img;  // [9216]
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_cond; // [9216]
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_txt;  // [9216]
  gpu::DeviceBuffer<__nv_bfloat16> final_mod_img;   // [6144] (shift, scale)

  std::size_t total_bytes = 0;

  gpu::AttentionWorkspace attn_ws() const {
    return {k_fp8, k_sc, v_fp8_t, v_sc};
  }
};

class Flux3DiT {
public:
  Flux3DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
           const std::string &safetensors_path,
           Flux3DiTConfig cfg = Flux3DiTConfig{});
  ~Flux3DiT() = default;

  Flux3DiT(const Flux3DiT &) = delete;
  Flux3DiT &operator=(const Flux3DiT &) = delete;

  Flux3DiTWorkspace allocate_workspace(int max_txt_len, int lat_h, int lat_w,
                                       int max_ref_tokens = 0) const;

  // Precompute txt_in(qwen_taps), optional emb_in.image_cond(refs), and 4D RoPE
  // tables once per request.
  Flux3Conditioning prepare_conditioning(
      cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_taps,
      int txt_len, int lat_h, int lat_w,
      const std::vector<Flux3RefLatentView> &refs = {}) const;

  // Device-parameterized single denoising forward pass (100% CUDA Graph safe):
  //   d_step_params[0] = sigma * 1000.0F
  //   d_step_params[1] = target_sigma * 1000.0F
  //   d_step_params[2] = 0.0F
  // Consumes latent_in [128, lat_h, lat_w] FP32 and writes velocity_out [128, lat_h, lat_w] FP32.
  void forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                        const float *latent_in_f32,
                        const float *d_step_params,
                        const Flux3Conditioning &cond, Flux3DiTWorkspace &ws,
                        float *velocity_out_f32) const;

  const Flux3DiTConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct BlockWeights {
    bool is_nvfp4 = false;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm; // [128]
    gpu::DeviceBuffer<__nv_bfloat16> k_norm; // [128]

    // BF16 weights (when !is_nvfp4)
    gpu::DeviceBuffer<__nv_bfloat16> bf16_q;
    gpu::DeviceBuffer<__nv_bfloat16> bf16_k;
    gpu::DeviceBuffer<__nv_bfloat16> bf16_v;
    gpu::DeviceBuffer<__nv_bfloat16> bf16_mlp_in;
    gpu::DeviceBuffer<__nv_bfloat16> bf16_attn_out;
    gpu::DeviceBuffer<__nv_bfloat16> bf16_mlp_out;

    // NVFP4 weights (when is_nvfp4):
    // SM120: Hybrid W4A4/W4A8-FP8; SM89: W4A8-FP8; SM86: W4A8-INT8.
    gpu::Nvfp4PreparedWeight w_q;
    gpu::Nvfp4PreparedWeight w_k;
    gpu::Nvfp4PreparedWeight w_v;
    gpu::Nvfp4PreparedWeight w_mlp_in;
    gpu::Nvfp4PreparedWeight w_attn_out;
    gpu::Nvfp4PreparedWeight w_mlp_out;
  };

  BlockWeights load_block(cublasHandle_t blas, cudaStream_t stream,
                          const SafeTensorsFile &st, const std::string &prefix,
                          WeightLoadScratch &scratch);

  void run_block(cublasHandle_t blas, cudaStream_t stream,
                 const BlockWeights &blk, __nv_bfloat16 *x,
                 const __nv_bfloat16 *prev_res,
                 const __nv_bfloat16 *prev_gate_a,
                 const __nv_bfloat16 *prev_gate_b,
                 const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a,
                 int split_row, const __nv_bfloat16 *scale_b,
                 const __nv_bfloat16 *shift_b, const float *rope_cos,
                 const float *rope_sin, int rows, Flux3DiTWorkspace &ws,
                 int split_row2 = -1,
                 const __nv_bfloat16 *prev_gate_c = nullptr,
                 const __nv_bfloat16 *scale_c = nullptr,
                 const __nv_bfloat16 *shift_c = nullptr) const;

  DeviceId dev_;
  Flux3DiTConfig cfg_;
  gpu::GpuArch arch_;
  gpu::ArchPrecisionPolicy policy_{};
  std::size_t total_weight_bytes_ = 0;

  // Input / time / modulation / final projections (all BF16, bias=False)
  gpu::DeviceBuffer<__nv_bfloat16> emb_in_image_;       // [3072, 128]
  gpu::DeviceBuffer<__nv_bfloat16> emb_in_image_cond_;  // [3072, 128] (I2I)
  gpu::DeviceBuffer<__nv_bfloat16> txt_in_;             // [3072, 20480]
  gpu::DeviceBuffer<__nv_bfloat16> time_in_w0_;         // [3072, 256]
  gpu::DeviceBuffer<__nv_bfloat16> time_in_w1_;         // [3072, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> ref_time_in_w0_;     // [3072, 256]
  gpu::DeviceBuffer<__nv_bfloat16> ref_time_in_w1_;     // [3072, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_img_lin_;  // [9216, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_cond_lin_; // [9216, 3072] (I2I)
  gpu::DeviceBuffer<__nv_bfloat16> early_mod_txt_lin_;  // [9216, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_img_lin_; // [9216, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_cond_lin_;// [9216, 3072] (I2I)
  gpu::DeviceBuffer<__nv_bfloat16> single_mod_txt_lin_; // [9216, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> final_mod_lin_;      // [6144, 3072]
  gpu::DeviceBuffer<__nv_bfloat16> final_linear_;       // [128, 3072]

  std::vector<BlockWeights> img_early_blocks_;
  std::vector<BlockWeights> img_cond_early_blocks_;
  std::vector<BlockWeights> txt_early_blocks_;
  std::vector<BlockWeights> single_blocks_;
};

} // namespace mdit::models
