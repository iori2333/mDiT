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

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace mdit::models {

struct Krea2DiTConfig {
  int features = 6144;
  int tdim = 256;
  int txtdim = 2560;
  int heads = 48;
  int kvheads = 12;
  int headdim = 128;
  int mlpdim = 16384;
  int layers = 28;
  int patch = 2;
  int channels = 16;
  float rope_theta = 1000.0F;
  float rms_norm_eps = 1.0e-5F;

  // TxtFusion
  int txtlayers = 12;
  int txtheads = 20;
  int txtkvheads = 20;
  int txtmlpdim = 6912;

  // 2-chunk MLP threshold to cap peak VRAM at 4K (32700 tokens).
  int mlp_chunk_tokens = 16384;
};

// Precomputed per-prompt conditioning (supports separate positive & negative prompts).
struct Krea2Conditioning {
  int txt_len = 0;
  int lat_h = 0;
  int lat_w = 0;
  gpu::DeviceBuffer<__nv_bfloat16> txt_cond; // [txt_len, 6144]
  gpu::DeviceBuffer<float> rope_cos;         // [txt_len + img_tokens, 64]
  gpu::DeviceBuffer<float> rope_sin;         // [txt_len + img_tokens, 64]
};

// Static pre-allocated workspace for Krea 2 DiT denoising loop (CUDA Graph safe).
struct Krea2DiTWorkspace {
  int max_txt_len = 0;
  int max_img_tokens = 0;
  int max_total_tokens = 0;
  int mlp_chunk_size = 0;

  // Main residual stream & aliased scratch (attention vs 2-chunk MLP)
  gpu::DeviceBuffer<__nv_bfloat16> combined;  // [max_total_tokens, 6144]
  gpu::DeviceBuffer<__nv_bfloat16> out_buf;   // [max_total_tokens, 6144]
  gpu::DeviceBuffer<std::byte> shared_scratch; // aliases (q,k,v,gate,k_fp8,v_fp8) OR mlp_buf

  // Non-owning views into shared_scratch (valid during attention phase)
  __nv_bfloat16 *q_buf = nullptr;     // [max_total_tokens, 6144]
  __nv_bfloat16 *k_buf = nullptr;     // [max_total_tokens, 1536]
  __nv_bfloat16 *v_buf = nullptr;     // [max_total_tokens, 1536]
  __nv_bfloat16 *gate_buf = nullptr;  // [max_total_tokens, 6144]
  std::uint8_t *k_fp8 = nullptr;
  float *k_sc = nullptr;
  std::uint8_t *v_fp8_t = nullptr;
  float *v_sc = nullptr;

  // Non-owning view into shared_scratch (valid during MLP phase)
  __nv_bfloat16 *mlp_buf = nullptr;   // [mlp_chunk_size, 32768]

  // Activation quant scratch
  gpu::QuantizedActScratch act_hidden;        // [max_total_tokens, 6144]
  gpu::QuantizedActScratch act_mlp;           // [mlp_chunk_size, 16384]

  // Timestep / modulation / patchify buffers
  gpu::DeviceBuffer<__nv_bfloat16> t_emb;     // [256]
  gpu::DeviceBuffer<__nv_bfloat16> t_hidden;  // [6144]
  gpu::DeviceBuffer<__nv_bfloat16> t_out;     // [6144]
  gpu::DeviceBuffer<__nv_bfloat16> tvec_base; // [36864]
  gpu::DeviceBuffer<__nv_bfloat16> mod_buf[2]; // ping-pong [36864] (6 x 6144)
  gpu::DeviceBuffer<__nv_bfloat16> last_mod;  // [12288] (2 x 6144)
  gpu::DeviceBuffer<__nv_bfloat16> patch_io;  // [max_img_tokens, 64]

  std::size_t total_bytes = 0;

  gpu::AttentionWorkspace attn_ws() const {
    return {k_fp8, k_sc, v_fp8_t, v_sc};
  }
};

class Krea2DiT {
public:
  Krea2DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
           const std::string &safetensors_path,
           const std::vector<LoraSpec> &loras = {},
           Krea2DiTConfig cfg = Krea2DiTConfig{});
  ~Krea2DiT() = default;

  Krea2DiT(const Krea2DiT &) = delete;
  Krea2DiT &operator=(const Krea2DiT &) = delete;

  Krea2DiTWorkspace allocate_workspace(int max_txt_len, int lat_h,
                                       int lat_w) const;

  // Stage 1.5 (runs ONCE per prompt before sampling): run txtfusion + txtmlp
  // on Qwen3-VL taps [txt_len, 12, 2560] BF16 and build 3-axis RoPE tables.
  Krea2Conditioning prepare_conditioning(cublasHandle_t blas,
                                         cudaStream_t stream,
                                         const __nv_bfloat16 *qwen_taps,
                                         int txt_len, int lat_h,
                                         int lat_w) const;

  // Single denoising forward pass (100% CUDA Graph capturable, zero allocations):
  // Consumes latent_in [16, lat_h, lat_w] FP32 and writes velocity_out [16, lat_h, lat_w] FP32.
  void forward_step(cublasHandle_t blas, cudaStream_t stream,
                    const float *latent_in_f32, float timestep,
                    const Krea2Conditioning &cond, Krea2DiTWorkspace &ws,
                    float *velocity_out_f32) const;

  const Krea2DiTConfig &config() const { return cfg_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct TxtFusionBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> prenorm;  // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> postnorm; // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> qnorm;    // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> knorm;    // 1 + scale pre-folded!
    gpu::Nvfp4PreparedWeight w_q;
    gpu::Nvfp4PreparedWeight w_k;
    gpu::Nvfp4PreparedWeight w_v;
    gpu::Nvfp4PreparedWeight w_gate;
    gpu::Nvfp4PreparedWeight w_o;
    gpu::Nvfp4PreparedWeight w_gate_up;
    gpu::Nvfp4PreparedWeight w_down;
  };

  struct SingleBlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> mod_lin;  // [36864]
    gpu::DeviceBuffer<__nv_bfloat16> prenorm;  // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> postnorm; // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> qnorm;    // 1 + scale pre-folded!
    gpu::DeviceBuffer<__nv_bfloat16> knorm;    // 1 + scale pre-folded!
    gpu::Nvfp4PreparedWeight w_q;
    gpu::Nvfp4PreparedWeight w_k;
    gpu::Nvfp4PreparedWeight w_v;
    gpu::Nvfp4PreparedWeight w_gate;
    gpu::Nvfp4PreparedWeight w_o;
    gpu::Nvfp4PreparedWeight w_gate_up;
    gpu::Nvfp4PreparedWeight w_down;
  };

  void run_txtfusion_block(cudaStream_t stream, const TxtFusionBlockWeights &blk,
                           __nv_bfloat16 *x, int batch, int seq_len,
                           __nv_bfloat16 *q_buf, __nv_bfloat16 *k_buf,
                           __nv_bfloat16 *v_buf, __nv_bfloat16 *gate_buf,
                           __nv_bfloat16 *out_buf, __nv_bfloat16 *mlp_buf,
                           gpu::QuantizedActView act_2560,
                           gpu::QuantizedActView act_6912,
                           const gpu::AttentionWorkspace &attn_ws) const;

  DeviceId dev_;
  Krea2DiTConfig cfg_;

  // Patchify / Unpatchify / Timestep / TxtMLP (BF16)
  gpu::DeviceBuffer<__nv_bfloat16> first_w, first_b;
  gpu::DeviceBuffer<__nv_bfloat16> tmlp0_w, tmlp0_b;
  gpu::DeviceBuffer<__nv_bfloat16> tmlp2_w, tmlp2_b;
  gpu::DeviceBuffer<__nv_bfloat16> tproj_w, tproj_b;
  gpu::DeviceBuffer<__nv_bfloat16> txtmlp_norm; // 1 + scale pre-folded!
  gpu::DeviceBuffer<__nv_bfloat16> txtmlp1_w, txtmlp1_b;
  gpu::DeviceBuffer<__nv_bfloat16> txtmlp3_w, txtmlp3_b;
  gpu::DeviceBuffer<__nv_bfloat16> last_norm;   // 1 + scale pre-folded!
  gpu::DeviceBuffer<__nv_bfloat16> last_mod_lin;
  gpu::DeviceBuffer<__nv_bfloat16> last_w, last_b;

  // TxtFusion
  std::array<TxtFusionBlockWeights, 2> layerwise_blocks_;
  gpu::DeviceBuffer<__nv_bfloat16> txt_projector_w; // [1, 12] BF16
  std::array<TxtFusionBlockWeights, 2> refiner_blocks_;

  // 28 SingleStreamBlocks
  std::vector<SingleBlockWeights> blocks_;

  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models
