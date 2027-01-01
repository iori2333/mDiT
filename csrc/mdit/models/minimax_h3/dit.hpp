#pragma once

#include "cuda/attention.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "models/weights_io.hpp"
#include "types.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mdit::models::minimax_h3 {

struct DiTConfig {
  int hidden_size = 5376;
  int num_layers = 50;
  int token_refiner_layers = 2;
  int num_heads = 56;
  int head_dim = 128;
  int inner_dim = 56 * 128; // 7168
  int ffn_dim = 14336;
  int video_latent_ch = 24;
  int audio_latent_ch = 32;
  int patch_h = 2;
  int patch_w = 2;
  int video_patch_dim = 24 * 2 * 2; // 96
  int text_dim = 5120;
  int rope_inv_freq_len = 16;
  int rope_rot_dim = 96; // 3 * 16 * 2
  float norm_eps = 1.0e-5F;
  float qk_norm_eps = 1.0e-5F;
  float final_norm_eps = 1.0e-5F;
  float sigma_shift_video = 12.0F;
  float sigma_shift_audio = 3.0F;
  int mlp_chunk_tokens = 8192;
};

struct KeyframeInput {
  int resolved_frame_index = 0; // 0 for first_frame, aligned_frames-1 for last_frame
  int latent_t = 0;             // 1 for single image, >= 2 for guide clip
  std::vector<float> video_latent; // [24, latent_t, lat_h, lat_w] normalized FP32
  int audio_t = 0;
  std::vector<float> audio_latent; // [32, 2, audio_t] normalized FP32
};

struct RefBlockInput {
  enum class Kind : std::uint8_t { IMAGE, AUDIO, VIDEO, VIDEO_AUDIO };
  Kind kind = Kind::IMAGE;
  int latent_t = 1;
  int latent_h = 0;
  int latent_w = 0;
  std::vector<float> video_latent; // [24, latent_t, latent_h, latent_w]
  int ref_audio_t = 0;
  std::vector<float> audio_latent; // [32, 2, ref_audio_t]
};

// Precomputed per-prompt conditioning (refined text embeddings, pre-embedded
// keyframe/reference condition rows, per-token AdaLN slot IDs, and 3D MM-RoPE).
struct Conditioning {
  int txt_len = 0;
  int cond_tokens = 0; // keyframe + reference condition rows
  int latent_t = 0;
  int lat_h = 0;
  int lat_w = 0;
  int audio_t = 0;
  int audio_tokens = 0; // 2 * audio_t
  int video_tokens = 0; // latent_t * (lat_h / 2) * (lat_w / 2)
  int audio_offset = 0; // txt_len + cond_tokens
  int video_offset = 0; // audio_offset + audio_tokens
  int total_tokens = 0; // video_offset + video_tokens

  gpu::DeviceBuffer<__nv_bfloat16> txt_cond;    // [txt_len, 5376] refined BF16
  gpu::DeviceBuffer<__nv_bfloat16> cond_embeds; // [cond_tokens, 5376] BF16
  gpu::DeviceBuffer<std::uint8_t> row_mod_ids;  // [total_tokens] (empty for pure T2V)
  gpu::DeviceBuffer<float> rope_cos;            // [total_tokens, 64] FP32
  gpu::DeviceBuffer<float> rope_sin;            // [total_tokens, 64] FP32
};

// Reusable workspace for MiniMax H3 DiT denoising loop.
struct DiTWorkspace {
  int max_total_tokens = 0;
  int max_video_tokens = 0;
  int max_audio_tokens = 0;
  int mlp_chunk_size = 0;

  // Main residual stream [S, 5376] + scratch [S, 5376] (reused for norm & linear out)
  gpu::DeviceBuffer<__nv_bfloat16> h_buf;
  gpu::DeviceBuffer<__nv_bfloat16> tmp_hidden;

  // Shared scratch aliasing attention buffers (qkv, attn_out, FA2 QKV scratch)
  // vs MLP fc1_out.
  gpu::DeviceBuffer<std::byte> shared_scratch;
  __nv_bfloat16 *qkv_buf = nullptr;     // [S, 21504]
  __nv_bfloat16 *attn_out = nullptr;    // [S, 7168]
  void *attn_qkv_scratch = nullptr;     // arch-specific FA2 QKV scratch
  __nv_bfloat16 *mlp_fc1_out = nullptr; // [mlp_chunk_size, 28672]

  // Activation quant scratch for ConvRot256 W8A8-INT8 blocks:
  // sized to max(S_pad * 7168, chunk_pad * 14336) bytes.
  gpu::DeviceBuffer<std::int8_t> act_i8;
  gpu::DeviceBuffer<float> act_scales;

  // Small BF16 scratch for zero-host-RAM runtime LoRA bypass on streamed blocks
  // (only allocated when LoRAs are active and resident_blocks < num_layers).
  gpu::DeviceBuffer<__nv_bfloat16> lora_mid;     // [max(S, mlp_chunk), max_rank]
  gpu::DeviceBuffer<__nv_bfloat16> lora_fc2_act; // [min(mlp_chunk, 2048), ffn_dim]
  int lora_fc2_subchunk = 0;

  // Per-step AdaLN buffers & FP32 I/O patch buffers
  gpu::DeviceBuffer<float> d_t_4x8;          // [4 * 8]: t_v, t_a, t_cond_v, t_cond_a
  gpu::DeviceBuffer<__nv_bfloat16> mod_5seg; // [5 * 6 * 5376]
  gpu::DeviceBuffer<float> final_shift;      // [5376]
  gpu::DeviceBuffer<float> final_scale;      // [5376]
  gpu::DeviceBuffer<float> patch_in_f32;     // max(video_tokens*96, audio_tokens*32)
  gpu::DeviceBuffer<float> patch_emb_f32;    // max(video_tokens, audio_tokens) * 5376
  gpu::DeviceBuffer<float> final_out_f32;    // max(video_tokens*96, audio_tokens*32)

  std::size_t total_bytes = 0;
};

// Optional contiguous layer slice for multi-GPU Pipeline Parallelism.
// Default covers all layers [0, num_layers) with both input and output heads.
struct StageSlice {
  int block_start = 0;
  int block_end = -1; // -1 => cfg.num_layers
  bool load_input_head = true;
  bool load_output_head = true;
};

// Mirror lightweight Conditioning metadata (`rope_cos`, `rope_sin`, `row_mod_ids`)
// onto another CUDA device for PP stages 1..P-1 (does not copy `txt_cond`).
Conditioning mirror_conditioning_to_device(DeviceId dst_dev,
                                           cudaStream_t src_stream,
                                           const Conditioning &src);

// MiniMax H3 50-layer official INT8 ConvRot256 DiT with Hybrid Partial Residency
// + Zero-Alloc Ping-Pong Pure-DMA Async Layer Streaming.
// All 50 blocks apply exact BF16 runtime LoRAs via `Bf16LoraPatch` (never
// re-quantizing LoRAs into INT8 base weights).
class DiT {
public:
  DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
      const std::string &safetensors_path,
      const std::vector<LoraSpec> &loras = {}, DiTConfig cfg = DiTConfig{},
      StageSlice slice = StageSlice{});
  ~DiT() = default;

  DiT(const DiT &) = delete;
  DiT &operator=(const DiT &) = delete;

  // Preprocess raw Qwen3-VL-32B [txt_len, 5120] hidden states through
  // condition_proj + 2-layer BF16 token_refiner (temporarily loaded & freed so
  // ~1.1 GB VRAM is reclaimed before denoising!), embed optional keyframes/refs
  // with condition noise augmentation, and build 3D MM-RoPE tables.
  Conditioning
  prepare_conditioning(cublasHandle_t blas, cudaStream_t stream,
                       const __nv_bfloat16 *qwen_hidden_bf16, int txt_len,
                       int latent_t, int lat_h, int lat_w, int audio_t,
                       std::span<const std::uint8_t> text_token_tags = {},
                       const std::vector<KeyframeInput> &keyframes = {},
                       const std::vector<RefBlockInput> &refs = {},
                       std::uint64_t cond_seed = 0ULL);

  // Preload assigned stage blocks into VRAM ahead of first generation (used by PP).
  void preload_resident_blocks(
      cublasHandle_t blas, cudaStream_t stream,
      std::size_t reserve_workspace_bytes = 2560ULL * 1024ULL * 1024ULL);

  // Allocate denoising workspace and configure hybrid partial residency
  // (keeps as many assigned DiT blocks resident on GPU as fit in VRAM).
  DiTWorkspace allocate_workspace(cublasHandle_t blas, cudaStream_t stream,
                                  int txt_len, int latent_t, int lat_h,
                                  int lat_w, int audio_t,
                                  int extra_cond_tokens = 0);

  // Returns true if an existing workspace can safely execute `cond` without realloc.
  bool workspace_fits(const DiTWorkspace &ws,
                      const Conditioning &cond) const noexcept;

  // Stage-0 input embedding: uploads AdaLN curve coords and packs
  // [text | cond_embeds | audio | video] into `ws.h_buf`.
  void embed_inputs(cublasHandle_t blas, cudaStream_t stream,
                    const float *video_latent_f32,
                    const float *audio_latent_f32, float sigma_v, float sigma_a,
                    const Conditioning &cond, DiTWorkspace &ws);

  // Execute this stage's assigned blocks [block_start, block_end) in-place on `ws.h_buf`.
  void run_assigned_blocks(cublasHandle_t blas, cudaStream_t stream,
                           float sigma_v, float sigma_a,
                           const Conditioning &cond, DiTWorkspace &ws);

  // Final-stage output head: converts `ws.h_buf` -> `video_vel_out_f32` & `audio_vel_out_f32`.
  void run_final_head(cublasHandle_t blas, cudaStream_t stream,
                      const Conditioning &cond, DiTWorkspace &ws,
                      float *video_vel_out_f32, float *audio_vel_out_f32);

  // Single-GPU full DiT denoising forward pass (embed -> all blocks -> final head).
  void forward_step(cublasHandle_t blas, cudaStream_t stream,
                    const float *video_latent_f32,
                    const float *audio_latent_f32, float sigma_v, float sigma_a,
                    const Conditioning &cond, DiTWorkspace &ws,
                    float *video_vel_out_f32, float *audio_vel_out_f32);

  // Release trailing resident blocks (if needed) so at least `min_free_bytes`
  // of GPU VRAM are available for a transient stage (e.g. LatentUpscaler or a
  // larger Pass-2 workspace) without unloading the entire DiT.
  void ensure_free_vram(std::size_t min_free_bytes);

  DeviceId device() const noexcept { return dev_; }
  const DiTConfig &config() const { return cfg_; }
  int block_start() const noexcept { return block_start_; }
  int block_end() const noexcept { return block_end_; }
  int stage_num_layers() const noexcept { return block_end_ - block_start_; }
  int resident_blocks() const { return resident_blocks_; }
  std::size_t weight_bytes() const { return total_weight_bytes_; }

private:
  struct Int8ConvRotLinear {
    gpu::DeviceBuffer<std::int8_t> weight; // [n, k] I8
    gpu::DeviceBuffer<float> scale;        // [n] F32
    int n = 0;
    int k = 0;

    std::size_t allocated_bytes() const noexcept {
      return weight.bytes() + scale.bytes();
    }
  };

  struct BlockWeights {
    gpu::DeviceBuffer<__nv_bfloat16> norm1;
    gpu::DeviceBuffer<__nv_bfloat16> norm2;
    gpu::DeviceBuffer<__nv_bfloat16> q_norm;
    gpu::DeviceBuffer<__nv_bfloat16> k_norm;
    gpu::DeviceBuffer<__half> adaln_w; // [96768, 8] F16
    gpu::DeviceBuffer<__half> adaln_b; // [96768] F16
    Int8ConvRotLinear qkv_proj;
    Int8ConvRotLinear out_proj;
    Int8ConvRotLinear fc1;
    Int8ConvRotLinear fc2;

    // Shared exact BF16 runtime LoRA patches (kept un-merged on all 50 blocks).
    std::vector<Bf16LoraPatch> qkv_loras;
    std::vector<Bf16LoraPatch> out_loras;
    std::vector<Bf16LoraPatch> fc1_loras;
    std::vector<Bf16LoraPatch> fc2_loras;

    std::size_t allocated_bytes() const noexcept {
      std::size_t bytes =
          norm1.bytes() + norm2.bytes() + q_norm.bytes() + k_norm.bytes() +
          adaln_w.bytes() + adaln_b.bytes() + qkv_proj.allocated_bytes() +
          out_proj.allocated_bytes() + fc1.allocated_bytes() +
          fc2.allocated_bytes();
      for (const auto &p : qkv_loras) bytes += p.allocated_bytes();
      for (const auto &p : out_loras) bytes += p.allocated_bytes();
      for (const auto &p : fc1_loras) bytes += p.allocated_bytes();
      for (const auto &p : fc2_loras) bytes += p.allocated_bytes();
      return bytes;
    }
  };

  Int8ConvRotLinear load_i8_linear(cudaStream_t stream,
                                   const std::string &prefix);
  BlockWeights load_resident_block(cudaStream_t stream, int block_idx);
  BlockWeights allocate_stream_slot() const;
  void stage_streamed_block(int block_idx, int slot_idx);
  void ensure_residency(cublasHandle_t blas, cudaStream_t stream,
                        std::size_t extra_reserve_bytes);
  void eval_adaln_curve(float t, float out8[8]) const;
  void upload_step_adaln(cudaStream_t stream, float sigma_v, float sigma_a,
                         DiTWorkspace &ws) const;

  void run_block(int block_idx, const BlockWeights &bw, cublasHandle_t blas,
                 cudaStream_t stream, const Conditioning &cond,
                 DiTWorkspace &ws);

  DeviceId dev_;
  DiTConfig cfg_;
  int block_start_ = 0;
  int block_end_ = 50;
  bool has_input_head_ = true;
  bool has_output_head_ = true;
  gpu::GpuArch arch_;
  SafeTensorsFile st_;
  std::unique_ptr<LoraIndex> loras_;

  // Max per-projection LoRA counts & ranks across all 50 blocks (for sizing stream slots).
  int max_lora_rank_any_ = 0;
  std::size_t per_stream_slot_lora_bytes_ = 0;
  std::vector<int> qkv_lora_cap_ranks_;
  std::vector<int> out_lora_cap_ranks_;
  std::vector<int> fc1_lora_cap_ranks_;
  std::vector<int> fc2_lora_cap_ranks_;

  // Host-resident small lookup tables
  std::vector<float> adaln_t_table_; // [grid_len * 8]
  int adaln_grid_len_ = 0;
  std::vector<float> rope_inv_freq_; // [16]

  // Small GPU-resident I/O projections & final layer (~18 MB total)
  gpu::DeviceBuffer<float> video_patch_w_; // [5376, 96]
  gpu::DeviceBuffer<float> video_patch_b_; // [5376]
  gpu::DeviceBuffer<float> audio_patch_w_; // [5376, 32]
  gpu::DeviceBuffer<float> audio_patch_b_; // [5376]
  gpu::DeviceBuffer<__nv_bfloat16> final_norm_w_; // [5376]
  gpu::DeviceBuffer<__half> final_adaln_w_;       // [10752, 8]
  gpu::DeviceBuffer<__half> final_adaln_b_;       // [10752]
  gpu::DeviceBuffer<float> final_video_w_;        // [96, 5376]
  gpu::DeviceBuffer<float> final_video_b_;        // [96]
  gpu::DeviceBuffer<float> final_audio_w_;        // [32, 5376]
  gpu::DeviceBuffer<float> final_audio_b_;        // [32]

  // 4-slot x 8 MiB chunked pinned DMA ring (32 MiB host RAM vs 154 MiB single
  // bounce buffer) so SafeTensors `pread` overlaps with PCIe H2D DMA.
  struct PinnedDmaRing {
    static constexpr std::size_t kSlots = 4;
    static constexpr std::size_t kChunkBytes = 8ULL * 1024ULL * 1024ULL;
    std::array<gpu::PinnedBuffer<std::byte>, kSlots> bufs;
    std::array<std::unique_ptr<gpu::Event>, kSlots> done;
    std::array<bool, kSlots> busy{false, false, false, false};
    std::size_t cursor = 0;

    ~PinnedDmaRing() {
      for (std::size_t i = 0; i < kSlots; ++i) {
        if (busy[i] && done[i]) {
          cudaEventSynchronize(done[i]->get());
        }
      }
    }

    void ensure_init(DeviceId dev) {
      if (bufs[0].size() >= kChunkBytes) {
        return;
      }
      for (std::size_t i = 0; i < kSlots; ++i) {
        bufs[i] = gpu::PinnedBuffer<std::byte>(kChunkBytes);
        done[i] = std::make_unique<gpu::Event>(dev);
        busy[i] = false;
      }
      cursor = 0;
    }
  };

  // Hybrid residency: blocks [0..resident_blocks_) live permanently on GPU;
  // blocks [resident_blocks_..num_layers) stream via 2 pre-allocated ping-pong slots.
  int resident_blocks_ = 0;
  std::vector<BlockWeights> resident_block_weights_;
  std::unique_ptr<gpu::Stream> copy_stream_;
  std::array<std::unique_ptr<gpu::Event>, 2> h2d_done_;
  std::array<std::unique_ptr<gpu::Event>, 2> compute_done_;
  std::array<bool, 2> slot_in_use_{false, false};
  std::array<BlockWeights, 2> stream_slots_;
  bool stream_slots_allocated_ = false;
  PinnedDmaRing stream_pinned_;
  std::size_t per_block_bytes_ = 0;
  std::size_t total_weight_bytes_ = 0;
};

} // namespace mdit::models::minimax_h3
