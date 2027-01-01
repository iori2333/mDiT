#include "models/qwen3vl/qwen3vl.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/attention.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/quant/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"
#include "cuda/text_ops.hpp"
#include "models/qwen3vl/ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models::qwen3vl {
namespace {

constexpr std::int32_t QWEN3VL_IMAGE_PAD_ID = 151655;

void smart_resize_qwen3vl(int height, int width, int factor, int min_pixels,
                          int max_pixels, int &h_bar, int &w_bar) {
  h_bar = static_cast<int>(std::llround(static_cast<double>(height) / factor)) *
          factor;
  w_bar = static_cast<int>(std::llround(static_cast<double>(width) / factor)) *
          factor;
  const double area = static_cast<double>(h_bar) * static_cast<double>(w_bar);
  if (area > static_cast<double>(max_pixels)) {
    const double beta =
        std::sqrt(static_cast<double>(height) * static_cast<double>(width) /
                  static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int>(std::floor(
                                 static_cast<double>(height) / beta / factor)) *
                                 factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(
                                 static_cast<double>(width) / beta / factor)) *
                                 factor);
  } else if (area < static_cast<double>(min_pixels)) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) /
                  (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = static_cast<int>(std::ceil(static_cast<double>(height) * beta /
                                       factor)) *
            factor;
    w_bar = static_cast<int>(std::ceil(static_cast<double>(width) * beta /
                                       factor)) *
            factor;
  }
  h_bar = std::max(factor, h_bar);
  w_bar = std::max(factor, w_bar);
}

// Bilinear resize (align_corners=False) of 1 RGB8 frame -> float [3, out_h, out_w]
// normalized to [-1, 1] (mean=0.5, std=0.5).
void resize_and_norm_qwen3vl_frame(const std::uint8_t *src_rgb8, int in_h,
                                   int in_w, int out_h, int out_w,
                                   float *dst_chw) {
  const double scale_y =
      static_cast<double>(in_h) / static_cast<double>(out_h);
  const double scale_x =
      static_cast<double>(in_w) / static_cast<double>(out_w);
  const std::size_t hw =
      static_cast<std::size_t>(out_h) * static_cast<std::size_t>(out_w);
  for (int y = 0; y < out_h; ++y) {
    const double fy =
        std::clamp((static_cast<double>(y) + 0.5) * scale_y - 0.5, 0.0,
                   static_cast<double>(in_h - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, in_h - 1);
    const float wy = static_cast<float>(fy - y0);
    const float wy0 = 1.0F - wy;
    for (int x = 0; x < out_w; ++x) {
      const double fx =
          std::clamp((static_cast<double>(x) + 0.5) * scale_x - 0.5, 0.0,
                     static_cast<double>(in_w - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, in_w - 1);
      const float wx = static_cast<float>(fx - x0);
      const float wx0 = 1.0F - wx;

      const std::uint8_t *p00 =
          src_rgb8 + (static_cast<std::size_t>(y0) * in_w + x0) * 3U;
      const std::uint8_t *p01 =
          src_rgb8 + (static_cast<std::size_t>(y0) * in_w + x1) * 3U;
      const std::uint8_t *p10 =
          src_rgb8 + (static_cast<std::size_t>(y1) * in_w + x0) * 3U;
      const std::uint8_t *p11 =
          src_rgb8 + (static_cast<std::size_t>(y1) * in_w + x1) * 3U;
      const std::size_t out_idx = static_cast<std::size_t>(y) * out_w + x;
      for (int c = 0; c < 3; ++c) {
        const float top = wx0 * p00[c] + wx * p01[c];
        const float bot = wx0 * p10[c] + wx * p11[c];
        const float val = (wy0 * top + wy * bot) * (1.0F / 255.0F);
        dst_chw[static_cast<std::size_t>(c) * hw + out_idx] =
            (val - 0.5F) * 2.0F;
      }
    }
  }
}

void lookup_embed_tokens_rows(const SafeTensorsFile &st,
                              const Config &cfg,
                              std::span<const std::int32_t> token_ids,
                              __nv_bfloat16 *dst_bf16) {
  const int hidden = cfg.hidden_size;
  const int seq_len = static_cast<int>(token_ids.size());
  const TensorMeta &emb_meta = st.meta("model.embed_tokens.weight");
  if (emb_meta.dtype == TensorDType::I8) {
    std::vector<std::int8_t> row_i8(static_cast<std::size_t>(hidden));
    for (int t = 0; t < seq_len; ++t) {
      const int id = token_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= cfg.vocab_size) {
        throw std::out_of_range("Encoder token_id out of vocab range");
      }
      float s = 1.0F;
      st.read_slice_into("model.embed_tokens.weight_scale",
                         static_cast<std::size_t>(id) * sizeof(float), &s,
                         sizeof(float));
      st.read_slice_into("model.embed_tokens.weight",
                         static_cast<std::size_t>(id) * hidden, row_i8.data(),
                         static_cast<std::size_t>(hidden));
      __nv_bfloat16 *dst_row = dst_bf16 + static_cast<std::size_t>(t) * hidden;
      for (int c = 0; c < hidden; ++c) {
        dst_row[c] = __float2bfloat16(static_cast<float>(row_i8[c]) * s);
      }
    }
  } else if (emb_meta.dtype == TensorDType::BF16) {
    const std::size_t row_bytes =
        static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
    for (int t = 0; t < seq_len; ++t) {
      const int id = token_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= cfg.vocab_size) {
        throw std::out_of_range("Encoder token_id out of vocab range");
      }
      st.read_slice_into("model.embed_tokens.weight",
                         static_cast<std::size_t>(id) * row_bytes,
                         dst_bf16 + static_cast<std::size_t>(t) * hidden,
                         row_bytes);
    }
  } else {
    throw std::runtime_error("Unsupported embed_tokens dtype in Qwen3-VL");
  }
}

} // namespace

Encoder::LayerWeights
Encoder::load_layer(cudaStream_t stream, int layer_idx,
                           WeightLoadScratch &scratch) {
  const std::string p = "model.layers." + std::to_string(layer_idx);
  LayerWeights lw;
  lw.input_ln = load_bf16_tensor(dev_, stream, st_, p + ".input_layernorm.weight");
  lw.post_attn_ln =
      load_bf16_tensor(dev_, stream, st_, p + ".post_attention_layernorm.weight");
  lw.q_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.q_norm.weight");
  lw.k_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.k_norm.weight");

  lw.fp8_q = load_fp8_linear(dev_, stream, st_, p + ".self_attn.q_proj", scratch);
  lw.fp8_k = load_fp8_linear(dev_, stream, st_, p + ".self_attn.k_proj", scratch);
  lw.fp8_v = load_fp8_linear(dev_, stream, st_, p + ".self_attn.v_proj", scratch);
  lw.fp8_o = load_fp8_linear(dev_, stream, st_, p + ".self_attn.o_proj", scratch);
  lw.fp8_gate = load_fp8_linear(dev_, stream, st_, p + ".mlp.gate_proj", scratch);
  lw.fp8_up = load_fp8_linear(dev_, stream, st_, p + ".mlp.up_proj", scratch);
  lw.fp8_down = load_fp8_linear(dev_, stream, st_, p + ".mlp.down_proj", scratch);
  return lw;
}

Encoder::Encoder(DeviceId dev, cudaStream_t stream,
                               const std::string &safetensors_path,
                               Config cfg)
    : dev_(dev), cfg_(cfg),
      st_(safetensors_path, /*map_file=*/(cfg.hidden_size < 5120)) {
  gpu::DeviceGuard guard(dev_);
  const auto &probe = st_.meta("model.layers.0.self_attn.q_proj.weight");
  if (probe.dtype == TensorDType::U8) {
    // NVFP4-AWQ checkpoint (e.g. qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors):
    // streamed layer-by-layer during encode() so 32B runs in ~1.2 GB VRAM.
    is_nvfp4_streaming_ = true;
    const int n_layers = cfg_.num_layers_to_run;
    for (int i = 0; i < n_layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      for (const char *proj : {".self_attn.q_proj", ".self_attn.k_proj",
                               ".self_attn.v_proj", ".self_attn.o_proj",
                               ".mlp.gate_proj", ".mlp.up_proj",
                               ".mlp.down_proj"}) {
        const std::string base = p + proj;
        total_weight_bytes_ += st_.meta(base + ".weight").nbytes;
        total_weight_bytes_ += st_.meta(base + ".weight_scale").nbytes;
      }
    }
    return;
  }
  if (probe.dtype != TensorDType::F8_E4M3) {
    throw std::invalid_argument(
        "Encoder requires an official FP8 E4M3 or NVFP4-AWQ checkpoint: " +
        safetensors_path);
  }
  WeightLoadScratch scratch;
  const int preload_layers = cfg_.load_lm_head
                                 ? std::max(cfg_.num_layers_to_run, cfg_.total_layers)
                                 : cfg_.num_layers_to_run;
  layers_.reserve(static_cast<std::size_t>(preload_layers));

  for (int i = 0; i < preload_layers; ++i) {
    LayerWeights lw = load_layer(stream, i, scratch);
    total_weight_bytes_ += lw.allocated_bytes();
    layers_.push_back(std::move(lw));
  }
  if (cfg_.load_lm_head) {
    final_norm_ = load_bf16_tensor(dev_, stream, st_, "model.norm.weight");
    const std::string head_key =
        st_.has("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight";
    lm_head_ = load_bf16_tensor(dev_, stream, st_, head_key);
    total_weight_bytes_ += final_norm_.bytes() + lm_head_.bytes();
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL weight load");
}

gpu::DeviceBuffer<__nv_bfloat16>
Encoder::encode_nvfp4_streaming(cudaStream_t stream,
                                       std::span<const std::int32_t> token_ids,
                                       int strip_prefix, int valid_len) {
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Encoder::encode: empty token_ids");
  }
  const int hidden = cfg_.hidden_size;
  std::vector<__nv_bfloat16> host_x(static_cast<std::size_t>(seq_len) * hidden);
  lookup_embed_tokens_rows(st_, cfg_, token_ids, host_x.data());
  gpu::DeviceBuffer<__nv_bfloat16> x(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(),
                                  host_x.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL-32B embeddings");
  const std::array<const __nv_bfloat16 *, 3> no_ds{nullptr, nullptr, nullptr};
  return encode_nvfp4_streaming_embeds(stream, std::move(x), seq_len,
                                       strip_prefix, valid_len, nullptr,
                                       nullptr, nullptr, 0, no_ds);
}

gpu::DeviceBuffer<__nv_bfloat16> Encoder::encode_nvfp4_streaming_embeds(
    cudaStream_t stream, gpu::DeviceBuffer<__nv_bfloat16> x, int seq_len,
    int strip_prefix, int valid_len, const float *custom_rope_cos,
    const float *custom_rope_sin, const int *d_visual_indices,
    int num_visual_tokens,
    const std::array<const __nv_bfloat16 *, 3> &deepstack_ptrs) {
  gpu::DeviceGuard guard(dev_);
  if (seq_len <= 0) {
    throw std::invalid_argument("Encoder::encode: empty sequence");
  }
  if (strip_prefix < 0 || strip_prefix >= seq_len) {
    throw std::invalid_argument("Encoder::encode: invalid strip_prefix");
  }
  const int kv_len =
      (valid_len > 0 && valid_len < seq_len) ? valid_len : seq_len;
  const int out_len = seq_len - strip_prefix;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);

  // 2. Build 1D RoPE tables [seq_len, head_dim / 2] unless custom M-RoPE provided.
  gpu::DeviceBuffer<float> own_rope_cos;
  gpu::DeviceBuffer<float> own_rope_sin;
  const float *rope_cos_ptr = custom_rope_cos;
  const float *rope_sin_ptr = custom_rope_sin;
  if (rope_cos_ptr == nullptr || rope_sin_ptr == nullptr) {
    own_rope_cos = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
    own_rope_sin = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
    if (kv_len < seq_len) {
      gpu::build_1d_rope_tables_padded(stream, own_rope_cos.data(),
                                       own_rope_sin.data(), seq_len, kv_len,
                                       cfg_.head_dim, cfg_.rope_theta);
    } else {
      gpu::build_1d_rope_tables(stream, own_rope_cos.data(),
                                own_rope_sin.data(), seq_len, cfg_.head_dim,
                                cfg_.rope_theta);
    }
    rope_cos_ptr = own_rope_cos.data();
    rope_sin_ptr = own_rope_sin.data();
  }

  // 3. Activation scratch + single reusable BF16 weight dequant buffer (~250 MB)
  //    + cuBLAS handle for full-precision BF16 GEMMs (matches full_precision_matrix_mult).
  gpu::CublasHandle blas(dev_);
  gpu::check_cublas(cublasSetStream(blas.get(), stream),
                    "Bind cuBLAS stream for Qwen3-VL-32B");

  gpu::DeviceBuffer<__nv_bfloat16> norm_buf(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> q_buf(
      dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(
      dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> o_buf(
      dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_gate_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_up_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter);

  const std::size_t max_w_elems =
      std::max<std::size_t>(static_cast<std::size_t>(inter) * hidden,
                            static_cast<std::size_t>(q_dim) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> deq_w(dev_, max_w_elems);

  gpu::DeviceBuffer<std::uint8_t> k_fp8(
      dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> k_sc(
      dev_, gpu::AttentionWorkspace::k_sc_bytes(1, kv_len, cfg_.num_kv_heads) /
                sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
      dev_, gpu::AttentionWorkspace::v_fp8_t_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> v_sc(
      dev_, gpu::AttentionWorkspace::v_sc_bytes(1, kv_len, cfg_.num_kv_heads,
                                                arch) /
                sizeof(float));
  gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                  v_sc.data()};

  // 4. Two ping-pong GPU layer slots + async copy stream + pinned staging (~275 MB/slot).
  struct ProjLayout {
    const char *suffix;
    int out_f;
    int in_f;
    bool has_pre_scale;
  };
  const std::array<ProjLayout, 7> proj_defs = {{
      {".self_attn.q_proj", q_dim, hidden, false},
      {".self_attn.k_proj", kv_dim, hidden, false},
      {".self_attn.v_proj", kv_dim, hidden, false},
      {".self_attn.o_proj", hidden, q_dim, true},
      {".mlp.gate_proj", inter, hidden, false},
      {".mlp.up_proj", inter, hidden, false},
      {".mlp.down_proj", hidden, inter, true},
  }};

  auto align16 = [](std::size_t x) -> std::size_t { return (x + 15U) & ~15U; };
  struct SlotOffsets {
    std::size_t input_ln = 0;
    std::size_t post_attn_ln = 0;
    std::size_t q_norm = 0;
    std::size_t k_norm = 0;
    std::array<std::size_t, 7> w_off{};
    std::array<std::size_t, 7> s_off{};
    std::array<std::size_t, 7> pre_off{};
    std::size_t total_bytes = 0;
  } off;

  {
    std::size_t cur = 0;
    off.input_ln = cur;
    cur = align16(cur + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    off.post_attn_ln = cur;
    cur = align16(cur + static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    off.q_norm = cur;
    cur = align16(cur + static_cast<std::size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16));
    off.k_norm = cur;
    cur = align16(cur + static_cast<std::size_t>(cfg_.head_dim) * sizeof(__nv_bfloat16));
    for (std::size_t p = 0; p < 7; ++p) {
      const std::string base = "model.layers.0" + std::string(proj_defs[p].suffix);
      off.w_off[p] = cur;
      cur = align16(cur + st_.meta(base + ".weight").nbytes);
      off.s_off[p] = cur;
      cur = align16(cur + st_.meta(base + ".weight_scale").nbytes);
      if (proj_defs[p].has_pre_scale) {
        off.pre_off[p] = cur;
        cur = align16(cur + static_cast<std::size_t>(proj_defs[p].in_f) *
                                sizeof(__nv_bfloat16));
      }
    }
    off.total_bytes = cur;
  }

  gpu::Stream copy_stream(dev_);
  std::array<gpu::DeviceBuffer<std::uint8_t>, 2> gpu_slots{
      gpu::DeviceBuffer<std::uint8_t>(dev_, off.total_bytes),
      gpu::DeviceBuffer<std::uint8_t>(dev_, off.total_bytes)};
  constexpr std::size_t kDmaSlots = 4;
  constexpr std::size_t kDmaChunkBytes = 8U * 1024U * 1024U;
  std::array<gpu::PinnedBuffer<std::byte>, kDmaSlots> dma_ring{
      gpu::PinnedBuffer<std::byte>(kDmaChunkBytes),
      gpu::PinnedBuffer<std::byte>(kDmaChunkBytes),
      gpu::PinnedBuffer<std::byte>(kDmaChunkBytes),
      gpu::PinnedBuffer<std::byte>(kDmaChunkBytes)};
  std::array<gpu::Event, kDmaSlots> dma_done{
      gpu::Event(dev_), gpu::Event(dev_), gpu::Event(dev_), gpu::Event(dev_)};
  std::array<bool, kDmaSlots> dma_busy{false, false, false, false};
  std::size_t dma_cursor = 0;

  std::array<gpu::Event, 2> h2d_done{gpu::Event(dev_), gpu::Event(dev_)};
  std::array<gpu::Event, 2> compute_done{gpu::Event(dev_), gpu::Event(dev_)};
  std::array<std::array<float, 7>, 2> slot_scale2{};
  std::array<std::array<bool, 7>, 2> slot_has_pre{};
  std::array<bool, 2> slot_used{false, false};

  auto stage_layer = [&](int layer_idx, int s) {
    cudaStream_t cs = copy_stream.get();
    if (slot_used[s]) {
      // Order next H2D into gpu_slots[s] after previous compute on slot `s`
      // without stalling the host thread.
      gpu::check_cuda(cudaStreamWaitEvent(cs, compute_done[s].get(), 0),
                      "Wait Qwen3-VL-32B compute before staging slot");
    }
    auto acquire_ring = [&]() -> std::size_t {
      const std::size_t r = dma_cursor;
      if (dma_busy[r]) {
        dma_done[r].synchronize();
      }
      dma_cursor = (r + 1U) % kDmaSlots;
      return r;
    };
    auto submit_ring = [&](std::size_t r, std::size_t dst_off,
                           std::size_t nbytes) {
      gpu::check_cuda(
          cudaMemcpyAsync(gpu_slots[s].data() + dst_off, dma_ring[r].data(),
                          nbytes, cudaMemcpyHostToDevice, cs),
          "Async H2D Qwen3-VL-32B chunk");
      dma_done[r].record(cs);
      dma_busy[r] = true;
    };
    auto stream_tensor = [&](const std::string &key, std::size_t dst_off) {
      const std::size_t nb = st_.meta(key).nbytes;
      std::size_t pos = 0;
      while (pos < nb) {
        const std::size_t chunk = std::min(kDmaChunkBytes, nb - pos);
        const std::size_t r = acquire_ring();
        st_.read_slice_into(key, pos, dma_ring[r].data(), chunk);
        submit_ring(r, dst_off + pos, chunk);
        pos += chunk;
      }
    };

    const std::string p = "model.layers." + std::to_string(layer_idx);
    // Coalesce the 4 small norm vectors [0 .. off.w_off[0]) into one DMA chunk.
    {
      const std::size_t r = acquire_ring();
      std::byte *hdr = dma_ring[r].data();
      auto read_hdr = [&](const std::string &key, std::size_t byte_off) {
        st_.read_into(key, hdr + byte_off, st_.meta(key).nbytes);
      };
      read_hdr(p + ".input_layernorm.weight", off.input_ln);
      read_hdr(p + ".post_attention_layernorm.weight", off.post_attn_ln);
      read_hdr(p + ".self_attn.q_norm.weight", off.q_norm);
      read_hdr(p + ".self_attn.k_norm.weight", off.k_norm);
      submit_ring(r, 0, off.w_off[0]);
    }
    for (std::size_t j = 0; j < 7; ++j) {
      const std::string base = p + proj_defs[j].suffix;
      stream_tensor(base + ".weight", off.w_off[j]);
      stream_tensor(base + ".weight_scale", off.s_off[j]);
      slot_scale2[s][j] = st_.read_scalar_f32(base + ".weight_scale_2");
      const std::string pre_key = base + ".pre_quant_scale";
      if (proj_defs[j].has_pre_scale && st_.has(pre_key)) {
        stream_tensor(pre_key, off.pre_off[j]);
        slot_has_pre[s][j] = true;
      } else {
        slot_has_pre[s][j] = false;
      }
    }
    h2d_done[s].record(cs);
    slot_used[s] = true;
  };

  auto linear_nvfp4_bf16 = [&](int s, std::size_t proj_idx,
                               const __nv_bfloat16 *in_bf16,
                               __nv_bfloat16 *out_bf16) {
    const int out_f = proj_defs[proj_idx].out_f;
    const int in_f = proj_defs[proj_idx].in_f;
    const std::uint8_t *base = gpu_slots[s].data();
    const __nv_bfloat16 *mat_in = in_bf16;
    if (slot_has_pre[s][proj_idx]) {
      const auto *pre =
          reinterpret_cast<const __nv_bfloat16 *>(base + off.pre_off[proj_idx]);
      // Input buffers passed to o_proj (attn_out_buf) and down_proj (mlp_act_buf)
      // are consumed exclusively here, so scaling in-place is safe and zero-alloc.
      gpu::mul_rowwise_bf16(stream, in_bf16, pre,
                            const_cast<__nv_bfloat16 *>(in_bf16), seq_len, in_f);
    }
    gpu::dequantize_comfy_nvfp4_to_bf16(
        stream, base + off.w_off[proj_idx], base + off.s_off[proj_idx],
        slot_scale2[s][proj_idx], deq_w.data(), out_f, in_f);
    // Row-major out[seq_len, out_f] = in[seq_len, in_f] @ W[out_f, in_f]^T
    // => col-major out^T[out_f, seq_len] = W^T^T[out_f, in_f] @ in^T[in_f, seq_len]
    const float alpha = 1.0F;
    const float beta = 0.0F;
    gpu::check_cublas(
        cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, out_f, seq_len, in_f,
                     &alpha, deq_w.data(), CUDA_R_16BF, in_f, mat_in,
                     CUDA_R_16BF, in_f, &beta, out_bf16, CUDA_R_16BF, out_f,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "Qwen3-VL-32B BF16 GEMM");
  };

  const int num_taps = static_cast<int>(cfg_.tap_layers.size());
  gpu::DeviceBuffer<__nv_bfloat16> taps_out(
      dev_, static_cast<std::size_t>(out_len) * num_taps * hidden);

  auto record_tap = [&](int tap_idx) {
    const __nv_bfloat16 *src_ptr =
        x.data() + static_cast<std::size_t>(strip_prefix) * hidden;
    __nv_bfloat16 *dst_ptr =
        taps_out.data() + static_cast<std::size_t>(tap_idx) * hidden;
    gpu::check_cuda(
        cudaMemcpy2DAsync(dst_ptr,
                          static_cast<std::size_t>(num_taps) * hidden *
                              sizeof(__nv_bfloat16),
                          src_ptr,
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(out_len),
                          cudaMemcpyDeviceToDevice, stream),
        "Copy Qwen3-VL-32B layer tap");
  };

  if (cfg_.num_layers_to_run > 0) {
    stage_layer(0, 0);
  }

  int next_tap = 0;
  for (int i = 0; i < cfg_.num_layers_to_run; ++i) {
    if (next_tap < num_taps && cfg_.tap_layers[next_tap] == i) {
      record_tap(next_tap++);
    }
    const int cur_s = i & 1;
    const int nxt_s = (i + 1) & 1;

    gpu::check_cuda(cudaStreamWaitEvent(stream, h2d_done[cur_s].get(), 0),
                    "Wait Qwen3-VL-32B layer H2D");

    const std::uint8_t *base = gpu_slots[cur_s].data();
    const auto *input_ln =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.input_ln);
    const auto *post_attn_ln =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.post_attn_ln);
    const auto *q_norm =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.q_norm);
    const auto *k_norm =
        reinterpret_cast<const __nv_bfloat16 *>(base + off.k_norm);

    // Pre-attention RMSNorm + Q, K, V
    gpu::rms_norm(stream, x.data(), input_ln, norm_buf.data(), seq_len, hidden,
                  cfg_.rms_norm_eps);
    linear_nvfp4_bf16(cur_s, 0, norm_buf.data(), q_buf.data());
    linear_nvfp4_bf16(cur_s, 1, norm_buf.data(), k_buf.data());
    linear_nvfp4_bf16(cur_s, 2, norm_buf.data(), v_buf.data());

    // Per-head QK-norm + Split-Half RoPE (1D or interleaved 3D M-RoPE) + Causal GQA
    gpu::flash_attention_d128_qk_rope(
        q_buf.data(), k_buf.data(), v_buf.data(), q_norm, k_norm, rope_cos_ptr,
        rope_sin_ptr, cfg_.rms_norm_eps, gpu::RopeLayout::SPLIT_HALF, nullptr,
        attn_out_buf.data(), attn_ws, 1, seq_len, kv_len, cfg_.num_heads,
        cfg_.num_kv_heads, gpu::GateMode::NONE, /*causal=*/true, stream);

    // Output projection + residual
    linear_nvfp4_bf16(cur_s, 3, attn_out_buf.data(), o_buf.data());
    gpu::residual_add(stream, x.data(), o_buf.data(),
                      static_cast<std::size_t>(seq_len) * hidden);

    // Post-attention RMSNorm + SwiGLU MLP + residual
    gpu::rms_norm(stream, x.data(), post_attn_ln, norm_buf.data(), seq_len,
                  hidden, cfg_.rms_norm_eps);
    linear_nvfp4_bf16(cur_s, 4, norm_buf.data(), mlp_gate_buf.data());
    linear_nvfp4_bf16(cur_s, 5, norm_buf.data(), mlp_up_buf.data());
    gpu::swiglu_split(stream, mlp_gate_buf.data(), mlp_up_buf.data(),
                      mlp_act_buf.data(), seq_len, inter);
    linear_nvfp4_bf16(cur_s, 6, mlp_act_buf.data(), o_buf.data());
    gpu::residual_add(stream, x.data(), o_buf.data(),
                      static_cast<std::size_t>(seq_len) * hidden);

    // DeepStack injection after LM layers 0, 1, 2 at visual token positions
    if (d_visual_indices != nullptr && num_visual_tokens > 0 && i < 3 &&
        deepstack_ptrs[static_cast<std::size_t>(i)] != nullptr) {
      ops::add_indexed_rows_bf16(
          stream, x.data(), deepstack_ptrs[static_cast<std::size_t>(i)],
          d_visual_indices, num_visual_tokens, hidden);
    }

    compute_done[cur_s].record(stream);
    // Stage layer i+1 AFTER queuing layer i compute so pread + chunked H2D
    // overlap completely with layer i GPU execution.
    if (i + 1 < cfg_.num_layers_to_run) {
      stage_layer(i + 1, nxt_s);
    }
  }

  if (next_tap < num_taps && cfg_.tap_layers[next_tap] == cfg_.num_layers_to_run) {
    record_tap(next_tap++);
  }
  if (next_tap != num_taps) {
    throw std::runtime_error(
        "Encoder did not collect all configured layer taps");
  }

  copy_stream.synchronize();
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL-32B encode");
  return taps_out;
}

MultimodalOutput Encoder::encode_multimodal(
    cudaStream_t stream, std::span<const std::int32_t> token_ids,
    const std::vector<VisualItem> &visuals) {
  if (!is_nvfp4_streaming_) {
    throw std::runtime_error(
        "Encoder::encode_multimodal is only supported for Qwen3-VL-32B "
        "NVFP4-AWQ checkpoints");
  }
  gpu::DeviceGuard guard(dev_);

  if (visuals.empty()) {
    MultimodalOutput out;
    out.hidden = encode_nvfp4_streaming(stream, token_ids, 0, -1);
    out.seq_len = static_cast<int>(token_ids.size());
    out.token_tags.assign(static_cast<std::size_t>(out.seq_len), 1U);
    return out;
  }

  int pad_count = 0;
  for (std::int32_t id : token_ids) {
    if (id == QWEN3VL_IMAGE_PAD_ID) {
      ++pad_count;
    }
  }
  if (pad_count != static_cast<int>(visuals.size())) {
    throw std::invalid_argument(
        "Encoder::encode_multimodal: <|image_pad|> count (" +
        std::to_string(pad_count) + ") != visuals.size() (" +
        std::to_string(visuals.size()) + ")");
  }

  // -------------------------------------------------------------------------
  // Step 1: Run Qwen3-VL Vision Encoder (27 BF16 ViT blocks + 3 DeepStack
  //         mergers at layers 8, 16, 24 + main PatchMerger) on each visual item.
  //         Weights (~540 MB BF16) live in this scope and are freed before the
  //         50-layer 32B LM runs.
  // -------------------------------------------------------------------------
  struct VisualEncoded {
    int grid_h = 0;
    int grid_w = 0;
    int num_merged = 0;
    std::vector<__nv_bfloat16> merged_host;
    std::array<std::vector<__nv_bfloat16>, 3> deepstack_host;
  };
  std::vector<VisualEncoded> encoded_vis(visuals.size());

  {
    constexpr int V_HIDDEN = 1152;
    constexpr int V_HEADS = 16;
    constexpr int V_FFN = 4304;
    constexpr int V_DEPTH = 27;
    constexpr int V_MERGE = 2;
    constexpr int V_PATCH = 16;
    constexpr int V_TEMP = 2;
    constexpr int V_MERGE_DIM = V_HIDDEN * V_MERGE * V_MERGE; // 4608
    constexpr int V_POS_SIDE = 48;                            // 48*48 = 2304
    constexpr int V_DEEPSTACK_LAYERS[3] = {8, 16, 24};
    constexpr float V_LN_EPS = 1.0e-6F;
    const int out_hidden = cfg_.hidden_size; // 5120

    gpu::CublasHandle blas(dev_);
    gpu::check_cublas(cublasSetStream(blas.get(), stream),
                      "Bind cuBLAS stream for Qwen3-VL ViT");

    // Load small shared ViT weights (patch_embed, pos_embed on host, mergers).
    gpu::DeviceBuffer<__nv_bfloat16> patch_w =
        load_bf16_tensor(dev_, stream, st_, "visual.patch_embed.proj.weight");
    gpu::DeviceBuffer<__nv_bfloat16> patch_b =
        load_bf16_tensor(dev_, stream, st_, "visual.patch_embed.proj.bias");

    std::vector<std::uint16_t> pos_embed_u16 =
        read_tensor_as_half_u16(st_, "visual.pos_embed.weight",
                                gpu::HalfDType::BF16);
    std::vector<float> pos_embed_f32(pos_embed_u16.size());
    for (std::size_t i = 0; i < pos_embed_u16.size(); ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(pos_embed_u16[i])
                                 << 16;
      std::memcpy(&pos_embed_f32[i], &bits, sizeof(float));
    }

    struct ViTMerger {
      gpu::DeviceBuffer<__nv_bfloat16> norm_w;
      gpu::DeviceBuffer<__nv_bfloat16> norm_b;
      gpu::DeviceBuffer<__nv_bfloat16> fc1_w;
      gpu::DeviceBuffer<__nv_bfloat16> fc1_b;
      gpu::DeviceBuffer<__nv_bfloat16> fc2_w;
      gpu::DeviceBuffer<__nv_bfloat16> fc2_b;
    };
    auto load_merger = [&](const std::string &pfx) -> ViTMerger {
      ViTMerger m;
      m.norm_w = load_bf16_tensor(dev_, stream, st_, pfx + ".norm.weight");
      m.norm_b = load_bf16_tensor(dev_, stream, st_, pfx + ".norm.bias");
      m.fc1_w = load_bf16_tensor(dev_, stream, st_, pfx + ".linear_fc1.weight");
      m.fc1_b = load_bf16_tensor(dev_, stream, st_, pfx + ".linear_fc1.bias");
      m.fc2_w = load_bf16_tensor(dev_, stream, st_, pfx + ".linear_fc2.weight");
      m.fc2_b = load_bf16_tensor(dev_, stream, st_, pfx + ".linear_fc2.bias");
      return m;
    };
    ViTMerger main_merger = load_merger("visual.merger");
    std::array<ViTMerger, 3> ds_mergers;
    for (int d = 0; d < 3; ++d) {
      ds_mergers[static_cast<std::size_t>(d)] =
          load_merger("visual.deepstack_merger_list." + std::to_string(d));
    }

    struct ViTBlockWeights {
      gpu::DeviceBuffer<__nv_bfloat16> norm1_w;
      gpu::DeviceBuffer<__nv_bfloat16> norm1_b;
      gpu::DeviceBuffer<__nv_bfloat16> qkv_w;
      gpu::DeviceBuffer<__nv_bfloat16> qkv_b;
      gpu::DeviceBuffer<__nv_bfloat16> proj_w;
      gpu::DeviceBuffer<__nv_bfloat16> proj_b;
      gpu::DeviceBuffer<__nv_bfloat16> norm2_w;
      gpu::DeviceBuffer<__nv_bfloat16> norm2_b;
      gpu::DeviceBuffer<__nv_bfloat16> fc1_w;
      gpu::DeviceBuffer<__nv_bfloat16> fc1_b;
      gpu::DeviceBuffer<__nv_bfloat16> fc2_w;
      gpu::DeviceBuffer<__nv_bfloat16> fc2_b;
    };
    std::vector<ViTBlockWeights> vit_blocks(V_DEPTH);
    for (int bi = 0; bi < V_DEPTH; ++bi) {
      const std::string p = "visual.blocks." + std::to_string(bi);
      auto &b = vit_blocks[static_cast<std::size_t>(bi)];
      b.norm1_w = load_bf16_tensor(dev_, stream, st_, p + ".norm1.weight");
      b.norm1_b = load_bf16_tensor(dev_, stream, st_, p + ".norm1.bias");
      b.qkv_w = load_bf16_tensor(dev_, stream, st_, p + ".attn.qkv.weight");
      b.qkv_b = load_bf16_tensor(dev_, stream, st_, p + ".attn.qkv.bias");
      b.proj_w = load_bf16_tensor(dev_, stream, st_, p + ".attn.proj.weight");
      b.proj_b = load_bf16_tensor(dev_, stream, st_, p + ".attn.proj.bias");
      b.norm2_w = load_bf16_tensor(dev_, stream, st_, p + ".norm2.weight");
      b.norm2_b = load_bf16_tensor(dev_, stream, st_, p + ".norm2.bias");
      b.fc1_w = load_bf16_tensor(dev_, stream, st_, p + ".mlp.linear_fc1.weight");
      b.fc1_b = load_bf16_tensor(dev_, stream, st_, p + ".mlp.linear_fc1.bias");
      b.fc2_w = load_bf16_tensor(dev_, stream, st_, p + ".mlp.linear_fc2.weight");
      b.fc2_b = load_bf16_tensor(dev_, stream, st_, p + ".mlp.linear_fc2.bias");
    }

    for (std::size_t vi = 0; vi < visuals.size(); ++vi) {
      const auto &item = visuals[vi];
      if (item.width <= 0 || item.height <= 0 ||
          (item.frames != 1 && item.frames != 2)) {
        throw std::invalid_argument(
            "VisualItem requires positive width/height and frames in {1, 2}");
      }
      const std::size_t expected_bytes =
          static_cast<std::size_t>(item.frames) * item.height * item.width * 3U;
      if (item.rgb8.size() != expected_bytes) {
        throw std::invalid_argument("VisualItem rgb8 size mismatch");
      }

      int h_bar = 0;
      int w_bar = 0;
      smart_resize_qwen3vl(item.height, item.width, V_PATCH * V_MERGE, 3136,
                           12845056, h_bar, w_bar);
      const int grid_h = h_bar / V_PATCH;
      const int grid_w = w_bar / V_PATCH;
      const int mh = grid_h / V_MERGE;
      const int mw = grid_w / V_MERGE;
      const int num_patches = grid_h * grid_w;
      const int num_merged = mh * mw;

      const std::size_t frame_f32_elems =
          static_cast<std::size_t>(3) * h_bar * w_bar;
      std::vector<float> frame0(frame_f32_elems);
      resize_and_norm_qwen3vl_frame(item.rgb8.data(), item.height, item.width,
                                    h_bar, w_bar, frame0.data());
      std::vector<float> frame1_storage;
      const float *f1_ptr = frame0.data();
      if (item.frames == 2) {
        frame1_storage.resize(frame_f32_elems);
        const std::size_t frame_u8 =
            static_cast<std::size_t>(item.height) * item.width * 3U;
        resize_and_norm_qwen3vl_frame(item.rgb8.data() + frame_u8, item.height,
                                      item.width, h_bar, w_bar,
                                      frame1_storage.data());
        f1_ptr = frame1_storage.data();
      }

      // Pack [num_patches, 3 * 2 * 16 * 16 = 1536] in exact merge-block order
      // (by, bx, iy, ix, c, tp, py, px).
      constexpr int PATCH_DIM = 3 * V_TEMP * V_PATCH * V_PATCH; // 1536
      std::vector<__nv_bfloat16> h_patches(
          static_cast<std::size_t>(num_patches) * PATCH_DIM);
      const std::size_t hw_bar =
          static_cast<std::size_t>(h_bar) * static_cast<std::size_t>(w_bar);
      for (int by = 0; by < mh; ++by) {
        for (int bx = 0; bx < mw; ++bx) {
          for (int iy = 0; iy < V_MERGE; ++iy) {
            for (int ix = 0; ix < V_MERGE; ++ix) {
              const int p_idx =
                  ((by * mw + bx) * V_MERGE + iy) * V_MERGE + ix;
              __nv_bfloat16 *dst =
                  h_patches.data() + static_cast<std::size_t>(p_idx) * PATCH_DIM;
              const int y0 = (by * V_MERGE + iy) * V_PATCH;
              const int x0 = (bx * V_MERGE + ix) * V_PATCH;
              int off_p = 0;
              for (int c = 0; c < 3; ++c) {
                for (int tp = 0; tp < 2; ++tp) {
                  const float *src_c =
                      (tp == 0 ? frame0.data() : f1_ptr) +
                      static_cast<std::size_t>(c) * hw_bar;
                  for (int py = 0; py < V_PATCH; ++py) {
                    const float *src_row =
                        src_c + static_cast<std::size_t>(y0 + py) * w_bar + x0;
                    for (int px = 0; px < V_PATCH; ++px) {
                      dst[off_p++] = __float2bfloat16(src_row[px]);
                    }
                  }
                }
              }
            }
          }
        }
      }

      // Bilinearly interpolate 48x48 pos_embed -> [num_patches, 1152] in merge order.
      std::vector<__nv_bfloat16> h_pos_emb(
          static_cast<std::size_t>(num_patches) * V_HIDDEN);
      for (int by = 0; by < mh; ++by) {
        for (int bx = 0; bx < mw; ++bx) {
          for (int iy = 0; iy < V_MERGE; ++iy) {
            for (int ix = 0; ix < V_MERGE; ++ix) {
              const int r = by * V_MERGE + iy;
              const int c = bx * V_MERGE + ix;
              const double hy =
                  (grid_h > 1)
                      ? (static_cast<double>(r) * (V_POS_SIDE - 1) /
                         static_cast<double>(grid_h - 1))
                      : 0.0;
              const double wx =
                  (grid_w > 1)
                      ? (static_cast<double>(c) * (V_POS_SIDE - 1) /
                         static_cast<double>(grid_w - 1))
                      : 0.0;
              const int y0 = static_cast<int>(std::floor(hy));
              const int x0 = static_cast<int>(std::floor(wx));
              const int y1 = std::min(y0 + 1, V_POS_SIDE - 1);
              const int x1 = std::min(x0 + 1, V_POS_SIDE - 1);
              const float dh = static_cast<float>(hy - y0);
              const float dw = static_cast<float>(wx - x0);
              const float w00 = (1.0F - dh) * (1.0F - dw);
              const float w01 = (1.0F - dh) * dw;
              const float w10 = dh * (1.0F - dw);
              const float w11 = dh * dw;

              const float *e00 =
                  pos_embed_f32.data() +
                  static_cast<std::size_t>(y0 * V_POS_SIDE + x0) * V_HIDDEN;
              const float *e01 =
                  pos_embed_f32.data() +
                  static_cast<std::size_t>(y0 * V_POS_SIDE + x1) * V_HIDDEN;
              const float *e10 =
                  pos_embed_f32.data() +
                  static_cast<std::size_t>(y1 * V_POS_SIDE + x0) * V_HIDDEN;
              const float *e11 =
                  pos_embed_f32.data() +
                  static_cast<std::size_t>(y1 * V_POS_SIDE + x1) * V_HIDDEN;

              const int p_idx =
                  ((by * mw + bx) * V_MERGE + iy) * V_MERGE + ix;
              __nv_bfloat16 *dst =
                  h_pos_emb.data() + static_cast<std::size_t>(p_idx) * V_HIDDEN;
              for (int d = 0; d < V_HIDDEN; ++d) {
                dst[d] = __float2bfloat16(w00 * e00[d] + w01 * e01[d] +
                                          w10 * e10[d] + w11 * e11[d]);
              }
            }
          }
        }
      }

      // 2D Vision RoPE tables [num_patches, 36] (18 row freqs + 18 col freqs).
      constexpr int V_HALF = 36;
      double v_inv_freq[18];
      for (int k = 0; k < 18; ++k) {
        v_inv_freq[k] = 1.0 / std::pow(10000.0, static_cast<double>(2 * k) / 36.0);
      }
      std::vector<float> h_v_cos(static_cast<std::size_t>(num_patches) * V_HALF);
      std::vector<float> h_v_sin(static_cast<std::size_t>(num_patches) * V_HALF);
      for (int by = 0; by < mh; ++by) {
        for (int bx = 0; bx < mw; ++bx) {
          for (int iy = 0; iy < V_MERGE; ++iy) {
            for (int ix = 0; ix < V_MERGE; ++ix) {
              const int r = by * V_MERGE + iy;
              const int c = bx * V_MERGE + ix;
              const int p_idx =
                  ((by * mw + bx) * V_MERGE + iy) * V_MERGE + ix;
              float *rc = h_v_cos.data() + static_cast<std::size_t>(p_idx) * V_HALF;
              float *rs = h_v_sin.data() + static_cast<std::size_t>(p_idx) * V_HALF;
              for (int k = 0; k < 18; ++k) {
                const double ar = static_cast<double>(r) * v_inv_freq[k];
                const double ac = static_cast<double>(c) * v_inv_freq[k];
                rc[k] = static_cast<float>(std::cos(ar));
                rs[k] = static_cast<float>(std::sin(ar));
                rc[18 + k] = static_cast<float>(std::cos(ac));
                rs[18 + k] = static_cast<float>(std::sin(ac));
              }
            }
          }
        }
      }

      // Upload patches, pos_embed, and RoPE tables.
      gpu::DeviceBuffer<__nv_bfloat16> d_patches(dev_, h_patches.size());
      gpu::DeviceBuffer<__nv_bfloat16> d_pos(dev_, h_pos_emb.size());
      gpu::DeviceBuffer<float> d_v_cos(dev_, h_v_cos.size());
      gpu::DeviceBuffer<float> d_v_sin(dev_, h_v_sin.size());
      gpu::check_cuda(cudaMemcpyAsync(d_patches.data(), h_patches.data(),
                                      h_patches.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream),
                      "Upload ViT patches");
      gpu::check_cuda(cudaMemcpyAsync(d_pos.data(), h_pos_emb.data(),
                                      h_pos_emb.size() * sizeof(__nv_bfloat16),
                                      cudaMemcpyHostToDevice, stream),
                      "Upload ViT pos_embed");
      gpu::check_cuda(cudaMemcpyAsync(d_v_cos.data(), h_v_cos.data(),
                                      h_v_cos.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream),
                      "Upload ViT RoPE cos");
      gpu::check_cuda(cudaMemcpyAsync(d_v_sin.data(), h_v_sin.data(),
                                      h_v_sin.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream),
                      "Upload ViT RoPE sin");

      gpu::DeviceBuffer<__nv_bfloat16> vx(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_norm(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_qkv(
          dev_, static_cast<std::size_t>(num_patches) * (3 * V_HIDDEN));
      gpu::DeviceBuffer<__nv_bfloat16> v_q(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_k(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_v(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_attn(
          dev_, static_cast<std::size_t>(num_patches) * V_HIDDEN);
      gpu::DeviceBuffer<__nv_bfloat16> v_mlp(
          dev_, static_cast<std::size_t>(num_patches) * V_FFN);
      gpu::DeviceBuffer<__nv_bfloat16> m_norm(
          dev_, static_cast<std::size_t>(num_merged) * V_MERGE_DIM);
      gpu::DeviceBuffer<__nv_bfloat16> m_fc1(
          dev_, static_cast<std::size_t>(num_merged) * V_MERGE_DIM);
      gpu::DeviceBuffer<__nv_bfloat16> m_out(
          dev_, static_cast<std::size_t>(num_merged) * out_hidden);

      // Patch embed + pos_embed
      gpu::bf16_linear(blas.get(), stream, d_patches.data(), patch_w.data(),
                       patch_b.data(), vx.data(), num_patches, PATCH_DIM,
                       V_HIDDEN);
      gpu::residual_add(stream, vx.data(), d_pos.data(),
                        static_cast<std::size_t>(num_patches) * V_HIDDEN);

      auto &ve = encoded_vis[vi];
      ve.grid_h = grid_h;
      ve.grid_w = grid_w;
      ve.num_merged = num_merged;

      int next_ds = 0;
      for (int bi = 0; bi < V_DEPTH; ++bi) {
        const auto &b = vit_blocks[static_cast<std::size_t>(bi)];
        ops::layer_norm(stream, vx.data(), b.norm1_w.data(),
                                b.norm1_b.data(), v_norm.data(), num_patches,
                                V_HIDDEN, V_LN_EPS);
        gpu::bf16_linear(blas.get(), stream, v_norm.data(), b.qkv_w.data(),
                         b.qkv_b.data(), v_qkv.data(), num_patches, V_HIDDEN,
                         3 * V_HIDDEN);
        ops::vision_qkv_rope(stream, v_qkv.data(), d_v_cos.data(),
                                     d_v_sin.data(), v_q.data(), v_k.data(),
                                     v_v.data(), num_patches, V_HEADS);
        ops::vision_attn_d72(stream, v_q.data(), v_k.data(), v_v.data(),
                                     v_attn.data(), num_patches, V_HEADS);
        gpu::bf16_linear(blas.get(), stream, v_attn.data(), b.proj_w.data(),
                         b.proj_b.data(), v_norm.data(), num_patches, V_HIDDEN,
                         V_HIDDEN);
        gpu::residual_add(stream, vx.data(), v_norm.data(),
                          static_cast<std::size_t>(num_patches) * V_HIDDEN);

        ops::layer_norm(stream, vx.data(), b.norm2_w.data(),
                                b.norm2_b.data(), v_norm.data(), num_patches,
                                V_HIDDEN, V_LN_EPS);
        gpu::bf16_linear(blas.get(), stream, v_norm.data(), b.fc1_w.data(),
                         b.fc1_b.data(), v_mlp.data(), num_patches, V_HIDDEN,
                         V_FFN);
        gpu::gelu_tanh_inplace(stream, v_mlp.data(),
                               static_cast<std::size_t>(num_patches) * V_FFN);
        gpu::bf16_linear(blas.get(), stream, v_mlp.data(), b.fc2_w.data(),
                         b.fc2_b.data(), v_norm.data(), num_patches, V_FFN,
                         V_HIDDEN);
        gpu::residual_add(stream, vx.data(), v_norm.data(),
                          static_cast<std::size_t>(num_patches) * V_HIDDEN);

        if (next_ds < 3 && bi == V_DEEPSTACK_LAYERS[next_ds]) {
          const auto &dm = ds_mergers[static_cast<std::size_t>(next_ds)];
          ops::layer_norm(stream, vx.data(), dm.norm_w.data(),
                                  dm.norm_b.data(), m_norm.data(), num_merged,
                                  V_MERGE_DIM, V_LN_EPS);
          gpu::bf16_linear(blas.get(), stream, m_norm.data(), dm.fc1_w.data(),
                           dm.fc1_b.data(), m_fc1.data(), num_merged,
                           V_MERGE_DIM, V_MERGE_DIM);
          ops::gelu_exact_inplace(
              stream, m_fc1.data(),
              static_cast<std::size_t>(num_merged) * V_MERGE_DIM);
          gpu::bf16_linear(blas.get(), stream, m_fc1.data(), dm.fc2_w.data(),
                           dm.fc2_b.data(), m_out.data(), num_merged,
                           V_MERGE_DIM, out_hidden);
          auto &dst_host = ve.deepstack_host[static_cast<std::size_t>(next_ds)];
          dst_host.resize(static_cast<std::size_t>(num_merged) * out_hidden);
          gpu::check_cuda(
              cudaMemcpyAsync(dst_host.data(), m_out.data(),
                              dst_host.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost, stream),
              "Download Qwen3-VL DeepStack features");
          ++next_ds;
        }
      }

      // Main merger: pre-shuffle LayerNorm over V_HIDDEN=1152, then view [M, 4608]
      ops::layer_norm(stream, vx.data(), main_merger.norm_w.data(),
                              main_merger.norm_b.data(), v_norm.data(),
                              num_patches, V_HIDDEN, V_LN_EPS);
      gpu::bf16_linear(blas.get(), stream, v_norm.data(),
                       main_merger.fc1_w.data(), main_merger.fc1_b.data(),
                       m_fc1.data(), num_merged, V_MERGE_DIM, V_MERGE_DIM);
      ops::gelu_exact_inplace(
          stream, m_fc1.data(),
          static_cast<std::size_t>(num_merged) * V_MERGE_DIM);
      gpu::bf16_linear(blas.get(), stream, m_fc1.data(),
                       main_merger.fc2_w.data(), main_merger.fc2_b.data(),
                       m_out.data(), num_merged, V_MERGE_DIM, out_hidden);
      ve.merged_host.resize(static_cast<std::size_t>(num_merged) * out_hidden);
      gpu::check_cuda(
          cudaMemcpyAsync(ve.merged_host.data(), m_out.data(),
                          ve.merged_host.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyDeviceToHost, stream),
          "Download Qwen3-VL merged vision embeddings");
      gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL ViT item");
    }
  } // All ViT weights & scratch freed here!

  // -------------------------------------------------------------------------
  // Step 2: Assemble expanded sequence embeddings, token_tags, DeepStack
  //         buffers, and interleaved 3D M-RoPE tables [3, seq_len].
  // -------------------------------------------------------------------------
  const int hidden = cfg_.hidden_size;
  int total_seq = 0;
  int total_vis = 0;
  {
    std::size_t vi = 0;
    for (std::int32_t id : token_ids) {
      if (id == QWEN3VL_IMAGE_PAD_ID) {
        total_seq += encoded_vis[vi].num_merged;
        total_vis += encoded_vis[vi].num_merged;
        ++vi;
      } else {
        ++total_seq;
      }
    }
  }

  std::vector<__nv_bfloat16> host_x(static_cast<std::size_t>(total_seq) *
                                    hidden);
  std::vector<std::uint8_t> token_tags(static_cast<std::size_t>(total_seq), 1U);
  std::vector<int> h_vis_indices;
  h_vis_indices.reserve(static_cast<std::size_t>(total_vis));
  std::array<std::vector<__nv_bfloat16>, 3> h_deepstack;
  for (int d = 0; d < 3; ++d) {
    h_deepstack[static_cast<std::size_t>(d)].reserve(
        static_cast<std::size_t>(total_vis) * hidden);
  }

  struct VisSpan {
    int start = 0;
    int size = 0;
    int grid_h = 0;
    int grid_w = 0;
  };
  std::vector<VisSpan> vis_spans;
  vis_spans.reserve(visuals.size());

  // Collect text tokens + positions for batched embed_tokens lookup.
  std::vector<std::int32_t> text_toks;
  std::vector<int> text_pos;
  text_toks.reserve(token_ids.size());
  text_pos.reserve(token_ids.size());

  int cur_pos = 0;
  std::size_t vi = 0;
  for (std::int32_t id : token_ids) {
    if (id == QWEN3VL_IMAGE_PAD_ID) {
      const auto &ve = encoded_vis[vi];
      const int start = cur_pos;
      const int sz = ve.num_merged;
      std::memcpy(host_x.data() + static_cast<std::size_t>(start) * hidden,
                  ve.merged_host.data(),
                  ve.merged_host.size() * sizeof(__nv_bfloat16));
      for (int k = 0; k < sz; ++k) {
        h_vis_indices.push_back(start + k);
      }
      for (int d = 0; d < 3; ++d) {
        const auto &ds = ve.deepstack_host[static_cast<std::size_t>(d)];
        h_deepstack[static_cast<std::size_t>(d)].insert(
            h_deepstack[static_cast<std::size_t>(d)].end(), ds.begin(),
            ds.end());
      }
      // Match ComfyUI token_tags_from_embeds_info: whole vision block including
      // flanking <|vision_start|> and <|vision_end|> gets VIDEO tag (0).
      const int tag_lo = std::max(0, start - 1);
      const int tag_hi = std::min(total_seq, start + sz + 1);
      for (int p = tag_lo; p < tag_hi; ++p) {
        token_tags[static_cast<std::size_t>(p)] = 0U;
      }
      vis_spans.push_back(VisSpan{start, sz, ve.grid_h, ve.grid_w});
      cur_pos += sz;
      ++vi;
    } else {
      text_toks.push_back(id);
      text_pos.push_back(cur_pos);
      ++cur_pos;
    }
  }

  if (!text_toks.empty()) {
    std::vector<__nv_bfloat16> text_embeds(text_toks.size() * hidden);
    lookup_embed_tokens_rows(st_, cfg_, text_toks, text_embeds.data());
    for (std::size_t k = 0; k < text_toks.size(); ++k) {
      std::memcpy(
          host_x.data() + static_cast<std::size_t>(text_pos[k]) * hidden,
          text_embeds.data() + k * hidden,
          static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16));
    }
  }

  // Build qwen2vl_mrope_position_ids [3, total_seq] (exact ComfyUI match).
  std::vector<int> pos_t(static_cast<std::size_t>(total_seq), 0);
  std::vector<int> pos_h(static_cast<std::size_t>(total_seq), 0);
  std::vector<int> pos_w(static_cast<std::size_t>(total_seq), 0);
  for (int p = 0; p < total_seq; ++p) {
    pos_t[static_cast<std::size_t>(p)] = p;
    pos_h[static_cast<std::size_t>(p)] = p;
    pos_w[static_cast<std::size_t>(p)] = p;
  }
  int mrope_offset = 0;
  for (const auto &sp : vis_spans) {
    const int start = sp.start;
    const int end = sp.start + sp.size;
    const int mh = sp.grid_h / 2;
    const int mw = sp.grid_w / 2;
    const int len_max = std::max(mh, mw);
    const int start_next = len_max + start;
    for (int p = end; p < total_seq; ++p) {
      const int v = start_next + (p - end) + mrope_offset;
      pos_t[static_cast<std::size_t>(p)] = v;
      pos_h[static_cast<std::size_t>(p)] = v;
      pos_w[static_cast<std::size_t>(p)] = v;
    }
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const int p = start + r * mw + c;
        pos_t[static_cast<std::size_t>(p)] = start + mrope_offset;
        pos_h[static_cast<std::size_t>(p)] = start + mrope_offset + r;
        pos_w[static_cast<std::size_t>(p)] = start + mrope_offset + c;
      }
    }
    mrope_offset += len_max - sp.size;
  }

  // Interleaved M-RoPE [total_seq, 64] with rope_dims = [24, 20, 20].
  const int half_d = cfg_.head_dim / 2; // 64
  std::vector<double> inv_freq(static_cast<std::size_t>(half_d));
  for (int k = 0; k < half_d; ++k) {
    inv_freq[static_cast<std::size_t>(k)] =
        1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                       static_cast<double>(2 * k) /
                           static_cast<double>(cfg_.head_dim));
  }
  std::vector<float> h_rope_cos(static_cast<std::size_t>(total_seq) * half_d);
  std::vector<float> h_rope_sin(static_cast<std::size_t>(total_seq) * half_d);
  for (int p = 0; p < total_seq; ++p) {
    const double pt = static_cast<double>(pos_t[static_cast<std::size_t>(p)]);
    const double ph = static_cast<double>(pos_h[static_cast<std::size_t>(p)]);
    const double pw = static_cast<double>(pos_w[static_cast<std::size_t>(p)]);
    float *rc = h_rope_cos.data() + static_cast<std::size_t>(p) * half_d;
    float *rs = h_rope_sin.data() + static_cast<std::size_t>(p) * half_d;
    for (int k = 0; k < half_d; ++k) {
      double coord = pt;
      if (k < 60 && (k % 3) == 1) {
        coord = ph;
      } else if (k < 60 && (k % 3) == 2) {
        coord = pw;
      }
      const double ang = coord * inv_freq[static_cast<std::size_t>(k)];
      rc[k] = static_cast<float>(std::cos(ang));
      rs[k] = static_cast<float>(std::sin(ang));
    }
  }

  // Upload x, M-RoPE, visual indices, and DeepStack features to GPU.
  gpu::DeviceBuffer<__nv_bfloat16> d_x(dev_, host_x.size());
  gpu::DeviceBuffer<float> d_cos(dev_, h_rope_cos.size());
  gpu::DeviceBuffer<float> d_sin(dev_, h_rope_sin.size());
  gpu::DeviceBuffer<int> d_vis_idx(dev_, h_vis_indices.size());
  std::array<gpu::DeviceBuffer<__nv_bfloat16>, 3> d_ds;
  std::array<const __nv_bfloat16 *, 3> ds_ptrs{nullptr, nullptr, nullptr};

  gpu::check_cuda(cudaMemcpyAsync(d_x.data(), host_x.data(),
                                  host_x.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL multimodal embeds");
  gpu::check_cuda(cudaMemcpyAsync(d_cos.data(), h_rope_cos.data(),
                                  h_rope_cos.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL M-RoPE cos");
  gpu::check_cuda(cudaMemcpyAsync(d_sin.data(), h_rope_sin.data(),
                                  h_rope_sin.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL M-RoPE sin");
  gpu::check_cuda(cudaMemcpyAsync(d_vis_idx.data(), h_vis_indices.data(),
                                  h_vis_indices.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL visual indices");
  for (int d = 0; d < 3; ++d) {
    const auto &hbuf = h_deepstack[static_cast<std::size_t>(d)];
    d_ds[static_cast<std::size_t>(d)] =
        gpu::DeviceBuffer<__nv_bfloat16>(dev_, hbuf.size());
    gpu::check_cuda(
        cudaMemcpyAsync(d_ds[static_cast<std::size_t>(d)].data(), hbuf.data(),
                        hbuf.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyHostToDevice, stream),
        "Upload Qwen3-VL DeepStack layer");
    ds_ptrs[static_cast<std::size_t>(d)] =
        d_ds[static_cast<std::size_t>(d)].data();
  }

  MultimodalOutput out;
  out.hidden = encode_nvfp4_streaming_embeds(
      stream, std::move(d_x), total_seq, 0, -1, d_cos.data(), d_sin.data(),
      d_vis_idx.data(), total_vis, ds_ptrs);
  out.token_tags = std::move(token_tags);
  out.seq_len = total_seq;
  return out;
}

gpu::DeviceBuffer<__nv_bfloat16>
Encoder::encode(cudaStream_t stream,
                       std::span<const std::int32_t> token_ids,
                       int strip_prefix, int valid_len) {
  if (is_nvfp4_streaming_) {
    return encode_nvfp4_streaming(stream, token_ids, strip_prefix, valid_len);
  }
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Encoder::encode: empty token_ids");
  }
  if (strip_prefix < 0 || strip_prefix >= seq_len) {
    throw std::invalid_argument("Encoder::encode: invalid strip_prefix");
  }
  const int kv_len =
      (valid_len > 0 && valid_len < seq_len) ? valid_len : seq_len;
  const int out_len = seq_len - strip_prefix;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;     // 4096
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const gpu::ArchPrecisionPolicy policy = gpu::arch_precision_policy(arch);
  const bool use_fp8_w8a16 =
      (policy.fp8_linear_mode == gpu::Fp8LinearMode::W8A16);
  const gpu::ActFormat act_fmt = policy.w4a8_act_fmt;

  // 1. CPU-mmap embed_tokens lookup -> upload [seq_len, hidden] BF16.
  const auto embed_bytes = st_.data("model.embed_tokens.weight");
  const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
  std::vector<std::byte> host_x(static_cast<std::size_t>(seq_len) * row_bytes);
  for (int t = 0; t < seq_len; ++t) {
    const int id = token_ids[static_cast<std::size_t>(t)];
    if (id < 0 || id >= cfg_.vocab_size) {
      throw std::out_of_range("Encoder token_id out of vocab range");
    }
    std::memcpy(host_x.data() + static_cast<std::size_t>(t) * row_bytes,
                embed_bytes.data() + static_cast<std::size_t>(id) * row_bytes,
                row_bytes);
  }

  gpu::DeviceBuffer<__nv_bfloat16> x(dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(), host_x.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3-VL embeddings");

  // 2. Build 1D RoPE tables [seq_len, head_dim / 2].
  gpu::DeviceBuffer<float> rope_cos(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  gpu::DeviceBuffer<float> rope_sin(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.head_dim / 2));
  if (kv_len < seq_len) {
    gpu::build_1d_rope_tables_padded(stream, rope_cos.data(), rope_sin.data(),
                                     seq_len, kv_len, cfg_.head_dim,
                                     cfg_.rope_theta);
  } else {
    gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(), seq_len,
                              cfg_.head_dim, cfg_.rope_theta);
  }

  // 3. Allocate temporary activation buffers (~20 MB total).
  gpu::DeviceBuffer<__nv_bfloat16> q_buf(dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(dev_, static_cast<std::size_t>(seq_len) * q_dim);
  gpu::DeviceBuffer<__nv_bfloat16> o_buf(dev_, static_cast<std::size_t>(seq_len) * hidden);
  gpu::DeviceBuffer<__nv_bfloat16> gate_up_buf(
      dev_, static_cast<std::size_t>(seq_len) * inter * 2);

  gpu::QuantizedActScratch act_hidden;
  gpu::QuantizedActScratch act_q;
  gpu::QuantizedActScratch act_inter;
  gpu::DeviceBuffer<__nv_bfloat16> norm_buf;
  gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf;
  if (use_fp8_w8a16) {
    norm_buf = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(seq_len) * hidden);
    mlp_act_buf = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(seq_len) * inter);
  } else {
    act_hidden = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, hidden);
    act_q = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, q_dim);
    act_inter = gpu::allocate_act_scratch(dev_, act_fmt, seq_len, inter);
  }

  gpu::DeviceBuffer<std::uint8_t> k_fp8(
      dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> k_sc(
      dev_, gpu::AttentionWorkspace::k_sc_bytes(1, kv_len, cfg_.num_kv_heads) /
                sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
      dev_, gpu::AttentionWorkspace::v_fp8_t_bytes(1, kv_len, cfg_.num_kv_heads));
  gpu::DeviceBuffer<float> v_sc(
      dev_, gpu::AttentionWorkspace::v_sc_bytes(1, kv_len, cfg_.num_kv_heads,
                                                arch) /
                sizeof(float));
  gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                  v_sc.data()};

  const int num_taps = static_cast<int>(cfg_.tap_layers.size());
  gpu::DeviceBuffer<__nv_bfloat16> taps_out(
      dev_, static_cast<std::size_t>(out_len) * num_taps * hidden);

  auto record_tap = [&](int tap_idx) {
    const __nv_bfloat16 *src_ptr =
        x.data() + static_cast<std::size_t>(strip_prefix) * hidden;
    __nv_bfloat16 *dst_ptr =
        taps_out.data() + static_cast<std::size_t>(tap_idx) * hidden;
    gpu::check_cuda(
        cudaMemcpy2DAsync(dst_ptr,
                          static_cast<std::size_t>(num_taps) * hidden *
                              sizeof(__nv_bfloat16),
                          src_ptr,
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(hidden) *
                              sizeof(__nv_bfloat16),
                          static_cast<std::size_t>(out_len),
                          cudaMemcpyDeviceToDevice, stream),
        "Copy Qwen3-VL layer tap");
  };

  auto linear_w8a8 = [&](const gpu::QuantizedActView &act,
                         const Fp8LinearWeight &w, __nv_bfloat16 *out, int in_f,
                         int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a8(
          stream, static_cast<const std::uint8_t *>(act.data), act.row_scales,
          w.weight.data(), w.scale, out, seq_len, in_f, out_f);
    });
  };

  auto linear_w8a16 = [&](const __nv_bfloat16 *in_bf16,
                          const Fp8LinearWeight &w, __nv_bfloat16 *out,
                          int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a16(
          stream, in_bf16, w.weight.data(), w.scale, out, seq_len, in_f, out_f);
    });
  };

  __nv_bfloat16 *mlp_gate_buf = gate_up_buf.data();
  __nv_bfloat16 *mlp_up_buf =
      gate_up_buf.data() + static_cast<std::size_t>(seq_len) * inter;

  int next_tap = 0;
  for (int i = 0; i < cfg_.num_layers_to_run; ++i) {
    if (next_tap < num_taps && cfg_.tap_layers[next_tap] == i) {
      record_tap(next_tap++);
    }
    const LayerWeights &lw = layers_[static_cast<std::size_t>(i)];

    // Pre-attention RMSNorm + Q, K, V projections
    if (use_fp8_w8a16) {
      gpu::rms_norm(stream, x.data(), lw.input_ln.data(), norm_buf.data(),
                         seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    } else {
      gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                               act_hidden.view(), seq_len, hidden,
                               cfg_.rms_norm_eps);
      linear_w8a8(act_hidden.view(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    }

    // Per-head QK-norm + Split-Half 1D RoPE + Causal 4:1 GQA Attention
    gpu::flash_attention_d128_qk_rope(
        q_buf.data(), k_buf.data(), v_buf.data(), lw.q_norm.data(),
        lw.k_norm.data(), rope_cos.data(), rope_sin.data(), cfg_.rms_norm_eps,
        gpu::RopeLayout::SPLIT_HALF, nullptr, attn_out_buf.data(), attn_ws, 1,
        seq_len, kv_len, cfg_.num_heads, cfg_.num_kv_heads,
        gpu::GateMode::NONE, /*causal=*/true, stream);

    // Output projection + residual + post-attention RMSNorm + SwiGLU MLP
    if (use_fp8_w8a16) {
      linear_w8a16(attn_out_buf.data(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      gpu::residual_add(stream, x.data(), o_buf.data(),
                             static_cast<std::size_t>(seq_len) * hidden);
      gpu::rms_norm(stream, x.data(), lw.post_attn_ln.data(),
                         norm_buf.data(), seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
      linear_w8a16(norm_buf.data(), lw.fp8_up, mlp_up_buf, hidden, inter);
      gpu::swiglu_split(stream, mlp_gate_buf, mlp_up_buf,
                             mlp_act_buf.data(), seq_len, inter);
      linear_w8a16(mlp_act_buf.data(), lw.fp8_down, o_buf.data(), inter,
                   hidden);
    } else {
      gpu::quantize_rows(stream, act_fmt, attn_out_buf.data(),
                              act_q.view(), seq_len, q_dim);
      linear_w8a8(act_q.view(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      gpu::fused_residual_rmsnorm_adaln_quant(
          stream, act_fmt, x.data(), o_buf.data(), nullptr,
          lw.post_attn_ln.data(), nullptr, nullptr, act_hidden.view(), seq_len,
          hidden, cfg_.rms_norm_eps);
      linear_w8a8(act_hidden.view(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
      linear_w8a8(act_hidden.view(), lw.fp8_up, mlp_up_buf, hidden, inter);
      gpu::fused_swiglu_quant_split(stream, act_fmt, mlp_gate_buf, mlp_up_buf,
                                    act_inter.view(), seq_len, inter);
      linear_w8a8(act_inter.view(), lw.fp8_down, o_buf.data(), inter, hidden);
    }
    gpu::residual_add(stream, x.data(), o_buf.data(),
                           static_cast<std::size_t>(seq_len) * hidden);
  }

  if (next_tap < num_taps && cfg_.tap_layers[next_tap] == cfg_.num_layers_to_run) {
    record_tap(next_tap++);
  }
  if (next_tap != num_taps) {
    throw std::runtime_error(
        "Encoder did not collect all configured layer taps");
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL encode");
  return taps_out;
}

void Encoder::release_lm_head() {
  extra_layers_.clear();
  extra_layers_.shrink_to_fit();
  if (!cfg_.load_lm_head) {
    final_norm_ = gpu::DeviceBuffer<__nv_bfloat16>{};
    lm_head_ = gpu::DeviceBuffer<__nv_bfloat16>{};
  }
}

LlmGenerateResult
Encoder::generate(cudaStream_t stream,
                         std::span<const std::int32_t> prompt_ids,
                         const LlmGenerateParams &params,
                         const LlmTokenCallback &on_token,
                         const LlmCancelCheck &is_cancelled) {
  gpu::DeviceGuard guard(dev_);
  LlmGenerateResult res;
  const int prompt_len = static_cast<int>(prompt_ids.size());
  if (prompt_len <= 0) {
    throw std::invalid_argument("Encoder::generate: empty prompt_ids");
  }
  const int max_new = std::max(0, params.max_new_tokens);
  if (max_new == 0) {
    return res;
  }
  if (is_cancelled && is_cancelled()) {
    res.cancelled = true;
    return res;
  }

  const int total_layers = cfg_.total_layers;
  const int hidden = cfg_.hidden_size;
  const int inter = cfg_.intermediate_size;
  const int vocab = cfg_.vocab_size;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;     // 4096
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim; // 1024
  const int max_seq = prompt_len + max_new;

  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const gpu::ArchPrecisionPolicy policy = gpu::arch_precision_policy(arch);
  const bool use_fp8_w8a16 =
      (policy.fp8_linear_mode == gpu::Fp8LinearMode::W8A16);
  const gpu::ActFormat act_fmt = policy.w4a8_act_fmt;

  // 1. Lazily load & cache any tail layers / final_norm / tied lm_head on GPU
  //    so consecutive generate() calls reuse them with 0 ms reload until
  //    release_lm_head() is called before image generation.
  const int resident_layers = static_cast<int>(layers_.size());
  const int needed_extra = std::max(0, total_layers - resident_layers);
  if (static_cast<int>(extra_layers_.size()) < needed_extra) {
    WeightLoadScratch scratch;
    extra_layers_.reserve(static_cast<std::size_t>(needed_extra));
    for (int i = resident_layers + static_cast<int>(extra_layers_.size());
         i < total_layers; ++i) {
      extra_layers_.push_back(load_layer(stream, i, scratch));
    }
    // Synchronize before destroying `scratch` so pinned H2D staging buffers
    // remain valid until all tail-layer async DMAs finish.
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL tail layers");
  }
  if (final_norm_.data() == nullptr) {
    final_norm_ = load_bf16_tensor(dev_, stream, st_, "model.norm.weight");
  }
  if (lm_head_.data() == nullptr) {
    const std::string head_key =
        st_.has("lm_head.weight") ? "lm_head.weight" : "model.embed_tokens.weight";
    lm_head_ = load_bf16_tensor(dev_, stream, st_, head_key);
  }
  const __nv_bfloat16 *final_norm_ptr = final_norm_.data();
  const __nv_bfloat16 *lm_head_ptr = lm_head_.data();

  auto layer_at = [&](int i) -> const LayerWeights & {
    return (i < resident_layers)
               ? layers_[static_cast<std::size_t>(i)]
               : extra_layers_[static_cast<std::size_t>(i - resident_layers)];
  };

  auto is_stop_token = [&](std::int32_t tid) -> bool {
    return std::find(params.stop_token_ids.begin(), params.stop_token_ids.end(),
                     tid) != params.stop_token_ids.end();
  };

  // 2. Allocate KV caches [total_layers][max_seq, kv_dim] and logits buffers.
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> k_caches;
  std::vector<gpu::DeviceBuffer<__nv_bfloat16>> v_caches;
  k_caches.reserve(static_cast<std::size_t>(total_layers));
  v_caches.reserve(static_cast<std::size_t>(total_layers));
  const std::size_t kv_cache_elems =
      static_cast<std::size_t>(max_seq) * static_cast<std::size_t>(kv_dim);
  for (int i = 0; i < total_layers; ++i) {
    k_caches.emplace_back(dev_, kv_cache_elems);
    v_caches.emplace_back(dev_, kv_cache_elems);
  }

  gpu::DeviceBuffer<float> d_logits(dev_, static_cast<std::size_t>(vocab));
  gpu::PinnedBuffer<float> h_logits(static_cast<std::size_t>(vocab));

  const auto embed_bytes = st_.data("model.embed_tokens.weight");
  const std::size_t row_bytes =
      static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);

  // 3. Prefill phase (prompt_len tokens -> populates KV caches + first logits).
  const auto t_prefill0 = std::chrono::steady_clock::now();
  {
    std::vector<std::byte> host_x(static_cast<std::size_t>(prompt_len) * row_bytes);
    for (int t = 0; t < prompt_len; ++t) {
      const int id = prompt_ids[static_cast<std::size_t>(t)];
      if (id < 0 || id >= vocab) {
        throw std::out_of_range("Encoder::generate token_id out of range");
      }
      std::memcpy(host_x.data() + static_cast<std::size_t>(t) * row_bytes,
                  embed_bytes.data() + static_cast<std::size_t>(id) * row_bytes,
                  row_bytes);
    }

    gpu::DeviceBuffer<__nv_bfloat16> x(
        dev_, static_cast<std::size_t>(prompt_len) * hidden);
    gpu::check_cuda(cudaMemcpyAsync(x.data(), host_x.data(), host_x.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Qwen3-VL prefill embeddings");

    gpu::DeviceBuffer<__nv_bfloat16> q_buf(
        dev_, static_cast<std::size_t>(prompt_len) * q_dim);
    gpu::DeviceBuffer<__nv_bfloat16> k_buf(
        dev_, static_cast<std::size_t>(prompt_len) * kv_dim);
    gpu::DeviceBuffer<__nv_bfloat16> v_buf(
        dev_, static_cast<std::size_t>(prompt_len) * kv_dim);
    gpu::DeviceBuffer<__nv_bfloat16> attn_out_buf(
        dev_, static_cast<std::size_t>(prompt_len) * q_dim);
    gpu::DeviceBuffer<__nv_bfloat16> o_buf(
        dev_, static_cast<std::size_t>(prompt_len) * hidden);
    gpu::DeviceBuffer<__nv_bfloat16> gate_up_buf(
        dev_, static_cast<std::size_t>(prompt_len) * inter * 2);

    gpu::QuantizedActScratch act_hidden;
    gpu::QuantizedActScratch act_q;
    gpu::QuantizedActScratch act_inter;
    gpu::DeviceBuffer<__nv_bfloat16> norm_buf;
    gpu::DeviceBuffer<__nv_bfloat16> mlp_act_buf;
    if (use_fp8_w8a16) {
      norm_buf = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(prompt_len) * hidden);
      mlp_act_buf = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(prompt_len) * inter);
    } else {
      act_hidden = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, hidden);
      act_q = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, q_dim);
      act_inter = gpu::allocate_act_scratch(dev_, act_fmt, prompt_len, inter);
    }

    auto linear_w8a8 = [&](const gpu::QuantizedActView &act,
                           const Fp8LinearWeight &w, __nv_bfloat16 *out,
                           int in_f, int out_f) {
      gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
        gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a8(
            stream, static_cast<const std::uint8_t *>(act.data), act.row_scales,
            w.weight.data(), w.scale, out, prompt_len, in_f, out_f);
      });
    };

    auto linear_w8a16 = [&](const __nv_bfloat16 *in_bf16,
                            const Fp8LinearWeight &w, __nv_bfloat16 *out,
                            int in_f, int out_f) {
      gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
        gpu::Nvfp4ArchOps<ARCH>::linear_fp8_w8a16(
            stream, in_bf16, w.weight.data(), w.scale, out, prompt_len, in_f,
            out_f);
      });
    };

    __nv_bfloat16 *mlp_gate_buf = gate_up_buf.data();
    __nv_bfloat16 *mlp_up_buf =
        gate_up_buf.data() + static_cast<std::size_t>(prompt_len) * inter;

    for (int i = 0; i < total_layers; ++i) {
      const LayerWeights &lw = layer_at(i);
      if (use_fp8_w8a16) {
        gpu::rms_norm(stream, x.data(), lw.input_ln.data(), norm_buf.data(),
                      prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a16(norm_buf.data(), lw.fp8_q, q_buf.data(), hidden, q_dim);
        linear_w8a16(norm_buf.data(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
        linear_w8a16(norm_buf.data(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
      } else {
        gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                                 act_hidden.view(), prompt_len, hidden,
                                 cfg_.rms_norm_eps);
        linear_w8a8(act_hidden.view(), lw.fp8_q, q_buf.data(), hidden, q_dim);
        linear_w8a8(act_hidden.view(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
        linear_w8a8(act_hidden.view(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
      }

      ops::qk_rope_write_kv(
          stream, q_buf.data(), k_buf.data(), v_buf.data(), lw.q_norm.data(),
          lw.k_norm.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), prompt_len,
          /*pos_offset=*/0, cfg_.num_heads, cfg_.num_kv_heads,
          cfg_.rms_norm_eps, cfg_.rope_theta);

      ops::prefill_attn_d128(
          stream, q_buf.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), attn_out_buf.data(),
          prompt_len, cfg_.num_heads, cfg_.num_kv_heads);

      if (use_fp8_w8a16) {
        linear_w8a16(attn_out_buf.data(), lw.fp8_o, o_buf.data(), q_dim, hidden);
        gpu::residual_add(stream, x.data(), o_buf.data(),
                          static_cast<std::size_t>(prompt_len) * hidden);
        gpu::rms_norm(stream, x.data(), lw.post_attn_ln.data(), norm_buf.data(),
                      prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a16(norm_buf.data(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
        linear_w8a16(norm_buf.data(), lw.fp8_up, mlp_up_buf, hidden, inter);
        gpu::swiglu_split(stream, mlp_gate_buf, mlp_up_buf, mlp_act_buf.data(),
                          prompt_len, inter);
        linear_w8a16(mlp_act_buf.data(), lw.fp8_down, o_buf.data(), inter,
                     hidden);
      } else {
        gpu::quantize_rows(stream, act_fmt, attn_out_buf.data(), act_q.view(),
                           prompt_len, q_dim);
        linear_w8a8(act_q.view(), lw.fp8_o, o_buf.data(), q_dim, hidden);
        gpu::fused_residual_rmsnorm_adaln_quant(
            stream, act_fmt, x.data(), o_buf.data(), nullptr,
            lw.post_attn_ln.data(), nullptr, nullptr, act_hidden.view(),
            prompt_len, hidden, cfg_.rms_norm_eps);
        linear_w8a8(act_hidden.view(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
        linear_w8a8(act_hidden.view(), lw.fp8_up, mlp_up_buf, hidden, inter);
        gpu::fused_swiglu_quant_split(stream, act_fmt, mlp_gate_buf, mlp_up_buf,
                                      act_inter.view(), prompt_len, inter);
        linear_w8a8(act_inter.view(), lw.fp8_down, o_buf.data(), inter, hidden);
      }
      gpu::residual_add(stream, x.data(), o_buf.data(),
                        static_cast<std::size_t>(prompt_len) * hidden);
    }

    gpu::DeviceBuffer<__nv_bfloat16> last_norm(dev_,
                                               static_cast<std::size_t>(hidden));
    const __nv_bfloat16 *last_x =
        x.data() + static_cast<std::size_t>(prompt_len - 1) * hidden;
    gpu::rms_norm(stream, last_x, final_norm_ptr, last_norm.data(), 1, hidden,
                  cfg_.rms_norm_eps);
    gpu::bf16_gemv(stream, last_norm.data(), lm_head_ptr, d_logits.data(),
                   vocab, hidden);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3-VL prefill logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL prefill");
  }
  const auto t_prefill1 = std::chrono::steady_clock::now();
  res.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

  std::mt19937_64 rng(params.seed);
  res.generated_ids.reserve(static_cast<std::size_t>(max_new));

  std::int32_t next_tok = sample_next_token(
      std::span<float>(h_logits.data(), static_cast<std::size_t>(vocab)),
      params, res.generated_ids, rng);

  // 4. Autoregressive M=1 decode loop.
  const auto t_dec0 = std::chrono::steady_clock::now();
  gpu::PinnedBuffer<std::byte> h_emb_1(row_bytes);
  gpu::DeviceBuffer<__nv_bfloat16> x_1(dev_, static_cast<std::size_t>(hidden));
  gpu::DeviceBuffer<__nv_bfloat16> norm_1(dev_,
                                          static_cast<std::size_t>(hidden));
  gpu::DeviceBuffer<__nv_bfloat16> q_1(dev_, static_cast<std::size_t>(q_dim));
  gpu::DeviceBuffer<__nv_bfloat16> k_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> v_1(dev_, static_cast<std::size_t>(kv_dim));
  gpu::DeviceBuffer<__nv_bfloat16> attn_1(dev_,
                                          static_cast<std::size_t>(q_dim));
  gpu::DeviceBuffer<__nv_bfloat16> gate_1(dev_,
                                          static_cast<std::size_t>(inter));
  gpu::DeviceBuffer<__nv_bfloat16> up_1(dev_, static_cast<std::size_t>(inter));
  gpu::DeviceBuffer<__nv_bfloat16> mlp_1(dev_, static_cast<std::size_t>(inter));

  for (int step = 0; step < max_new; ++step) {
    if (is_cancelled && is_cancelled()) {
      res.cancelled = true;
      break;
    }
    if (is_stop_token(next_tok)) {
      res.stopped_by_eos = true;
      break;
    }
    res.generated_ids.push_back(next_tok);
    if (on_token) {
      on_token(next_tok);
    }
    if (step + 1 >= max_new) {
      break;
    }
    if (is_cancelled && is_cancelled()) {
      res.cancelled = true;
      break;
    }

    const int pos = prompt_len + step;
    std::memcpy(h_emb_1.data(),
                embed_bytes.data() + static_cast<std::size_t>(next_tok) * row_bytes,
                row_bytes);
    gpu::check_cuda(cudaMemcpyAsync(x_1.data(), h_emb_1.data(), row_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Qwen3-VL decode embedding");

    for (int i = 0; i < total_layers; ++i) {
      const LayerWeights &lw = layer_at(i);
      gpu::rms_norm(stream, x_1.data(), lw.input_ln.data(), norm_1.data(), 1,
                    hidden, cfg_.rms_norm_eps);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_q.weight.data(),
                    lw.fp8_q.scale, nullptr, q_1.data(), q_dim, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_k.weight.data(),
                    lw.fp8_k.scale, nullptr, k_1.data(), kv_dim, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_v.weight.data(),
                    lw.fp8_v.scale, nullptr, v_1.data(), kv_dim, hidden);

      ops::qk_rope_write_kv(
          stream, q_1.data(), k_1.data(), v_1.data(), lw.q_norm.data(),
          lw.k_norm.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), /*seq_len=*/1,
          /*pos_offset=*/pos, cfg_.num_heads, cfg_.num_kv_heads,
          cfg_.rms_norm_eps, cfg_.rope_theta);

      ops::decode_attn_d128(
          stream, q_1.data(), k_caches[static_cast<std::size_t>(i)].data(),
          v_caches[static_cast<std::size_t>(i)].data(), attn_1.data(),
          /*kv_len=*/pos + 1, cfg_.num_heads, cfg_.num_kv_heads);

      gpu::fp8_gemv(stream, attn_1.data(), lw.fp8_o.weight.data(),
                    lw.fp8_o.scale, x_1.data(), x_1.data(), hidden, q_dim);

      gpu::rms_norm(stream, x_1.data(), lw.post_attn_ln.data(), norm_1.data(),
                    1, hidden, cfg_.rms_norm_eps);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_gate.weight.data(),
                    lw.fp8_gate.scale, nullptr, gate_1.data(), inter, hidden);
      gpu::fp8_gemv(stream, norm_1.data(), lw.fp8_up.weight.data(),
                    lw.fp8_up.scale, nullptr, up_1.data(), inter, hidden);
      gpu::swiglu_split(stream, gate_1.data(), up_1.data(), mlp_1.data(), 1,
                        inter);
      gpu::fp8_gemv(stream, mlp_1.data(), lw.fp8_down.weight.data(),
                    lw.fp8_down.scale, x_1.data(), x_1.data(), hidden, inter);
    }

    gpu::rms_norm(stream, x_1.data(), final_norm_ptr, norm_1.data(), 1, hidden,
                  cfg_.rms_norm_eps);
    gpu::bf16_gemv(stream, norm_1.data(), lm_head_ptr, d_logits.data(), vocab,
                   hidden);
    gpu::check_cuda(
        cudaMemcpyAsync(h_logits.data(), d_logits.data(),
                        static_cast<std::size_t>(vocab) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream),
        "D2H Qwen3-VL decode logits");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL decode step");

    next_tok = sample_next_token(
        std::span<float>(h_logits.data(), static_cast<std::size_t>(vocab)),
        params, res.generated_ids, rng);
  }
  const auto t_dec1 = std::chrono::steady_clock::now();
  res.decode_ms =
      std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
  return res;
}

} // namespace mdit::models::qwen3vl
