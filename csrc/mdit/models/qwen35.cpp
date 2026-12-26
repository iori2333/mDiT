#include "models/qwen35.hpp"

#include "cuda/dit_ops.hpp"
#include "cuda/int8_convrot.hpp"
#include "cuda/qwen35_ops.hpp"
#include "cuda/runtime.hpp"

#include <cstring>
#include <stdexcept>

namespace mdit::models {
namespace {

std::uint16_t f32_to_bf16_rne(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint32_t rounding = 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16);
}

float bf16_u16_to_f32(std::uint16_t b) {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float v = 0.0F;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

gpu::DeviceBuffer<float> load_f32_tensor(DeviceId dev, cudaStream_t stream,
                                         const SafeTensorsFile &st,
                                         const std::string &key) {
  const auto &m = st.meta(key);
  const auto raw = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : m.shape) {
    count *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<float> dst(dev, count);
  if (m.dtype == TensorDType::F32) {
    gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(),
                                    count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "H2D F32 tensor " + key);
    return dst;
  }
  if (m.dtype == TensorDType::BF16) {
    std::vector<float> tmp(count);
    const auto *src = reinterpret_cast<const std::uint16_t *>(raw.data());
    for (std::size_t i = 0; i < count; ++i) {
      tmp[i] = bf16_u16_to_f32(src[i]);
    }
    gpu::check_cuda(cudaMemcpyAsync(dst.data(), tmp.data(),
                                    count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "H2D BF16->F32 tensor " + key);
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync tmp F32 upload");
    return dst;
  }
  throw std::runtime_error("Unsupported dtype for F32 tensor: " + key);
}

gpu::DeviceBuffer<std::int8_t> load_i8_tensor(DeviceId dev, cudaStream_t stream,
                                              const SafeTensorsFile &st,
                                              const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::I8) {
    throw std::runtime_error("Expected I8 tensor for: " + key);
  }
  const auto raw = st.data(key);
  gpu::DeviceBuffer<std::int8_t> dst(dev, raw.size());
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D I8 tensor " + key);
  return dst;
}

gpu::DeviceBuffer<std::uint8_t>
load_u8_or_fp8_tensor(DeviceId dev, cudaStream_t stream,
                      const SafeTensorsFile &st, const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::F8_E4M3 && m.dtype != TensorDType::U8) {
    throw std::runtime_error("Expected F8_E4M3/U8 tensor for: " + key);
  }
  const auto raw = st.data(key);
  gpu::DeviceBuffer<std::uint8_t> dst(dev, raw.size());
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D FP8/U8 tensor " + key);
  return dst;
}

} // namespace

Qwen35Encoder::QuantLinear
Qwen35Encoder::load_quant_linear(cudaStream_t stream,
                                 const std::string &prefix) {
  QuantLinear w;
  const std::string w_key = prefix + ".weight";
  const auto &wm = st_.meta(w_key);
  if (wm.shape.size() != 2 || wm.dtype != TensorDType::I8) {
    throw std::runtime_error(
        "Qwen35Encoder expects 2D I8 quantized weight for: " + w_key);
  }
  w.qdata = load_i8_tensor(dev_, stream, st_, w_key);

  if (st_.has(prefix + ".weight_s_rel")) {
    w.is_w4a8 = true;
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]) * 2;
    w.s_rel = load_u8_or_fp8_tensor(dev_, stream, st_, prefix + ".weight_s_rel");
    w.s_channel = load_f32_tensor(dev_, stream, st_, prefix + ".weight_s_channel");
    w.codebook = load_f32_tensor(dev_, stream, st_, prefix + ".weight_codebook");
  } else if (st_.has(prefix + ".weight_scale")) {
    w.is_w4a8 = false;
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]);
    w.s_channel = load_f32_tensor(dev_, stream, st_, prefix + ".weight_scale");
  } else {
    throw std::runtime_error(
        "Qwen35Encoder missing weight_s_rel / weight_scale for: " + prefix);
  }
  total_weight_bytes_ += w.allocated_bytes();
  return w;
}

Qwen35Encoder::Qwen35Encoder(DeviceId dev, cudaStream_t stream,
                             const std::string &safetensors_path,
                             Qwen35Config cfg)
    : dev_(dev), cfg_(cfg), st_(safetensors_path) {
  gpu::DeviceGuard guard(dev_);

  if (!st_.has("model.language_model.embed_tokens.weight")) {
    throw std::runtime_error(
        "Qwen35Encoder checkpoint missing model.language_model.embed_tokens.weight");
  }

  auto load_b = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st_, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };
  auto load_f = [&](const std::string &key) {
    auto buf = load_f32_tensor(dev_, stream, st_, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  layers_.reserve(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p =
        "model.language_model.layers." + std::to_string(i);
    LayerWeights l;
    l.is_full_attn = ((i + 1) % 4 == 0);
    l.input_ln = load_b(p + ".input_layernorm.weight");
    l.post_attn_ln = load_b(p + ".post_attention_layernorm.weight");

    if (!l.is_full_attn) {
      const std::string lp = p + ".linear_attn";
      l.in_proj_qkv = load_quant_linear(stream, lp + ".in_proj_qkv");
      l.in_proj_z = load_quant_linear(stream, lp + ".in_proj_z");
      l.out_proj = load_quant_linear(stream, lp + ".out_proj");
      l.in_proj_a = load_b(lp + ".in_proj_a.weight");
      l.in_proj_b = load_b(lp + ".in_proj_b.weight");
      l.conv1d_w = load_b(lp + ".conv1d.weight");
      l.a_log = load_f(lp + ".A_log");
      l.dt_bias = load_b(lp + ".dt_bias");
      l.delta_norm = load_f(lp + ".norm.weight");
    } else {
      const std::string ap = p + ".self_attn";
      l.q_proj = load_quant_linear(stream, ap + ".q_proj");
      l.k_proj = load_quant_linear(stream, ap + ".k_proj");
      l.v_proj = load_quant_linear(stream, ap + ".v_proj");
      l.o_proj = load_quant_linear(stream, ap + ".o_proj");
      l.q_norm = load_b(ap + ".q_norm.weight");
      l.k_norm = load_b(ap + ".k_norm.weight");
    }

    const std::string mp = p + ".mlp";
    l.gate_proj = load_quant_linear(stream, mp + ".gate_proj");
    l.up_proj = load_quant_linear(stream, mp + ".up_proj");
    l.down_proj = load_quant_linear(stream, mp + ".down_proj");

    layers_.push_back(std::move(l));
  }

  final_norm_ = load_b("model.language_model.norm.weight");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen35Encoder load");
}

gpu::DeviceBuffer<__nv_bfloat16>
Qwen35Encoder::encode(cublasHandle_t blas, cudaStream_t stream,
                      std::span<const std::int32_t> token_ids) {
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Qwen35Encoder::encode requires seq_len > 0");
  }

  const int H = cfg_.hidden_size;       // 4096
  const int M = cfg_.intermediate_size; // 12288
  const int conv_dim =
      2 * cfg_.linear_num_k_heads * cfg_.linear_head_dim +
      cfg_.linear_num_v_heads * cfg_.linear_head_dim; // 8192
  const int qg_dim = cfg_.num_heads * 2 * cfg_.head_dim; // 8192
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;  // 1024
  const int padded_m = (seq_len + 127) & ~127;

  // 1. CPU-mmap embedding lookup + ConvRot256 un-rotation -> BF16 upload.
  const std::string emb_key = "model.language_model.embed_tokens.weight";
  const auto &emb_meta = st_.meta(emb_key);
  const auto emb_raw = st_.data(emb_key);
  std::vector<std::uint16_t> h_emb_bf16(static_cast<std::size_t>(seq_len) * H);

  if (emb_meta.dtype == TensorDType::I8) {
    const auto sc_raw =
        st_.data("model.language_model.embed_tokens.weight_scale");
    const auto *i8_table = reinterpret_cast<const std::int8_t *>(emb_raw.data());
    const auto *sc_table = reinterpret_cast<const float *>(sc_raw.data());
    std::vector<float> h_f32(static_cast<std::size_t>(seq_len) * H);
    for (int t = 0; t < seq_len; ++t) {
      const std::int32_t tid = token_ids[static_cast<std::size_t>(t)];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3.5 token ID out of vocab range");
      }
      const std::int8_t *row_i8 =
          i8_table + static_cast<std::size_t>(tid) * H;
      const float sc = sc_table[tid];
      float *dst = h_f32.data() + static_cast<std::size_t>(t) * H;
      for (int c = 0; c < H; ++c) {
        dst[c] = static_cast<float>(row_i8[c]) * sc;
      }
    }
    // Un-rotate ConvRot256 (H_256 is symmetric and self-inverse).
    gpu::convrot256_host_inplace(h_f32.data(), seq_len, H);
    for (std::size_t i = 0; i < h_f32.size(); ++i) {
      h_emb_bf16[i] = f32_to_bf16_rne(h_f32[i]);
    }
  } else if (emb_meta.dtype == TensorDType::BF16) {
    const auto *bf_table =
        reinterpret_cast<const std::uint16_t *>(emb_raw.data());
    for (int t = 0; t < seq_len; ++t) {
      const std::int32_t tid = token_ids[static_cast<std::size_t>(t)];
      if (tid < 0 || tid >= cfg_.vocab_size) {
        throw std::out_of_range("Qwen3.5 token ID out of vocab range");
      }
      std::memcpy(h_emb_bf16.data() + static_cast<std::size_t>(t) * H,
                  bf_table + static_cast<std::size_t>(tid) * H,
                  static_cast<std::size_t>(H) * sizeof(std::uint16_t));
    }
  } else {
    throw std::runtime_error("Unsupported embed_tokens dtype in Qwen35Encoder");
  }

  // 2. Allocate compact per-encode scratch buffers (released when encode returns).
  gpu::DeviceBuffer<__nv_bfloat16> x(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::check_cuda(cudaMemcpyAsync(x.data(), h_emb_bf16.data(),
                                  h_emb_bf16.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Qwen3.5 embeddings");

  gpu::DeviceBuffer<__nv_bfloat16> h_norm(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> attn_out(dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_a(
      dev_, static_cast<std::size_t>(seq_len) * std::max(conv_dim, qg_dim));
  gpu::DeviceBuffer<__nv_bfloat16> buf_8k_b(
      dev_, static_cast<std::size_t>(seq_len) * conv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> z_buf(
      dev_, static_cast<std::size_t>(seq_len) * H);
  gpu::DeviceBuffer<__nv_bfloat16> a_buf(
      dev_, static_cast<std::size_t>(seq_len) * cfg_.linear_num_v_heads);
  gpu::DeviceBuffer<__nv_bfloat16> b_buf(
      dev_, static_cast<std::size_t>(seq_len) * cfg_.linear_num_v_heads);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(
      dev_, static_cast<std::size_t>(seq_len) * kv_dim);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_gate(
      dev_, static_cast<std::size_t>(seq_len) * M);
  gpu::DeviceBuffer<__nv_bfloat16> mlp_up(
      dev_, static_cast<std::size_t>(seq_len) * M);
  gpu::DeviceBuffer<float> delta_ws_f32(
      dev_, static_cast<std::size_t>(seq_len) * H);

  // Reusable ConvRot256 quantized activation buffer [padded_m, 12288] (shared for H=4096 & M=12288)
  gpu::DeviceBuffer<std::int8_t> act_i8(
      dev_, static_cast<std::size_t>(padded_m) * M);
  gpu::DeviceBuffer<float> act_sc(dev_, static_cast<std::size_t>(padded_m));

  // Reusable unpacked W4A8->INT8 weight buffer (max layer = 12288 * 4096 = 48 MiB)
  gpu::DeviceBuffer<std::int8_t> unpack_i8(
      dev_, static_cast<std::size_t>(M) * H);

  // 1D partial RoPE tables for full attention layers (rotary_dim = 64 -> 32 pairs)
  gpu::DeviceBuffer<float> rope_cos(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.rotary_dim / 2));
  gpu::DeviceBuffer<float> rope_sin(
      dev_, static_cast<std::size_t>(seq_len) * (cfg_.rotary_dim / 2));
  gpu::build_1d_rope_tables(stream, rope_cos.data(), rope_sin.data(), seq_len,
                            cfg_.rotary_dim, cfg_.rope_theta);

  auto run_qlinear = [&](const std::int8_t *a_ptr, const float *a_scale_ptr,
                         const QuantLinear &w, const __nv_bfloat16 *residual,
                         __nv_bfloat16 *out_ptr) {
    const std::int8_t *w_ptr = w.qdata.data();
    if (w.is_w4a8) {
      gpu::unpack_w4a8_asym_to_i8(stream, w.qdata.data(), w.s_rel.data(),
                                  w.codebook.data(), unpack_i8.data(), w.n,
                                  w.k);
      w_ptr = unpack_i8.data();
    }
    gpu::int8_gemm_bf16(stream, a_ptr, a_scale_ptr, w_ptr, w.s_channel.data(),
                        nullptr, residual, nullptr, out_ptr, seq_len, w.n, w.k);
  };

  // 3. Run all 32 hybrid layers (24 GatedDeltaNet + 8 GatedAttention).
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto &l = layers_[static_cast<std::size_t>(i)];
    if (!l.is_full_attn) {
      // GatedDeltaNet: need BF16 h_norm for BF16 in_proj_a/b AND ConvRot INT8 for qkv/z.
      gpu::qwen35_rmsnorm_add1_bf16(stream, x.data(), l.input_ln.data(),
                                    h_norm.data(), seq_len, H,
                                    cfg_.rms_norm_eps);
      gpu::convrot256_quant_rows_i8(stream, h_norm.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_qkv, nullptr,
                  buf_8k_a.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.in_proj_z, nullptr,
                  z_buf.data());
      gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_a.data(), nullptr,
                       a_buf.data(), seq_len, H, cfg_.linear_num_v_heads);
      gpu::bf16_linear(blas, stream, h_norm.data(), l.in_proj_b.data(), nullptr,
                       b_buf.data(), seq_len, H, cfg_.linear_num_v_heads);

      gpu::qwen35_causal_conv1d_silu_bf16(stream, buf_8k_a.data(),
                                          l.conv1d_w.data(), buf_8k_b.data(),
                                          seq_len, conv_dim);
      gpu::qwen35_gated_delta_rule_bf16(
          stream, buf_8k_b.data(), a_buf.data(), b_buf.data(), l.a_log.data(),
          l.dt_bias.data(), z_buf.data(), l.delta_norm.data(), attn_out.data(),
          seq_len, cfg_.linear_num_k_heads, cfg_.linear_num_v_heads,
          cfg_.linear_head_dim, cfg_.rms_norm_eps, delta_ws_f32.data());

      gpu::convrot256_quant_rows_i8(stream, attn_out.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.out_proj, x.data(), x.data());
    } else {
      // GatedAttention (head_dim=256, rotary_dim=64, 16:4 GQA, output*sigmoid(gate))
      gpu::fused_rmsnorm_add1_convrot256_quant_i8(
          stream, x.data(), l.input_ln.data(), act_i8.data(), act_sc.data(),
          seq_len, H, cfg_.rms_norm_eps, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.q_proj, nullptr,
                  buf_8k_a.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.k_proj, nullptr, k_buf.data());
      run_qlinear(act_i8.data(), act_sc.data(), l.v_proj, nullptr, v_buf.data());

      gpu::qwen35_gated_attention_d256_bf16(
          stream, buf_8k_a.data(), k_buf.data(), v_buf.data(), l.q_norm.data(),
          l.k_norm.data(), rope_cos.data(), rope_sin.data(), attn_out.data(),
          seq_len, cfg_.num_heads, cfg_.num_kv_heads, cfg_.head_dim,
          cfg_.rotary_dim, cfg_.rms_norm_eps);

      gpu::convrot256_quant_rows_i8(stream, attn_out.data(), act_i8.data(),
                                    act_sc.data(), seq_len, H, padded_m);
      run_qlinear(act_i8.data(), act_sc.data(), l.o_proj, x.data(), x.data());
    }

    // SwiGLU MLP
    gpu::fused_rmsnorm_add1_convrot256_quant_i8(
        stream, x.data(), l.post_attn_ln.data(), act_i8.data(), act_sc.data(),
        seq_len, H, cfg_.rms_norm_eps, padded_m);
    run_qlinear(act_i8.data(), act_sc.data(), l.gate_proj, nullptr,
                mlp_gate.data());
    run_qlinear(act_i8.data(), act_sc.data(), l.up_proj, nullptr,
                mlp_up.data());
    gpu::fused_swiglu_split_convrot256_quant_i8(
        stream, mlp_gate.data(), mlp_up.data(), act_i8.data(), act_sc.data(),
        seq_len, M, padded_m);
    run_qlinear(act_i8.data(), act_sc.data(), l.down_proj, x.data(), x.data());
  }

  // 4. Final zero-centered RMSNorm -> output [seq_len, 4096] BF16.
  gpu::DeviceBuffer<__nv_bfloat16> out(dev_,
                                       static_cast<std::size_t>(seq_len) * H);
  gpu::qwen35_rmsnorm_add1_bf16(stream, x.data(), final_norm_.data(),
                                out.data(), seq_len, H, cfg_.rms_norm_eps);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen35Encoder encode");
  return out;
}

} // namespace mdit::models
