#include "models/qwen3vl.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/attention.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/runtime.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {

Qwen3VLEncoder::Qwen3VLEncoder(DeviceId dev, cublasHandle_t blas,
                               cudaStream_t stream,
                               const std::string &safetensors_path,
                               Qwen3VLConfig cfg)
    : dev_(dev), cfg_(cfg), st_(safetensors_path) {
  gpu::DeviceGuard guard(dev_);
  const auto &probe = st_.meta("model.layers.0.self_attn.q_proj.weight");
  use_fp8_w8a8_ = (probe.dtype == TensorDType::F8_E4M3);
  const auto act_mode = gpu::Nvfp4ActMode::W4A8;
  WeightLoadScratch scratch;
  layers_.reserve(static_cast<std::size_t>(cfg_.num_layers_to_run));

  for (int i = 0; i < cfg_.num_layers_to_run; ++i) {
    const std::string p = "model.layers." + std::to_string(i);
    LayerWeights lw;
    lw.input_ln = load_bf16_tensor(dev_, stream, st_, p + ".input_layernorm.weight");
    lw.post_attn_ln =
        load_bf16_tensor(dev_, stream, st_, p + ".post_attention_layernorm.weight");
    lw.q_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.q_norm.weight");
    lw.k_norm = load_bf16_tensor(dev_, stream, st_, p + ".self_attn.k_norm.weight");

    total_weight_bytes_ += lw.input_ln.bytes() + lw.post_attn_ln.bytes() +
                           lw.q_norm.bytes() + lw.k_norm.bytes();

    if (use_fp8_w8a8_) {
      lw.fp8_q = load_fp8_linear(dev_, stream, st_, p + ".self_attn.q_proj", scratch);
      lw.fp8_k = load_fp8_linear(dev_, stream, st_, p + ".self_attn.k_proj", scratch);
      lw.fp8_v = load_fp8_linear(dev_, stream, st_, p + ".self_attn.v_proj", scratch);
      lw.fp8_o = load_fp8_linear(dev_, stream, st_, p + ".self_attn.o_proj", scratch);
      lw.fp8_gate = load_fp8_linear(dev_, stream, st_, p + ".mlp.gate_proj", scratch);
      lw.fp8_up = load_fp8_linear(dev_, stream, st_, p + ".mlp.up_proj", scratch);
      lw.fp8_down = load_fp8_linear(dev_, stream, st_, p + ".mlp.down_proj", scratch);
      total_weight_bytes_ +=
          lw.fp8_q.allocated_bytes() + lw.fp8_k.allocated_bytes() +
          lw.fp8_v.allocated_bytes() + lw.fp8_o.allocated_bytes() +
          lw.fp8_gate.allocated_bytes() + lw.fp8_up.allocated_bytes() +
          lw.fp8_down.allocated_bytes();
    } else {
      lw.w_q = load_nvfp4_linear(dev_, blas, stream, st_, p + ".self_attn.q_proj",
                                 nullptr, act_mode, scratch);
      lw.w_k = load_nvfp4_linear(dev_, blas, stream, st_, p + ".self_attn.k_proj",
                                 nullptr, act_mode, scratch);
      lw.w_v = load_nvfp4_linear(dev_, blas, stream, st_, p + ".self_attn.v_proj",
                                 nullptr, act_mode, scratch);
      lw.w_o = load_nvfp4_linear(dev_, blas, stream, st_, p + ".self_attn.o_proj",
                                 nullptr, act_mode, scratch);
      lw.w_gate_up = load_nvfp4_concat2_linear(
          dev_, blas, stream, st_, p + ".mlp.gate_proj", p + ".mlp.up_proj",
          nullptr, act_mode, scratch);
      lw.w_down = load_nvfp4_linear(dev_, blas, stream, st_, p + ".mlp.down_proj",
                                    nullptr, act_mode, scratch);
      total_weight_bytes_ +=
          lw.w_q.allocated_bytes() + lw.w_k.allocated_bytes() +
          lw.w_v.allocated_bytes() + lw.w_o.allocated_bytes() +
          lw.w_gate_up.allocated_bytes() + lw.w_down.allocated_bytes();
    }
    layers_.push_back(std::move(lw));
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL weight load");
}

gpu::DeviceBuffer<__nv_bfloat16>
Qwen3VLEncoder::encode(cudaStream_t stream,
                       std::span<const std::int32_t> token_ids,
                       int strip_prefix, int valid_len) {
  gpu::DeviceGuard guard(dev_);
  const int seq_len = static_cast<int>(token_ids.size());
  if (seq_len <= 0) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: empty token_ids");
  }
  if (strip_prefix < 0 || strip_prefix >= seq_len) {
    throw std::invalid_argument("Qwen3VLEncoder::encode: invalid strip_prefix");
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
      use_fp8_w8a8_ &&
      (policy.fp8_linear_policy == gpu::Fp8LinearPolicy::W8A16_BF16);
  const gpu::Nvfp4ActMode mode = policy.nvfp4_sensitive_mode;
  const gpu::ActFormat act_fmt = policy.w4a8_act_fmt;

  // 1. CPU-mmap embed_tokens lookup -> upload [seq_len, hidden] BF16.
  const auto embed_bytes = st_.data("model.embed_tokens.weight");
  const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
  std::vector<std::byte> host_x(static_cast<std::size_t>(seq_len) * row_bytes);
  for (int t = 0; t < seq_len; ++t) {
    const int id = token_ids[static_cast<std::size_t>(t)];
    if (id < 0 || id >= cfg_.vocab_size) {
      throw std::out_of_range("Qwen3VLEncoder token_id out of vocab range");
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

  auto linear_w4a8 = [&](const gpu::QuantizedActView &act,
                         const gpu::Nvfp4PreparedWeight &w, __nv_bfloat16 *out,
                         int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
          stream, mode, act, w, nullptr, out, seq_len, in_f, out_f);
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
      gpu::rms_norm_bf16(stream, x.data(), lw.input_ln.data(), norm_buf.data(),
                         seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a16(norm_buf.data(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    } else if (use_fp8_w8a8_) {
      gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                               act_hidden.view(), seq_len, hidden,
                               cfg_.rms_norm_eps);
      linear_w8a8(act_hidden.view(), lw.fp8_q, q_buf.data(), hidden, q_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_k, k_buf.data(), hidden, kv_dim);
      linear_w8a8(act_hidden.view(), lw.fp8_v, v_buf.data(), hidden, kv_dim);
    } else {
      gpu::fused_rmsnorm_quant(stream, act_fmt, x.data(), lw.input_ln.data(),
                               act_hidden.view(), seq_len, hidden,
                               cfg_.rms_norm_eps);
      linear_w4a8(act_hidden.view(), lw.w_q, q_buf.data(), hidden, q_dim);
      linear_w4a8(act_hidden.view(), lw.w_k, k_buf.data(), hidden, kv_dim);
      linear_w4a8(act_hidden.view(), lw.w_v, v_buf.data(), hidden, kv_dim);
    }

    // Per-head QK-norm + Split-Half 1D RoPE + Causal 4:1 GQA Attention
    gpu::per_head_rmsnorm_rope_inplace(
        stream, q_buf.data(), lw.q_norm.data(), rope_cos.data(), rope_sin.data(),
        seq_len, cfg_.num_heads, cfg_.head_dim, cfg_.rms_norm_eps,
        gpu::RopeLayout::SPLIT_HALF);
    if (policy.has_fp8_tc) {
      gpu::per_head_rmsnorm_rope_to_fp8_k(
          stream, k_buf.data(), lw.k_norm.data(), rope_cos.data(),
          rope_sin.data(), attn_ws.k_fp8, attn_ws.k_sc, kv_len,
          cfg_.num_kv_heads, cfg_.head_dim, cfg_.rms_norm_eps,
          gpu::RopeLayout::SPLIT_HALF);
      gpu::prequant_v_fp8(v_buf.data(), attn_ws, 1, kv_len, cfg_.num_kv_heads,
                          stream);
      gpu::flash_attention_d128_bf16(
          q_buf.data(), nullptr, nullptr, nullptr, attn_out_buf.data(), attn_ws,
          1, seq_len, kv_len, cfg_.num_heads, cfg_.num_kv_heads,
          gpu::GateMode::NONE, /*causal=*/true, /*prequantized_kv=*/true,
          stream);
    } else {
      gpu::per_head_rmsnorm_rope_inplace(
          stream, k_buf.data(), lw.k_norm.data(), rope_cos.data(),
          rope_sin.data(), kv_len, cfg_.num_kv_heads, cfg_.head_dim,
          cfg_.rms_norm_eps, gpu::RopeLayout::SPLIT_HALF);
      gpu::flash_attention_d128_bf16(
          q_buf.data(), k_buf.data(), v_buf.data(), nullptr,
          attn_out_buf.data(), attn_ws, 1, seq_len, kv_len, cfg_.num_heads,
          cfg_.num_kv_heads, gpu::GateMode::NONE, /*causal=*/true,
          /*prequantized_kv=*/false, stream);
    }

    // Output projection + residual + post-attention RMSNorm + SwiGLU MLP
    if (use_fp8_w8a16) {
      linear_w8a16(attn_out_buf.data(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      gpu::residual_add_bf16(stream, x.data(), o_buf.data(),
                             static_cast<std::size_t>(seq_len) * hidden);
      gpu::rms_norm_bf16(stream, x.data(), lw.post_attn_ln.data(),
                         norm_buf.data(), seq_len, hidden, cfg_.rms_norm_eps);
      linear_w8a16(norm_buf.data(), lw.fp8_gate, mlp_gate_buf, hidden, inter);
      linear_w8a16(norm_buf.data(), lw.fp8_up, mlp_up_buf, hidden, inter);
      gpu::swiglu_split_bf16(stream, mlp_gate_buf, mlp_up_buf,
                             mlp_act_buf.data(), seq_len, inter);
      linear_w8a16(mlp_act_buf.data(), lw.fp8_down, o_buf.data(), inter,
                   hidden);
    } else {
      gpu::quantize_rows_bf16(stream, act_fmt, attn_out_buf.data(),
                              act_q.view(), seq_len, q_dim);
      if (use_fp8_w8a8_) {
        linear_w8a8(act_q.view(), lw.fp8_o, o_buf.data(), q_dim, hidden);
      } else {
        linear_w4a8(act_q.view(), lw.w_o, o_buf.data(), q_dim, hidden);
      }
      gpu::fused_residual_rmsnorm_adaln_quant(
          stream, act_fmt, x.data(), o_buf.data(), nullptr,
          lw.post_attn_ln.data(), nullptr, nullptr, act_hidden.view(), seq_len,
          hidden, cfg_.rms_norm_eps);
      if (use_fp8_w8a8_) {
        linear_w8a8(act_hidden.view(), lw.fp8_gate, mlp_gate_buf, hidden,
                    inter);
        linear_w8a8(act_hidden.view(), lw.fp8_up, mlp_up_buf, hidden, inter);
        gpu::fused_swiglu_quant_split(stream, act_fmt, mlp_gate_buf, mlp_up_buf,
                                      act_inter.view(), seq_len, inter);
        linear_w8a8(act_inter.view(), lw.fp8_down, o_buf.data(), inter, hidden);
      } else {
        linear_w4a8(act_hidden.view(), lw.w_gate_up, gate_up_buf.data(), hidden,
                    inter * 2);
        gpu::fused_swiglu_quant(stream, act_fmt, gate_up_buf.data(),
                                act_inter.view(), seq_len, inter);
        linear_w4a8(act_inter.view(), lw.w_down, o_buf.data(), inter, hidden);
      }
    }
    gpu::residual_add_bf16(stream, x.data(), o_buf.data(),
                           static_cast<std::size_t>(seq_len) * hidden);
  }

  if (next_tap < num_taps && cfg_.tap_layers[next_tap] == cfg_.num_layers_to_run) {
    record_tap(next_tap++);
  }
  if (next_tap != num_taps) {
    throw std::runtime_error(
        "Qwen3VLEncoder did not collect all configured layer taps");
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Qwen3-VL encode");
  return taps_out;
}

} // namespace mdit::models
