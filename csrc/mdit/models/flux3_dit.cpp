#include "models/flux3_dit.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <stdexcept>

namespace mdit::models {
namespace {

void bf16_linear_add(cublasHandle_t blas, cudaStream_t stream,
                     const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                     __nv_bfloat16 *output, int rows, int in_features,
                     int out_features) {
  gpu::check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream");
  const float alpha = 1.0F;
  const float beta = 1.0F;
  gpu::check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features,
                                 rows, in_features, &alpha, weights,
                                 CUDA_R_16BF, in_features, input, CUDA_R_16BF,
                                 in_features, &beta, output, CUDA_R_16BF,
                                 out_features, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "BF16 linear accumulate GEMM");
}

} // namespace

Flux3DiT::BlockWeights Flux3DiT::load_block(cublasHandle_t blas,
                                            cudaStream_t stream,
                                            const SafeTensorsFile &st,
                                            const std::string &prefix,
                                            WeightLoadScratch &scratch) {
  BlockWeights blk;
  blk.q_norm = load_bf16_tensor(dev_, stream, st, prefix + ".norm.query_norm.scale");
  blk.k_norm = load_bf16_tensor(dev_, stream, st, prefix + ".norm.key_norm.scale");
  total_weight_bytes_ += blk.q_norm.bytes() + blk.k_norm.bytes();

  blk.is_nvfp4 = st.has(prefix + ".q_proj.weight_scale");
  if (blk.is_nvfp4) {
    // SM120: Hybrid W4A4/W4A8-FP8; SM89: W4A8-FP8; SM86: W4A8-INT8.
    const gpu::Nvfp4ActMode main_mode = policy_.nvfp4_smooth_mode;
    const gpu::Nvfp4ActMode out_mode = policy_.nvfp4_sensitive_mode;
    blk.w_q = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".q_proj",
                                nullptr, main_mode, scratch);
    blk.w_k = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".k_proj",
                                nullptr, main_mode, scratch);
    blk.w_v = load_nvfp4_linear(dev_, blas, stream, st, prefix + ".v_proj",
                                nullptr, main_mode, scratch);
    blk.w_mlp_in = load_nvfp4_linear(dev_, blas, stream, st,
                                     prefix + ".mlp_in", nullptr, main_mode,
                                     scratch);
    blk.w_attn_out = load_nvfp4_linear(dev_, blas, stream, st,
                                       prefix + ".attn_out", nullptr, out_mode,
                                       scratch);
    blk.w_mlp_out = load_nvfp4_linear(dev_, blas, stream, st,
                                      prefix + ".mlp_out", nullptr, out_mode,
                                      scratch);
    total_weight_bytes_ += blk.w_q.allocated_bytes() +
                           blk.w_k.allocated_bytes() +
                           blk.w_v.allocated_bytes() +
                           blk.w_mlp_in.allocated_bytes() +
                           blk.w_attn_out.allocated_bytes() +
                           blk.w_mlp_out.allocated_bytes();
  } else {
    blk.bf16_q = load_bf16_tensor(dev_, stream, st, prefix + ".q_proj.weight");
    blk.bf16_k = load_bf16_tensor(dev_, stream, st, prefix + ".k_proj.weight");
    blk.bf16_v = load_bf16_tensor(dev_, stream, st, prefix + ".v_proj.weight");
    blk.bf16_mlp_in =
        load_bf16_tensor(dev_, stream, st, prefix + ".mlp_in.weight");
    blk.bf16_attn_out =
        load_bf16_tensor(dev_, stream, st, prefix + ".attn_out.weight");
    blk.bf16_mlp_out =
        load_bf16_tensor(dev_, stream, st, prefix + ".mlp_out.weight");
    total_weight_bytes_ += blk.bf16_q.bytes() + blk.bf16_k.bytes() +
                           blk.bf16_v.bytes() + blk.bf16_mlp_in.bytes() +
                           blk.bf16_attn_out.bytes() + blk.bf16_mlp_out.bytes();
  }
  return blk;
}

Flux3DiT::Flux3DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                   const std::string &safetensors_path, Flux3DiTConfig cfg)
    : dev_(dev), cfg_(cfg), arch_(gpu::query_device_arch(dev)),
      policy_(gpu::arch_precision_policy(arch_)) {
  SafeTensorsFile st(safetensors_path);
  WeightLoadScratch scratch;

  cfg_.flow_map = st.has("ref_time_in.in_layer.weight");

  auto load_b = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  emb_in_image_ = load_b("emb_in.image.weight");
  txt_in_ = load_b("txt_in.weight");
  time_in_w0_ = load_b("time_in.in_layer.weight");
  time_in_w1_ = load_b("time_in.out_layer.weight");
  if (cfg_.flow_map) {
    ref_time_in_w0_ = load_b("ref_time_in.in_layer.weight");
    ref_time_in_w1_ = load_b("ref_time_in.out_layer.weight");
  }
  early_mod_img_lin_ = load_b("early_stream_modulations.image.lin.weight");
  early_mod_txt_lin_ = load_b("early_stream_modulations.txt.lin.weight");
  single_mod_img_lin_ = load_b("single_stream_modulations.image.lin.weight");
  single_mod_txt_lin_ = load_b("single_stream_modulations.txt.lin.weight");
  final_mod_lin_ = load_b("final_layer.image.adaLN_modulation.1.weight");
  final_linear_ = load_b("final_layer.image.linear.weight");

  img_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
  for (int i = 0; i < cfg_.depth; ++i) {
    img_early_blocks_.push_back(load_block(
        blas, stream, st, "content_mode_blocks.image." + std::to_string(i),
        scratch));
  }

  if (cfg_.load_image_cond) {
    emb_in_image_cond_ = load_b("emb_in.image_cond.weight");
    early_mod_cond_lin_ =
        load_b("early_stream_modulations.image_cond.lin.weight");
    single_mod_cond_lin_ =
        load_b("single_stream_modulations.image_cond.lin.weight");
    img_cond_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
    for (int i = 0; i < cfg_.depth; ++i) {
      img_cond_early_blocks_.push_back(load_block(
          blas, stream, st,
          "content_mode_blocks.image_cond." + std::to_string(i), scratch));
    }
  }

  txt_early_blocks_.reserve(static_cast<std::size_t>(cfg_.depth));
  for (int i = 0; i < cfg_.depth; ++i) {
    txt_early_blocks_.push_back(load_block(
        blas, stream, st, "txt_mode_blocks." + std::to_string(i), scratch));
  }

  single_blocks_.reserve(static_cast<std::size_t>(cfg_.depth_single_blocks));
  for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
    single_blocks_.push_back(load_block(
        blas, stream, st, "single_blocks." + std::to_string(i), scratch));
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux3DiT weight load");
}

Flux3DiTWorkspace Flux3DiT::allocate_workspace(int max_txt_len, int lat_h,
                                               int lat_w,
                                               int max_ref_tokens) const {
  Flux3DiTWorkspace ws;
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + max_ref_tokens + max_txt_len;
  const int H = cfg_.hidden_size;
  const int M = cfg_.mlp_hidden_dim;

  ws.max_txt_len = max_txt_len;
  ws.max_img_tokens = img_tokens;
  ws.max_total_tokens = total_tokens;

  ws.joint = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);
  ws.out_buf = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);
  ws.x_mod_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);
  ws.attn_out_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);
  ws.lat_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(img_tokens) * cfg_.in_channels);

  // Attention phase layout inside shared_scratch: q, k, v, k_fp8, k_sc, v_fp8_t, v_sc
  const std::size_t qkv_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * H * sizeof(__nv_bfloat16));
  const std::size_t k_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_fp8_bytes(1, total_tokens, cfg_.num_heads));
  const std::size_t k_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_sc_bytes(1, total_tokens, cfg_.num_heads));
  const std::size_t v_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_fp8_t_bytes(1, total_tokens, cfg_.num_heads));
  const std::size_t v_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_sc_bytes(1, total_tokens, cfg_.num_heads, arch_));
  const std::size_t attn_scratch_bytes =
      3U * qkv_bytes + k_fp8_b + k_sc_b + v_fp8_b + v_sc_b;

  // MLP phase layout inside shared_scratch: mlp_in_bf16 [total, 2*M] + mlp_act_bf16 [total, M]
  const std::size_t mlp_in_b = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * (2U * M) * sizeof(__nv_bfloat16));
  const std::size_t mlp_act_b = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * M * sizeof(__nv_bfloat16));
  const std::size_t mlp_scratch_bytes = mlp_in_b + mlp_act_b;

  ws.shared_scratch = gpu::DeviceBuffer<std::byte>(
      dev_, std::max(attn_scratch_bytes, mlp_scratch_bytes));
  std::byte *base = ws.shared_scratch.data();

  std::byte *p = base;
  ws.q_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.k_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.v_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  p += qkv_bytes;
  ws.k_fp8 = reinterpret_cast<std::uint8_t *>(p);
  p += k_fp8_b;
  ws.k_sc = reinterpret_cast<float *>(p);
  p += k_sc_b;
  ws.v_fp8_t = reinterpret_cast<std::uint8_t *>(p);
  p += v_fp8_b;
  ws.v_sc = reinterpret_cast<float *>(p);

  ws.mlp_in_bf16 = reinterpret_cast<__nv_bfloat16 *>(base);
  ws.mlp_act_bf16 = reinterpret_cast<__nv_bfloat16 *>(base + mlp_in_b);

  ws.act_hidden = gpu::allocate_act_scratch(
      dev_, policy_.nvfp4_smooth_act_fmt, total_tokens, H);
  ws.act_out_attn = gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt,
                                              total_tokens, H);
  ws.act_out_mlp = gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt,
                                             total_tokens, M);

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 256);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_zero = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_target = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.vec_silu = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.early_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.early_mod_cond = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.early_mod_txt = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_cond = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.single_mod_txt = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 3U * H);
  ws.final_mod_img = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2U * H);

  ws.total_bytes = ws.joint.bytes() + ws.out_buf.bytes() + ws.x_mod_bf16.bytes() +
                   ws.attn_out_bf16.bytes() + ws.lat_io.bytes() +
                   ws.shared_scratch.bytes() +
                   ws.act_hidden.allocated_bytes() +
                   ws.act_out_attn.allocated_bytes() +
                   ws.act_out_mlp.allocated_bytes() +
                   ws.t_emb.bytes() + ws.t_hidden.bytes() + ws.vec_img.bytes() +
                   ws.vec_zero.bytes() + ws.vec_target.bytes() +
                   ws.vec_silu.bytes() + ws.early_mod_img.bytes() +
                   ws.early_mod_cond.bytes() + ws.early_mod_txt.bytes() +
                   ws.single_mod_img.bytes() + ws.single_mod_cond.bytes() +
                   ws.single_mod_txt.bytes() + ws.final_mod_img.bytes();
  return ws;
}

Flux3Conditioning Flux3DiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_taps,
    int txt_len, int lat_h, int lat_w,
    const std::vector<Flux3RefLatentView> &refs) const {
  Flux3Conditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;

  int ref_tokens = 0;
  for (const auto &r : refs) {
    ref_tokens += r.lat_h * r.lat_w;
  }
  cond.ref_tokens = ref_tokens;
  if (ref_tokens > 0 && !cfg_.load_image_cond) {
    throw std::runtime_error(
        "Flux3DiT was constructed with load_image_cond=false but received "
        "reference latents");
  }

  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + ref_tokens + txt_len;
  cond.txt_emb = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(txt_len) * cfg_.hidden_size);
  cond.rope_cos = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);
  cond.rope_sin = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);

  gpu::bf16_linear(blas, stream, qwen_taps, txt_in_.data(), nullptr,
                   cond.txt_emb.data(), txt_len, cfg_.txt_in_dim,
                   cfg_.hidden_size);

  if (ref_tokens == 0) {
    gpu::build_flux3_rope_tables(stream, cond.rope_cos.data(),
                                 cond.rope_sin.data(), lat_h, lat_w, txt_len,
                                 cfg_.rope_theta, cfg_.image_rope_scale);
  } else {
    cond.ref_emb = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(ref_tokens) * cfg_.hidden_size);

    // 1. Project each reference latent via emb_in.image_cond -> cond.ref_emb
    int max_ref_tok = 0;
    for (const auto &r : refs) {
      max_ref_tok = std::max(max_ref_tok, r.lat_h * r.lat_w);
    }
    gpu::DeviceBuffer<__nv_bfloat16> ref_nhwc(
        dev_, static_cast<std::size_t>(max_ref_tok) * cfg_.in_channels);
    std::size_t tok_off = 0;
    for (const auto &r : refs) {
      const int r_tok = r.lat_h * r.lat_w;
      gpu::nchw_f32_to_nhwc_bf16(stream, r.data_nchw_f32, ref_nhwc.data(),
                                 cfg_.in_channels, r.lat_h, r.lat_w);
      gpu::bf16_linear(blas, stream, ref_nhwc.data(), emb_in_image_cond_.data(),
                       nullptr,
                       cond.ref_emb.data() + tok_off * cfg_.hidden_size, r_tok,
                       cfg_.in_channels, cfg_.hidden_size);
      tok_off += static_cast<std::size_t>(r_tok);
    }

    // 2. Build 4D RoPE segments: [image (l=0), ref_0 (l=-1), ref_1 (l=-2)..., txt]
    gpu::build_flux3_rope_image_segment(
        stream, cond.rope_cos.data(), cond.rope_sin.data(), lat_h, lat_w, 0.0F,
        cfg_.rope_theta, cfg_.image_rope_scale);
    std::size_t rope_tok_off = static_cast<std::size_t>(img_tokens);
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto &r = refs[i];
      const int r_tok = r.lat_h * r.lat_w;
      gpu::build_flux3_rope_image_segment(
          stream, cond.rope_cos.data() + rope_tok_off * 64U,
          cond.rope_sin.data() + rope_tok_off * 64U, r.lat_h, r.lat_w,
          static_cast<float>(-1 - static_cast<int>(i)), cfg_.rope_theta,
          cfg_.image_rope_scale);
      rope_tok_off += static_cast<std::size_t>(r_tok);
    }
    gpu::build_flux3_rope_text_segment(
        stream, cond.rope_cos.data() + rope_tok_off * 64U,
        cond.rope_sin.data() + rope_tok_off * 64U, txt_len, cfg_.rope_theta);
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync Flux3DiT prepare_conditioning");
  return cond;
}

void Flux3DiT::run_block(
    cublasHandle_t blas, cudaStream_t stream, const BlockWeights &blk,
    __nv_bfloat16 *x, const __nv_bfloat16 *prev_res,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    const float *rope_cos, const float *rope_sin, int rows,
    Flux3DiTWorkspace &ws, int split_row2, const __nv_bfloat16 *prev_gate_c,
    const __nv_bfloat16 *scale_c, const __nv_bfloat16 *shift_c) const {
  const int H = cfg_.hidden_size;
  const int M = cfg_.mlp_hidden_dim;
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();

  auto run_attention = [&]() {
    if (policy_.has_fp8_tc) {
      gpu::per_head_rmsnorm_rope_to_fp8_k(
          stream, ws.k_buf, blk.k_norm.data(), rope_cos, rope_sin, ws.k_fp8,
          ws.k_sc, rows, cfg_.num_heads, cfg_.head_dim, cfg_.norm_eps,
          gpu::RopeLayout::INTERLEAVED);
      gpu::prequant_v_fp8(ws.v_buf, attn_ws, 1, rows, cfg_.num_heads, stream);
      if (arch_ == gpu::GpuArch::SM89) {
        gpu::flash_attention_d128_rope_sm89(
            ws.q_buf, blk.q_norm.data(), rope_cos, rope_sin, cfg_.norm_eps,
            nullptr, ws.attn_out_bf16.data(), attn_ws, 1, rows, rows,
            cfg_.num_heads, cfg_.num_heads, gpu::GateMode::NONE, stream);
      } else {
        gpu::per_head_rmsnorm_rope_inplace(
            stream, ws.q_buf, blk.q_norm.data(), rope_cos, rope_sin, rows,
            cfg_.num_heads, cfg_.head_dim, cfg_.norm_eps,
            gpu::RopeLayout::INTERLEAVED);
        gpu::flash_attention_d128_bf16(
            ws.q_buf, nullptr, nullptr, nullptr, ws.attn_out_bf16.data(),
            attn_ws, 1, rows, rows, cfg_.num_heads, cfg_.num_heads,
            gpu::GateMode::NONE, /*causal=*/false, /*prequantized_kv=*/true,
            stream);
      }
    } else if (arch_ == gpu::GpuArch::SM86 && rows >= 256) {
      gpu::flash_attention_d128_rope_sm86(
          ws.q_buf, ws.k_buf, ws.v_buf, blk.q_norm.data(), blk.k_norm.data(),
          rope_cos, rope_sin, cfg_.norm_eps, nullptr, ws.attn_out_bf16.data(),
          attn_ws, 1, rows, rows, cfg_.num_heads, cfg_.num_heads,
          gpu::GateMode::NONE, stream);
    } else {
      gpu::per_head_rmsnorm_rope_inplace(
          stream, ws.q_buf, blk.q_norm.data(), rope_cos, rope_sin, rows,
          cfg_.num_heads, cfg_.head_dim, cfg_.norm_eps,
          gpu::RopeLayout::INTERLEAVED);
      gpu::per_head_rmsnorm_rope_inplace(
          stream, ws.k_buf, blk.k_norm.data(), rope_cos, rope_sin, rows,
          cfg_.num_heads, cfg_.head_dim, cfg_.norm_eps,
          gpu::RopeLayout::INTERLEAVED);
      gpu::flash_attention_d128_bf16(
          ws.q_buf, ws.k_buf, ws.v_buf, nullptr, ws.attn_out_bf16.data(),
          attn_ws, 1, rows, rows, cfg_.num_heads, cfg_.num_heads,
          gpu::GateMode::NONE, /*causal=*/false, /*prequantized_kv=*/false,
          stream);
    }
  };

  if (!blk.is_nvfp4) {
    // Native BF16 block (first image block, all 5 text blocks, last 4 single blocks)
    gpu::layernorm_adaln_spans_bf16(
        stream, x, prev_res, prev_gate_a, prev_gate_b, scale_a, shift_a,
        split_row, scale_b, shift_b, ws.x_mod_bf16.data(), rows, H,
        cfg_.norm_eps, split_row2, prev_gate_c, scale_c, shift_c);

    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_q.data(),
                     nullptr, ws.q_buf, rows, H, H);
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_k.data(),
                     nullptr, ws.k_buf, rows, H, H);
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_v.data(),
                     nullptr, ws.v_buf, rows, H, H);

    run_attention();

    gpu::bf16_linear(blas, stream, ws.attn_out_bf16.data(),
                     blk.bf16_attn_out.data(), nullptr, ws.out_buf.data(), rows,
                     H, H);

    // Attention scratch is now dead; run SwiGLU MLP using aliased mlp_in/mlp_act.
    gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), blk.bf16_mlp_in.data(),
                     nullptr, ws.mlp_in_bf16, rows, H, 2 * M);
    gpu::swiglu_concat_bf16(stream, ws.mlp_in_bf16, ws.mlp_act_bf16, rows, M);
    bf16_linear_add(blas, stream, ws.mlp_act_bf16, blk.bf16_mlp_out.data(),
                    ws.out_buf.data(), rows, M, H);
    return;
  }

  // NVFP4 block (content_mode_blocks.image.1..4 and single_blocks.0..23):
  // SM120: Hybrid W4A4/W4A8-FP8; SM89: W4A8-FP8; SM86: W4A8-INT8.
  const gpu::Nvfp4ActMode main_mode = policy_.nvfp4_smooth_mode;
  const gpu::ActFormat main_fmt = policy_.nvfp4_smooth_act_fmt;
  const gpu::Nvfp4ActMode out_mode = policy_.nvfp4_sensitive_mode;
  const gpu::ActFormat out_fmt = policy_.w4a8_act_fmt;

  gpu::fused_layernorm_adaln_quant_spans(
      stream, main_fmt, x, prev_res, prev_gate_a, prev_gate_b, scale_a, shift_a,
      split_row, scale_b, shift_b, ws.act_hidden.view(), rows, H,
      cfg_.norm_eps, split_row2, prev_gate_c, scale_c, shift_c);

  const gpu::QuantizedActView x_act = ws.act_hidden.view();

  gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
    using Ops = gpu::Nvfp4ArchOps<ARCH>;
    Ops::linear_prequantized(stream, main_mode, x_act, blk.w_q, nullptr,
                             ws.q_buf, rows, H, H);
    Ops::linear_prequantized(stream, main_mode, x_act, blk.w_k, nullptr,
                             ws.k_buf, rows, H, H);
    Ops::linear_prequantized(stream, main_mode, x_act, blk.w_v, nullptr,
                             ws.v_buf, rows, H, H);
  });

  run_attention();

  const gpu::QuantizedActView attn_act = ws.act_out_attn.view();
  gpu::quantize_rows_bf16(stream, out_fmt, ws.attn_out_bf16.data(), attn_act,
                          rows, H);

  bool fused_mlp = false;
  gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
    using Ops = gpu::Nvfp4ArchOps<ARCH>;
    Ops::linear_prequantized(stream, out_mode, attn_act, blk.w_attn_out,
                             nullptr, ws.out_buf.data(), rows, H, H);
    // Attention scratch is now dead; run parallel SwiGLU MLP and fold sum into out_buf.
    if (out_fmt == gpu::ActFormat::FP8 &&
        Ops::linear_prequantized_swiglu(
            stream, main_mode, x_act, blk.w_mlp_in, ws.mlp_act_bf16,
            ws.act_out_mlp.view().row_scales, rows, H, M)) {
      fused_mlp = true;
    } else {
      Ops::linear_prequantized(stream, main_mode, x_act, blk.w_mlp_in, nullptr,
                               ws.mlp_in_bf16, rows, H, 2 * M);
    }
  });

  if (fused_mlp) {
    gpu::quantize_rows_fp8_prescaled(stream, ws.mlp_act_bf16,
                                     ws.act_out_mlp.view(), rows, M);
  } else {
    gpu::fused_swiglu_quant(stream, out_fmt, ws.mlp_in_bf16,
                            ws.act_out_mlp.view(), rows, M);
  }

  gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
    using Ops = gpu::Nvfp4ArchOps<ARCH>;
    Ops::linear_prequantized_add(stream, out_mode, ws.act_out_mlp.view(),
                                 blk.w_mlp_out, ws.out_buf.data(), rows, M, H);
  });
}

void Flux3DiT::forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                                const float *latent_in_f32,
                                const float *d_step_params,
                                const Flux3Conditioning &cond,
                                Flux3DiTWorkspace &ws,
                                float *velocity_out_f32) const {
  const int H = cfg_.hidden_size;
  const int img_tokens = cond.lat_h * cond.lat_w;
  const int ref_tokens = cond.ref_tokens;
  const int txt_len = cond.txt_len;
  const int total_tokens = img_tokens + ref_tokens + txt_len;

  if (total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens) {
    throw std::invalid_argument("Flux3DiTWorkspace too small for sequence");
  }
  if (ref_tokens > 0 && img_cond_early_blocks_.empty()) {
    throw std::runtime_error(
        "Flux3DiT missing image_cond weights for I2I forward pass");
  }

  // 1. Timestep & flow-map embeddings (d_step_params: [sigma*1000, target*1000, 0.0]).
  auto run_time_mlp = [&](const float *d_t, const __nv_bfloat16 *w0,
                          const __nv_bfloat16 *w1, __nv_bfloat16 *out) {
    gpu::flux_timestep_embed_ptr_bf16(stream, d_t, ws.t_emb.data(), 256);
    gpu::bf16_linear(blas, stream, ws.t_emb.data(), w0, nullptr,
                     ws.t_hidden.data(), 1, 256, H);
    gpu::silu_bf16_inplace(stream, ws.t_hidden.data(), H);
    gpu::bf16_linear(blas, stream, ws.t_hidden.data(), w1, nullptr, out, 1, H,
                     H);
  };

  run_time_mlp(d_step_params + 0, time_in_w0_.data(), time_in_w1_.data(),
               ws.vec_img.data());
  run_time_mlp(d_step_params + 2, time_in_w0_.data(), time_in_w1_.data(),
               ws.vec_zero.data());
  if (cfg_.flow_map) {
    run_time_mlp(d_step_params + 1, ref_time_in_w0_.data(),
                 ref_time_in_w1_.data(), ws.vec_target.data());
    gpu::vec_add_bf16(stream, ws.vec_img.data(), ws.vec_target.data(),
                      ws.vec_img.data(), H);
    gpu::vec_add_bf16(stream, ws.vec_zero.data(), ws.vec_target.data(),
                      ws.vec_zero.data(), H);
  }

  // Modulations: Modulation(v) = lin(silu(v)) -> [shift, scale, gate]
  gpu::check_cuda(cudaMemcpyAsync(ws.vec_silu.data(), ws.vec_img.data(),
                                  static_cast<std::size_t>(H) *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy vec_img for silu");
  gpu::silu_bf16_inplace(stream, ws.vec_silu.data(), H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), early_mod_img_lin_.data(),
                   nullptr, ws.early_mod_img.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), single_mod_img_lin_.data(),
                   nullptr, ws.single_mod_img.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), final_mod_lin_.data(),
                   nullptr, ws.final_mod_img.data(), 1, H, 2 * H);

  gpu::check_cuda(cudaMemcpyAsync(ws.vec_silu.data(), ws.vec_zero.data(),
                                  static_cast<std::size_t>(H) *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy vec_zero for silu");
  gpu::silu_bf16_inplace(stream, ws.vec_silu.data(), H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), early_mod_txt_lin_.data(),
                   nullptr, ws.early_mod_txt.data(), 1, H, 3 * H);
  gpu::bf16_linear(blas, stream, ws.vec_silu.data(), single_mod_txt_lin_.data(),
                   nullptr, ws.single_mod_txt.data(), 1, H, 3 * H);
  if (ref_tokens > 0) {
    gpu::bf16_linear(blas, stream, ws.vec_silu.data(),
                     early_mod_cond_lin_.data(), nullptr,
                     ws.early_mod_cond.data(), 1, H, 3 * H);
    gpu::bf16_linear(blas, stream, ws.vec_silu.data(),
                     single_mod_cond_lin_.data(), nullptr,
                     ws.single_mod_cond.data(), 1, H, 3 * H);
  }

  const __nv_bfloat16 *e_img_shift = ws.early_mod_img.data();
  const __nv_bfloat16 *e_img_scale = ws.early_mod_img.data() + H;
  const __nv_bfloat16 *e_img_gate = ws.early_mod_img.data() + 2 * H;

  const __nv_bfloat16 *e_cond_shift = ws.early_mod_cond.data();
  const __nv_bfloat16 *e_cond_scale = ws.early_mod_cond.data() + H;
  const __nv_bfloat16 *e_cond_gate = ws.early_mod_cond.data() + 2 * H;

  const __nv_bfloat16 *e_txt_shift = ws.early_mod_txt.data();
  const __nv_bfloat16 *e_txt_scale = ws.early_mod_txt.data() + H;
  const __nv_bfloat16 *e_txt_gate = ws.early_mod_txt.data() + 2 * H;

  const __nv_bfloat16 *s_img_shift = ws.single_mod_img.data();
  const __nv_bfloat16 *s_img_scale = ws.single_mod_img.data() + H;
  const __nv_bfloat16 *s_img_gate = ws.single_mod_img.data() + 2 * H;

  const __nv_bfloat16 *s_cond_shift = ws.single_mod_cond.data();
  const __nv_bfloat16 *s_cond_scale = ws.single_mod_cond.data() + H;
  const __nv_bfloat16 *s_cond_gate = ws.single_mod_cond.data() + 2 * H;

  const __nv_bfloat16 *s_txt_shift = ws.single_mod_txt.data();
  const __nv_bfloat16 *s_txt_scale = ws.single_mod_txt.data() + H;
  const __nv_bfloat16 *s_txt_gate = ws.single_mod_txt.data() + 2 * H;

  // Joint sequence layout: [image (0..img_tokens), image_cond (..+ref_tokens), txt (..total)]
  __nv_bfloat16 *img_ptr = ws.joint.data();
  __nv_bfloat16 *ref_ptr =
      ws.joint.data() + static_cast<std::size_t>(img_tokens) * H;
  __nv_bfloat16 *txt_ptr =
      ws.joint.data() + static_cast<std::size_t>(img_tokens + ref_tokens) * H;
  const float *img_rope_cos = cond.rope_cos.data();
  const float *img_rope_sin = cond.rope_sin.data();
  const float *ref_rope_cos =
      cond.rope_cos.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *ref_rope_sin =
      cond.rope_sin.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *txt_rope_cos =
      cond.rope_cos.data() +
      static_cast<std::size_t>(img_tokens + ref_tokens) * 64U;
  const float *txt_rope_sin =
      cond.rope_sin.data() +
      static_cast<std::size_t>(img_tokens + ref_tokens) * 64U;

  // 2. Text early stream (5 BF16 blocks) into joint[img+ref .. total].
  gpu::check_cuda(
      cudaMemcpyAsync(txt_ptr, cond.txt_emb.data(),
                      static_cast<std::size_t>(txt_len) * H *
                          sizeof(__nv_bfloat16),
                      cudaMemcpyDeviceToDevice, stream),
      "Seed txt early stream");
  for (int i = 0; i < cfg_.depth; ++i) {
    run_block(blas, stream, txt_early_blocks_[static_cast<std::size_t>(i)],
              txt_ptr, (i > 0) ? ws.out_buf.data() : nullptr,
              (i > 0) ? e_txt_gate : nullptr, nullptr, e_txt_scale, e_txt_shift,
              txt_len, nullptr, nullptr, txt_rope_cos, txt_rope_sin, txt_len,
              ws);
  }
  gpu::gated_residual_add_bf16(stream, txt_ptr, ws.out_buf.data(), e_txt_gate,
                               txt_len, H);

  // 2b. Reference image_cond early stream (5 NVFP4 blocks) into joint[img .. img+ref].
  if (ref_tokens > 0) {
    gpu::check_cuda(
        cudaMemcpyAsync(ref_ptr, cond.ref_emb.data(),
                        static_cast<std::size_t>(ref_tokens) * H *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream),
        "Seed image_cond early stream");
    for (int i = 0; i < cfg_.depth; ++i) {
      run_block(blas, stream,
                img_cond_early_blocks_[static_cast<std::size_t>(i)], ref_ptr,
                (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? e_cond_gate : nullptr, nullptr, e_cond_scale,
                e_cond_shift, ref_tokens, nullptr, nullptr, ref_rope_cos,
                ref_rope_sin, ref_tokens, ws);
    }
    gpu::gated_residual_add_bf16(stream, ref_ptr, ws.out_buf.data(),
                                 e_cond_gate, ref_tokens, H);
  }

  // 3. Image input projection + early stream (5 blocks) into joint[0..img_tokens].
  gpu::nchw_f32_to_nhwc_bf16(stream, latent_in_f32, ws.lat_io.data(),
                             cfg_.in_channels, cond.lat_h, cond.lat_w);
  gpu::bf16_linear(blas, stream, ws.lat_io.data(), emb_in_image_.data(),
                   nullptr, img_ptr, img_tokens, cfg_.in_channels, H);
  for (int i = 0; i < cfg_.depth; ++i) {
    run_block(blas, stream, img_early_blocks_[static_cast<std::size_t>(i)],
              img_ptr, (i > 0) ? ws.out_buf.data() : nullptr,
              (i > 0) ? e_img_gate : nullptr, nullptr, e_img_scale, e_img_shift,
              img_tokens, nullptr, nullptr, img_rope_cos, img_rope_sin,
              img_tokens, ws);
  }
  gpu::gated_residual_add_bf16(stream, img_ptr, ws.out_buf.data(), e_img_gate,
                               img_tokens, H);

  // 4. Joint single-stream blocks (28 blocks over [image, (image_cond), text]).
  if (ref_tokens > 0) {
    const int split2 = img_tokens + ref_tokens;
    for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
      run_block(blas, stream, single_blocks_[static_cast<std::size_t>(i)],
                ws.joint.data(), (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? s_img_gate : nullptr, (i > 0) ? s_cond_gate : nullptr,
                s_img_scale, s_img_shift, img_tokens, s_cond_scale,
                s_cond_shift, cond.rope_cos.data(), cond.rope_sin.data(),
                total_tokens, ws, split2, (i > 0) ? s_txt_gate : nullptr,
                s_txt_scale, s_txt_shift);
    }
  } else {
    for (int i = 0; i < cfg_.depth_single_blocks; ++i) {
      run_block(blas, stream, single_blocks_[static_cast<std::size_t>(i)],
                ws.joint.data(), (i > 0) ? ws.out_buf.data() : nullptr,
                (i > 0) ? s_img_gate : nullptr, (i > 0) ? s_txt_gate : nullptr,
                s_img_scale, s_img_shift, img_tokens, s_txt_scale, s_txt_shift,
                cond.rope_cos.data(), cond.rope_sin.data(), total_tokens, ws);
    }
  }
  // Only image tokens are consumed by final_layer.image.
  gpu::gated_residual_add_bf16(stream, img_ptr, ws.out_buf.data(), s_img_gate,
                               img_tokens, H);

  // 5. Final Layer (image tokens only).
  const __nv_bfloat16 *final_shift = ws.final_mod_img.data();
  const __nv_bfloat16 *final_scale = ws.final_mod_img.data() + H;
  gpu::layernorm_adaln_spans_bf16(stream, img_ptr, nullptr, nullptr, nullptr,
                                  final_scale, final_shift, img_tokens, nullptr,
                                  nullptr, ws.x_mod_bf16.data(), img_tokens, H,
                                  cfg_.norm_eps);
  gpu::bf16_linear(blas, stream, ws.x_mod_bf16.data(), final_linear_.data(),
                   nullptr, ws.lat_io.data(), img_tokens, H, cfg_.in_channels);
  gpu::nhwc_bf16_to_nchw_f32(stream, ws.lat_io.data(), velocity_out_f32,
                             cfg_.in_channels, cond.lat_h, cond.lat_w);
}

} // namespace mdit::models
