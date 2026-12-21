#include "models/krea2_dit.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mdit::models {
namespace {

std::size_t align256(std::size_t n) { return (n + 255U) & ~std::size_t{255U}; }

gpu::DeviceBuffer<__nv_bfloat16>
load_zero_centered_rmsnorm(DeviceId dev, cudaStream_t stream,
                           const SafeTensorsFile &st, const std::string &key) {
  auto buf = load_bf16_tensor(dev, stream, st, key);
  gpu::add_one_bf16_inplace(stream, buf.data(), buf.size());
  return buf;
}

} // namespace

Krea2DiT::Krea2DiT(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                   const std::string &safetensors_path,
                   const std::vector<LoraSpec> &loras, Krea2DiTConfig cfg)
    : dev_(dev), cfg_(cfg) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);
  LoraIndex lora_index(loras);
  const LoraIndex *lptr = lora_index.empty() ? nullptr : &lora_index;
  const auto act_mode = gpu::Nvfp4ActMode::W4A4;
  WeightLoadScratch scratch;

  auto track = [&](const auto &buf) { total_weight_bytes_ += buf.bytes(); };
  auto track_w = [&](const gpu::Nvfp4PreparedWeight &w) {
    total_weight_bytes_ += w.allocated_bytes();
  };

  // Patchify / Timestep / TxtMLP / Final layer (BF16, LoRA-merged if targeted)
  first_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "first", lptr,
                                        scratch);
  first_b = load_bf16_tensor(dev_, stream, st, "first.bias");
  tmlp0_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "tmlp.0", lptr,
                                        scratch);
  tmlp0_b = load_bf16_tensor(dev_, stream, st, "tmlp.0.bias");
  tmlp2_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "tmlp.2", lptr,
                                        scratch);
  tmlp2_b = load_bf16_tensor(dev_, stream, st, "tmlp.2.bias");
  tproj_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "tproj.1", lptr,
                                        scratch);
  tproj_b = load_bf16_tensor(dev_, stream, st, "tproj.1.bias");

  txtmlp_norm = load_zero_centered_rmsnorm(dev_, stream, st, "txtmlp.0.scale");
  txtmlp1_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "txtmlp.1",
                                          lptr, scratch);
  txtmlp1_b = load_bf16_tensor(dev_, stream, st, "txtmlp.1.bias");
  txtmlp3_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "txtmlp.3",
                                          lptr, scratch);
  txtmlp3_b = load_bf16_tensor(dev_, stream, st, "txtmlp.3.bias");

  last_norm = load_zero_centered_rmsnorm(dev_, stream, st, "last.norm.scale");
  last_mod_lin = load_bf16_tensor(dev_, stream, st, "last.modulation.lin");
  last_w = load_bf16_linear_with_loras(dev_, blas, stream, st, "last.linear",
                                       lptr, scratch);
  last_b = load_bf16_tensor(dev_, stream, st, "last.linear.bias");

  track(first_w); track(first_b);
  track(tmlp0_w); track(tmlp0_b);
  track(tmlp2_w); track(tmlp2_b);
  track(tproj_w); track(tproj_b);
  track(txtmlp_norm); track(txtmlp1_w); track(txtmlp1_b);
  track(txtmlp3_w); track(txtmlp3_b);
  track(last_norm); track(last_mod_lin); track(last_w); track(last_b);

  auto load_txt_block = [&](const std::string &p) -> TxtFusionBlockWeights {
    TxtFusionBlockWeights b;
    b.prenorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".prenorm.scale");
    b.postnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".postnorm.scale");
    b.qnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.qnorm.scale");
    b.knorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.knorm.scale");
    b.w_q = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wq", lptr, act_mode, scratch);
    b.w_k = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wk", lptr, act_mode, scratch);
    b.w_v = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wv", lptr, act_mode, scratch);
    b.w_gate = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.gate", lptr, act_mode, scratch);
    b.w_o = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wo", lptr, act_mode, scratch);
    b.w_gate_up = load_nvfp4_concat2_linear(dev_, blas, stream, st, p + ".mlp.gate",
                                            p + ".mlp.up", lptr, act_mode, scratch);
    b.w_down = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.down", lptr, act_mode, scratch);
    track(b.prenorm); track(b.postnorm); track(b.qnorm); track(b.knorm);
    track_w(b.w_q); track_w(b.w_k); track_w(b.w_v); track_w(b.w_gate);
    track_w(b.w_o); track_w(b.w_gate_up); track_w(b.w_down);
    return b;
  };

  for (int i = 0; i < 2; ++i) {
    layerwise_blocks_[static_cast<std::size_t>(i)] =
        load_txt_block("txtfusion.layerwise_blocks." + std::to_string(i));
  }
  txt_projector_w = load_bf16_linear_with_loras(
      dev_, blas, stream, st, "txtfusion.projector", lptr, scratch);
  track(txt_projector_w);
  for (int i = 0; i < 2; ++i) {
    refiner_blocks_[static_cast<std::size_t>(i)] =
        load_txt_block("txtfusion.refiner_blocks." + std::to_string(i));
  }

  blocks_.reserve(static_cast<std::size_t>(cfg_.layers));
  for (int i = 0; i < cfg_.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    SingleBlockWeights b;
    b.mod_lin = load_bf16_tensor(dev_, stream, st, p + ".mod.lin");
    b.prenorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".prenorm.scale");
    b.postnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".postnorm.scale");
    b.qnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.qnorm.scale");
    b.knorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.knorm.scale");
    b.w_q = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wq", lptr, act_mode, scratch);
    b.w_k = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wk", lptr, act_mode, scratch);
    b.w_v = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wv", lptr, act_mode, scratch);
    b.w_gate = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.gate", lptr, act_mode, scratch);
    b.w_o = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wo", lptr, act_mode, scratch);
    b.w_gate_up = load_nvfp4_concat2_linear(dev_, blas, stream, st, p + ".mlp.gate",
                                            p + ".mlp.up", lptr, act_mode, scratch);
    b.w_down = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.down", lptr, act_mode, scratch);
    track(b.mod_lin); track(b.prenorm); track(b.postnorm); track(b.qnorm); track(b.knorm);
    track_w(b.w_q); track_w(b.w_k); track_w(b.w_v); track_w(b.w_gate);
    track_w(b.w_o); track_w(b.w_gate_up); track_w(b.w_down);
    blocks_.push_back(std::move(b));
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Krea2DiT weight load");
}

Krea2DiTWorkspace Krea2DiT::allocate_workspace(int txt_len, int lat_h,
                                               int lat_w) const {
  gpu::DeviceGuard guard(dev_);
  if ((lat_h % cfg_.patch) != 0 || (lat_w % cfg_.patch) != 0) {
    throw std::invalid_argument(
        "Krea2DiT requires latent H and W divisible by patch size 2");
  }
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  const int total_tokens = txt_len + img_tokens;
  const int chunk_size = std::min(total_tokens, cfg_.mlp_chunk_tokens);
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const gpu::ActFormat act_fmt =
      gpu::nvfp4_act_format(arch, gpu::Nvfp4ActMode::W4A4);

  Krea2DiTWorkspace ws;
  ws.max_txt_len = txt_len;
  ws.max_img_tokens = img_tokens;
  ws.max_total_tokens = total_tokens;
  ws.mlp_chunk_size = chunk_size;

  const int H = cfg_.features;
  const int KV = cfg_.kvheads * cfg_.headdim;

  ws.combined = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);
  ws.out_buf = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * H);

  // Aliased scratch: Attention buffers vs 2-chunk MLP buffer.
  const std::size_t q_bytes = align256(static_cast<std::size_t>(total_tokens) * H * 2U);
  const std::size_t k_bytes = align256(static_cast<std::size_t>(total_tokens) * KV * 2U);
  const std::size_t v_bytes = align256(static_cast<std::size_t>(total_tokens) * KV * 2U);
  const std::size_t g_bytes = align256(static_cast<std::size_t>(total_tokens) * H * 2U);
  const std::size_t kf_bytes = align256(
      gpu::AttentionWorkspace::k_fp8_bytes(1, total_tokens, cfg_.kvheads));
  const std::size_t ksc_bytes = align256(
      gpu::AttentionWorkspace::k_sc_bytes(1, total_tokens, cfg_.kvheads));
  const std::size_t vf_bytes = align256(
      gpu::AttentionWorkspace::v_fp8_t_bytes(1, total_tokens, cfg_.kvheads));
  const std::size_t vsc_bytes = align256(
      gpu::AttentionWorkspace::v_sc_bytes(1, total_tokens, cfg_.kvheads));
  const std::size_t attn_total =
      q_bytes + k_bytes + v_bytes + g_bytes + kf_bytes + ksc_bytes + vf_bytes + vsc_bytes;
  const std::size_t mlp_total =
      align256(static_cast<std::size_t>(chunk_size) * (cfg_.mlpdim * 2) * 2U);

  ws.shared_scratch =
      gpu::DeviceBuffer<std::byte>(dev_, std::max(attn_total, mlp_total));
  std::byte *base = ws.shared_scratch.data();
  std::size_t off = 0;
  ws.q_buf = reinterpret_cast<__nv_bfloat16 *>(base + off); off += q_bytes;
  ws.k_buf = reinterpret_cast<__nv_bfloat16 *>(base + off); off += k_bytes;
  ws.v_buf = reinterpret_cast<__nv_bfloat16 *>(base + off); off += v_bytes;
  ws.gate_buf = reinterpret_cast<__nv_bfloat16 *>(base + off); off += g_bytes;
  ws.k_fp8 = reinterpret_cast<std::uint8_t *>(base + off); off += kf_bytes;
  ws.k_sc = reinterpret_cast<float *>(base + off); off += ksc_bytes;
  ws.v_fp8_t = reinterpret_cast<std::uint8_t *>(base + off); off += vf_bytes;
  ws.v_sc = reinterpret_cast<float *>(base + off);
  ws.mlp_buf = reinterpret_cast<__nv_bfloat16 *>(base);

  ws.act_hidden = gpu::allocate_act_scratch(dev_, act_fmt, total_tokens, H);
  ws.act_mlp = gpu::allocate_act_scratch(dev_, act_fmt, chunk_size, cfg_.mlpdim);

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, cfg_.tdim);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.t_out = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.tvec_base = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_buf[0] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_buf[1] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.last_mod = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2 * H);
  ws.patch_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(img_tokens) * cfg_.channels * cfg_.patch *
                cfg_.patch);

  ws.total_bytes = ws.combined.bytes() + ws.out_buf.bytes() +
                   ws.shared_scratch.bytes() + ws.act_hidden.data.bytes() +
                   ws.act_hidden.block_scales.bytes() +
                   ws.act_hidden.row_scales.bytes() + ws.act_mlp.data.bytes() +
                   ws.act_mlp.block_scales.bytes() +
                   ws.act_mlp.row_scales.bytes() + ws.patch_io.bytes();
  return ws;
}

void Krea2DiT::run_txtfusion_block(
    cudaStream_t stream, const TxtFusionBlockWeights &blk, __nv_bfloat16 *x,
    int batch, int seq_len, __nv_bfloat16 *q_buf, __nv_bfloat16 *k_buf,
    __nv_bfloat16 *v_buf, __nv_bfloat16 *gate_buf, __nv_bfloat16 *out_buf,
    __nv_bfloat16 *mlp_buf, gpu::QuantizedActView act_2560,
    gpu::QuantizedActView act_6912,
    const gpu::AttentionWorkspace &attn_ws) const {
  const int rows = batch * seq_len;
  const int D = cfg_.txtdim;
  const int MLP = cfg_.txtmlpdim;
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const auto mode = gpu::Nvfp4ActMode::W4A4;
  const auto fmt = gpu::nvfp4_act_format(arch, mode);

  auto linear = [&](const gpu::QuantizedActView &act,
                    const gpu::Nvfp4PreparedWeight &w, __nv_bfloat16 *out,
                    int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(stream, mode, act, w,
                                                   nullptr, out, rows, in_f,
                                                   out_f);
    });
  };

  // Pre-attention RMSNorm + quant
  gpu::fused_rmsnorm_quant(stream, fmt, x, blk.prenorm.data(), act_2560, rows,
                           D, cfg_.rms_norm_eps);
  linear(act_2560, blk.w_q, q_buf, D, D);
  linear(act_2560, blk.w_k, k_buf, D, D);
  linear(act_2560, blk.w_v, v_buf, D, D);
  linear(act_2560, blk.w_gate, gate_buf, D, D);

  // Per-head QK-norm without RoPE (txtfusion uses freqs=None).
  gpu::per_head_rmsnorm_rope_inplace(stream, q_buf, blk.qnorm.data(), nullptr,
                                     nullptr, rows, cfg_.txtheads, cfg_.headdim,
                                     cfg_.rms_norm_eps, gpu::RopeLayout::NONE);
  gpu::per_head_rmsnorm_rope_inplace(stream, k_buf, blk.knorm.data(), nullptr,
                                     nullptr, rows, cfg_.txtkvheads,
                                     cfg_.headdim, cfg_.rms_norm_eps,
                                     gpu::RopeLayout::NONE);

  // Batched gated FlashAttention-2 -> fused NVFP4 output for W_o
  gpu::flash_attention_d128_nvfp4(
      q_buf, k_buf, v_buf, gate_buf, static_cast<std::uint8_t *>(act_2560.data),
      static_cast<std::uint8_t *>(act_2560.block_scales), act_2560.row_scales,
      attn_ws, batch, seq_len, seq_len, cfg_.txtheads, cfg_.txtkvheads,
      gpu::GateMode::PER_ELEMENT, /*causal=*/false, /*prequantized_kv=*/false,
      stream);

  linear(act_2560, blk.w_o, out_buf, D, D);

  // Fused x += out_buf -> postnorm -> quant
  gpu::fused_residual_rmsnorm_adaln_quant(
      stream, fmt, x, out_buf, nullptr, blk.postnorm.data(), nullptr, nullptr,
      act_2560, rows, D, cfg_.rms_norm_eps);

  // SwiGLU MLP -> residual add
  linear(act_2560, blk.w_gate_up, mlp_buf, D, MLP * 2);
  gpu::fused_swiglu_quant(stream, fmt, mlp_buf, act_6912, rows, MLP);
  linear(act_6912, blk.w_down, out_buf, MLP, D);
  gpu::residual_add_bf16(stream, x, out_buf, static_cast<std::size_t>(rows) * D);
}

Krea2Conditioning Krea2DiT::prepare_conditioning(cublasHandle_t blas,
                                                 cudaStream_t stream,
                                                 const __nv_bfloat16 *qwen_taps,
                                                 int txt_len, int lat_h,
                                                 int lat_w) const {
  gpu::DeviceGuard guard(dev_);
  const int D = cfg_.txtdim;
  const int L = cfg_.txtlayers;
  const int MLP = cfg_.txtmlpdim;
  const int rows_lw = txt_len * L;
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  const int total_tokens = txt_len + img_tokens;
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const auto act_fmt = gpu::nvfp4_act_format(arch, gpu::Nvfp4ActMode::W4A4);

  Krea2Conditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;
  cond.txt_cond = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(txt_len) * cfg_.features);
  cond.rope_cos = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * (cfg_.headdim / 2));
  cond.rope_sin = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * (cfg_.headdim / 2));

  // Temporary buffers for one-shot txtfusion (discarded after prepare_conditioning).
  gpu::DeviceBuffer<__nv_bfloat16> x_lw(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::check_cuda(cudaMemcpyAsync(x_lw.data(), qwen_taps, x_lw.bytes(),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy qwen_taps into txtfusion");
  gpu::DeviceBuffer<__nv_bfloat16> q_buf(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::DeviceBuffer<__nv_bfloat16> k_buf(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::DeviceBuffer<__nv_bfloat16> v_buf(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::DeviceBuffer<__nv_bfloat16> g_buf(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::DeviceBuffer<__nv_bfloat16> o_buf(dev_, static_cast<std::size_t>(rows_lw) * D);
  gpu::DeviceBuffer<__nv_bfloat16> m_buf(dev_, static_cast<std::size_t>(rows_lw) * MLP * 2);

  auto act_d = gpu::allocate_act_scratch(dev_, act_fmt, rows_lw, D);
  auto act_m = gpu::allocate_act_scratch(dev_, act_fmt, rows_lw, MLP);

  const std::size_t k_fp8_b = std::max(
      gpu::AttentionWorkspace::k_fp8_bytes(txt_len, L, cfg_.txtkvheads),
      gpu::AttentionWorkspace::k_fp8_bytes(1, txt_len, cfg_.txtkvheads));
  const std::size_t k_sc_b = std::max(
      gpu::AttentionWorkspace::k_sc_bytes(txt_len, L, cfg_.txtkvheads),
      gpu::AttentionWorkspace::k_sc_bytes(1, txt_len, cfg_.txtkvheads));
  const std::size_t v_fp8_b = std::max(
      gpu::AttentionWorkspace::v_fp8_t_bytes(txt_len, L, cfg_.txtkvheads),
      gpu::AttentionWorkspace::v_fp8_t_bytes(1, txt_len, cfg_.txtkvheads));
  const std::size_t v_sc_b = std::max(
      gpu::AttentionWorkspace::v_sc_bytes(txt_len, L, cfg_.txtkvheads),
      gpu::AttentionWorkspace::v_sc_bytes(1, txt_len, cfg_.txtkvheads));
  gpu::DeviceBuffer<std::uint8_t> kf(dev_, k_fp8_b);
  gpu::DeviceBuffer<float> ksc(dev_, k_sc_b / sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> vf(dev_, v_fp8_b);
  gpu::DeviceBuffer<float> vsc(dev_, v_sc_b / sizeof(float));
  gpu::AttentionWorkspace attn_ws{kf.data(), ksc.data(), vf.data(), vsc.data()};

  // 1. Two layerwise blocks: batch=txt_len, seq_len=12.
  for (int i = 0; i < 2; ++i) {
    run_txtfusion_block(stream, layerwise_blocks_[static_cast<std::size_t>(i)],
                        x_lw.data(), txt_len, L, q_buf.data(), k_buf.data(),
                        v_buf.data(), g_buf.data(), o_buf.data(), m_buf.data(),
                        act_d.view(), act_m.view(), attn_ws);
  }

  // 2. Projector across the 12 layer axis: [txt_len, 12, 2560] -> [txt_len, 2560].
  gpu::DeviceBuffer<__nv_bfloat16> x_ref(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::weighted_sum_axis1_bf16(stream, x_lw.data(), txt_projector_w.data(),
                               x_ref.data(), txt_len, L, D);

  // 3. Two refiner blocks: batch=1, seq_len=txt_len.
  for (int i = 0; i < 2; ++i) {
    run_txtfusion_block(stream, refiner_blocks_[static_cast<std::size_t>(i)],
                        x_ref.data(), 1, txt_len, q_buf.data(), k_buf.data(),
                        v_buf.data(), g_buf.data(), o_buf.data(), m_buf.data(),
                        act_d.view(), act_m.view(), attn_ws);
  }

  // 4. txtmlp: RMSNorm(2560) -> Linear(2560,6144) -> GELU(tanh) -> Linear(6144,6144)
  gpu::rms_norm_bf16(stream, x_ref.data(), txtmlp_norm.data(), o_buf.data(),
                     txt_len, D, cfg_.rms_norm_eps);
  gpu::DeviceBuffer<__nv_bfloat16> txt_mid(
      dev_, static_cast<std::size_t>(txt_len) * cfg_.features);
  gpu::bf16_linear(blas, stream, o_buf.data(), txtmlp1_w.data(),
                   txtmlp1_b.data(), txt_mid.data(), txt_len, D, cfg_.features);
  gpu::gelu_tanh_bf16_inplace(stream, txt_mid.data(), txt_mid.size());
  gpu::bf16_linear(blas, stream, txt_mid.data(), txtmlp3_w.data(),
                   txtmlp3_b.data(), cond.txt_cond.data(), txt_len,
                   cfg_.features, cfg_.features);

  // 5. Build 3-axis RoPE tables for [txt_len + h_patches * w_patches, 64].
  gpu::build_krea2_rope_tables(stream, cond.rope_cos.data(),
                               cond.rope_sin.data(), txt_len,
                               lat_h / cfg_.patch, lat_w / cfg_.patch,
                               cfg_.rope_theta);

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync Krea2DiT prepare_conditioning");
  return cond;
}

void Krea2DiT::forward_step(cublasHandle_t blas, cudaStream_t stream,
                            const float *latent_in_f32, float timestep,
                            const Krea2Conditioning &cond,
                            Krea2DiTWorkspace &ws,
                            float *velocity_out_f32) const {
  const int H = cfg_.features;
  const int KV = cfg_.kvheads * cfg_.headdim;
  const int MLP = cfg_.mlpdim;
  const int txt_len = cond.txt_len;
  const int lat_h = cond.lat_h;
  const int lat_w = cond.lat_w;
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  const int total_tokens = txt_len + img_tokens;
  if (total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens) {
    throw std::invalid_argument("Krea2DiT::forward_step exceeds workspace capacity");
  }
  const gpu::GpuArch arch = gpu::query_device_arch(dev_);
  const auto mode = gpu::Nvfp4ActMode::W4A4;
  const auto act_fmt = gpu::nvfp4_act_format(arch, mode);
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();

  auto linear_w4a4 = [&](const gpu::QuantizedActView &act,
                         const gpu::Nvfp4PreparedWeight &w,
                         __nv_bfloat16 *out, int rows, int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(stream, mode, act, w,
                                                   nullptr, out, rows, in_f,
                                                   out_f);
    });
  };

  // 1. Copy precomputed text conditioning -> combined[0 .. txt_len)
  gpu::check_cuda(cudaMemcpyAsync(ws.combined.data(), cond.txt_cond.data(),
                                  static_cast<std::size_t>(txt_len) * H *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy txt_cond into combined");

  // 2. Patchify latent_in -> first(img) -> combined[txt_len .. total_tokens)
  gpu::krea2_patchify_f32_to_bf16(stream, latent_in_f32, ws.patch_io.data(),
                                  lat_h, lat_w);
  gpu::bf16_linear(blas, stream, ws.patch_io.data(), first_w.data(),
                   first_b.data(),
                   ws.combined.data() + static_cast<std::size_t>(txt_len) * H,
                   img_tokens, cfg_.channels * cfg_.patch * cfg_.patch, H);

  // 3. Timestep embedding -> tmlp -> tproj -> tvec_base [6 * H]
  gpu::krea2_timestep_embed_bf16(stream, timestep, ws.t_emb.data(), cfg_.tdim);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), tmlp0_w.data(),
                   tmlp0_b.data(), ws.t_hidden.data(), 1, cfg_.tdim, H);
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tmlp2_w.data(),
                   tmlp2_b.data(), ws.t_out.data(), 1, H, H);
  // tproj: GELU(tanh)(t_out) -> Linear(H, 6*H) (keep t_out intact for LastLayer!)
  gpu::check_cuda(cudaMemcpyAsync(ws.t_hidden.data(), ws.t_out.data(),
                                  H * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy t_out to t_hidden for tproj");
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tproj_w.data(),
                   tproj_b.data(), ws.tvec_base.data(), 1, H, 6 * H);

  // 4. 28 SingleStreamBlocks with cross-block fused residual+norm+AdaLN+quant
  //    and 2-chunk MLP aliasing Attention scratch.
  const int chunk_size = ws.mlp_chunk_size;
  for (int i = 0; i < cfg_.layers; ++i) {
    const SingleBlockWeights &blk = blocks_[static_cast<std::size_t>(i)];
    __nv_bfloat16 *mod_cur = ws.mod_buf[i & 1].data();
    const __nv_bfloat16 *prev_mod = ws.mod_buf[(i - 1) & 1].data();

    gpu::vec_add_bf16(stream, ws.tvec_base.data(), blk.mod_lin.data(), mod_cur,
                      6 * H);
    const __nv_bfloat16 *prescale = mod_cur + 0 * H;
    const __nv_bfloat16 *preshift = mod_cur + 1 * H;
    const __nv_bfloat16 *pregate = mod_cur + 2 * H;
    const __nv_bfloat16 *postscale = mod_cur + 3 * H;
    const __nv_bfloat16 *postshift = mod_cur + 4 * H;
    const __nv_bfloat16 *prev_postgate = prev_mod + 5 * H;

    // 4a. Pre-attention norm + AdaLN + NVFP4 quant (fuses previous block's MLP residual)
    gpu::fused_residual_rmsnorm_adaln_quant(
        stream, act_fmt, ws.combined.data(),
        (i > 0) ? ws.out_buf.data() : nullptr,
        (i > 0) ? prev_postgate : nullptr, blk.prenorm.data(), prescale,
        preshift, ws.act_hidden.view(), total_tokens, H, cfg_.rms_norm_eps);

    // 4b. Q, K, V, Gate projections (W4A4 NVFP4 Tensor Cores)
    linear_w4a4(ws.act_hidden.view(), blk.w_q, ws.q_buf, total_tokens, H, H);
    linear_w4a4(ws.act_hidden.view(), blk.w_k, ws.k_buf, total_tokens, H, KV);
    linear_w4a4(ws.act_hidden.view(), blk.w_v, ws.v_buf, total_tokens, H, KV);
    linear_w4a4(ws.act_hidden.view(), blk.w_gate, ws.gate_buf, total_tokens, H, H);

    // 4c. Per-head QK-norm + 3-axis Interleaved RoPE (K directly to FP8 FA2 layout)
    gpu::per_head_rmsnorm_rope_inplace(
        stream, ws.q_buf, blk.qnorm.data(), cond.rope_cos.data(),
        cond.rope_sin.data(), total_tokens, cfg_.heads, cfg_.headdim,
        cfg_.rms_norm_eps, gpu::RopeLayout::INTERLEAVED);
    gpu::per_head_rmsnorm_rope_to_fp8_k(
        stream, ws.k_buf, blk.knorm.data(), cond.rope_cos.data(),
        cond.rope_sin.data(), attn_ws.k_fp8, attn_ws.k_sc, total_tokens,
        cfg_.kvheads, cfg_.headdim, cfg_.rms_norm_eps,
        gpu::RopeLayout::INTERLEAVED);
    gpu::prequant_v_fp8(ws.v_buf, attn_ws, 1, total_tokens, cfg_.kvheads, stream);

    // 4d. SM120 FP8-TC 4:1 GQA FlashAttention-2 + fused sigmoid(gate) + NVFP4 out
    gpu::flash_attention_d128_nvfp4(
        ws.q_buf, nullptr, nullptr, ws.gate_buf,
        reinterpret_cast<std::uint8_t *>(ws.act_hidden.data.data()),
        reinterpret_cast<std::uint8_t *>(ws.act_hidden.block_scales.data()),
        ws.act_hidden.row_scales.data(), attn_ws, 1, total_tokens, total_tokens,
        cfg_.heads, cfg_.kvheads, gpu::GateMode::PER_ELEMENT, /*causal=*/false,
        /*prequantized_kv=*/true, stream);

    // 4e. Output projection W_o -> out_buf
    linear_w4a4(ws.act_hidden.view(), blk.w_o, ws.out_buf.data(), total_tokens,
                H, H);

    // 4f. 2-chunk MLP (aliases shared_scratch as mlp_buf):
    //     Fused combined[chunk] += pregate * out_buf[chunk] -> postnorm -> AdaLN -> NVFP4
    //     -> W_gate_up -> fused_swiglu_quant -> W_down -> out_buf[chunk]
    for (int row0 = 0; row0 < total_tokens; row0 += chunk_size) {
      const int chunk = std::min(chunk_size, total_tokens - row0);
      __nv_bfloat16 *x_ptr =
          ws.combined.data() + static_cast<std::size_t>(row0) * H;
      __nv_bfloat16 *o_ptr =
          ws.out_buf.data() + static_cast<std::size_t>(row0) * H;

      gpu::fused_residual_rmsnorm_adaln_quant(
          stream, act_fmt, x_ptr, o_ptr, pregate, blk.postnorm.data(),
          postscale, postshift, ws.act_hidden.view(), chunk, H,
          cfg_.rms_norm_eps);

      linear_w4a4(ws.act_hidden.view(), blk.w_gate_up, ws.mlp_buf, chunk, H,
                  MLP * 2);
      gpu::fused_swiglu_quant(stream, act_fmt, ws.mlp_buf, ws.act_mlp.view(),
                              chunk, MLP);
      linear_w4a4(ws.act_mlp.view(), blk.w_down, o_ptr, chunk, MLP, H);
    }
  }

  // 5. Finalize last block's MLP residual on image tokens only + LastLayer.
  const __nv_bfloat16 *final_postgate =
      ws.mod_buf[(cfg_.layers - 1) & 1].data() + 5 * H;
  __nv_bfloat16 *img_x =
      ws.combined.data() + static_cast<std::size_t>(txt_len) * H;
  const __nv_bfloat16 *img_mlp =
      ws.out_buf.data() + static_cast<std::size_t>(txt_len) * H;
  gpu::gated_residual_add_bf16(stream, img_x, img_mlp, final_postgate,
                               img_tokens, H);

  // SimpleModulation: scale = t_out + lin[0], shift = t_out + lin[1]
  gpu::vec_add_bf16(stream, ws.t_out.data(), last_mod_lin.data(),
                    ws.last_mod.data(), H);
  gpu::vec_add_bf16(stream, ws.t_out.data(), last_mod_lin.data() + H,
                    ws.last_mod.data() + H, H);

  gpu::rmsnorm_modulate_bf16(stream, img_x, last_norm.data(), ws.last_mod.data(),
                             ws.last_mod.data() + H, ws.out_buf.data(),
                             img_tokens, H, cfg_.rms_norm_eps);
  gpu::bf16_linear(blas, stream, ws.out_buf.data(), last_w.data(),
                   last_b.data(), ws.patch_io.data(), img_tokens, H,
                   cfg_.channels * cfg_.patch * cfg_.patch);
  gpu::krea2_unpatchify_bf16_to_f32(stream, ws.patch_io.data(),
                                    velocity_out_f32, lat_h, lat_w);
}

} // namespace mdit::models
