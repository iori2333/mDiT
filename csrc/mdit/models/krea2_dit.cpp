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
  const auto W4A8 = gpu::Nvfp4ActMode::W4A8;
  arch_ = gpu::query_device_arch(dev_);
  policy_ = gpu::arch_precision_policy(arch_);
  const auto main_mode = policy_.nvfp4_smooth_mode;
  WeightLoadScratch scratch;

  auto track = [&](const auto &buf) { total_weight_bytes_ += buf.bytes(); };
  auto track_w = [&](const gpu::Nvfp4PreparedWeight &w) {
    total_weight_bytes_ += w.allocated_bytes();
  };

  // Patchify / Timestep / TxtMLP / Final layer (BF16, lossless FP32 LoRA merge)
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

  const int D = cfg_.txtdim;
  const int TMLP = cfg_.txtmlpdim;
  auto load_txt_block = [&](const std::string &p) -> TxtFusionBlockWeights {
    TxtFusionBlockWeights b;
    b.prenorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".prenorm.scale");
    b.postnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".postnorm.scale");
    b.qnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.qnorm.scale");
    b.knorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.knorm.scale");

    // Load bit-exact NVFP4 base weights in W4A8 mode (zero re-quantization).
    b.w_q = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wq", nullptr, W4A8, scratch);
    b.w_k = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wk", nullptr, W4A8, scratch);
    b.w_v = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wv", nullptr, W4A8, scratch);
    b.w_gate = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.gate", nullptr, W4A8, scratch);
    b.w_o = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wo", nullptr, W4A8, scratch);
    b.w_gate_mlp = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.gate", nullptr, W4A8, scratch);
    b.w_up_mlp = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.up", nullptr, W4A8, scratch);
    b.w_down = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.down", nullptr, W4A8, scratch);

    // Independent balanced W4A8 LoRA bypasses.
    b.lora_qkvg = load_nvfp4_lora_group4(
        dev_, stream,
        {p + ".attn.wq", p + ".attn.wk", p + ".attn.wv", p + ".attn.gate"}, D,
        {D, D, D, D}, {W4A8, W4A8, W4A8, W4A8}, lptr, scratch);
    b.lora_o = load_nvfp4_lora_layer(dev_, stream, p + ".attn.wo", D, D, W4A8,
                                     lptr, scratch);
    b.lora_gu = load_nvfp4_lora_group2(dev_, stream,
                                       {p + ".mlp.gate", p + ".mlp.up"}, D,
                                       {TMLP, TMLP}, {W4A8, W4A8}, lptr,
                                       scratch);
    b.lora_down = load_nvfp4_lora_layer(dev_, stream, p + ".mlp.down", TMLP, D,
                                        W4A8, lptr, scratch);

    max_txt_lora_rank_ =
        std::max({max_txt_lora_rank_, b.lora_qkvg.padded_rank,
                  b.lora_o.padded_rank, b.lora_gu.padded_rank,
                  b.lora_down.padded_rank});

    track(b.prenorm); track(b.postnorm); track(b.qnorm); track(b.knorm);
    track_w(b.w_q); track_w(b.w_k); track_w(b.w_v); track_w(b.w_gate);
    track_w(b.w_o); track_w(b.w_gate_mlp); track_w(b.w_up_mlp); track_w(b.w_down);
    total_weight_bytes_ += b.lora_qkvg.allocated_bytes() +
                           b.lora_o.allocated_bytes() +
                           b.lora_gu.allocated_bytes() +
                           b.lora_down.allocated_bytes();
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

  const int H = cfg_.features;
  const int KV = cfg_.kvheads * cfg_.headdim;
  const int MLP = cfg_.mlpdim;
  blocks_.reserve(static_cast<std::size_t>(cfg_.layers));
  for (int i = 0; i < cfg_.layers; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    SingleBlockWeights b;
    b.mod_lin = load_bf16_tensor(dev_, stream, st, p + ".mod.lin");
    b.prenorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".prenorm.scale");
    b.postnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".postnorm.scale");
    b.qnorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.qnorm.scale");
    b.knorm = load_zero_centered_rmsnorm(dev_, stream, st, p + ".attn.qknorm.knorm.scale");

    // Bit-exact original NVFP4 base weights (zero load-time re-quantization):
    //   SM120: Non-sensitive 5 layers -> W4A4, sensitive 3 -> W4A8-FP8
    //   SM89 : All 8 layers -> W4A8-FP8
    //   SM86 : All 8 layers -> W4A8-INT8 (zero-SMEM-B repacked INT8 TC)
    b.w_q = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wq", nullptr, main_mode, scratch);
    b.w_k = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wk", nullptr, main_mode, scratch);
    b.w_v = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wv", nullptr, main_mode, scratch);
    b.w_gate = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.gate", nullptr, W4A8, scratch);
    b.w_o = load_nvfp4_linear(dev_, blas, stream, st, p + ".attn.wo", nullptr, W4A8, scratch);
    b.w_gate_mlp = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.gate", nullptr, main_mode, scratch);
    b.w_up_mlp = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.up", nullptr, main_mode, scratch);
    b.w_down = load_nvfp4_linear(dev_, blas, stream, st, p + ".mlp.down", nullptr, W4A8, scratch);

    // Independent balanced LoRA bypasses matched to each base layer's mode
    // so LoRA-B fuses directly into the Base GEMM K-loop (zero RMW HBM traffic!).
    b.lora_qkvg = load_nvfp4_lora_group4(
        dev_, stream,
        {p + ".attn.wq", p + ".attn.wk", p + ".attn.wv", p + ".attn.gate"}, H,
        {H, KV, KV, H}, {main_mode, main_mode, main_mode, W4A8}, lptr, scratch);
    b.lora_o = load_nvfp4_lora_layer(dev_, stream, p + ".attn.wo", H, H, W4A8,
                                     lptr, scratch);
    b.lora_gu = load_nvfp4_lora_group2(dev_, stream,
                                       {p + ".mlp.gate", p + ".mlp.up"}, H,
                                       {MLP, MLP}, {main_mode, main_mode}, lptr,
                                       scratch);
    b.lora_down = load_nvfp4_lora_layer(dev_, stream, p + ".mlp.down", MLP, H,
                                        W4A8, lptr, scratch);

    max_dit_lora_rank_ =
        std::max({max_dit_lora_rank_, b.lora_qkvg.padded_rank,
                  b.lora_o.padded_rank, b.lora_gu.padded_rank,
                  b.lora_down.padded_rank});

    track(b.mod_lin); track(b.prenorm); track(b.postnorm); track(b.qnorm); track(b.knorm);
    track_w(b.w_q); track_w(b.w_k); track_w(b.w_v); track_w(b.w_gate);
    track_w(b.w_o); track_w(b.w_gate_mlp); track_w(b.w_up_mlp); track_w(b.w_down);
    total_weight_bytes_ += b.lora_qkvg.allocated_bytes() +
                           b.lora_o.allocated_bytes() +
                           b.lora_gu.allocated_bytes() +
                           b.lora_down.allocated_bytes();
    blocks_.push_back(std::move(b));
  }
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Krea2DiT weight load");
}

Krea2DiTWorkspace Krea2DiT::allocate_workspace(int txt_len, int lat_h,
                                               int lat_w,
                                               int max_ref_tokens) const {
  gpu::DeviceGuard guard(dev_);
  if ((lat_h % cfg_.patch) != 0 || (lat_w % cfg_.patch) != 0) {
    throw std::invalid_argument(
        "Krea2DiT requires latent H and W divisible by patch size 2");
  }
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  const int total_tokens = txt_len + img_tokens + max_ref_tokens;
  const int chunk_size = std::min(total_tokens, cfg_.mlp_chunk_tokens);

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

  // Aliased scratch: Attention buffers vs 2-chunk split MLP buffers (gate + up).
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
      gpu::AttentionWorkspace::v_sc_bytes(1, total_tokens, cfg_.kvheads, arch_));
  const std::size_t attn_total =
      q_bytes + k_bytes + v_bytes + g_bytes + kf_bytes + ksc_bytes + vf_bytes + vsc_bytes;

  const std::size_t mlp_half_bytes =
      align256(static_cast<std::size_t>(chunk_size) * cfg_.mlpdim * 2U);
  const std::size_t mlp_total = mlp_half_bytes * 2U;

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
  ws.mlp_buf_gate = reinterpret_cast<__nv_bfloat16 *>(base);
  ws.mlp_buf_up = reinterpret_cast<__nv_bfloat16 *>(base + mlp_half_bytes);

  if (policy_.has_fp4_tc) {
    ws.act_hidden_nv4 =
        gpu::allocate_act_scratch(dev_, gpu::ActFormat::NVFP4, total_tokens, H);
  }
  ws.act_hidden_fp8 =
      gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt, total_tokens, H);
  ws.act_mlp_fp8 = gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt,
                                             chunk_size, cfg_.mlpdim);

  if (max_dit_lora_rank_ > 0) {
    const std::size_t max_r = static_cast<std::size_t>(max_dit_lora_rank_);
    const std::size_t fp8_splits = policy_.has_fp4_tc ? 1U : 4U;
    ws.lora_h_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(total_tokens) * 4U * max_r);
    ws.lora_h_fp8 = gpu::DeviceBuffer<std::uint8_t>(
        dev_,
        (fp8_splits * static_cast<std::size_t>(total_tokens) + 128U) * max_r);
    ws.lora_h_fp8_scales = gpu::DeviceBuffer<float>(
        dev_, fp8_splits * static_cast<std::size_t>(total_tokens));
    if (policy_.has_fp4_tc) {
      const std::size_t rows_even =
          (static_cast<std::size_t>(total_tokens) + 1U) &
          ~static_cast<std::size_t>(1U);
      ws.lora_h_nv4_packed = gpu::DeviceBuffer<std::uint8_t>(
          dev_, 3U * static_cast<std::size_t>(total_tokens) * (max_r / 2U));
      ws.lora_h_nv4_blk = gpu::DeviceBuffer<std::uint8_t>(
          dev_, 3U * (max_r / 128U) * rows_even * 8U);
      ws.lora_h_nv4_row_scales = gpu::DeviceBuffer<float>(
          dev_, 3U * static_cast<std::size_t>(total_tokens));
    }
  }

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, cfg_.tdim);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.t_out = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  ws.tvec_base = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.tvec_zero_base = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_buf[0] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_buf[1] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_zero_buf[0] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.mod_zero_buf[1] = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6 * H);
  ws.last_mod = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2 * H);
  ws.patch_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(img_tokens) * cfg_.channels * cfg_.patch *
                cfg_.patch);

  ws.total_bytes = ws.combined.bytes() + ws.out_buf.bytes() +
                   ws.shared_scratch.bytes() +
                   ws.act_hidden_nv4.allocated_bytes() +
                   ws.act_hidden_fp8.allocated_bytes() +
                   ws.act_mlp_fp8.allocated_bytes() + ws.lora_h_bf16.bytes() +
                   ws.lora_h_fp8.bytes() + ws.lora_h_fp8_scales.bytes() +
                   ws.lora_h_nv4_packed.bytes() + ws.lora_h_nv4_blk.bytes() +
                   ws.lora_h_nv4_row_scales.bytes() + ws.patch_io.bytes();
  return ws;
}

void Krea2DiT::run_txtfusion_block(
    cudaStream_t stream, const TxtFusionBlockWeights &blk, __nv_bfloat16 *x,
    int batch, int seq_len, __nv_bfloat16 *q_buf, __nv_bfloat16 *k_buf,
    __nv_bfloat16 *v_buf, __nv_bfloat16 *gate_buf, __nv_bfloat16 *out_buf,
    __nv_bfloat16 *mlp_gate_buf, __nv_bfloat16 *mlp_up_buf,
    __nv_bfloat16 *lora_h_bf16, std::uint8_t *lora_h_fp8, float *lora_h_scales,
    gpu::QuantizedActView act_2560, gpu::QuantizedActView act_6912,
    const gpu::AttentionWorkspace &attn_ws) const {
  const int rows = batch * seq_len;
  const int D = cfg_.txtdim;
  const int MLP = cfg_.txtmlpdim;
  constexpr auto W4A8 = gpu::Nvfp4ActMode::W4A8;
  const auto w4a8_fmt = policy_.w4a8_act_fmt;

  auto linear_w4a8 = [&](const gpu::QuantizedActView &act,
                         const gpu::Nvfp4PreparedWeight &w, __nv_bfloat16 *out,
                         int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(stream, W4A8, act, w,
                                                   nullptr, out, rows, in_f,
                                                   out_f);
    });
  };
  auto linear_w4a8_add = [&](const gpu::QuantizedActView &act,
                             const gpu::Nvfp4PreparedWeight &w,
                             __nv_bfloat16 *out, int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_add(stream, W4A8, act, w,
                                                       out, rows, in_f, out_f);
    });
  };
  auto h_view = [&](int split_idx, int r_cols) -> gpu::QuantizedActView {
    return gpu::QuantizedActView{
        lora_h_fp8 + static_cast<std::size_t>(split_idx) * rows * r_cols,
        nullptr, lora_h_scales + static_cast<std::size_t>(split_idx) * rows,
        true};
  };

  // Pre-attention RMSNorm + W4A8 activation quant
  gpu::fused_rmsnorm_quant(stream, w4a8_fmt, x, blk.prenorm.data(), act_2560,
                           rows, D, cfg_.rms_norm_eps);
  linear_w4a8(act_2560, blk.w_q, q_buf, D, D);
  linear_w4a8(act_2560, blk.w_k, k_buf, D, D);
  linear_w4a8(act_2560, blk.w_v, v_buf, D, D);
  linear_w4a8(act_2560, blk.w_gate, gate_buf, D, D);

  if (!blk.lora_qkvg.empty()) {
    const int R = blk.lora_qkvg.padded_rank;
    linear_w4a8(act_2560, blk.lora_qkvg.a_fused, lora_h_bf16, D, 4 * R);
    gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, lora_h_bf16, lora_h_fp8,
                                  lora_h_scales, rows, 4, 0, 4, R);
    if (blk.lora_qkvg.active[0]) linear_w4a8_add(h_view(0, R), blk.lora_qkvg.b[0], q_buf, R, D);
    if (blk.lora_qkvg.active[1]) linear_w4a8_add(h_view(1, R), blk.lora_qkvg.b[1], k_buf, R, D);
    if (blk.lora_qkvg.active[2]) linear_w4a8_add(h_view(2, R), blk.lora_qkvg.b[2], v_buf, R, D);
    if (blk.lora_qkvg.active[3]) linear_w4a8_add(h_view(3, R), blk.lora_qkvg.b[3], gate_buf, R, D);
  }

  // Per-head QK-norm without RoPE (txtfusion uses freqs=None).
  gpu::per_head_rmsnorm_rope_inplace(stream, q_buf, blk.qnorm.data(), nullptr,
                                     nullptr, rows, cfg_.txtheads, cfg_.headdim,
                                     cfg_.rms_norm_eps, gpu::RopeLayout::NONE);
  gpu::per_head_rmsnorm_rope_inplace(stream, k_buf, blk.knorm.data(), nullptr,
                                     nullptr, rows, cfg_.txtkvheads,
                                     cfg_.headdim, cfg_.rms_norm_eps,
                                     gpu::RopeLayout::NONE);

  // Batched gated attention -> BF16 -> W4A8 quant -> W_o (W4A8) + lora_o
  gpu::flash_attention_d128_bf16(q_buf, k_buf, v_buf, gate_buf, out_buf, attn_ws,
                            batch, seq_len, seq_len, cfg_.txtheads,
                            cfg_.txtkvheads, gpu::GateMode::PER_ELEMENT,
                            /*causal=*/false, /*prequantized_kv=*/false,
                            stream);
  gpu::quantize_rows_bf16(stream, w4a8_fmt, out_buf, act_2560, rows, D);
  linear_w4a8(act_2560, blk.w_o, out_buf, D, D);
  if (!blk.lora_o.empty()) {
    const int R = blk.lora_o.padded_rank;
    linear_w4a8(act_2560, blk.lora_o.a, lora_h_bf16, D, R);
    gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, lora_h_bf16, lora_h_fp8,
                                  lora_h_scales, rows, 1, 0, 1, R);
    linear_w4a8_add(h_view(0, R), blk.lora_o.b, out_buf, R, D);
  }

  // Fused x += out_buf -> postnorm -> W4A8 quant
  gpu::fused_residual_rmsnorm_adaln_quant(
      stream, w4a8_fmt, x, out_buf, nullptr, blk.postnorm.data(), nullptr,
      nullptr, act_2560, rows, D, cfg_.rms_norm_eps);

  // SwiGLU MLP (W4A8) + lora_gu + lora_down -> residual add
  bool fused_txt_mlp = false;
  if (blk.lora_gu.empty() && w4a8_fmt == gpu::ActFormat::FP8) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      fused_txt_mlp = gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_swiglu_split(
          stream, W4A8, act_2560, blk.w_gate_mlp, blk.w_up_mlp, mlp_gate_buf,
          act_6912.row_scales, rows, D, MLP);
    });
  }
  if (fused_txt_mlp) {
    gpu::quantize_rows_fp8_prescaled(stream, mlp_gate_buf, act_6912, rows, MLP);
  } else {
    linear_w4a8(act_2560, blk.w_gate_mlp, mlp_gate_buf, D, MLP);
    linear_w4a8(act_2560, blk.w_up_mlp, mlp_up_buf, D, MLP);
    if (!blk.lora_gu.empty()) {
      const int R = blk.lora_gu.padded_rank;
      linear_w4a8(act_2560, blk.lora_gu.a_fused, lora_h_bf16, D, 2 * R);
      gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, lora_h_bf16, lora_h_fp8,
                                    lora_h_scales, rows, 2, 0, 2, R);
      if (blk.lora_gu.active[0]) linear_w4a8_add(h_view(0, R), blk.lora_gu.b[0], mlp_gate_buf, R, MLP);
      if (blk.lora_gu.active[1]) linear_w4a8_add(h_view(1, R), blk.lora_gu.b[1], mlp_up_buf, R, MLP);
    }
    gpu::fused_swiglu_quant_split(stream, w4a8_fmt, mlp_gate_buf, mlp_up_buf,
                                  act_6912, rows, MLP);
  }
  linear_w4a8(act_6912, blk.w_down, out_buf, MLP, D);
  if (!blk.lora_down.empty()) {
    const int R = blk.lora_down.padded_rank;
    linear_w4a8(act_6912, blk.lora_down.a, lora_h_bf16, MLP, R);
    gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, lora_h_bf16, lora_h_fp8,
                                  lora_h_scales, rows, 1, 0, 1, R);
    linear_w4a8_add(h_view(0, R), blk.lora_down.b, out_buf, R, D);
  }
  gpu::residual_add_bf16(stream, x, out_buf, static_cast<std::size_t>(rows) * D);
}

Krea2Conditioning Krea2DiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_taps,
    int txt_len, int lat_h, int lat_w,
    const std::vector<Krea2RefLatentView> &refs) const {
  gpu::DeviceGuard guard(dev_);
  const int D = cfg_.txtdim;
  const int L = cfg_.txtlayers;
  const int MLP = cfg_.txtmlpdim;
  const int rows_lw = txt_len * L;
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  int ref_tokens = 0;
  for (const auto &r : refs) {
    if ((r.lat_h % cfg_.patch) != 0 || (r.lat_w % cfg_.patch) != 0) {
      throw std::invalid_argument(
          "Krea2DiT reference latent H and W must be divisible by patch size 2");
    }
    ref_tokens += (r.lat_h / cfg_.patch) * (r.lat_w / cfg_.patch);
  }
  const int total_tokens = txt_len + img_tokens + ref_tokens;

  Krea2Conditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;
  cond.ref_tokens = ref_tokens;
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
  gpu::DeviceBuffer<__nv_bfloat16> m_gate_buf(dev_, static_cast<std::size_t>(rows_lw) * MLP);
  gpu::DeviceBuffer<__nv_bfloat16> m_up_buf(dev_, static_cast<std::size_t>(rows_lw) * MLP);

  gpu::DeviceBuffer<__nv_bfloat16> lora_h_bf16;
  gpu::DeviceBuffer<std::uint8_t> lora_h_fp8;
  gpu::DeviceBuffer<float> lora_h_scales;
  if (max_txt_lora_rank_ > 0) {
    const std::size_t max_h = static_cast<std::size_t>(rows_lw) * 4U *
                              static_cast<std::size_t>(max_txt_lora_rank_);
    lora_h_bf16 = gpu::DeviceBuffer<__nv_bfloat16>(dev_, max_h);
    lora_h_fp8 = gpu::DeviceBuffer<std::uint8_t>(
        dev_, max_h + 128U * static_cast<std::size_t>(max_txt_lora_rank_));
    lora_h_scales = gpu::DeviceBuffer<float>(
        dev_, static_cast<std::size_t>(rows_lw) * 4U);
  }

  auto act_d =
      gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt, rows_lw, D);
  auto act_m =
      gpu::allocate_act_scratch(dev_, policy_.w4a8_act_fmt, rows_lw, MLP);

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
      gpu::AttentionWorkspace::v_sc_bytes(txt_len, L, cfg_.txtkvheads, arch_),
      gpu::AttentionWorkspace::v_sc_bytes(1, txt_len, cfg_.txtkvheads, arch_));
  gpu::DeviceBuffer<std::uint8_t> kf(dev_, k_fp8_b);
  gpu::DeviceBuffer<float> ksc(dev_, k_sc_b / sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> vf(dev_, v_fp8_b);
  gpu::DeviceBuffer<float> vsc(dev_, v_sc_b / sizeof(float));
  gpu::AttentionWorkspace attn_ws{kf.data(), ksc.data(), vf.data(), vsc.data()};

  __nv_bfloat16 *lh_bf16 = lora_h_bf16.empty() ? nullptr : lora_h_bf16.data();
  std::uint8_t *lh_fp8 = lora_h_fp8.empty() ? nullptr : lora_h_fp8.data();
  float *lh_sc = lora_h_scales.empty() ? nullptr : lora_h_scales.data();

  // 1. Two layerwise blocks: batch=txt_len, seq_len=12.
  for (int i = 0; i < 2; ++i) {
    run_txtfusion_block(stream, layerwise_blocks_[static_cast<std::size_t>(i)],
                        x_lw.data(), txt_len, L, q_buf.data(), k_buf.data(),
                        v_buf.data(), g_buf.data(), o_buf.data(),
                        m_gate_buf.data(), m_up_buf.data(), lh_bf16, lh_fp8,
                        lh_sc, act_d.view(), act_m.view(), attn_ws);
  }

  // 2. Projector across the 12 layer axis: [txt_len, 12, 2560] -> [txt_len, 2560].
  gpu::DeviceBuffer<__nv_bfloat16> x_ref(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::weighted_sum_axis1_bf16(stream, x_lw.data(), txt_projector_w.data(),
                               x_ref.data(), txt_len, L, D);

  // 3. Two refiner blocks: batch=1, seq_len=txt_len.
  for (int i = 0; i < 2; ++i) {
    run_txtfusion_block(stream, refiner_blocks_[static_cast<std::size_t>(i)],
                        x_ref.data(), 1, txt_len, q_buf.data(), k_buf.data(),
                        v_buf.data(), g_buf.data(), o_buf.data(),
                        m_gate_buf.data(), m_up_buf.data(), lh_bf16, lh_fp8,
                        lh_sc, act_d.view(), act_m.view(), attn_ws);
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

  // 5. Build 3-axis RoPE tables (and optional pre-embedded reference latents).
  if (ref_tokens == 0) {
    gpu::build_krea2_rope_tables(stream, cond.rope_cos.data(),
                                 cond.rope_sin.data(), txt_len,
                                 lat_h / cfg_.patch, lat_w / cfg_.patch,
                                 cfg_.rope_theta);
  } else {
    cond.ref_emb = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(ref_tokens) * cfg_.features);
    int max_ref_tok = 0;
    for (const auto &r : refs) {
      max_ref_tok =
          std::max(max_ref_tok, (r.lat_h / cfg_.patch) * (r.lat_w / cfg_.patch));
    }
    gpu::DeviceBuffer<__nv_bfloat16> ref_patch(
        dev_, static_cast<std::size_t>(max_ref_tok) * cfg_.channels *
                  cfg_.patch * cfg_.patch);
    std::size_t ref_off = 0;
    for (const auto &r : refs) {
      const int r_tok = (r.lat_h / cfg_.patch) * (r.lat_w / cfg_.patch);
      gpu::krea2_patchify_f32_to_bf16(stream, r.data_nchw_f32, ref_patch.data(),
                                      r.lat_h, r.lat_w);
      gpu::bf16_linear(blas, stream, ref_patch.data(), first_w.data(),
                       first_b.data(),
                       cond.ref_emb.data() + ref_off * cfg_.features, r_tok,
                       cfg_.channels * cfg_.patch * cfg_.patch, cfg_.features);
      ref_off += static_cast<std::size_t>(r_tok);
    }

    gpu::build_krea2_rope_text_segment(stream, cond.rope_cos.data(),
                                       cond.rope_sin.data(), txt_len);
    std::size_t rope_off = static_cast<std::size_t>(txt_len);
    gpu::build_krea2_rope_image_segment(
        stream, cond.rope_cos.data() + rope_off * 64U,
        cond.rope_sin.data() + rope_off * 64U, lat_h / cfg_.patch,
        lat_w / cfg_.patch, 0.0F, cfg_.rope_theta);
    rope_off += static_cast<std::size_t>(img_tokens);
    for (std::size_t i = 0; i < refs.size(); ++i) {
      const auto &r = refs[i];
      const int hp = r.lat_h / cfg_.patch;
      const int wp = r.lat_w / cfg_.patch;
      gpu::build_krea2_rope_image_segment(
          stream, cond.rope_cos.data() + rope_off * 64U,
          cond.rope_sin.data() + rope_off * 64U, hp, wp,
          static_cast<float>(i + 1U), cfg_.rope_theta);
      rope_off += static_cast<std::size_t>(hp * wp);
    }
  }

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
  // Timestep embedding -> tmlp -> tproj -> tvec_base [6 * H]
  gpu::krea2_timestep_embed_bf16(stream, timestep, ws.t_emb.data(), cfg_.tdim);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), tmlp0_w.data(),
                   tmlp0_b.data(), ws.t_hidden.data(), 1, cfg_.tdim, H);
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tmlp2_w.data(),
                   tmlp2_b.data(), ws.t_out.data(), 1, H, H);
  gpu::check_cuda(cudaMemcpyAsync(ws.t_hidden.data(), ws.t_out.data(),
                                  H * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy t_out to t_hidden for tproj");
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tproj_w.data(),
                   tproj_b.data(), ws.tvec_base.data(), 1, H, 6 * H);

  const bool has_ref_zero = cond.ref_tokens > 0;
  if (has_ref_zero) {
    gpu::krea2_timestep_embed_bf16(stream, 0.0F, ws.t_emb.data(), cfg_.tdim);
    gpu::bf16_linear(blas, stream, ws.t_emb.data(), tmlp0_w.data(),
                     tmlp0_b.data(), ws.t_hidden.data(), 1, cfg_.tdim, H);
    gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
    gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tmlp2_w.data(),
                     tmlp2_b.data(), ws.out_buf.data(), 1, H, H);
    gpu::gelu_tanh_bf16_inplace(stream, ws.out_buf.data(), H);
    gpu::bf16_linear(blas, stream, ws.out_buf.data(), tproj_w.data(),
                     tproj_b.data(), ws.tvec_zero_base.data(), 1, H, 6 * H);
  }
  run_forward_core(blas, stream, latent_in_f32, cond, ws, velocity_out_f32,
                   has_ref_zero);
}

void Krea2DiT::forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                                const float *latent_in_f32,
                                const float *d_step_params,
                                const Krea2Conditioning &cond,
                                Krea2DiTWorkspace &ws,
                                float *velocity_out_f32) const {
  const int H = cfg_.features;
  // d_step_params[0] = timestep * 1000.0F, d_step_params[1] = 0.0F.
  gpu::flux_timestep_embed_ptr_bf16(stream, d_step_params + 0, ws.t_emb.data(),
                                    cfg_.tdim);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), tmlp0_w.data(),
                   tmlp0_b.data(), ws.t_hidden.data(), 1, cfg_.tdim, H);
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tmlp2_w.data(),
                   tmlp2_b.data(), ws.t_out.data(), 1, H, H);
  gpu::check_cuda(cudaMemcpyAsync(ws.t_hidden.data(), ws.t_out.data(),
                                  H * sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy t_out to t_hidden for tproj");
  gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tproj_w.data(),
                   tproj_b.data(), ws.tvec_base.data(), 1, H, 6 * H);

  const bool has_ref_zero = cond.ref_tokens > 0;
  if (has_ref_zero) {
    gpu::flux_timestep_embed_ptr_bf16(stream, d_step_params + 1,
                                      ws.t_emb.data(), cfg_.tdim);
    gpu::bf16_linear(blas, stream, ws.t_emb.data(), tmlp0_w.data(),
                     tmlp0_b.data(), ws.t_hidden.data(), 1, cfg_.tdim, H);
    gpu::gelu_tanh_bf16_inplace(stream, ws.t_hidden.data(), H);
    gpu::bf16_linear(blas, stream, ws.t_hidden.data(), tmlp2_w.data(),
                     tmlp2_b.data(), ws.out_buf.data(), 1, H, H);
    gpu::gelu_tanh_bf16_inplace(stream, ws.out_buf.data(), H);
    gpu::bf16_linear(blas, stream, ws.out_buf.data(), tproj_w.data(),
                     tproj_b.data(), ws.tvec_zero_base.data(), 1, H, 6 * H);
  }
  run_forward_core(blas, stream, latent_in_f32, cond, ws, velocity_out_f32,
                   has_ref_zero);
}

void Krea2DiT::run_forward_core(cublasHandle_t blas, cudaStream_t stream,
                                const float *latent_in_f32,
                                const Krea2Conditioning &cond,
                                Krea2DiTWorkspace &ws, float *velocity_out_f32,
                                bool has_ref_zero) const {
  const int H = cfg_.features;
  const int KV = cfg_.kvheads * cfg_.headdim;
  const int MLP = cfg_.mlpdim;
  const int txt_len = cond.txt_len;
  const int lat_h = cond.lat_h;
  const int lat_w = cond.lat_w;
  const int img_tokens = (lat_h / cfg_.patch) * (lat_w / cfg_.patch);
  const int ref_tokens = cond.ref_tokens;
  const int tz_idx = txt_len + img_tokens;
  const int total_tokens = tz_idx + ref_tokens;
  if (total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens) {
    throw std::invalid_argument("Krea2DiT::forward_step exceeds workspace capacity");
  }
  constexpr auto W4A4 = gpu::Nvfp4ActMode::W4A4;
  constexpr auto W4A8 = gpu::Nvfp4ActMode::W4A8;
  const gpu::ActFormat w4a8_fmt = policy_.w4a8_act_fmt;
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();

  auto linear_w4a4 = [&](const gpu::QuantizedActView &act,
                         const gpu::Nvfp4PreparedWeight &w,
                         __nv_bfloat16 *out, int rows, int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(stream, W4A4, act, w,
                                                   nullptr, out, rows, in_f,
                                                   out_f);
    });
  };
  auto linear_w4a8 = [&](const gpu::QuantizedActView &act,
                         const gpu::Nvfp4PreparedWeight &w,
                         __nv_bfloat16 *out, int rows, int in_f, int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(stream, W4A8, act, w,
                                                   nullptr, out, rows, in_f,
                                                   out_f);
    });
  };
  auto linear_w4a4_lora = [&](const gpu::QuantizedActView &act,
                              const gpu::Nvfp4PreparedWeight &w,
                              const gpu::QuantizedActView &h_act,
                              const gpu::Nvfp4PreparedWeight &b, int r_dim,
                              __nv_bfloat16 *out, int rows, int in_f,
                              int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_with_lora(
          stream, W4A4, act, w, h_act, b, r_dim, out, rows, in_f, out_f);
    });
  };
  auto linear_w4a8_lora = [&](const gpu::QuantizedActView &act,
                              const gpu::Nvfp4PreparedWeight &w,
                              const gpu::QuantizedActView &h_act,
                              const gpu::Nvfp4PreparedWeight &b, int r_dim,
                              __nv_bfloat16 *out, int rows, int in_f,
                              int out_f) {
    gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
      gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_with_lora(
          stream, W4A8, act, w, h_act, b, r_dim, out, rows, in_f, out_f);
    });
  };
  auto h_fp8_view = [&]() -> gpu::QuantizedActView {
    return gpu::QuantizedActView{ws.lora_h_fp8.data(), nullptr,
                                 ws.lora_h_fp8_scales.data(), true};
  };
  auto h_fp8_split_view = [&](int split_idx, int r_rows,
                              int r_cols) -> gpu::QuantizedActView {
    return gpu::QuantizedActView{
        ws.lora_h_fp8.data() +
            static_cast<std::size_t>(split_idx) * r_rows * r_cols,
        nullptr,
        ws.lora_h_fp8_scales.data() +
            static_cast<std::size_t>(split_idx) * r_rows,
        true};
  };
  auto h_nv4_view = [&](int split_idx, int r_rows,
                        int r_cols) -> gpu::QuantizedActView {
    const std::size_t rows_even =
        (static_cast<std::size_t>(r_rows) + 1U) & ~static_cast<std::size_t>(1U);
    const std::size_t k128 = static_cast<std::size_t>(r_cols / 128);
    return gpu::QuantizedActView{
        ws.lora_h_nv4_packed.data() +
            static_cast<std::size_t>(split_idx) * r_rows * (r_cols / 2),
        ws.lora_h_nv4_blk.data() +
            static_cast<std::size_t>(split_idx) * k128 * rows_even * 8U,
        ws.lora_h_nv4_row_scales.data() +
            static_cast<std::size_t>(split_idx) * r_rows};
  };

  // 1. Copy precomputed text conditioning -> combined[0 .. txt_len)
  gpu::check_cuda(cudaMemcpyAsync(ws.combined.data(), cond.txt_cond.data(),
                                  static_cast<std::size_t>(txt_len) * H *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy txt_cond into combined");

  // 2. Patchify latent_in -> first(img) -> combined[txt_len .. txt_len + img_tokens)
  gpu::krea2_patchify_f32_to_bf16(stream, latent_in_f32, ws.patch_io.data(),
                                  lat_h, lat_w);
  gpu::bf16_linear(blas, stream, ws.patch_io.data(), first_w.data(),
                   first_b.data(),
                   ws.combined.data() + static_cast<std::size_t>(txt_len) * H,
                   img_tokens, cfg_.channels * cfg_.patch * cfg_.patch, H);

  // 2b. Optional pre-embedded reference latents -> combined[tz_idx .. total_tokens)
  if (ref_tokens > 0) {
    gpu::check_cuda(
        cudaMemcpyAsync(ws.combined.data() +
                            static_cast<std::size_t>(tz_idx) * H,
                        cond.ref_emb.data(),
                        static_cast<std::size_t>(ref_tokens) * H *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream),
        "Copy ref_emb into combined");
  }

  // 4. 28 SingleStreamBlocks:
  //    Non-sensitive 5 layers (wq/wk/wv/mlp.gate/mlp.up) -> W4A4
  //    Sensitive 3 layers (attn.gate/wo/mlp.down)        -> W4A8
  //    Independent balanced LoRA bypasses                -> W4A8 (in-place add)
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

    const __nv_bfloat16 *ref_prescale = nullptr;
    const __nv_bfloat16 *ref_preshift = nullptr;
    const __nv_bfloat16 *ref_pregate = nullptr;
    const __nv_bfloat16 *ref_postscale = nullptr;
    const __nv_bfloat16 *ref_postshift = nullptr;
    const __nv_bfloat16 *ref_prev_postgate = nullptr;
    const int pre_split = has_ref_zero ? tz_idx : -1;
    if (has_ref_zero) {
      __nv_bfloat16 *mod_z = ws.mod_zero_buf[i & 1].data();
      const __nv_bfloat16 *prev_mod_z = ws.mod_zero_buf[(i - 1) & 1].data();
      gpu::vec_add_bf16(stream, ws.tvec_zero_base.data(), blk.mod_lin.data(),
                        mod_z, 6 * H);
      ref_prescale = mod_z + 0 * H;
      ref_preshift = mod_z + 1 * H;
      ref_pregate = mod_z + 2 * H;
      ref_postscale = mod_z + 3 * H;
      ref_postshift = mod_z + 4 * H;
      ref_prev_postgate = prev_mod_z + 5 * H;
    }

    // 4a. Single-pass pre-attention norm + AdaLN ->
    //     SM120: BOTH NVFP4 (wq/wk/wv) and FP8 (gate + LoRA A)
    //     SM89 : FP8 only (wq/wk/wv/gate + LoRA A)
    //     SM86 : INT8 only (wq/wk/wv/gate + LoRA A)
    if (policy_.has_fp4_tc) {
      gpu::fused_residual_rmsnorm_adaln_quant_dual(
          stream, ws.combined.data(), (i > 0) ? ws.out_buf.data() : nullptr,
          (i > 0) ? prev_postgate : nullptr, blk.prenorm.data(), prescale,
          preshift, ws.act_hidden_nv4.view(), ws.act_hidden_fp8.view(),
          total_tokens, H, cfg_.rms_norm_eps, pre_split,
          (i > 0) ? ref_prev_postgate : nullptr, ref_prescale, ref_preshift);
    } else {
      gpu::fused_residual_rmsnorm_adaln_quant(
          stream, w4a8_fmt, ws.combined.data(),
          (i > 0) ? ws.out_buf.data() : nullptr,
          (i > 0) ? prev_postgate : nullptr, blk.prenorm.data(), prescale,
          preshift, ws.act_hidden_fp8.view(), total_tokens, H,
          cfg_.rms_norm_eps, pre_split, (i > 0) ? ref_prev_postgate : nullptr,
          ref_prescale, ref_preshift);
    }

    // 4b. Compute fused Q/K/V/Gate LoRA-A first, then launch 4 single-write
    //     Base+LoRA-B fused GEMMs — zero BF16 RMW!
    if (policy_.has_fp4_tc) {
      if (!blk.lora_qkvg.empty()) {
        const int R = blk.lora_qkvg.padded_rank;
        linear_w4a8(ws.act_hidden_fp8.view(), blk.lora_qkvg.a_fused,
                    ws.lora_h_bf16.data(), total_tokens, H, 4 * R);
        gpu::split_quantize_rows_nvfp4(
            stream, ws.lora_h_bf16.data(), ws.lora_h_nv4_packed.data(),
            ws.lora_h_nv4_blk.data(), ws.lora_h_nv4_row_scales.data(),
            total_tokens, 4, 0, 3, R);
        gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, ws.lora_h_bf16.data(),
                                      ws.lora_h_fp8.data(),
                                      ws.lora_h_fp8_scales.data(), total_tokens,
                                      4, 3, 1, R);

        if (blk.lora_qkvg.active[0]) {
          linear_w4a4_lora(ws.act_hidden_nv4.view(), blk.w_q,
                           h_nv4_view(0, total_tokens, R), blk.lora_qkvg.b[0],
                           R, ws.q_buf, total_tokens, H, H);
        } else {
          linear_w4a4(ws.act_hidden_nv4.view(), blk.w_q, ws.q_buf, total_tokens,
                      H, H);
        }
        if (blk.lora_qkvg.active[1]) {
          linear_w4a4_lora(ws.act_hidden_nv4.view(), blk.w_k,
                           h_nv4_view(1, total_tokens, R), blk.lora_qkvg.b[1],
                           R, ws.k_buf, total_tokens, H, KV);
        } else {
          linear_w4a4(ws.act_hidden_nv4.view(), blk.w_k, ws.k_buf, total_tokens,
                      H, KV);
        }
        if (blk.lora_qkvg.active[2]) {
          linear_w4a4_lora(ws.act_hidden_nv4.view(), blk.w_v,
                           h_nv4_view(2, total_tokens, R), blk.lora_qkvg.b[2],
                           R, ws.v_buf, total_tokens, H, KV);
        } else {
          linear_w4a4(ws.act_hidden_nv4.view(), blk.w_v, ws.v_buf, total_tokens,
                      H, KV);
        }
        if (blk.lora_qkvg.active[3]) {
          linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_gate, h_fp8_view(),
                           blk.lora_qkvg.b[3], R, ws.gate_buf, total_tokens, H,
                           H);
        } else {
          linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate, ws.gate_buf,
                      total_tokens, H, H);
        }
      } else {
        linear_w4a4(ws.act_hidden_nv4.view(), blk.w_q, ws.q_buf, total_tokens,
                    H, H);
        linear_w4a4(ws.act_hidden_nv4.view(), blk.w_k, ws.k_buf, total_tokens,
                    H, KV);
        linear_w4a4(ws.act_hidden_nv4.view(), blk.w_v, ws.v_buf, total_tokens,
                    H, KV);
        linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate, ws.gate_buf,
                    total_tokens, H, H);
      }
    } else {
      if (!blk.lora_qkvg.empty()) {
        const int R = blk.lora_qkvg.padded_rank;
        linear_w4a8(ws.act_hidden_fp8.view(), blk.lora_qkvg.a_fused,
                    ws.lora_h_bf16.data(), total_tokens, H, 4 * R);
        gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, ws.lora_h_bf16.data(),
                                      ws.lora_h_fp8.data(),
                                      ws.lora_h_fp8_scales.data(), total_tokens,
                                      4, 0, 4, R);

        if (blk.lora_qkvg.active[0]) {
          linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_q,
                           h_fp8_split_view(0, total_tokens, R),
                           blk.lora_qkvg.b[0], R, ws.q_buf, total_tokens, H, H);
        } else {
          linear_w4a8(ws.act_hidden_fp8.view(), blk.w_q, ws.q_buf, total_tokens,
                      H, H);
        }
        if (blk.lora_qkvg.active[1]) {
          linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_k,
                           h_fp8_split_view(1, total_tokens, R),
                           blk.lora_qkvg.b[1], R, ws.k_buf, total_tokens, H,
                           KV);
        } else {
          linear_w4a8(ws.act_hidden_fp8.view(), blk.w_k, ws.k_buf, total_tokens,
                      H, KV);
        }
        if (blk.lora_qkvg.active[2]) {
          linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_v,
                           h_fp8_split_view(2, total_tokens, R),
                           blk.lora_qkvg.b[2], R, ws.v_buf, total_tokens, H,
                           KV);
        } else {
          linear_w4a8(ws.act_hidden_fp8.view(), blk.w_v, ws.v_buf, total_tokens,
                      H, KV);
        }
        if (blk.lora_qkvg.active[3]) {
          linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_gate,
                           h_fp8_split_view(3, total_tokens, R),
                           blk.lora_qkvg.b[3], R, ws.gate_buf, total_tokens, H,
                           H);
        } else {
          linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate, ws.gate_buf,
                      total_tokens, H, H);
        }
      } else {
        linear_w4a8(ws.act_hidden_fp8.view(), blk.w_q, ws.q_buf, total_tokens,
                    H, H);
        linear_w4a8(ws.act_hidden_fp8.view(), blk.w_k, ws.k_buf, total_tokens,
                    H, KV);
        linear_w4a8(ws.act_hidden_fp8.view(), blk.w_v, ws.v_buf, total_tokens,
                    H, KV);
        linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate, ws.gate_buf,
                    total_tokens, H, H);
      }
    }

    // 4c. Per-head QK-norm + 3-axis Interleaved RoPE + 4:1 GQA gated attention
    if (policy_.has_fp8_tc) {
      gpu::per_head_rmsnorm_rope_to_fp8_k(
          stream, ws.k_buf, blk.knorm.data(), cond.rope_cos.data(),
          cond.rope_sin.data(), attn_ws.k_fp8, attn_ws.k_sc, total_tokens,
          cfg_.kvheads, cfg_.headdim, cfg_.rms_norm_eps,
          gpu::RopeLayout::INTERLEAVED);
      gpu::prequant_v_fp8(ws.v_buf, attn_ws, 1, total_tokens, cfg_.kvheads,
                          stream);
      if (arch_ == gpu::GpuArch::SM89) {
        gpu::flash_attention_d128_rope_sm89(
            ws.q_buf, blk.qnorm.data(), cond.rope_cos.data(),
            cond.rope_sin.data(), cfg_.rms_norm_eps, ws.gate_buf,
            ws.out_buf.data(), attn_ws, 1, total_tokens, total_tokens,
            cfg_.heads, cfg_.kvheads, gpu::GateMode::PER_ELEMENT, stream);
      } else {
        gpu::per_head_rmsnorm_rope_inplace(
            stream, ws.q_buf, blk.qnorm.data(), cond.rope_cos.data(),
            cond.rope_sin.data(), total_tokens, cfg_.heads, cfg_.headdim,
            cfg_.rms_norm_eps, gpu::RopeLayout::INTERLEAVED);
        gpu::flash_attention_d128_bf16(
            ws.q_buf, nullptr, nullptr, ws.gate_buf, ws.out_buf.data(), attn_ws,
            1, total_tokens, total_tokens, cfg_.heads, cfg_.kvheads,
            gpu::GateMode::PER_ELEMENT, /*causal=*/false,
            /*prequantized_kv=*/true, stream);
      }
    } else if (arch_ == gpu::GpuArch::SM86 && total_tokens >= 256) {
      gpu::flash_attention_d128_rope_sm86(
          ws.q_buf, ws.k_buf, ws.v_buf, blk.qnorm.data(), blk.knorm.data(),
          cond.rope_cos.data(), cond.rope_sin.data(), cfg_.rms_norm_eps,
          ws.gate_buf, ws.out_buf.data(), attn_ws, 1, total_tokens,
          total_tokens, cfg_.heads, cfg_.kvheads, gpu::GateMode::PER_ELEMENT,
          stream);
    } else {
      gpu::per_head_rmsnorm_rope_inplace(
          stream, ws.q_buf, blk.qnorm.data(), cond.rope_cos.data(),
          cond.rope_sin.data(), total_tokens, cfg_.heads, cfg_.headdim,
          cfg_.rms_norm_eps, gpu::RopeLayout::INTERLEAVED);
      gpu::per_head_rmsnorm_rope_inplace(
          stream, ws.k_buf, blk.knorm.data(), cond.rope_cos.data(),
          cond.rope_sin.data(), total_tokens, cfg_.kvheads, cfg_.headdim,
          cfg_.rms_norm_eps, gpu::RopeLayout::INTERLEAVED);
      gpu::flash_attention_d128_bf16(
          ws.q_buf, ws.k_buf, ws.v_buf, ws.gate_buf, ws.out_buf.data(), attn_ws,
          1, total_tokens, total_tokens, cfg_.heads, cfg_.kvheads,
          gpu::GateMode::PER_ELEMENT, /*causal=*/false,
          /*prequantized_kv=*/false, stream);
    }

    // 4d. Per-row W4A8 quant (act_hidden_fp8) -> fused W_o + lora_o (W4A8)
    gpu::quantize_rows_bf16(stream, w4a8_fmt, ws.out_buf.data(),
                            ws.act_hidden_fp8.view(), total_tokens, H);
    if (!blk.lora_o.empty()) {
      const int R = blk.lora_o.padded_rank;
      linear_w4a8(ws.act_hidden_fp8.view(), blk.lora_o.a, ws.lora_h_bf16.data(),
                  total_tokens, H, R);
      gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, ws.lora_h_bf16.data(),
                                    ws.lora_h_fp8.data(),
                                    ws.lora_h_fp8_scales.data(), total_tokens,
                                    1, 0, 1, R);
      linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_o, h_fp8_view(),
                       blk.lora_o.b, R, ws.out_buf.data(), total_tokens, H, H);
    } else {
      linear_w4a8(ws.act_hidden_fp8.view(), blk.w_o, ws.out_buf.data(),
                  total_tokens, H, H);
    }

    // 4f. 2-chunk MLP (aliases shared_scratch as split mlp_buf_gate + mlp_buf_up):
    //     Fused W_gate+LoRA & W_up+LoRA -> fused_swiglu_quant_split (W4A8)
    //     -> Fused W_down+LoRA (W4A8) -> out_buf[chunk]
    for (int row0 = 0; row0 < total_tokens; row0 += chunk_size) {
      const int chunk = std::min(chunk_size, total_tokens - row0);
      __nv_bfloat16 *x_ptr =
          ws.combined.data() + static_cast<std::size_t>(row0) * H;
      __nv_bfloat16 *o_ptr =
          ws.out_buf.data() + static_cast<std::size_t>(row0) * H;

      const __nv_bfloat16 *c_pregate = pregate;
      const __nv_bfloat16 *c_postscale = postscale;
      const __nv_bfloat16 *c_postshift = postshift;
      int c_split = -1;
      const __nv_bfloat16 *c_pregate_b = nullptr;
      const __nv_bfloat16 *c_postscale_b = nullptr;
      const __nv_bfloat16 *c_postshift_b = nullptr;
      if (has_ref_zero) {
        if (row0 >= tz_idx) {
          c_pregate = ref_pregate;
          c_postscale = ref_postscale;
          c_postshift = ref_postshift;
        } else if (row0 + chunk > tz_idx) {
          c_split = tz_idx - row0;
          c_pregate_b = ref_pregate;
          c_postscale_b = ref_postscale;
          c_postshift_b = ref_postshift;
        }
      }

      bool fused_mlp = false;
      if (policy_.has_fp4_tc) {
        if (!blk.lora_gu.empty()) {
          gpu::fused_residual_rmsnorm_adaln_quant_dual(
              stream, x_ptr, o_ptr, c_pregate, blk.postnorm.data(), c_postscale,
              c_postshift, ws.act_hidden_nv4.view(), ws.act_hidden_fp8.view(),
              chunk, H, cfg_.rms_norm_eps, c_split, c_pregate_b, c_postscale_b,
              c_postshift_b);
          const int R = blk.lora_gu.padded_rank;
          linear_w4a8(ws.act_hidden_fp8.view(), blk.lora_gu.a_fused,
                      ws.lora_h_bf16.data(), chunk, H, 2 * R);
          gpu::split_quantize_rows_nvfp4(
              stream, ws.lora_h_bf16.data(), ws.lora_h_nv4_packed.data(),
              ws.lora_h_nv4_blk.data(), ws.lora_h_nv4_row_scales.data(), chunk,
              2, 0, 2, R);
          if (blk.lora_gu.active[0]) {
            linear_w4a4_lora(ws.act_hidden_nv4.view(), blk.w_gate_mlp,
                             h_nv4_view(0, chunk, R), blk.lora_gu.b[0], R,
                             ws.mlp_buf_gate, chunk, H, MLP);
          } else {
            linear_w4a4(ws.act_hidden_nv4.view(), blk.w_gate_mlp,
                        ws.mlp_buf_gate, chunk, H, MLP);
          }
          if (blk.lora_gu.active[1]) {
            linear_w4a4_lora(ws.act_hidden_nv4.view(), blk.w_up_mlp,
                             h_nv4_view(1, chunk, R), blk.lora_gu.b[1], R,
                             ws.mlp_buf_up, chunk, H, MLP);
          } else {
            linear_w4a4(ws.act_hidden_nv4.view(), blk.w_up_mlp, ws.mlp_buf_up,
                        chunk, H, MLP);
          }
        } else {
          gpu::fused_residual_rmsnorm_adaln_quant(
              stream, gpu::ActFormat::NVFP4, x_ptr, o_ptr, c_pregate,
              blk.postnorm.data(), c_postscale, c_postshift,
              ws.act_hidden_nv4.view(), chunk, H, cfg_.rms_norm_eps, c_split,
              c_pregate_b, c_postscale_b, c_postshift_b);
          linear_w4a4(ws.act_hidden_nv4.view(), blk.w_gate_mlp, ws.mlp_buf_gate,
                      chunk, H, MLP);
          linear_w4a4(ws.act_hidden_nv4.view(), blk.w_up_mlp, ws.mlp_buf_up,
                      chunk, H, MLP);
        }
      } else {
        gpu::fused_residual_rmsnorm_adaln_quant(
            stream, w4a8_fmt, x_ptr, o_ptr, c_pregate, blk.postnorm.data(),
            c_postscale, c_postshift, ws.act_hidden_fp8.view(), chunk, H,
            cfg_.rms_norm_eps, c_split, c_pregate_b, c_postscale_b,
            c_postshift_b);
        if (!blk.lora_gu.empty()) {
          const int R = blk.lora_gu.padded_rank;
          linear_w4a8(ws.act_hidden_fp8.view(), blk.lora_gu.a_fused,
                      ws.lora_h_bf16.data(), chunk, H, 2 * R);
          gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, ws.lora_h_bf16.data(),
                                        ws.lora_h_fp8.data(),
                                        ws.lora_h_fp8_scales.data(), chunk, 2,
                                        0, 2, R);
          if (blk.lora_gu.active[0]) {
            linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_gate_mlp,
                             h_fp8_split_view(0, chunk, R), blk.lora_gu.b[0], R,
                             ws.mlp_buf_gate, chunk, H, MLP);
          } else {
            linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate_mlp,
                        ws.mlp_buf_gate, chunk, H, MLP);
          }
          if (blk.lora_gu.active[1]) {
            linear_w4a8_lora(ws.act_hidden_fp8.view(), blk.w_up_mlp,
                             h_fp8_split_view(1, chunk, R), blk.lora_gu.b[1], R,
                             ws.mlp_buf_up, chunk, H, MLP);
          } else {
            linear_w4a8(ws.act_hidden_fp8.view(), blk.w_up_mlp, ws.mlp_buf_up,
                        chunk, H, MLP);
          }
        } else {
          if (w4a8_fmt == gpu::ActFormat::FP8) {
            gpu::dispatch_gpu_arch(arch_, [&]<gpu::GpuArch ARCH>() {
              fused_mlp =
                  gpu::Nvfp4ArchOps<ARCH>::linear_prequantized_swiglu_split(
                      stream, W4A8, ws.act_hidden_fp8.view(), blk.w_gate_mlp,
                      blk.w_up_mlp, ws.mlp_buf_gate,
                      ws.act_mlp_fp8.view().row_scales, chunk, H, MLP);
            });
          }
          if (!fused_mlp) {
            linear_w4a8(ws.act_hidden_fp8.view(), blk.w_gate_mlp,
                        ws.mlp_buf_gate, chunk, H, MLP);
            linear_w4a8(ws.act_hidden_fp8.view(), blk.w_up_mlp, ws.mlp_buf_up,
                        chunk, H, MLP);
          }
        }
      }

      if (fused_mlp) {
        gpu::quantize_rows_fp8_prescaled(stream, ws.mlp_buf_gate,
                                         ws.act_mlp_fp8.view(), chunk, MLP);
      } else {
        gpu::fused_swiglu_quant_split(stream, w4a8_fmt, ws.mlp_buf_gate,
                                      ws.mlp_buf_up, ws.act_mlp_fp8.view(),
                                      chunk, MLP);
      }
      if (!blk.lora_down.empty()) {
        const int R = blk.lora_down.padded_rank;
        linear_w4a8(ws.act_mlp_fp8.view(), blk.lora_down.a,
                    ws.lora_h_bf16.data(), chunk, MLP, R);
        gpu::split_quantize_rows_w4a8(stream, w4a8_fmt, ws.lora_h_bf16.data(),
                                      ws.lora_h_fp8.data(),
                                      ws.lora_h_fp8_scales.data(), chunk, 1, 0,
                                      1, R);
        linear_w4a8_lora(ws.act_mlp_fp8.view(), blk.w_down, h_fp8_view(),
                         blk.lora_down.b, R, o_ptr, chunk, MLP, H);
      } else {
        linear_w4a8(ws.act_mlp_fp8.view(), blk.w_down, o_ptr, chunk, MLP, H);
      }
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
