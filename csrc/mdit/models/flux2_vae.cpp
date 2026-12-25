#include "models/flux2_vae.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/runtime.hpp"
#include "cuda/vae_ops.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {
namespace {

std::uint16_t float_to_bf16_u16(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

std::vector<std::uint16_t> read_tensor_as_bf16_vec(const SafeTensorsFile &st,
                                                   const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  const auto bytes = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  std::vector<std::uint16_t> out(count);
  if (tm.dtype == TensorDType::BF16) {
    std::memcpy(out.data(), bytes.data(), count * sizeof(std::uint16_t));
  } else if (tm.dtype == TensorDType::F32) {
    const auto *src = reinterpret_cast<const float *>(bytes.data());
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = float_to_bf16_u16(src[i]);
    }
  } else {
    throw std::runtime_error("Flux2VAE: unsupported tensor dtype for " + key);
  }
  return out;
}

gpu::DeviceBuffer<float> load_f32_tensor(DeviceId dev, cudaStream_t stream,
                                         const SafeTensorsFile &st,
                                         const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  const auto bytes = st.data(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  std::vector<float> host(count);
  if (tm.dtype == TensorDType::F32) {
    std::memcpy(host.data(), bytes.data(), count * sizeof(float));
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(bytes.data());
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t u = static_cast<std::uint32_t>(src[i]) << 16;
      std::memcpy(&host[i], &u, sizeof(float));
    }
  } else {
    throw std::runtime_error("Flux2VAE: expected F32/BF16 for " + key);
  }
  gpu::DeviceBuffer<float> d(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(d.data(), host.data(),
                                  count * sizeof(float), cudaMemcpyHostToDevice,
                                  stream),
                  "Upload Flux2VAE F32 tensor " + key);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE F32 " + key);
  return d;
}

gpu::DeviceBuffer<__nv_bfloat16>
load_conv3x3_ohwi_bf16(DeviceId dev, cudaStream_t stream,
                       const SafeTensorsFile &st, const std::string &wkey,
                       int &out_c_out, int &in_c_out) {
  const TensorMeta &tm = st.meta(wkey);
  if (tm.shape.size() != 4 || tm.shape[2] != 3 || tm.shape[3] != 3) {
    throw std::runtime_error("Flux2VAE expected 4D 3x3 conv weight for " + wkey);
  }
  const int out_c = static_cast<int>(tm.shape[0]);
  const int in_c = static_cast<int>(tm.shape[1]);
  out_c_out = out_c;
  in_c_out = in_c;

  const auto src = read_tensor_as_bf16_vec(st, wkey);
  std::vector<std::uint16_t> ohwi(
      static_cast<std::size_t>(out_c) * 9U * static_cast<std::size_t>(in_c));
  for (int oc = 0; oc < out_c; ++oc) {
    for (int ic = 0; ic < in_c; ++ic) {
      const std::size_t src_base =
          (static_cast<std::size_t>(oc) * in_c + ic) * 9U;
      for (int tap = 0; tap < 9; ++tap) {
        ohwi[(static_cast<std::size_t>(oc) * 9U + tap) * in_c + ic] =
            src[src_base + tap];
      }
    }
  }
  gpu::DeviceBuffer<__nv_bfloat16> out(dev, ohwi.size());
  gpu::check_cuda(cudaMemcpyAsync(out.data(), ohwi.data(),
                                  ohwi.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Flux2VAE conv3x3 " + wkey);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE conv3x3 " + wkey);
  return out;
}

std::vector<int> compute_tile_starts(int total, int tile_size, int overlap) {
  if (total <= tile_size) {
    return {0};
  }
  const int stride = std::max(1, tile_size - overlap);
  std::vector<int> starts;
  for (int pos = 0; pos < total; pos += stride) {
    if (pos + tile_size >= total) {
      starts.push_back(std::max(0, total - tile_size));
      break;
    }
    starts.push_back(pos);
  }
  return starts;
}

} // namespace

Flux2VAE::Flux2VAE(DeviceId dev, cudaStream_t stream,
                   const std::string &safetensors_path, float bn_eps)
    : dev_(dev), bn_eps_(bn_eps) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  auto load_c3 = [&](const std::string &base) -> Conv2dWeights {
    Conv2dWeights c;
    c.w_ohwi = load_conv3x3_ohwi_bf16(dev_, stream, st, base + ".weight",
                                      c.out_c, c.in_c);
    c.bias = load_bf16_tensor(dev_, stream, st, base + ".bias");
    total_weight_bytes_ += c.w_ohwi.bytes() + c.bias.bytes();
    return c;
  };
  auto load_c1 = [&](const std::string &base) -> Conv2dWeights {
    Conv2dWeights c;
    const TensorMeta &tm = st.meta(base + ".weight");
    c.out_c = static_cast<int>(tm.shape[0]);
    c.in_c = static_cast<int>(tm.shape[1]);
    c.w_ohwi = load_bf16_tensor(dev_, stream, st, base + ".weight");
    c.bias = load_bf16_tensor(dev_, stream, st, base + ".bias");
    total_weight_bytes_ += c.w_ohwi.bytes() + c.bias.bytes();
    return c;
  };
  auto load_res = [&](const std::string &base) -> ResBlockWeights {
    ResBlockWeights rb;
    rb.norm1_w = load_bf16_tensor(dev_, stream, st, base + ".norm1.weight");
    rb.norm1_b = load_bf16_tensor(dev_, stream, st, base + ".norm1.bias");
    rb.conv1 = load_c3(base + ".conv1");
    rb.norm2_w = load_bf16_tensor(dev_, stream, st, base + ".norm2.weight");
    rb.norm2_b = load_bf16_tensor(dev_, stream, st, base + ".norm2.bias");
    rb.conv2 = load_c3(base + ".conv2");
    total_weight_bytes_ += rb.norm1_w.bytes() + rb.norm1_b.bytes() +
                           rb.norm2_w.bytes() + rb.norm2_b.bytes();
    if (st.has(base + ".nin_shortcut.weight")) {
      rb.has_shortcut = true;
      rb.shortcut = load_c1(base + ".nin_shortcut");
    }
    return rb;
  };

  bn_mean_ = load_f32_tensor(dev_, stream, st, "bn.running_mean");
  bn_var_ = load_f32_tensor(dev_, stream, st, "bn.running_var");
  total_weight_bytes_ += bn_mean_.bytes() + bn_var_.bytes();

  post_quant_conv_ = load_c1("decoder.post_quant_conv");
  conv_in_ = load_c3("decoder.conv_in");
  mid_ch_ = conv_in_.out_c;

  mid_res0_ = load_res("decoder.mid.block_1");
  {
    const std::string ap = "decoder.mid.attn_1";
    mid_attn_.norm_w = load_bf16_tensor(dev_, stream, st, ap + ".norm.weight");
    mid_attn_.norm_b = load_bf16_tensor(dev_, stream, st, ap + ".norm.bias");
    auto wq = read_tensor_as_bf16_vec(st, ap + ".q.weight");
    auto wk = read_tensor_as_bf16_vec(st, ap + ".k.weight");
    auto wv = read_tensor_as_bf16_vec(st, ap + ".v.weight");
    std::vector<std::uint16_t> wqkv;
    wqkv.reserve(wq.size() + wk.size() + wv.size());
    wqkv.insert(wqkv.end(), wq.begin(), wq.end());
    wqkv.insert(wqkv.end(), wk.begin(), wk.end());
    wqkv.insert(wqkv.end(), wv.begin(), wv.end());

    auto bq = read_tensor_as_bf16_vec(st, ap + ".q.bias");
    auto bk = read_tensor_as_bf16_vec(st, ap + ".k.bias");
    auto bv = read_tensor_as_bf16_vec(st, ap + ".v.bias");
    std::vector<std::uint16_t> bqkv;
    bqkv.reserve(bq.size() + bk.size() + bv.size());
    bqkv.insert(bqkv.end(), bq.begin(), bq.end());
    bqkv.insert(bqkv.end(), bk.begin(), bk.end());
    bqkv.insert(bqkv.end(), bv.begin(), bv.end());

    mid_attn_.to_qkv.in_c = mid_ch_;
    mid_attn_.to_qkv.out_c = 3 * mid_ch_;
    mid_attn_.to_qkv.w_ohwi =
        gpu::DeviceBuffer<__nv_bfloat16>(dev_, wqkv.size());
    mid_attn_.to_qkv.bias =
        gpu::DeviceBuffer<__nv_bfloat16>(dev_, bqkv.size());
    gpu::check_cuda(cudaMemcpyAsync(mid_attn_.to_qkv.w_ohwi.data(),
                                    wqkv.data(),
                                    wqkv.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Flux2VAE mid_attn to_qkv");
    gpu::check_cuda(cudaMemcpyAsync(mid_attn_.to_qkv.bias.data(), bqkv.data(),
                                    bqkv.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Flux2VAE mid_attn to_qkv bias");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE mid_attn");

    mid_attn_.to_out = load_c1(ap + ".proj_out");
    total_weight_bytes_ += mid_attn_.norm_w.bytes() +
                           mid_attn_.norm_b.bytes() +
                           mid_attn_.to_qkv.w_ohwi.bytes() +
                           mid_attn_.to_qkv.bias.bytes();
  }
  mid_res1_ = load_res("decoder.mid.block_2");

  // ComfyUI LDM decoder.up runs 3 -> 2 -> 1 -> 0 (3, 2, 1 have upsample.conv)
  for (int b = 0; b < 4; ++b) {
    const int ldm_idx = 3 - b;
    const std::string bp = "decoder.up." + std::to_string(ldm_idx);
    for (int r = 0; r < 3; ++r) {
      up_res_[static_cast<std::size_t>(b)][static_cast<std::size_t>(r)] =
          load_res(bp + ".block." + std::to_string(r));
    }
    if (b < 3) {
      up_conv_[static_cast<std::size_t>(b)] = load_c3(bp + ".upsample.conv");
    }
  }

  conv_norm_out_w_ =
      load_bf16_tensor(dev_, stream, st, "decoder.norm_out.weight");
  conv_norm_out_b_ =
      load_bf16_tensor(dev_, stream, st, "decoder.norm_out.bias");
  conv_out_ = load_c3("decoder.conv_out");
  out_ch_ = conv_out_.in_c;
  total_weight_bytes_ += conv_norm_out_w_.bytes() + conv_norm_out_b_.bytes();

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE weight load");
}

void Flux2VAE::run_resblock(cublasHandle_t blas, cudaStream_t stream,
                            const ResBlockWeights &rb, const __nv_bfloat16 *in,
                            __nv_bfloat16 *out, __nv_bfloat16 *tmp0,
                            __nv_bfloat16 *tmp1, float *gn_stats, int h,
                            int w) const {
  constexpr float GN_EPS = 1.0e-6F;
  const int pixels = h * w;
  const __nv_bfloat16 *shortcut_ptr = in;
  if (rb.has_shortcut) {
    gpu::bf16_linear(blas, stream, in, rb.shortcut.w_ohwi.data(),
                     rb.shortcut.bias.data(), tmp1, pixels, rb.shortcut.in_c,
                     rb.shortcut.out_c);
    shortcut_ptr = tmp1;
  }
  gpu::groupnorm32_nhwc_bf16(stream, in, rb.norm1_w.data(), rb.norm1_b.data(),
                             tmp0, gn_stats, pixels, rb.conv1.in_c, GN_EPS,
                             /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc_bf16(stream, tmp0, rb.conv1.w_ohwi.data(),
                            rb.conv1.bias.data(), nullptr, out, h, w,
                            rb.conv1.in_c, rb.conv1.out_c);

  gpu::groupnorm32_nhwc_bf16(stream, out, rb.norm2_w.data(), rb.norm2_b.data(),
                             tmp0, gn_stats, pixels, rb.conv2.in_c, GN_EPS,
                             /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc_bf16(stream, tmp0, rb.conv2.w_ohwi.data(),
                            rb.conv2.bias.data(), shortcut_ptr, out, h, w,
                            rb.conv2.in_c, rb.conv2.out_c);
}

void Flux2VAE::decode_tile(cublasHandle_t blas, cudaStream_t stream,
                           const __nv_bfloat16 *tile_in_nhwc, int th, int tw,
                           __nv_bfloat16 *buf_a, __nv_bfloat16 *buf_b,
                           __nv_bfloat16 *buf_c, __nv_bfloat16 *attn_scores,
                           float *gn_stats,
                           __nv_bfloat16 *tile_rgb_out) const {
  constexpr float GN_EPS = 1.0e-6F;
  int h = th;
  int w = tw;

  // conv_in: 32 -> mid_ch into buf_a
  const int c0 = up_res_[0][0].conv2.out_c; // 512 or 384
  const int c1 = up_res_[1][0].conv2.out_c; // 512 or 384
  const int c2 = up_res_[2][0].conv2.out_c; // 256 or 192
  const int c3 = up_res_[3][0].conv2.out_c; // 128 or 96
  gpu::conv2d_3x3_nhwc_bf16(stream, tile_in_nhwc, conv_in_.w_ohwi.data(),
                            conv_in_.bias.data(), nullptr, buf_a, h, w, 32,
                            mid_ch_);

  // mid_block: res0 -> attn -> res1
  run_resblock(blas, stream, mid_res0_, buf_a, buf_b, buf_c, nullptr, gn_stats,
               h, w);
  {
    const int pix = h * w;
    gpu::groupnorm32_nhwc_bf16(stream, buf_b, mid_attn_.norm_w.data(),
                               mid_attn_.norm_b.data(), buf_a, gn_stats, pix,
                               mid_ch_, GN_EPS, /*apply_silu=*/false);
    gpu::bf16_linear(blas, stream, buf_a, mid_attn_.to_qkv.w_ohwi.data(),
                     mid_attn_.to_qkv.bias.data(), buf_c, pix, mid_ch_,
                     3 * mid_ch_);
    gpu::wan_mid_attention_nhwc_bf16(blas, stream, buf_c, attn_scores, buf_a,
                                     pix, mid_ch_);
    gpu::bf16_linear(blas, stream, buf_a, mid_attn_.to_out.w_ohwi.data(),
                     mid_attn_.to_out.bias.data(), buf_c, pix, mid_ch_,
                     mid_ch_);
    gpu::residual_add_bf16(stream, buf_b, buf_c,
                           static_cast<std::size_t>(pix) * mid_ch_);
  }
  run_resblock(blas, stream, mid_res1_, buf_b, buf_a, buf_c, nullptr, gn_stats,
               h, w);

  // up_blocks.0 (1x) + upsample 2x
  run_resblock(blas, stream, up_res_[0][0], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[0][1], buf_b, buf_a, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[0][2], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc_bf16(stream, buf_b, buf_c, h, w, c0);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc_bf16(stream, buf_c, up_conv_[0].w_ohwi.data(),
                            up_conv_[0].bias.data(), nullptr, buf_a, h, w, c0,
                            c0);

  // up_blocks.1 (2x) + upsample 2x
  run_resblock(blas, stream, up_res_[1][0], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[1][1], buf_b, buf_a, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[1][2], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc_bf16(stream, buf_b, buf_c, h, w, c1);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc_bf16(stream, buf_c, up_conv_[1].w_ohwi.data(),
                            up_conv_[1].bias.data(), nullptr, buf_a, h, w, c1,
                            c1);

  // up_blocks.2 (4x, w/ shortcut) + upsample 2x
  run_resblock(blas, stream, up_res_[2][0], buf_a, buf_b, buf_c, attn_scores,
               gn_stats, h, w);
  run_resblock(blas, stream, up_res_[2][1], buf_b, buf_a, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[2][2], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc_bf16(stream, buf_b, buf_c, h, w, c2);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc_bf16(stream, buf_c, up_conv_[2].w_ohwi.data(),
                            up_conv_[2].bias.data(), nullptr, buf_a, h, w, c2,
                            c2);

  // up_blocks.3 (8x, w/ shortcut)
  run_resblock(blas, stream, up_res_[3][0], buf_a, buf_b, buf_c, attn_scores,
               gn_stats, h, w);
  run_resblock(blas, stream, up_res_[3][1], buf_b, buf_a, buf_c, nullptr, gn_stats, h, w);
  run_resblock(blas, stream, up_res_[3][2], buf_a, buf_b, buf_c, nullptr, gn_stats, h, w);

  // Head: GroupNorm32(c3) + SiLU -> Conv3x3(c3->3)
  gpu::groupnorm32_nhwc_bf16(stream, buf_b, conv_norm_out_w_.data(),
                             conv_norm_out_b_.data(), buf_a, gn_stats, h * w,
                             c3, GN_EPS, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc_bf16(stream, buf_a, conv_out_.w_ohwi.data(),
                            conv_out_.bias.data(), nullptr, tile_rgb_out, h, w,
                            c3, 3);
}

std::vector<std::uint8_t> Flux2VAE::decode_tiled_to_rgb_u8(
    cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
    int lat_h, int lat_w, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  gpu::DeviceGuard guard(dev_);
  // Unpatchified spatial grid (H/8, W/8)
  const int unp_h = lat_h * 2;
  const int unp_w = lat_w * 2;
  const int unp_pix = unp_h * unp_w;
  const int full_h = unp_h * 8;
  const int full_w = unp_w * 8;
  const int full_pix = full_h * full_w;

  // 1. BatchNorm denorm + 2x2 unpatchify -> post_quant_conv (32 -> 32)
  gpu::DeviceBuffer<__nv_bfloat16> z_nhwc(
      dev_, static_cast<std::size_t>(unp_pix) * 32U);
  gpu::DeviceBuffer<__nv_bfloat16> z_post(
      dev_, static_cast<std::size_t>(unp_pix) * 32U);
  gpu::flux2_bn_unpatchify_nchw_to_nhwc_bf16(
      stream, latent_nchw_f32, bn_mean_.data(), bn_var_.data(), bn_eps_,
      z_nhwc.data(), lat_h, lat_w);
  gpu::bf16_linear(blas, stream, z_nhwc.data(), post_quant_conv_.w_ohwi.data(),
                   post_quant_conv_.bias.data(), z_post.data(), unp_pix, 32,
                   32);

  // 2. Full-image FP32 RGB & weight accumulators
  gpu::DeviceBuffer<float> rgb_accum(dev_,
                                     static_cast<std::size_t>(full_pix) * 3U);
  gpu::DeviceBuffer<float> weight_accum(dev_,
                                        static_cast<std::size_t>(full_pix));
  gpu::check_cuda(
      cudaMemsetAsync(rgb_accum.data(), 0, rgb_accum.bytes(), stream),
      "Zero Flux2VAE rgb_accum");
  gpu::check_cuda(
      cudaMemsetAsync(weight_accum.data(), 0, weight_accum.bytes(), stream),
      "Zero Flux2VAE weight_accum");

  // 3. Per-tile reusable scratch buffers (sized dynamically for 512/256/128 or 384/192/96)
  const int max_th = std::min(tile_size, unp_h);
  const int max_tw = std::min(tile_size, unp_w);
  const std::size_t c2 = static_cast<std::size_t>(up_res_[2][0].conv2.out_c);
  const std::size_t c3 = static_cast<std::size_t>(up_res_[3][0].conv2.out_c);
  const std::size_t max_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * c2,
      static_cast<std::size_t>(max_th * 4) * (max_tw * 4) *
          static_cast<std::size_t>(mid_ch_));
  const std::size_t attn_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * max_tw) * (max_th * max_tw),
      static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * c3);

  gpu::DeviceBuffer<__nv_bfloat16> tile_in(
      dev_, static_cast<std::size_t>(max_th) * max_tw * 32U);
  gpu::DeviceBuffer<__nv_bfloat16> buf_a(dev_, max_elems);
  gpu::DeviceBuffer<__nv_bfloat16> buf_b(dev_, max_elems);
  gpu::DeviceBuffer<__nv_bfloat16> buf_c(dev_, max_elems);
  gpu::DeviceBuffer<__nv_bfloat16> attn_scores(dev_, attn_elems);
  gpu::DeviceBuffer<float> gn_stats(dev_, 64U);
  gpu::DeviceBuffer<__nv_bfloat16> tile_rgb(
      dev_, static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 3U);

  const auto y_starts = compute_tile_starts(unp_h, tile_size, overlap);
  const auto x_starts = compute_tile_starts(unp_w, tile_size, overlap);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const int ly0 = y_starts[yi];
    const int th = std::min(tile_size, unp_h - ly0);
    const int f_top = (yi > 0) ? (overlap * 8) : 0;
    const int f_bot = (yi + 1 < y_starts.size()) ? (overlap * 8) : 0;

    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      if (is_cancelled && is_cancelled()) {
        gpu::check_cuda(cudaStreamSynchronize(stream),
                        "Sync Flux2VAE before cancel");
        throw CancelledError("MDIT_CANCELLED: cancelled during VAE decode");
      }
      const int lx0 = x_starts[xi];
      const int tw = std::min(tile_size, unp_w - lx0);
      const int f_left = (xi > 0) ? (overlap * 8) : 0;
      const int f_right = (xi + 1 < x_starts.size()) ? (overlap * 8) : 0;

      const __nv_bfloat16 *src_tile =
          z_post.data() +
          (static_cast<std::size_t>(ly0) * unp_w + lx0) * 32U;
      gpu::check_cuda(
          cudaMemcpy2DAsync(tile_in.data(),
                            static_cast<std::size_t>(tw) * 32U *
                                sizeof(__nv_bfloat16),
                            src_tile,
                            static_cast<std::size_t>(unp_w) * 32U *
                                sizeof(__nv_bfloat16),
                            static_cast<std::size_t>(tw) * 32U *
                                sizeof(__nv_bfloat16),
                            static_cast<std::size_t>(th),
                            cudaMemcpyDeviceToDevice, stream),
          "Extract Flux2VAE latent tile");

      decode_tile(blas, stream, tile_in.data(), th, tw, buf_a.data(),
                  buf_b.data(), buf_c.data(), attn_scores.data(),
                  gn_stats.data(), tile_rgb.data());

      gpu::accumulate_rgb_tile_f32(stream, tile_rgb.data(), rgb_accum.data(),
                                   weight_accum.data(), full_h, full_w, ly0 * 8,
                                   lx0 * 8, th * 8, tw * 8, f_top, f_bot,
                                   f_left, f_right);
    }
  }

  gpu::DeviceBuffer<std::uint8_t> d_rgb(
      dev_, static_cast<std::size_t>(full_pix) * 3U);
  gpu::finalize_rgb_f32_to_u8(stream, rgb_accum.data(), weight_accum.data(),
                              d_rgb.data(), full_pix);

  std::vector<std::uint8_t> host_rgb(static_cast<std::size_t>(full_pix) * 3U);
  gpu::check_cuda(cudaMemcpyAsync(host_rgb.data(), d_rgb.data(),
                                  host_rgb.size(), cudaMemcpyDeviceToHost,
                                  stream),
                  "Download decoded RGB image");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE decode");
  return host_rgb;
}

} // namespace mdit::models
