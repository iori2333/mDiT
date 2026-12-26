#include "models/flux2_vae.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/runtime.hpp"
#include "cuda/vae_ops.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {
namespace {

template <typename HalfT>
const HalfT *as_half(const gpu::DeviceBuffer<std::uint16_t> &buf) noexcept {
  return reinterpret_cast<const HalfT *>(buf.data());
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
      host[i] = gpu::bf16_bits_to_float(src[i]);
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(bytes.data());
    for (std::size_t i = 0; i < count; ++i) {
      host[i] = gpu::f16_bits_to_float(src[i]);
    }
  } else {
    throw std::runtime_error("Flux2VAE: expected F32/BF16/F16 for " + key);
  }
  gpu::DeviceBuffer<float> d(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(d.data(), host.data(),
                                  count * sizeof(float), cudaMemcpyHostToDevice,
                                  stream),
                  "Upload Flux2VAE F32 tensor " + key);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE F32 " + key);
  return d;
}

gpu::DeviceBuffer<std::uint16_t>
load_conv3x3_ohwi_half(DeviceId dev, cudaStream_t stream,
                       const SafeTensorsFile &st, const std::string &wkey,
                       gpu::HalfDType dtype, int &out_c_out, int &in_c_out) {
  const TensorMeta &tm = st.meta(wkey);
  if (tm.shape.size() != 4 || tm.shape[2] != 3 || tm.shape[3] != 3) {
    throw std::runtime_error("Flux2VAE expected 4D 3x3 conv weight for " + wkey);
  }
  const int out_c = static_cast<int>(tm.shape[0]);
  const int in_c = static_cast<int>(tm.shape[1]);
  out_c_out = out_c;
  in_c_out = in_c;

  const auto src = read_tensor_as_half_u16(st, wkey, dtype);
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
  gpu::DeviceBuffer<std::uint16_t> out(dev, ohwi.size());
  gpu::check_cuda(cudaMemcpyAsync(out.data(), ohwi.data(),
                                  ohwi.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload Flux2VAE conv3x3 " + wkey);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE conv3x3 " + wkey);
  return out;
}

// Evenly distribute the minimal number of tiles covering [0, total) with at
// least `overlap` units between adjacent tiles. This maximizes feather width
// across every seam without adding extra tiles (important for spatial
// GroupNorm32 VAEs such as FLUX.2 at 2K/4K).
std::vector<int> compute_tile_starts(int total, int tile_size, int overlap) {
  if (total <= tile_size) {
    return {0};
  }
  const int max_stride = std::max(1, tile_size - overlap);
  const int span = total - tile_size;
  const int intervals = (span + max_stride - 1) / max_stride;
  std::vector<int> starts;
  starts.reserve(static_cast<std::size_t>(intervals + 1));
  for (int i = 0; i <= intervals; ++i) {
    const int pos = (i == intervals) ? span : (span * i) / intervals;
    if (starts.empty() || pos > starts.back()) {
      starts.push_back(pos);
    }
  }
  return starts;
}

} // namespace

Flux2VAE::Flux2VAE(DeviceId dev, cudaStream_t stream,
                   const std::string &safetensors_path, float bn_eps,
                   std::optional<gpu::HalfDType> dtype_override,
                   bool load_encoder)
    : dev_(dev),
      dtype_(dtype_override.value_or(
          gpu::arch_precision_policy(gpu::query_device_arch(dev))
              .vae_half_dtype)),
      has_encoder_(load_encoder),
      bn_eps_(bn_eps) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  auto load_c3 = [&](const std::string &base) -> Conv2dWeights {
    Conv2dWeights c;
    c.w_ohwi = load_conv3x3_ohwi_half(dev_, stream, st, base + ".weight",
                                      dtype_, c.out_c, c.in_c);
    c.bias = load_half_tensor_u16(dev_, stream, st, base + ".bias", dtype_);
    total_weight_bytes_ += c.w_ohwi.bytes() + c.bias.bytes();
    return c;
  };
  auto load_c1 = [&](const std::string &base) -> Conv2dWeights {
    Conv2dWeights c;
    const TensorMeta &tm = st.meta(base + ".weight");
    c.out_c = static_cast<int>(tm.shape[0]);
    c.in_c = static_cast<int>(tm.shape[1]);
    c.w_ohwi = load_half_tensor_u16(dev_, stream, st, base + ".weight", dtype_);
    c.bias = load_half_tensor_u16(dev_, stream, st, base + ".bias", dtype_);
    total_weight_bytes_ += c.w_ohwi.bytes() + c.bias.bytes();
    return c;
  };
  auto load_res = [&](const std::string &base) -> ResBlockWeights {
    ResBlockWeights rb;
    rb.norm1_w =
        load_half_tensor_u16(dev_, stream, st, base + ".norm1.weight", dtype_);
    rb.norm1_b =
        load_half_tensor_u16(dev_, stream, st, base + ".norm1.bias", dtype_);
    rb.conv1 = load_c3(base + ".conv1");
    rb.norm2_w =
        load_half_tensor_u16(dev_, stream, st, base + ".norm2.weight", dtype_);
    rb.norm2_b =
        load_half_tensor_u16(dev_, stream, st, base + ".norm2.bias", dtype_);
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

  auto load_mid_attn = [&](const std::string &ap, int ch) -> MidAttnWeights {
    MidAttnWeights attn;
    attn.norm_w =
        load_half_tensor_u16(dev_, stream, st, ap + ".norm.weight", dtype_);
    attn.norm_b =
        load_half_tensor_u16(dev_, stream, st, ap + ".norm.bias", dtype_);
    auto wq = read_tensor_as_half_u16(st, ap + ".q.weight", dtype_);
    auto wk = read_tensor_as_half_u16(st, ap + ".k.weight", dtype_);
    auto wv = read_tensor_as_half_u16(st, ap + ".v.weight", dtype_);
    std::vector<std::uint16_t> wqkv;
    wqkv.reserve(wq.size() + wk.size() + wv.size());
    wqkv.insert(wqkv.end(), wq.begin(), wq.end());
    wqkv.insert(wqkv.end(), wk.begin(), wk.end());
    wqkv.insert(wqkv.end(), wv.begin(), wv.end());

    auto bq = read_tensor_as_half_u16(st, ap + ".q.bias", dtype_);
    auto bk = read_tensor_as_half_u16(st, ap + ".k.bias", dtype_);
    auto bv = read_tensor_as_half_u16(st, ap + ".v.bias", dtype_);
    std::vector<std::uint16_t> bqkv;
    bqkv.reserve(bq.size() + bk.size() + bv.size());
    bqkv.insert(bqkv.end(), bq.begin(), bq.end());
    bqkv.insert(bqkv.end(), bk.begin(), bk.end());
    bqkv.insert(bqkv.end(), bv.begin(), bv.end());

    attn.to_qkv.in_c = ch;
    attn.to_qkv.out_c = 3 * ch;
    attn.to_qkv.w_ohwi = gpu::DeviceBuffer<std::uint16_t>(dev_, wqkv.size());
    attn.to_qkv.bias = gpu::DeviceBuffer<std::uint16_t>(dev_, bqkv.size());
    gpu::check_cuda(cudaMemcpyAsync(attn.to_qkv.w_ohwi.data(), wqkv.data(),
                                    wqkv.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Flux2VAE mid_attn to_qkv");
    gpu::check_cuda(cudaMemcpyAsync(attn.to_qkv.bias.data(), bqkv.data(),
                                    bqkv.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload Flux2VAE mid_attn to_qkv bias");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE mid_attn");

    attn.to_out = load_c1(ap + ".proj_out");
    total_weight_bytes_ += attn.norm_w.bytes() + attn.norm_b.bytes() +
                           attn.to_qkv.w_ohwi.bytes() +
                           attn.to_qkv.bias.bytes();
    return attn;
  };

  mid_res0_ = load_res("decoder.mid.block_1");
  mid_attn_ = load_mid_attn("decoder.mid.attn_1", mid_ch_);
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
      load_half_tensor_u16(dev_, stream, st, "decoder.norm_out.weight", dtype_);
  conv_norm_out_b_ =
      load_half_tensor_u16(dev_, stream, st, "decoder.norm_out.bias", dtype_);
  conv_out_ = load_c3("decoder.conv_out");
  out_ch_ = conv_out_.in_c;
  total_weight_bytes_ += conv_norm_out_w_.bytes() + conv_norm_out_b_.bytes();

  if (load_encoder) {
    if (!st.has("encoder.conv_in.weight")) {
      throw std::runtime_error(
          "Flux2VAE checkpoint does not contain encoder weights (use full "
          "flux2_vae_full.safetensors for I2I): " +
          safetensors_path);
    }
    enc_conv_in_ = load_c3("encoder.conv_in");
    for (int b = 0; b < 4; ++b) {
      const std::string bp = "encoder.down." + std::to_string(b);
      for (int r = 0; r < 2; ++r) {
        enc_down_res_[static_cast<std::size_t>(b)][static_cast<std::size_t>(r)] =
            load_res(bp + ".block." + std::to_string(r));
      }
      if (b < 3) {
        enc_down_conv_[static_cast<std::size_t>(b)] =
            load_c3(bp + ".downsample.conv");
      }
    }
    enc_mid_ch_ = enc_down_res_[3][1].conv2.out_c;
    enc_mid_res0_ = load_res("encoder.mid.block_1");
    enc_mid_attn_ = load_mid_attn("encoder.mid.attn_1", enc_mid_ch_);
    enc_mid_res1_ = load_res("encoder.mid.block_2");
    enc_norm_out_w_ =
        load_half_tensor_u16(dev_, stream, st, "encoder.norm_out.weight", dtype_);
    enc_norm_out_b_ =
        load_half_tensor_u16(dev_, stream, st, "encoder.norm_out.bias", dtype_);
    enc_conv_out_ = load_c3("encoder.conv_out");
    quant_conv_ = load_c1("encoder.quant_conv");
    total_weight_bytes_ += enc_norm_out_w_.bytes() + enc_norm_out_b_.bytes();
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE weight load");
}

template <typename HalfT>
void Flux2VAE::run_resblock(cublasHandle_t blas, cudaStream_t stream,
                            const ResBlockWeights &rb, const HalfT *in,
                            HalfT *out, HalfT *tmp0, HalfT *tmp1,
                            float *gn_stats, int h, int w) const {
  constexpr float GN_EPS = 1.0e-6F;
  const int pixels = h * w;
  const HalfT *shortcut_ptr = in;
  if (rb.has_shortcut) {
    gpu::vae_linear_nhwc<HalfT>(blas, stream, in,
                                as_half<HalfT>(rb.shortcut.w_ohwi),
                                as_half<HalfT>(rb.shortcut.bias), tmp1, pixels,
                                rb.shortcut.in_c, rb.shortcut.out_c);
    shortcut_ptr = tmp1;
  }
  gpu::groupnorm32_nhwc<HalfT>(stream, in, as_half<HalfT>(rb.norm1_w),
                               as_half<HalfT>(rb.norm1_b), tmp0, gn_stats,
                               pixels, rb.conv1.in_c, GN_EPS,
                               /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tmp0, as_half<HalfT>(rb.conv1.w_ohwi),
                              as_half<HalfT>(rb.conv1.bias), nullptr, out, h, w,
                              rb.conv1.in_c, rb.conv1.out_c);

  gpu::groupnorm32_nhwc<HalfT>(stream, out, as_half<HalfT>(rb.norm2_w),
                               as_half<HalfT>(rb.norm2_b), tmp0, gn_stats,
                               pixels, rb.conv2.in_c, GN_EPS,
                               /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tmp0, as_half<HalfT>(rb.conv2.w_ohwi),
                              as_half<HalfT>(rb.conv2.bias), shortcut_ptr, out,
                              h, w, rb.conv2.in_c, rb.conv2.out_c);
}

template <typename HalfT>
void Flux2VAE::decode_tile(cublasHandle_t blas, cudaStream_t stream,
                           const HalfT *tile_in_nhwc, int th, int tw,
                           HalfT *buf_a, HalfT *buf_b, HalfT *buf_c,
                           HalfT *attn_scores, float *gn_stats,
                           HalfT *tile_rgb_out) const {
  constexpr float GN_EPS = 1.0e-6F;
  int h = th;
  int w = tw;

  const int c0 = up_res_[0][0].conv2.out_c; // 512 or 384
  const int c1 = up_res_[1][0].conv2.out_c; // 512 or 384
  const int c2 = up_res_[2][0].conv2.out_c; // 256 or 192
  const int c3 = up_res_[3][0].conv2.out_c; // 128 or 96
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tile_in_nhwc,
                              as_half<HalfT>(conv_in_.w_ohwi),
                              as_half<HalfT>(conv_in_.bias), nullptr, buf_a, h,
                              w, 32, mid_ch_);

  // mid_block: res0 -> attn -> res1
  run_resblock<HalfT>(blas, stream, mid_res0_, buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  {
    const int pix = h * w;
    gpu::groupnorm32_nhwc<HalfT>(
        stream, buf_b, as_half<HalfT>(mid_attn_.norm_w),
        as_half<HalfT>(mid_attn_.norm_b), buf_a, gn_stats, pix, mid_ch_, GN_EPS,
        /*apply_silu=*/false);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_a,
                                as_half<HalfT>(mid_attn_.to_qkv.w_ohwi),
                                as_half<HalfT>(mid_attn_.to_qkv.bias), buf_c,
                                pix, mid_ch_, 3 * mid_ch_);
    gpu::wan_mid_attention_nhwc<HalfT>(blas, stream, buf_c, attn_scores, buf_a,
                                       pix, mid_ch_);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_a,
                                as_half<HalfT>(mid_attn_.to_out.w_ohwi),
                                as_half<HalfT>(mid_attn_.to_out.bias), buf_c,
                                pix, mid_ch_, mid_ch_);
    gpu::vae_residual_add<HalfT>(stream, buf_b, buf_c,
                                 static_cast<std::size_t>(pix) * mid_ch_);
  }
  run_resblock<HalfT>(blas, stream, mid_res1_, buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);

  // up_blocks.0 (1x) + upsample 2x
  run_resblock<HalfT>(blas, stream, up_res_[0][0], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[0][1], buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[0][2], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, c0);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[0].w_ohwi),
                              as_half<HalfT>(up_conv_[0].bias), nullptr, buf_a,
                              h, w, c0, c0);

  // up_blocks.1 (2x) + upsample 2x
  run_resblock<HalfT>(blas, stream, up_res_[1][0], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[1][1], buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[1][2], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, c1);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[1].w_ohwi),
                              as_half<HalfT>(up_conv_[1].bias), nullptr, buf_a,
                              h, w, c1, c1);

  // up_blocks.2 (4x, w/ shortcut) + upsample 2x
  run_resblock<HalfT>(blas, stream, up_res_[2][0], buf_a, buf_b, buf_c,
                      attn_scores, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[2][1], buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[2][2], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, c2);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[2].w_ohwi),
                              as_half<HalfT>(up_conv_[2].bias), nullptr, buf_a,
                              h, w, c2, c2);

  // up_blocks.3 (8x, w/ shortcut)
  run_resblock<HalfT>(blas, stream, up_res_[3][0], buf_a, buf_b, buf_c,
                      attn_scores, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[3][1], buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[3][2], buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);

  // Head: GroupNorm32(c3) + SiLU -> Conv3x3(c3->3)
  gpu::groupnorm32_nhwc<HalfT>(stream, buf_b, as_half<HalfT>(conv_norm_out_w_),
                               as_half<HalfT>(conv_norm_out_b_), buf_a,
                               gn_stats, h * w, c3, GN_EPS,
                               /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_a, as_half<HalfT>(conv_out_.w_ohwi),
                              as_half<HalfT>(conv_out_.bias), nullptr,
                              tile_rgb_out, h, w, c3, 3);
}

template <typename HalfT>
std::vector<std::uint8_t> Flux2VAE::decode_tiled_impl(
    cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
    int lat_h, int lat_w, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  gpu::DeviceGuard guard(dev_);
  const int unp_h = lat_h * 2;
  const int unp_w = lat_w * 2;
  const int unp_pix = unp_h * unp_w;
  const int full_h = unp_h * 8;
  const int full_w = unp_w * 8;
  const int full_pix = full_h * full_w;

  // 1. BatchNorm denorm + 2x2 unpatchify -> post_quant_conv (32 -> 32)
  gpu::DeviceBuffer<HalfT> z_nhwc(dev_,
                                  static_cast<std::size_t>(unp_pix) * 32U);
  gpu::DeviceBuffer<HalfT> z_post(dev_,
                                  static_cast<std::size_t>(unp_pix) * 32U);
  gpu::flux2_bn_unpatchify_nchw_to_nhwc<HalfT>(
      stream, latent_nchw_f32, bn_mean_.data(), bn_var_.data(), bn_eps_,
      z_nhwc.data(), lat_h, lat_w);
  gpu::vae_linear_nhwc<HalfT>(blas, stream, z_nhwc.data(),
                              as_half<HalfT>(post_quant_conv_.w_ohwi),
                              as_half<HalfT>(post_quant_conv_.bias),
                              z_post.data(), unp_pix, 32, 32);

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

  // 3. Per-tile reusable scratch buffers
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

  gpu::DeviceBuffer<HalfT> tile_in(dev_,
                                   static_cast<std::size_t>(max_th) * max_tw *
                                       32U);
  gpu::DeviceBuffer<HalfT> buf_a(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_b(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_c(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> attn_scores(dev_, attn_elems);
  gpu::DeviceBuffer<float> gn_stats(dev_, 64U);
  gpu::DeviceBuffer<HalfT> tile_rgb(
      dev_, static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 3U);

  const auto y_starts = compute_tile_starts(unp_h, tile_size, overlap);
  const auto x_starts = compute_tile_starts(unp_w, tile_size, overlap);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const int ly0 = y_starts[yi];
    const int th = std::min(tile_size, unp_h - ly0);
    const int ov_top =
        (yi > 0) ? std::max(0, y_starts[yi - 1] + tile_size - ly0) : 0;
    const int ov_bot = (yi + 1 < y_starts.size())
                           ? std::max(0, ly0 + th - y_starts[yi + 1])
                           : 0;
    const int f_top = ov_top * 8;
    const int f_bot = ov_bot * 8;

    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      if (is_cancelled && is_cancelled()) {
        gpu::check_cuda(cudaStreamSynchronize(stream),
                        "Sync Flux2VAE before cancel");
        throw CancelledError("MDIT_CANCELLED: cancelled during VAE decode");
      }
      const int lx0 = x_starts[xi];
      const int tw = std::min(tile_size, unp_w - lx0);
      const int ov_left =
          (xi > 0) ? std::max(0, x_starts[xi - 1] + tile_size - lx0) : 0;
      const int ov_right = (xi + 1 < x_starts.size())
                               ? std::max(0, lx0 + tw - x_starts[xi + 1])
                               : 0;
      const int f_left = ov_left * 8;
      const int f_right = ov_right * 8;

      const HalfT *src_tile =
          z_post.data() +
          (static_cast<std::size_t>(ly0) * unp_w + lx0) * 32U;
      gpu::check_cuda(
          cudaMemcpy2DAsync(
              tile_in.data(),
              static_cast<std::size_t>(tw) * 32U * sizeof(HalfT), src_tile,
              static_cast<std::size_t>(unp_w) * 32U * sizeof(HalfT),
              static_cast<std::size_t>(tw) * 32U * sizeof(HalfT),
              static_cast<std::size_t>(th), cudaMemcpyDeviceToDevice, stream),
          "Extract Flux2VAE latent tile");

      decode_tile<HalfT>(blas, stream, tile_in.data(), th, tw, buf_a.data(),
                         buf_b.data(), buf_c.data(), attn_scores.data(),
                         gn_stats.data(), tile_rgb.data());

      gpu::accumulate_rgb_tile_f32<HalfT>(
          stream, tile_rgb.data(), rgb_accum.data(), weight_accum.data(),
          full_h, full_w, ly0 * 8, lx0 * 8, th * 8, tw * 8, f_top, f_bot,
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

std::vector<std::uint8_t> Flux2VAE::decode_tiled_to_rgb_u8(
    cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
    int lat_h, int lat_w, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  return gpu::dispatch_half_dtype(
      dtype_, [&]<typename HalfT>() -> std::vector<std::uint8_t> {
        return decode_tiled_impl<HalfT>(blas, stream, latent_nchw_f32, lat_h,
                                        lat_w, tile_size, overlap,
                                        is_cancelled);
      });
}

template <typename HalfT>
void Flux2VAE::encode_tile(cublasHandle_t blas, cudaStream_t stream,
                           const HalfT *tile_rgb_nhwc, int th, int tw,
                           HalfT *buf_a, HalfT *buf_b, HalfT *buf_c,
                           HalfT *attn_scores, float *gn_stats,
                           HalfT *tile_mu_out) const {
  constexpr float GN_EPS = 1.0e-6F;
  int h = th * 8;
  int w = tw * 8;

  const int c0 = enc_down_res_[0][0].conv2.out_c; // 128
  const int c1 = enc_down_res_[1][0].conv2.out_c; // 256
  const int c2 = enc_down_res_[2][0].conv2.out_c; // 512

  // encoder.conv_in: 3 -> c0
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tile_rgb_nhwc,
                              as_half<HalfT>(enc_conv_in_.w_ohwi),
                              as_half<HalfT>(enc_conv_in_.bias), nullptr, buf_a,
                              h, w, 3, c0);

  // down.0 (8x): c0 -> c0 + stride-2 asym downsample -> (4*th, 4*tw)
  run_resblock<HalfT>(blas, stream, enc_down_res_[0][0], buf_a, buf_b, buf_c,
                      nullptr, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[0][1], buf_b, buf_a, buf_c,
                      nullptr, gn_stats, h, w);
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_down_conv_[0].w_ohwi),
      as_half<HalfT>(enc_down_conv_[0].bias), buf_b, h, w, c0, c0);
  h >>= 1;
  w >>= 1;

  // down.1 (4x): c0 -> c1 (w/ shortcut) -> c1 + stride-2 asym -> (2*th, 2*tw)
  run_resblock<HalfT>(blas, stream, enc_down_res_[1][0], buf_b, buf_a, buf_c,
                      attn_scores, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[1][1], buf_a, buf_b, buf_c,
                      nullptr, gn_stats, h, w);
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_b, as_half<HalfT>(enc_down_conv_[1].w_ohwi),
      as_half<HalfT>(enc_down_conv_[1].bias), buf_a, h, w, c1, c1);
  h >>= 1;
  w >>= 1;

  // down.2 (2x): c1 -> c2 (w/ shortcut) -> c2 + stride-2 asym -> (th, tw)
  run_resblock<HalfT>(blas, stream, enc_down_res_[2][0], buf_a, buf_b, buf_c,
                      attn_scores, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[2][1], buf_b, buf_a, buf_c,
                      nullptr, gn_stats, h, w);
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_down_conv_[2].w_ohwi),
      as_half<HalfT>(enc_down_conv_[2].bias), buf_b, h, w, c2, c2);
  h >>= 1;
  w >>= 1;

  // down.3 (1x): c2 -> enc_mid_ch -> enc_mid_ch
  run_resblock<HalfT>(blas, stream, enc_down_res_[3][0], buf_b, buf_a, buf_c,
                      nullptr, gn_stats, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[3][1], buf_a, buf_b, buf_c,
                      nullptr, gn_stats, h, w);

  // mid: block_1 -> attn_1 -> block_2
  run_resblock<HalfT>(blas, stream, enc_mid_res0_, buf_b, buf_a, buf_c, nullptr,
                      gn_stats, h, w);
  {
    const int pix = h * w;
    gpu::groupnorm32_nhwc<HalfT>(
        stream, buf_a, as_half<HalfT>(enc_mid_attn_.norm_w),
        as_half<HalfT>(enc_mid_attn_.norm_b), buf_b, gn_stats, pix, enc_mid_ch_,
        GN_EPS, /*apply_silu=*/false);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_b,
                                as_half<HalfT>(enc_mid_attn_.to_qkv.w_ohwi),
                                as_half<HalfT>(enc_mid_attn_.to_qkv.bias),
                                buf_c, pix, enc_mid_ch_, 3 * enc_mid_ch_);
    gpu::wan_mid_attention_nhwc<HalfT>(blas, stream, buf_c, attn_scores, buf_b,
                                       pix, enc_mid_ch_);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_b,
                                as_half<HalfT>(enc_mid_attn_.to_out.w_ohwi),
                                as_half<HalfT>(enc_mid_attn_.to_out.bias),
                                buf_c, pix, enc_mid_ch_, enc_mid_ch_);
    gpu::vae_residual_add<HalfT>(stream, buf_a, buf_c,
                                 static_cast<std::size_t>(pix) * enc_mid_ch_);
  }
  run_resblock<HalfT>(blas, stream, enc_mid_res1_, buf_a, buf_b, buf_c, nullptr,
                      gn_stats, h, w);

  // Head: GroupNorm32(enc_mid_ch) + SiLU -> conv_out(enc_mid_ch->64) -> quant_conv(64->64)
  gpu::groupnorm32_nhwc<HalfT>(
      stream, buf_b, as_half<HalfT>(enc_norm_out_w_),
      as_half<HalfT>(enc_norm_out_b_), buf_a, gn_stats, h * w, enc_mid_ch_,
      GN_EPS, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_conv_out_.w_ohwi),
      as_half<HalfT>(enc_conv_out_.bias), nullptr, buf_c, h, w, enc_mid_ch_,
      64);
  gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_c,
                              as_half<HalfT>(quant_conv_.w_ohwi),
                              as_half<HalfT>(quant_conv_.bias), tile_mu_out,
                              h * w, 64, 64);
}

template <typename HalfT>
gpu::DeviceBuffer<float> Flux2VAE::encode_tiled_impl(
    cublasHandle_t blas, cudaStream_t stream, const std::uint8_t *host_rgb_u8,
    int height, int width, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  if (!has_encoder_) {
    throw std::runtime_error(
        "Flux2VAE was constructed with load_encoder=false");
  }
  if (height <= 0 || width <= 0 || (height % 16) != 0 || (width % 16) != 0) {
    throw std::invalid_argument(
        "Flux2VAE::encode requires positive height and width divisible by 16");
  }
  gpu::DeviceGuard guard(dev_);
  const int unp_h = height / 8;
  const int unp_w = width / 8;
  const int unp_pix = unp_h * unp_w;
  const int lat_h = height / 16;
  const int lat_w = width / 16;

  // 1. Upload full RGB uint8 image once.
  const std::size_t rgb_bytes =
      static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3U;
  gpu::DeviceBuffer<std::uint8_t> d_rgb(dev_, rgb_bytes);
  gpu::check_cuda(cudaMemcpyAsync(d_rgb.data(), host_rgb_u8, rgb_bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "Upload input RGB for Flux2VAE encode");

  // 2. Allocate unpatchified [32, H/8, W/8] FP32 accumulators.
  gpu::DeviceBuffer<float> unp_accum(dev_,
                                     static_cast<std::size_t>(unp_pix) * 32U);
  gpu::DeviceBuffer<float> weight_accum(dev_,
                                        static_cast<std::size_t>(unp_pix));
  gpu::check_cuda(
      cudaMemsetAsync(unp_accum.data(), 0, unp_accum.bytes(), stream),
      "Zero Flux2VAE encode unp_accum");
  gpu::check_cuda(
      cudaMemsetAsync(weight_accum.data(), 0, weight_accum.bytes(), stream),
      "Zero Flux2VAE encode weight_accum");

  // 3. Per-tile reusable scratch buffers.
  const int max_th = std::min(tile_size, unp_h);
  const int max_tw = std::min(tile_size, unp_w);
  const std::size_t c0 = static_cast<std::size_t>(enc_down_res_[0][0].conv2.out_c);
  const std::size_t c1 = static_cast<std::size_t>(enc_down_res_[1][0].conv2.out_c);
  const std::size_t max_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * c0,
      static_cast<std::size_t>(max_th) * max_tw *
          static_cast<std::size_t>(3 * enc_mid_ch_));
  const std::size_t attn_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * max_tw) * (max_th * max_tw),
      static_cast<std::size_t>(max_th * 4) * (max_tw * 4) * c1);

  gpu::DeviceBuffer<HalfT> tile_rgb(
      dev_, static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 3U);
  gpu::DeviceBuffer<HalfT> buf_a(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_b(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_c(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> attn_scores(dev_, attn_elems);
  gpu::DeviceBuffer<float> gn_stats(dev_, 64U);
  gpu::DeviceBuffer<HalfT> tile_mu(
      dev_, static_cast<std::size_t>(max_th) * max_tw * 64U);

  const auto y_starts = compute_tile_starts(unp_h, tile_size, overlap);
  const auto x_starts = compute_tile_starts(unp_w, tile_size, overlap);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const int ly0 = y_starts[yi];
    const int th = std::min(tile_size, unp_h - ly0);
    const int f_top =
        (yi > 0) ? std::max(0, y_starts[yi - 1] + tile_size - ly0) : 0;
    const int f_bot = (yi + 1 < y_starts.size())
                          ? std::max(0, ly0 + th - y_starts[yi + 1])
                          : 0;

    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      if (is_cancelled && is_cancelled()) {
        gpu::check_cuda(cudaStreamSynchronize(stream),
                        "Sync Flux2VAE encode before cancel");
        throw CancelledError("MDIT_CANCELLED: cancelled during VAE encode");
      }
      const int lx0 = x_starts[xi];
      const int tw = std::min(tile_size, unp_w - lx0);
      const int f_left =
          (xi > 0) ? std::max(0, x_starts[xi - 1] + tile_size - lx0) : 0;
      const int f_right = (xi + 1 < x_starts.size())
                              ? std::max(0, lx0 + tw - x_starts[xi + 1])
                              : 0;

      gpu::rgb_u8_tile_to_nhwc_half<HalfT>(stream, d_rgb.data(),
                                           tile_rgb.data(), height, width,
                                           ly0 * 8, lx0 * 8, th * 8, tw * 8);
      encode_tile<HalfT>(blas, stream, tile_rgb.data(), th, tw, buf_a.data(),
                         buf_b.data(), buf_c.data(), attn_scores.data(),
                         gn_stats.data(), tile_mu.data());
      gpu::accumulate_latent_tile_f32<HalfT>(
          stream, tile_mu.data(), 64, 32, unp_accum.data(), weight_accum.data(),
          unp_h, unp_w, ly0, lx0, th, tw, f_top, f_bot, f_left, f_right);
    }
  }

  // 4. Finalize + 2x2 patchify + BatchNorm normalize -> [128, H/16, W/16] FP32.
  gpu::DeviceBuffer<float> latent_out(
      dev_, static_cast<std::size_t>(lat_h) * lat_w * 128U);
  gpu::finalize_flux2_latent_f32(stream, unp_accum.data(), weight_accum.data(),
                                 bn_mean_.data(), bn_var_.data(), bn_eps_,
                                 latent_out.data(), lat_h, lat_w);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Flux2VAE encode");
  return latent_out;
}

gpu::DeviceBuffer<float> Flux2VAE::encode_tiled_from_rgb_u8(
    cublasHandle_t blas, cudaStream_t stream, const std::uint8_t *host_rgb_u8,
    int height, int width, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  return gpu::dispatch_half_dtype(
      dtype_, [&]<typename HalfT>() -> gpu::DeviceBuffer<float> {
        return encode_tiled_impl<HalfT>(blas, stream, host_rgb_u8, height,
                                        width, tile_size, overlap,
                                        is_cancelled);
      });
}

} // namespace mdit::models
