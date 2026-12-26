#include "models/wan_vae.hpp"
#include "cuda/arch_dispatch.hpp"
#include "cuda/runtime.hpp"
#include "cuda/vae_ops.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace mdit::models {
namespace {

template <typename HalfT>
const HalfT *as_half(const gpu::DeviceBuffer<std::uint16_t> &buf) noexcept {
  return reinterpret_cast<const HalfT *>(buf.data());
}

// Fold 3D CausalConv3d [out_c, in_c, 3, 3, 3] (taking t=2 slice for T=1) or
// 2D Conv [out_c, in_c, 3, 3] into NHWC Implicit-GEMM layout [out_c, 9, in_c]
// encoded as `dtype` (BF16 or FP16).
gpu::DeviceBuffer<std::uint16_t>
load_conv3x3_ohwi_half(DeviceId dev, cudaStream_t stream,
                       const SafeTensorsFile &st, const std::string &wkey,
                       gpu::HalfDType dtype, int &out_c_out, int &in_c_out) {
  const TensorMeta &tm = st.meta(wkey);
  const int out_c = static_cast<int>(tm.shape[0]);
  const int in_c = static_cast<int>(tm.shape[1]);
  out_c_out = out_c;
  in_c_out = in_c;

  const auto src = read_tensor_as_half_u16(st, wkey, dtype);
  std::vector<std::uint16_t> ohwi(
      static_cast<std::size_t>(out_c) * 9U * static_cast<std::size_t>(in_c));

  if (tm.shape.size() == 5) {
    // [out_c, in_c, kt=3, kh=3, kw=3] -> take t = kt - 1 (causal_zero for T=1)
    const int kt = static_cast<int>(tm.shape[2]);
    const int t_slice = kt - 1;
    for (int oc = 0; oc < out_c; ++oc) {
      for (int ic = 0; ic < in_c; ++ic) {
        const std::size_t src_base =
            ((static_cast<std::size_t>(oc) * in_c + ic) * kt + t_slice) * 9U;
        for (int tap = 0; tap < 9; ++tap) {
          ohwi[(static_cast<std::size_t>(oc) * 9U + tap) * in_c + ic] =
              src[src_base + tap];
        }
      }
    }
  } else if (tm.shape.size() == 4) {
    // [out_c, in_c, 3, 3]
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
  } else {
    throw std::runtime_error("Unexpected Conv3x3 rank for " + wkey);
  }

  gpu::DeviceBuffer<std::uint16_t> out(dev, ohwi.size());
  gpu::check_cuda(cudaMemcpyAsync(out.data(), ohwi.data(),
                                  ohwi.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload VAE conv3x3 " + wkey);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync VAE conv3x3 " + wkey);
  return out;
}

// Load 1x1 Conv weight [out_c, in_c, 1, 1(, 1)] as [out_c, in_c] Half.
gpu::DeviceBuffer<std::uint16_t>
load_conv1x1_half(DeviceId dev, cudaStream_t stream, const SafeTensorsFile &st,
                  const std::string &wkey, gpu::HalfDType dtype, int &out_c_out,
                  int &in_c_out) {
  const TensorMeta &tm = st.meta(wkey);
  out_c_out = static_cast<int>(tm.shape[0]);
  in_c_out = static_cast<int>(tm.shape[1]);
  return load_half_tensor_u16(dev, stream, st, wkey, dtype);
}

// Evenly distribute the minimal number of tiles covering [0, total) with at
// least `overlap` units between adjacent tiles so feather widths are uniform
// and maximized without extra tile evaluations.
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

Wan21VAE::Wan21VAE(DeviceId dev, cudaStream_t stream,
                   const std::string &safetensors_path,
                   std::optional<gpu::HalfDType> dtype_override,
                   bool load_encoder)
    : dev_(dev),
      dtype_(dtype_override.value_or(
          gpu::arch_precision_policy(gpu::query_device_arch(dev))
              .vae_half_dtype)),
      has_encoder_(load_encoder) {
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
    c.w_ohwi = load_conv1x1_half(dev_, stream, st, base + ".weight", dtype_,
                                 c.out_c, c.in_c);
    c.bias = load_half_tensor_u16(dev_, stream, st, base + ".bias", dtype_);
    total_weight_bytes_ += c.w_ohwi.bytes() + c.bias.bytes();
    return c;
  };
  auto load_res = [&](const std::string &base) -> ResBlockWeights {
    ResBlockWeights rb;
    rb.gamma0 = load_half_tensor_u16(dev_, stream, st,
                                     base + ".residual.0.gamma", dtype_);
    rb.conv0 = load_c3(base + ".residual.2");
    rb.gamma1 = load_half_tensor_u16(dev_, stream, st,
                                     base + ".residual.3.gamma", dtype_);
    rb.conv1 = load_c3(base + ".residual.6");
    total_weight_bytes_ += rb.gamma0.bytes() + rb.gamma1.bytes();
    if (st.has(base + ".shortcut.weight")) {
      rb.has_shortcut = true;
      rb.shortcut = load_c1(base + ".shortcut");
    }
    return rb;
  };

  conv2_ = load_c1("conv2");
  decoder_conv1_ = load_c3("decoder.conv1");
  mid0_ = load_res("decoder.middle.0");
  mid1_.gamma = load_half_tensor_u16(dev_, stream, st,
                                     "decoder.middle.1.norm.gamma", dtype_);
  mid1_.to_qkv = load_c1("decoder.middle.1.to_qkv");
  mid1_.proj = load_c1("decoder.middle.1.proj");
  total_weight_bytes_ += mid1_.gamma.bytes();
  mid2_ = load_res("decoder.middle.2");

  const int res_indices[12] = {0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14};
  for (int i = 0; i < 12; ++i) {
    up_res_[static_cast<std::size_t>(i)] =
        load_res("decoder.upsamples." + std::to_string(res_indices[i]));
  }
  const int up_indices[3] = {3, 7, 11};
  for (int i = 0; i < 3; ++i) {
    up_conv_[static_cast<std::size_t>(i)] = load_c3(
        "decoder.upsamples." + std::to_string(up_indices[i]) + ".resample.1");
  }

  head_gamma_ =
      load_half_tensor_u16(dev_, stream, st, "decoder.head.0.gamma", dtype_);
  head_conv_ = load_c3("decoder.head.2");
  total_weight_bytes_ += head_gamma_.bytes();

  if (load_encoder) {
    if (!st.has("encoder.conv1.weight")) {
      throw std::runtime_error(
          "Wan21VAE checkpoint does not contain encoder weights: " +
          safetensors_path);
    }
    enc_conv1_ = load_c3("encoder.conv1");
    const int enc_res_indices[8] = {0, 1, 3, 4, 6, 7, 9, 10};
    for (int i = 0; i < 8; ++i) {
      enc_down_res_[static_cast<std::size_t>(i)] =
          load_res("encoder.downsamples." + std::to_string(enc_res_indices[i]));
    }
    const int enc_down_indices[3] = {2, 5, 8};
    for (int i = 0; i < 3; ++i) {
      enc_down_conv_[static_cast<std::size_t>(i)] = load_c3(
          "encoder.downsamples." + std::to_string(enc_down_indices[i]) +
          ".resample.1");
    }
    enc_mid0_ = load_res("encoder.middle.0");
    enc_mid1_.gamma = load_half_tensor_u16(
        dev_, stream, st, "encoder.middle.1.norm.gamma", dtype_);
    enc_mid1_.to_qkv = load_c1("encoder.middle.1.to_qkv");
    enc_mid1_.proj = load_c1("encoder.middle.1.proj");
    total_weight_bytes_ += enc_mid1_.gamma.bytes();
    enc_mid2_ = load_res("encoder.middle.2");
    enc_head_gamma_ =
        load_half_tensor_u16(dev_, stream, st, "encoder.head.0.gamma", dtype_);
    enc_head_conv_ = load_c3("encoder.head.2");
    conv1_ = load_c1("conv1");
    total_weight_bytes_ += enc_head_gamma_.bytes();
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Wan21VAE weight load");
}

template <typename HalfT>
void Wan21VAE::run_resblock(cublasHandle_t blas, cudaStream_t stream,
                            const ResBlockWeights &rb, const HalfT *in,
                            HalfT *out, HalfT *tmp0, HalfT *tmp1, int h,
                            int w) const {
  const int pixels = h * w;
  const HalfT *shortcut_ptr = in;
  if (rb.has_shortcut) {
    gpu::vae_linear_nhwc<HalfT>(blas, stream, in,
                                as_half<HalfT>(rb.shortcut.w_ohwi),
                                as_half<HalfT>(rb.shortcut.bias), tmp1, pixels,
                                rb.shortcut.in_c, rb.shortcut.out_c);
    shortcut_ptr = tmp1;
  }
  gpu::wan_rmsnorm_nhwc<HalfT>(stream, in, as_half<HalfT>(rb.gamma0), tmp0,
                               pixels, rb.conv0.in_c, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tmp0, as_half<HalfT>(rb.conv0.w_ohwi),
                              as_half<HalfT>(rb.conv0.bias), nullptr, out, h, w,
                              rb.conv0.in_c, rb.conv0.out_c);
  gpu::wan_rmsnorm_nhwc<HalfT>(stream, out, as_half<HalfT>(rb.gamma1), tmp0,
                               pixels, rb.conv1.in_c, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tmp0, as_half<HalfT>(rb.conv1.w_ohwi),
                              as_half<HalfT>(rb.conv1.bias), shortcut_ptr, out,
                              h, w, rb.conv1.in_c, rb.conv1.out_c);
}

template <typename HalfT>
void Wan21VAE::decode_tile(cublasHandle_t blas, cudaStream_t stream,
                           const HalfT *tile_in_nhwc, int th, int tw,
                           HalfT *buf_a, HalfT *buf_b, HalfT *buf_c,
                           HalfT *attn_scores, HalfT *tile_rgb_out) const {
  int h = th;
  int w = tw;

  // decoder.conv1: 16 -> 384 into buf_a
  gpu::conv2d_3x3_nhwc<HalfT>(
      stream, tile_in_nhwc, as_half<HalfT>(decoder_conv1_.w_ohwi),
      as_half<HalfT>(decoder_conv1_.bias), nullptr, buf_a, h, w, 16, 384);

  // middle.0: ResBlock(384->384) buf_a -> buf_b
  run_resblock<HalfT>(blas, stream, mid0_, buf_a, buf_b, buf_c, nullptr, h, w);

  // middle.1: AttentionBlock(384) on buf_b (in-place residual add)
  {
    const int pix = h * w;
    gpu::wan_rmsnorm_nhwc<HalfT>(stream, buf_b, as_half<HalfT>(mid1_.gamma),
                                 buf_a, pix, 384, /*apply_silu=*/false);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_a,
                                as_half<HalfT>(mid1_.to_qkv.w_ohwi),
                                as_half<HalfT>(mid1_.to_qkv.bias), buf_c, pix,
                                384, 1152);
    gpu::wan_mid_attention_nhwc<HalfT>(blas, stream, buf_c, attn_scores, buf_a,
                                       pix, 384);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_a,
                                as_half<HalfT>(mid1_.proj.w_ohwi),
                                as_half<HalfT>(mid1_.proj.bias), buf_c, pix,
                                384, 384);
    gpu::vae_residual_add<HalfT>(stream, buf_b, buf_c,
                                 static_cast<std::size_t>(pix) * 384U);
  }

  // middle.2: ResBlock(384->384) buf_b -> buf_a
  run_resblock<HalfT>(blas, stream, mid2_, buf_b, buf_a, buf_c, nullptr, h, w);

  // Stage 0 (1x): upsamples 0, 1, 2 (384->384)
  run_resblock<HalfT>(blas, stream, up_res_[0], buf_a, buf_b, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[1], buf_b, buf_a, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[2], buf_a, buf_b, buf_c, nullptr, h,
                      w);

  // Upsample 3: 2x nearest + Conv(384->192) -> buf_a at (2h, 2w)
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, 384);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[0].w_ohwi),
                              as_half<HalfT>(up_conv_[0].bias), nullptr, buf_a,
                              h, w, 384, 192);

  // Stage 1 (2x): upsamples 4 (192->384 w/ shortcut), 5, 6 (384->384)
  run_resblock<HalfT>(blas, stream, up_res_[3], buf_a, buf_b, buf_c,
                      attn_scores, h, w);
  run_resblock<HalfT>(blas, stream, up_res_[4], buf_b, buf_a, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[5], buf_a, buf_b, buf_c, nullptr, h,
                      w);

  // Upsample 7: 2x nearest + Conv(384->192) -> buf_a at (4h, 4w)
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, 384);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[1].w_ohwi),
                              as_half<HalfT>(up_conv_[1].bias), nullptr, buf_a,
                              h, w, 384, 192);

  // Stage 2 (4x): upsamples 8, 9, 10 (192->192)
  run_resblock<HalfT>(blas, stream, up_res_[6], buf_a, buf_b, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[7], buf_b, buf_a, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[8], buf_a, buf_b, buf_c, nullptr, h,
                      w);

  // Upsample 11: 2x nearest + Conv(192->96) -> buf_a at (8h, 8w)
  gpu::upsample2x_nearest_nhwc<HalfT>(stream, buf_b, buf_c, h, w, 192);
  h *= 2;
  w *= 2;
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_c, as_half<HalfT>(up_conv_[2].w_ohwi),
                              as_half<HalfT>(up_conv_[2].bias), nullptr, buf_a,
                              h, w, 192, 96);

  // Stage 3 (8x): upsamples 12, 13, 14 (96->96)
  run_resblock<HalfT>(blas, stream, up_res_[9], buf_a, buf_b, buf_c, nullptr, h,
                      w);
  run_resblock<HalfT>(blas, stream, up_res_[10], buf_b, buf_a, buf_c, nullptr,
                      h, w);
  run_resblock<HalfT>(blas, stream, up_res_[11], buf_a, buf_b, buf_c, nullptr,
                      h, w);

  // Head: RMSNorm(96) + SiLU -> Conv3x3(96->3)
  gpu::wan_rmsnorm_nhwc<HalfT>(stream, buf_b, as_half<HalfT>(head_gamma_),
                               buf_a, h * w, 96, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(stream, buf_a, as_half<HalfT>(head_conv_.w_ohwi),
                              as_half<HalfT>(head_conv_.bias), nullptr,
                              tile_rgb_out, h, w, 96, 3);
}

template <typename HalfT>
std::vector<std::uint8_t> Wan21VAE::decode_tiled_impl(
    cublasHandle_t blas, cudaStream_t stream, const float *latent_nchw_f32,
    int lat_h, int lat_w, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  gpu::DeviceGuard guard(dev_);
  const int full_h = lat_h * 8;
  const int full_w = lat_w * 8;
  const int full_pix = full_h * full_w;

  // 1. Unscale Wan2.1 latent + NCHW->NHWC + conv2 (16->16 1x1).
  const int lat_pix = lat_h * lat_w;
  gpu::DeviceBuffer<HalfT> z_nhwc(dev_,
                                  static_cast<std::size_t>(lat_pix) * 16U);
  gpu::DeviceBuffer<HalfT> z_post(dev_,
                                  static_cast<std::size_t>(lat_pix) * 16U);
  gpu::wan_unscale_nchw_to_nhwc<HalfT>(stream, latent_nchw_f32, z_nhwc.data(),
                                       lat_h, lat_w);
  gpu::vae_linear_nhwc<HalfT>(blas, stream, z_nhwc.data(),
                              as_half<HalfT>(conv2_.w_ohwi),
                              as_half<HalfT>(conv2_.bias), z_post.data(),
                              lat_pix, 16, 16);

  // 2. Allocate full-image FP32 RGB & weight accumulators.
  gpu::DeviceBuffer<float> rgb_accum(dev_,
                                     static_cast<std::size_t>(full_pix) * 3U);
  gpu::DeviceBuffer<float> weight_accum(dev_,
                                        static_cast<std::size_t>(full_pix));
  gpu::check_cuda(
      cudaMemsetAsync(rgb_accum.data(), 0, rgb_accum.bytes(), stream),
      "Zero VAE rgb_accum");
  gpu::check_cuda(
      cudaMemsetAsync(weight_accum.data(), 0, weight_accum.bytes(), stream),
      "Zero VAE weight_accum");

  // 3. Allocate reusable per-tile scratch buffers.
  const int max_th = std::min(tile_size, lat_h);
  const int max_tw = std::min(tile_size, lat_w);
  const std::size_t max_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 192U,
      static_cast<std::size_t>(max_th * 4) * (max_tw * 4) * 384U);
  const std::size_t attn_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * max_tw) * (max_th * max_tw),
      static_cast<std::size_t>(max_th * 2) * (max_tw * 2) * 384U);

  gpu::DeviceBuffer<HalfT> tile_in(dev_,
                                   static_cast<std::size_t>(max_th) * max_tw *
                                       16U);
  gpu::DeviceBuffer<HalfT> buf_a(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_b(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_c(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> attn_scores(dev_, attn_elems);
  gpu::DeviceBuffer<HalfT> tile_rgb(
      dev_, static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 3U);

  const auto y_starts = compute_tile_starts(lat_h, tile_size, overlap);
  const auto x_starts = compute_tile_starts(lat_w, tile_size, overlap);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const int ly0 = y_starts[yi];
    const int th = std::min(tile_size, lat_h - ly0);
    const int ov_top =
        (yi > 0) ? std::max(0, y_starts[yi - 1] + tile_size - ly0) : 0;
    const int ov_bot = (yi + 1 < y_starts.size())
                           ? std::max(0, ly0 + th - y_starts[yi + 1])
                           : 0;
    const int f_top = ov_top * 8;
    const int f_bot = ov_bot * 8;

    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      if (is_cancelled && is_cancelled()) {
        gpu::check_cuda(cudaStreamSynchronize(stream), "Sync VAE before cancel");
        throw CancelledError("MDIT_CANCELLED: cancelled during VAE decode");
      }
      const int lx0 = x_starts[xi];
      const int tw = std::min(tile_size, lat_w - lx0);
      const int ov_left =
          (xi > 0) ? std::max(0, x_starts[xi - 1] + tile_size - lx0) : 0;
      const int ov_right = (xi + 1 < x_starts.size())
                               ? std::max(0, lx0 + tw - x_starts[xi + 1])
                               : 0;
      const int f_left = ov_left * 8;
      const int f_right = ov_right * 8;

      const HalfT *src_tile =
          z_post.data() +
          (static_cast<std::size_t>(ly0) * lat_w + lx0) * 16U;
      gpu::check_cuda(
          cudaMemcpy2DAsync(
              tile_in.data(),
              static_cast<std::size_t>(tw) * 16U * sizeof(HalfT), src_tile,
              static_cast<std::size_t>(lat_w) * 16U * sizeof(HalfT),
              static_cast<std::size_t>(tw) * 16U * sizeof(HalfT),
              static_cast<std::size_t>(th), cudaMemcpyDeviceToDevice, stream),
          "Extract VAE latent tile");

      decode_tile<HalfT>(blas, stream, tile_in.data(), th, tw, buf_a.data(),
                         buf_b.data(), buf_c.data(), attn_scores.data(),
                         tile_rgb.data());

      gpu::accumulate_rgb_tile_f32<HalfT>(
          stream, tile_rgb.data(), rgb_accum.data(), weight_accum.data(),
          full_h, full_w, ly0 * 8, lx0 * 8, th * 8, tw * 8, f_top, f_bot,
          f_left, f_right);
    }
  }

  // 4. Finalize FP32 -> uint8 RGB [H, W, 3] and copy to host.
  gpu::DeviceBuffer<std::uint8_t> d_rgb(
      dev_, static_cast<std::size_t>(full_pix) * 3U);
  gpu::finalize_rgb_f32_to_u8(stream, rgb_accum.data(), weight_accum.data(),
                              d_rgb.data(), full_pix);

  std::vector<std::uint8_t> host_rgb(static_cast<std::size_t>(full_pix) * 3U);
  gpu::check_cuda(cudaMemcpyAsync(host_rgb.data(), d_rgb.data(),
                                  host_rgb.size(), cudaMemcpyDeviceToHost,
                                  stream),
                  "Download decoded RGB image");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync VAE decode");
  return host_rgb;
}

std::vector<std::uint8_t> Wan21VAE::decode_tiled_to_rgb_u8(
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
void Wan21VAE::encode_tile(cublasHandle_t blas, cudaStream_t stream,
                           const HalfT *tile_rgb_nhwc, int th, int tw,
                           HalfT *buf_a, HalfT *buf_b, HalfT *buf_c,
                           HalfT *attn_scores, HalfT *tile_mu_out) const {
  int h = th * 8;
  int w = tw * 8;

  // encoder.conv1: 3 -> 96 into buf_a
  gpu::conv2d_3x3_nhwc<HalfT>(stream, tile_rgb_nhwc,
                              as_half<HalfT>(enc_conv1_.w_ohwi),
                              as_half<HalfT>(enc_conv1_.bias), nullptr, buf_a,
                              h, w, 3, 96);

  // Stage 0 (8x): downsamples 0, 1 (96->96)
  run_resblock<HalfT>(blas, stream, enc_down_res_[0], buf_a, buf_b, buf_c,
                      nullptr, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[1], buf_b, buf_a, buf_c,
                      nullptr, h, w);
  // Downsample 2: 96->96 stride 2 asym -> buf_b at (4*th, 4*tw)
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_down_conv_[0].w_ohwi),
      as_half<HalfT>(enc_down_conv_[0].bias), buf_b, h, w, 96, 96);
  h >>= 1;
  w >>= 1;

  // Stage 1 (4x): downsamples 3 (96->192 w/ shortcut), 4 (192->192)
  run_resblock<HalfT>(blas, stream, enc_down_res_[2], buf_b, buf_a, buf_c,
                      attn_scores, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[3], buf_a, buf_b, buf_c,
                      nullptr, h, w);
  // Downsample 5: 192->192 stride 2 asym -> buf_a at (2*th, 2*tw)
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_b, as_half<HalfT>(enc_down_conv_[1].w_ohwi),
      as_half<HalfT>(enc_down_conv_[1].bias), buf_a, h, w, 192, 192);
  h >>= 1;
  w >>= 1;

  // Stage 2 (2x): downsamples 6 (192->384 w/ shortcut), 7 (384->384)
  run_resblock<HalfT>(blas, stream, enc_down_res_[4], buf_a, buf_b, buf_c,
                      attn_scores, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[5], buf_b, buf_a, buf_c,
                      nullptr, h, w);
  // Downsample 8: 384->384 stride 2 asym -> buf_b at (th, tw)
  gpu::conv2d_3x3_stride2_asym_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_down_conv_[2].w_ohwi),
      as_half<HalfT>(enc_down_conv_[2].bias), buf_b, h, w, 384, 384);
  h >>= 1;
  w >>= 1;

  // Stage 3 (1x): downsamples 9, 10 (384->384)
  run_resblock<HalfT>(blas, stream, enc_down_res_[6], buf_b, buf_a, buf_c,
                      nullptr, h, w);
  run_resblock<HalfT>(blas, stream, enc_down_res_[7], buf_a, buf_b, buf_c,
                      nullptr, h, w);

  // Middle: res0 -> attn -> res2
  run_resblock<HalfT>(blas, stream, enc_mid0_, buf_b, buf_a, buf_c, nullptr, h,
                      w);
  {
    const int pix = h * w;
    gpu::wan_rmsnorm_nhwc<HalfT>(stream, buf_a, as_half<HalfT>(enc_mid1_.gamma),
                                 buf_b, pix, 384, /*apply_silu=*/false);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_b,
                                as_half<HalfT>(enc_mid1_.to_qkv.w_ohwi),
                                as_half<HalfT>(enc_mid1_.to_qkv.bias), buf_c,
                                pix, 384, 1152);
    gpu::wan_mid_attention_nhwc<HalfT>(blas, stream, buf_c, attn_scores, buf_b,
                                       pix, 384);
    gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_b,
                                as_half<HalfT>(enc_mid1_.proj.w_ohwi),
                                as_half<HalfT>(enc_mid1_.proj.bias), buf_c, pix,
                                384, 384);
    gpu::vae_residual_add<HalfT>(stream, buf_a, buf_c,
                                 static_cast<std::size_t>(pix) * 384U);
  }
  run_resblock<HalfT>(blas, stream, enc_mid2_, buf_a, buf_b, buf_c, nullptr, h,
                      w);

  // Head: RMSNorm(384) + SiLU -> Conv3x3(384->32) -> conv1 1x1(32->32)
  gpu::wan_rmsnorm_nhwc<HalfT>(stream, buf_b, as_half<HalfT>(enc_head_gamma_),
                               buf_a, h * w, 384, /*apply_silu=*/true);
  gpu::conv2d_3x3_nhwc<HalfT>(
      stream, buf_a, as_half<HalfT>(enc_head_conv_.w_ohwi),
      as_half<HalfT>(enc_head_conv_.bias), nullptr, buf_c, h, w, 384, 32);
  gpu::vae_linear_nhwc<HalfT>(blas, stream, buf_c,
                              as_half<HalfT>(conv1_.w_ohwi),
                              as_half<HalfT>(conv1_.bias), tile_mu_out, h * w,
                              32, 32);
}

template <typename HalfT>
gpu::DeviceBuffer<float> Wan21VAE::encode_tiled_impl(
    cublasHandle_t blas, cudaStream_t stream, const std::uint8_t *host_rgb_u8,
    int height, int width, int tile_size, int overlap,
    const std::function<bool()> &is_cancelled) const {
  if (!has_encoder_) {
    throw std::runtime_error(
        "Wan21VAE was constructed with load_encoder=false");
  }
  if (height <= 0 || width <= 0 || (height % 8) != 0 || (width % 8) != 0) {
    throw std::invalid_argument(
        "Wan21VAE::encode requires positive height and width divisible by 8");
  }
  gpu::DeviceGuard guard(dev_);
  const int lat_h = height / 8;
  const int lat_w = width / 8;
  const int lat_pix = lat_h * lat_w;

  // 1. Upload full RGB uint8 image to GPU once.
  const std::size_t rgb_bytes =
      static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * 3U;
  gpu::DeviceBuffer<std::uint8_t> d_rgb(dev_, rgb_bytes);
  gpu::check_cuda(cudaMemcpyAsync(d_rgb.data(), host_rgb_u8, rgb_bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "Upload input RGB for Wan21VAE encode");

  // 2. Allocate latent FP32 accumulators.
  gpu::DeviceBuffer<float> lat_accum(dev_,
                                     static_cast<std::size_t>(lat_pix) * 16U);
  gpu::DeviceBuffer<float> weight_accum(dev_,
                                        static_cast<std::size_t>(lat_pix));
  gpu::check_cuda(
      cudaMemsetAsync(lat_accum.data(), 0, lat_accum.bytes(), stream),
      "Zero Wan21VAE encode lat_accum");
  gpu::check_cuda(
      cudaMemsetAsync(weight_accum.data(), 0, weight_accum.bytes(), stream),
      "Zero Wan21VAE encode weight_accum");

  // 3. Allocate reusable per-tile scratch buffers.
  const int max_th = std::min(tile_size, lat_h);
  const int max_tw = std::min(tile_size, lat_w);
  const std::size_t max_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 96U,
      static_cast<std::size_t>(max_th) * max_tw * 1152U);
  const std::size_t attn_elems = std::max<std::size_t>(
      static_cast<std::size_t>(max_th * max_tw) * (max_th * max_tw),
      static_cast<std::size_t>(max_th * 4) * (max_tw * 4) * 192U);

  gpu::DeviceBuffer<HalfT> tile_rgb(
      dev_, static_cast<std::size_t>(max_th * 8) * (max_tw * 8) * 3U);
  gpu::DeviceBuffer<HalfT> buf_a(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_b(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> buf_c(dev_, max_elems);
  gpu::DeviceBuffer<HalfT> attn_scores(dev_, attn_elems);
  gpu::DeviceBuffer<HalfT> tile_mu(
      dev_, static_cast<std::size_t>(max_th) * max_tw * 32U);

  const auto y_starts = compute_tile_starts(lat_h, tile_size, overlap);
  const auto x_starts = compute_tile_starts(lat_w, tile_size, overlap);

  for (std::size_t yi = 0; yi < y_starts.size(); ++yi) {
    const int ly0 = y_starts[yi];
    const int th = std::min(tile_size, lat_h - ly0);
    const int f_top =
        (yi > 0) ? std::max(0, y_starts[yi - 1] + tile_size - ly0) : 0;
    const int f_bot = (yi + 1 < y_starts.size())
                          ? std::max(0, ly0 + th - y_starts[yi + 1])
                          : 0;

    for (std::size_t xi = 0; xi < x_starts.size(); ++xi) {
      if (is_cancelled && is_cancelled()) {
        gpu::check_cuda(cudaStreamSynchronize(stream),
                        "Sync Wan21VAE encode before cancel");
        throw CancelledError("MDIT_CANCELLED: cancelled during VAE encode");
      }
      const int lx0 = x_starts[xi];
      const int tw = std::min(tile_size, lat_w - lx0);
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
                         tile_mu.data());
      gpu::accumulate_latent_tile_f32<HalfT>(
          stream, tile_mu.data(), 32, 16, lat_accum.data(), weight_accum.data(),
          lat_h, lat_w, ly0, lx0, th, tw, f_top, f_bot, f_left, f_right);
    }
  }

  gpu::DeviceBuffer<float> latent_out(dev_,
                                      static_cast<std::size_t>(lat_pix) * 16U);
  gpu::finalize_wan_latent_f32(stream, lat_accum.data(), weight_accum.data(),
                               latent_out.data(), lat_h, lat_w);
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync Wan21VAE encode");
  return latent_out;
}

gpu::DeviceBuffer<float> Wan21VAE::encode_tiled_from_rgb_u8(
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
