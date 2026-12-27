#include "cuda/dit/common.hpp"
#include "cuda/mma_sm80.cuh"
#include "cuda/quant/device.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

using namespace detail;

constexpr int THREADS = 256;
constexpr float QK_FP8_RANGE = 8.0F;

__global__ void add_bias_bf16_kernel(__nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ bias,
                                     int rows, int cols) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    const int c = static_cast<int>(idx % static_cast<std::size_t>(cols));
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) +
                              __bfloat162float(bias[c]));
  }
}

__global__ void add_one_bf16_kernel(__nv_bfloat16 *__restrict__ w,
                                    std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    w[idx] = __float2bfloat16(__bfloat162float(w[idx]) + 1.0F);
  }
}

__global__ void vec_add_bf16_kernel(const __nv_bfloat16 *__restrict__ a,
                                    const __nv_bfloat16 *__restrict__ b,
                                    __nv_bfloat16 *__restrict__ out,
                                    std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    out[idx] =
        __float2bfloat16(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
  }
}

__global__ void gelu_tanh_bf16_inplace_kernel(__nv_bfloat16 *__restrict__ x,
                                              std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] = __float2bfloat16(gelu_tanh_f32(__bfloat162float(x[idx])));
  }
}

__global__ void silu_bf16_inplace_kernel(__nv_bfloat16 *__restrict__ x,
                                         std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] = __float2bfloat16(silu_f32(__bfloat162float(x[idx])));
  }
}

__global__ void swiglu_concat_bf16_vec8_kernel(
    const __nv_bfloat16 *__restrict__ mlp_in, __nv_bfloat16 *__restrict__ out,
    int mlp_dim) {
  const int vec8_cols = mlp_dim >> 3;
  const int c = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;
  if (c >= vec8_cols) {
    return;
  }
  const std::size_t r = static_cast<std::size_t>(blockIdx.y);
  const auto *gate_v =
      reinterpret_cast<const uint4 *>(mlp_in) + r * (2U * vec8_cols);
  const auto *up_v = gate_v + vec8_cols;
  const uint4 gv = gate_v[c];
  const uint4 uv = up_v[c];
  auto apply_pair = [](std::uint32_t gb, std::uint32_t ub) -> std::uint32_t {
    const float2 g =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gb));
    const float2 u =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&ub));
    const __nv_bfloat162 y =
        __floats2bfloat162_rn(silu_f32(g.x) * u.x, silu_f32(g.y) * u.y);
    return *reinterpret_cast<const std::uint32_t *>(&y);
  };
  reinterpret_cast<uint4 *>(out)[r * vec8_cols + c] =
      make_uint4(apply_pair(gv.x, uv.x), apply_pair(gv.y, uv.y),
                 apply_pair(gv.z, uv.z), apply_pair(gv.w, uv.w));
}

__global__ void swiglu_concat_bf16_kernel(
    const __nv_bfloat16 *__restrict__ mlp_in, __nv_bfloat16 *__restrict__ out,
    int rows, int mlp_dim) {
  const int vec_cols = mlp_dim >> 2;
  const std::size_t total = static_cast<std::size_t>(rows) * vec_cols;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const std::size_t r = idx / vec_cols;
  const std::size_t c = idx - r * vec_cols;
  const auto *gate_v =
      reinterpret_cast<const uint2 *>(mlp_in) + r * (2U * vec_cols);
  const auto *up_v = gate_v + vec_cols;
  float2 gp0, gp1, up0, up1;
  load_bf16x4(gate_v + c, gp0, gp1);
  load_bf16x4(up_v + c, up0, up1);
  const float2 y0 =
      make_float2(silu_f32(gp0.x) * up0.x, silu_f32(gp0.y) * up0.y);
  const float2 y1 =
      make_float2(silu_f32(gp1.x) * up1.x, silu_f32(gp1.y) * up1.y);
  reinterpret_cast<uint2 *>(out)[idx] = pack_bf16x4(y0, y1);
}

__global__ void swiglu_split_bf16_kernel(
    const __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ up, __nv_bfloat16 *__restrict__ out,
    int rows, int mlp_dim) {
  const int vec_cols = mlp_dim >> 2;
  const std::size_t total = static_cast<std::size_t>(rows) * vec_cols;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  float2 gp0, gp1, up0, up1;
  load_bf16x4(reinterpret_cast<const uint2 *>(gate) + idx, gp0, gp1);
  load_bf16x4(reinterpret_cast<const uint2 *>(up) + idx, up0, up1);
  const float2 y0 =
      make_float2(silu_f32(gp0.x) * up0.x, silu_f32(gp0.y) * up0.y);
  const float2 y1 =
      make_float2(silu_f32(gp1.x) * up1.x, silu_f32(gp1.y) * up1.y);
  reinterpret_cast<uint2 *>(out)[idx] = pack_bf16x4(y0, y1);
}

__global__ void nchw_f32_to_nhwc_bf16_kernel(const float *__restrict__ in_nchw,
                                             __nv_bfloat16 *__restrict__ out_nhwc,
                                             int channels, int hw) {
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const int pix = static_cast<int>(idx / channels);
  out_nhwc[idx] =
      __float2bfloat16(in_nchw[static_cast<std::size_t>(c) * hw + pix]);
}

__global__ void nhwc_bf16_to_nchw_f32_kernel(
    const __nv_bfloat16 *__restrict__ in_nhwc, float *__restrict__ out_nchw,
    int channels, int hw) {
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const int pix = static_cast<int>(idx / channels);
  out_nchw[static_cast<std::size_t>(c) * hw + pix] =
      __bfloat162float(in_nhwc[idx]);
}

__global__ void build_1d_rope_tables_padded_kernel(float *__restrict__ cos_out,
                                                   float *__restrict__ sin_out,
                                                   int seq_len, int valid_len,
                                                   int half_dim, float theta) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= seq_len * half_dim) {
    return;
  }
  const int tok = idx / half_dim;
  const int p = idx % half_dim;
  const int pos = (tok < valid_len) ? tok : 1;
  const double omega =
      1.0 / pow(static_cast<double>(theta),
                static_cast<double>(2 * p) / static_cast<double>(2 * half_dim));
  const double angle = static_cast<double>(pos) * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void residual_add_bf16_kernel(__nv_bfloat16 *__restrict__ x,
                                         const __nv_bfloat16 *__restrict__ out,
                                         std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] =
        __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(out[idx]));
  }
}

__global__ void gated_residual_add_bf16_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ out,
    const __nv_bfloat16 *__restrict__ gate, int rows, int hidden_dim) {
  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *o_v = reinterpret_cast<const uint2 *>(out) + row * vec_cols;
  const auto *g_v = reinterpret_cast<const uint2 *>(gate);
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 xp0, xp1, op0, op1, gp0, gp1;
    load_bf16x4(x_v + col4, xp0, xp1);
    load_bf16x4(o_v + col4, op0, op1);
    load_bf16x4(g_v + col4, gp0, gp1);
    xp0.x += op0.x * gp0.x;
    xp0.y += op0.y * gp0.y;
    xp1.x += op1.x * gp1.x;
    xp1.y += op1.y * gp1.y;
    x_v[col4] = pack_bf16x4(xp0, xp1);
  }
}

__global__ void rms_norm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ weight,
                                     __nv_bfloat16 *__restrict__ out, int cols,
                                     float eps) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float inv_rms_shared;

  const int vec_cols = cols >> 2;
  const std::size_t row = blockIdx.x;
  const auto *in_v = reinterpret_cast<const uint2 *>(x) + row * vec_cols;
  const auto *w_v = reinterpret_cast<const uint2 *>(weight);
  auto *out_v = reinterpret_cast<uint2 *>(out) + row * vec_cols;

  float sq_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    sq_sum += p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
  }
  const float total_sq = BlockReduce(reduction).Sum(sq_sum);
  if (threadIdx.x == 0) {
    inv_rms_shared = rsqrtf(total_sq / static_cast<float>(cols) + eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_shared;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    p0.x *= inv_rms;
    p0.y *= inv_rms;
    p1.x *= inv_rms;
    p1.y *= inv_rms;
    if (w_v != nullptr) {
      float2 wp0, wp1;
      load_bf16x4(w_v + col4, wp0, wp1);
      p0.x *= wp0.x;
      p0.y *= wp0.y;
      p1.x *= wp1.x;
      p1.y *= wp1.y;
    }
    out_v[col4] = pack_bf16x4(p0, p1);
  }
}

__global__ void rmsnorm_modulate_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ scale,
    const __nv_bfloat16 *__restrict__ shift, __nv_bfloat16 *__restrict__ out,
    int hidden_dim, float eps) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float inv_rms_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const auto *in_v = reinterpret_cast<const uint2 *>(x) + row * vec_cols;
  const auto *w_v = reinterpret_cast<const uint2 *>(norm_weight);
  const auto *sc_v = reinterpret_cast<const uint2 *>(scale);
  const auto *sh_v = reinterpret_cast<const uint2 *>(shift);
  auto *out_v = reinterpret_cast<uint2 *>(out) + row * vec_cols;

  float sq_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    sq_sum += p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
  }
  const float total_sq = BlockReduce(reduction).Sum(sq_sum);
  if (threadIdx.x == 0) {
    inv_rms_shared = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_shared;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, wp0, wp1, scp0, scp1, shp0, shp1;
    load_bf16x4(in_v + col4, p0, p1);
    load_bf16x4(w_v + col4, wp0, wp1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * (p0.x * inv_rms * wp0.x) + shp0.x;
    p0.y = (1.0F + scp0.y) * (p0.y * inv_rms * wp0.y) + shp0.y;
    p1.x = (1.0F + scp1.x) * (p1.x * inv_rms * wp1.x) + shp1.x;
    p1.y = (1.0F + scp1.y) * (p1.y * inv_rms * wp1.y) + shp1.y;
    out_v[col4] = pack_bf16x4(p0, p1);
  }
}

// Fused (optional gated residual add) + weighted RMSNorm + optional AdaLN +
// dynamic activation quantization (ActFormat::NVFP4 or ActFormat::FP8).
// Uses dynamic shared memory to stage BF16 normalized+modulated values so `x`
// is only read once from HBM and quantized without a global BF16 round-trip.
template <ActFormat FORMAT, bool HAS_RESIDUAL, bool HAS_ADALN>
__global__ void fused_rmsnorm_adaln_quant_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, int split_row,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ mod_scale_b,
    const __nv_bfloat16 *__restrict__ mod_shift_b, void *__restrict__ out_data,
    std::uint8_t *__restrict__ out_block_scales,
    float *__restrict__ out_row_scales, int rows, int hidden_dim, float eps) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float inv_rms_shared;
  __shared__ float row_scale_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const bool use_b =
      (split_row >= 0) && (static_cast<int>(row) >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const auto *pg_v =
      HAS_RESIDUAL
          ? reinterpret_cast<const uint2 *>(
                (use_b && prev_gate_b != nullptr) ? prev_gate_b : prev_gate)
          : nullptr;
  const auto *w_v = reinterpret_cast<const uint2 *>(norm_weight);
  const auto *sc_v =
      HAS_ADALN
          ? reinterpret_cast<const uint2 *>(
                (use_b && mod_scale_b != nullptr) ? mod_scale_b : mod_scale)
          : nullptr;
  const auto *sh_v =
      HAS_ADALN
          ? reinterpret_cast<const uint2 *>(
                (use_b && mod_shift_b != nullptr) ? mod_shift_b : mod_shift)
          : nullptr;

  float sq_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(x_v + col4, p0, p1);
    if constexpr (HAS_RESIDUAL) {
      float2 rp0, rp1;
      load_bf16x4(res_v + col4, rp0, rp1);
      if (pg_v != nullptr) {
        float2 gp0, gp1;
        load_bf16x4(pg_v + col4, gp0, gp1);
        p0.x += rp0.x * gp0.x;
        p0.y += rp0.y * gp0.y;
        p1.x += rp1.x * gp1.x;
        p1.y += rp1.y * gp1.y;
      } else {
        p0.x += rp0.x;
        p0.y += rp0.y;
        p1.x += rp1.x;
        p1.y += rp1.y;
      }
      const uint2 updated = pack_bf16x4(p0, p1);
      x_v[col4] = updated;
      s_staged[col4] = updated;
      // Match BF16 rounding of residual stream before RMSNorm.
      load_bf16x4(&updated, p0, p1);
    } else {
      s_staged[col4] = x_v[col4];
    }
    sq_sum += p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
  }
  const float total_sq = BlockReduce(reduction).Sum(sq_sum);
  if (threadIdx.x == 0) {
    inv_rms_shared = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_shared;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, wp0, wp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(w_v + col4, wp0, wp1);
    p0.x *= inv_rms * wp0.x;
    p0.y *= inv_rms * wp0.y;
    p1.x *= inv_rms * wp1.x;
    p1.y *= inv_rms * wp1.y;
    if constexpr (HAS_ADALN) {
      float2 scp0, scp1, shp0, shp1;
      load_bf16x4(sc_v + col4, scp0, scp1);
      load_bf16x4(sh_v + col4, shp0, shp1);
      p0.x = (1.0F + scp0.x) * p0.x + shp0.x;
      p0.y = (1.0F + scp0.y) * p0.y + shp0.y;
      p1.x = (1.0F + scp1.x) * p1.x + shp1.x;
      p1.y = (1.0F + scp1.y) * p1.y + shp1.y;
    }
    s_staged[col4] = pack_bf16x4(p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else if constexpr (FORMAT == ActFormat::FP8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    } else {
      row_scale_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    }
    out_row_scales[row] = row_scale_shared;
  }
  __syncthreads();

  if constexpr (FORMAT == ActFormat::INT8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    }
  } else if constexpr (FORMAT == ActFormat::FP8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  } else {
    const float s2 = row_scale_shared;
    const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
    const int k128_groups = (hidden_dim + 127) >> 7;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    auto *out_u16 =
        reinterpret_cast<std::uint16_t *>(out_data) + row * vec_cols;
    auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_block_scales);

    const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
    for (int base = 0; base < aligned_vec_cols; base += THREADS) {
      const int col4 = base + static_cast<int>(threadIdx.x);
      const bool active = col4 < vec_cols;
      float2 p0 = make_float2(0.0F, 0.0F);
      float2 p1 = make_float2(0.0F, 0.0F);
      if (active) {
        load_bf16x4(s_staged + col4, p0, p1);
      }
      std::uint8_t blk_scale = 0U;
      const std::uint16_t packed4 =
          quantize_nvfp4_group16(p0, p1, s2, inv_6_s2, blk_scale);
      if (active) {
        out_u16[col4] = packed4;
      } else {
        blk_scale = 0U;
      }
      const int k128_idx = (base >> 5) + warp;
      if (k128_idx < k128_groups) {
        store_nvfp4_k128_scales(out_blk_u2, k128_idx, row,
                                static_cast<std::size_t>(rows), blk_scale);
      }
    }
  }
}

template <ActFormat FORMAT>
__global__ void fused_swiglu_quant_kernel(
    const __nv_bfloat16 *__restrict__ gate_up, void *__restrict__ out_data,
    std::uint8_t *__restrict__ out_block_scales,
    float *__restrict__ out_row_scales, int rows, int mlp_dim) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_shared;

  const int vec_cols = mlp_dim >> 2;
  const std::size_t row = blockIdx.x;
  const auto *gate_v =
      reinterpret_cast<const uint2 *>(gate_up) + row * (vec_cols * 2);
  const auto *up_v = gate_v + vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 gp0, gp1, up0, up1;
    load_bf16x4(gate_v + col4, gp0, gp1);
    load_bf16x4(up_v + col4, up0, up1);
    float2 y0 = make_float2(silu_f32(gp0.x) * up0.x, silu_f32(gp0.y) * up0.y);
    float2 y1 = make_float2(silu_f32(gp1.x) * up1.x, silu_f32(gp1.y) * up1.y);
    s_staged[col4] = pack_bf16x4(y0, y1);
    maximum = fmaxf(maximum, fmaxf(fabsf(y0.x), fabsf(y0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(y1.x), fabsf(y1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else if constexpr (FORMAT == ActFormat::FP8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    } else {
      row_scale_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    }
    out_row_scales[row] = row_scale_shared;
  }
  __syncthreads();

  if constexpr (FORMAT == ActFormat::INT8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    }
  } else if constexpr (FORMAT == ActFormat::FP8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  } else {
    const float s2 = row_scale_shared;
    const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
    const int k128_groups = (mlp_dim + 127) >> 7;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    auto *out_u16 =
        reinterpret_cast<std::uint16_t *>(out_data) + row * vec_cols;
    auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_block_scales);

    const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
    for (int base = 0; base < aligned_vec_cols; base += THREADS) {
      const int col4 = base + static_cast<int>(threadIdx.x);
      const bool active = col4 < vec_cols;
      float2 p0 = make_float2(0.0F, 0.0F);
      float2 p1 = make_float2(0.0F, 0.0F);
      if (active) {
        load_bf16x4(s_staged + col4, p0, p1);
      }
      std::uint8_t blk_scale = 0U;
      const std::uint16_t packed4 =
          quantize_nvfp4_group16(p0, p1, s2, inv_6_s2, blk_scale);
      if (active) {
        out_u16[col4] = packed4;
      } else {
        blk_scale = 0U;
      }
      const int k128_idx = (base >> 5) + warp;
      if (k128_idx < k128_groups) {
        store_nvfp4_k128_scales(out_blk_u2, k128_idx, row,
                                static_cast<std::size_t>(rows), blk_scale);
      }
    }
  }
}

template <ActFormat FORMAT>
__global__ void fused_swiglu_quant_split_kernel(
    const __nv_bfloat16 *__restrict__ gate,
    const __nv_bfloat16 *__restrict__ up, void *__restrict__ out_data,
    std::uint8_t *__restrict__ out_block_scales,
    float *__restrict__ out_row_scales, int rows, int mlp_dim) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_shared;

  const int vec_cols = mlp_dim >> 2;
  const std::size_t row = blockIdx.x;
  const auto *gate_v = reinterpret_cast<const uint2 *>(gate) + row * vec_cols;
  const auto *up_v = reinterpret_cast<const uint2 *>(up) + row * vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 gp0, gp1, up0, up1;
    load_bf16x4(gate_v + col4, gp0, gp1);
    load_bf16x4(up_v + col4, up0, up1);
    float2 y0 = make_float2(silu_f32(gp0.x) * up0.x, silu_f32(gp0.y) * up0.y);
    float2 y1 = make_float2(silu_f32(gp1.x) * up1.x, silu_f32(gp1.y) * up1.y);
    s_staged[col4] = pack_bf16x4(y0, y1);
    maximum = fmaxf(maximum, fmaxf(fabsf(y0.x), fabsf(y0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(y1.x), fabsf(y1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else if constexpr (FORMAT == ActFormat::FP8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    } else {
      row_scale_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    }
    out_row_scales[row] = row_scale_shared;
  }
  __syncthreads();

  if constexpr (FORMAT == ActFormat::INT8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    }
  } else if constexpr (FORMAT == ActFormat::FP8) {
    const float inv_s = 1.0F / row_scale_shared;
    auto *out_v =
        reinterpret_cast<std::uint32_t *>(out_data) + row * vec_cols;
    for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
      float2 p0, p1;
      load_bf16x4(s_staged + col4, p0, p1);
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  } else {
    const float s2 = row_scale_shared;
    const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
    const int k128_groups = (mlp_dim + 127) >> 7;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    auto *out_u16 =
        reinterpret_cast<std::uint16_t *>(out_data) + row * vec_cols;
    auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_block_scales);
    const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
    for (int base = 0; base < aligned_vec_cols; base += THREADS) {
      const int col4 = base + static_cast<int>(threadIdx.x);
      const bool active = col4 < vec_cols;
      float2 p0 = make_float2(0.0F, 0.0F);
      float2 p1 = make_float2(0.0F, 0.0F);
      if (active) {
        load_bf16x4(s_staged + col4, p0, p1);
      }
      std::uint8_t blk_scale = 0U;
      const std::uint16_t packed4 =
          quantize_nvfp4_group16(p0, p1, s2, inv_6_s2, blk_scale);
      if (active) {
        out_u16[col4] = packed4;
      } else {
        blk_scale = 0U;
      }
      const int k128_idx = (base >> 5) + warp;
      if (k128_idx < k128_groups) {
        store_nvfp4_k128_scales(out_blk_u2, k128_idx, row,
                                static_cast<std::size_t>(rows), blk_scale);
      }
    }
  }
}

// Per-head RMSNorm (head_dim=128) + RoPE in-place.
// One warp (32 lanes) handles 1 (token, head) = 128 elements (4 floats / lane).
template <RopeLayout LAYOUT>
__global__ void per_head_rmsnorm_rope_128_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    int tokens, int num_heads, float eps) {
  const int warp_id =
      (static_cast<int>(blockIdx.x) * (THREADS / 32)) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_heads = tokens * num_heads;
  if (warp_id >= total_heads) {
    return;
  }
  const int tok = warp_id / num_heads;
  const int head = warp_id % num_heads;
  __nv_bfloat16 *ptr =
      x + (static_cast<std::size_t>(tok) * num_heads + head) * 128;

  if constexpr (LAYOUT == RopeLayout::SPLIT_HALF) {
    // Lane l handles indices (l, l+32) in first half and (l+64, l+96) in second half.
    const int i0 = lane;
    const int i1 = lane + 32;
    const int j0 = lane + 64;
    const int j1 = lane + 96;
    float a0 = __bfloat162float(ptr[i0]);
    float a1 = __bfloat162float(ptr[i1]);
    float b0 = __bfloat162float(ptr[j0]);
    float b1 = __bfloat162float(ptr[j1]);

    float sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
    a0 *= inv_rms * __bfloat162float(weight[i0]);
    a1 *= inv_rms * __bfloat162float(weight[i1]);
    b0 *= inv_rms * __bfloat162float(weight[j0]);
    b1 *= inv_rms * __bfloat162float(weight[j1]);

    const float c0 = rope_cos[tok * 64 + i0];
    const float s0 = rope_sin[tok * 64 + i0];
    const float c1 = rope_cos[tok * 64 + i1];
    const float s1 = rope_sin[tok * 64 + i1];

    ptr[i0] = __float2bfloat16(a0 * c0 - b0 * s0);
    ptr[j0] = __float2bfloat16(b0 * c0 + a0 * s0);
    ptr[i1] = __float2bfloat16(a1 * c1 - b1 * s1);
    ptr[j1] = __float2bfloat16(b1 * c1 + a1 * s1);
  } else {
    // Interleaved or NONE: lane l handles 4 contiguous elements [4*l .. 4*l+3].
    auto *v_ptr = reinterpret_cast<uint2 *>(ptr) + lane;
    const auto *w_ptr = reinterpret_cast<const uint2 *>(weight) + lane;
    float2 p0, p1, wp0, wp1;
    load_bf16x4(v_ptr, p0, p1);
    load_bf16x4(w_ptr, wp0, wp1);

    float sq = p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
    p0.x *= inv_rms * wp0.x;
    p0.y *= inv_rms * wp0.y;
    p1.x *= inv_rms * wp1.x;
    p1.y *= inv_rms * wp1.y;

    if constexpr (LAYOUT == RopeLayout::INTERLEAVED) {
      const float c0 = rope_cos[tok * 64 + lane * 2 + 0];
      const float s0 = rope_sin[tok * 64 + lane * 2 + 0];
      const float c1 = rope_cos[tok * 64 + lane * 2 + 1];
      const float s1 = rope_sin[tok * 64 + lane * 2 + 1];
      const float r0x = p0.x * c0 - p0.y * s0;
      const float r0y = p0.x * s0 + p0.y * c0;
      const float r1x = p1.x * c1 - p1.y * s1;
      const float r1y = p1.x * s1 + p1.y * c1;
      p0 = make_float2(r0x, r0y);
      p1 = make_float2(r1x, r1y);
    }
    *v_ptr = pack_bf16x4(p0, p1);
  }
}

// Single-pass per-head RMSNorm + RoPE -> SM89/SM120 FA2 per-KV-tile FP8 K layout:
// k_fp8[head, padded_kv, 128], k_sc[head, num_kv_tiles] (1 float per 64-row tile).
// Grid: (num_kv_tiles, num_kv_heads), Block: 256 threads (8 warps, 8 rows/warp).
// For INTERLEAVED / NONE layouts, each thread keeps its own 8x4 rotated values
// in registers (zero 32 KiB SMEM staging -> 2x occupancy, 0 bank conflicts).
template <RopeLayout LAYOUT>
__global__ void per_head_rmsnorm_rope_to_fp8_k_128_kernel(
    const __nv_bfloat16 *__restrict__ k_bf16,
    const __nv_bfloat16 *__restrict__ weight,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    std::uint8_t *__restrict__ k_fp8, float *__restrict__ k_sc, int tokens,
    int padded_kv, int num_kv_heads, float eps) {
  constexpr int BC = 64;
  constexpr bool USE_SMEM_STAGING = (LAYOUT == RopeLayout::SPLIT_HALF);
  __shared__ float s_k[USE_SMEM_STAGING ? BC : 1][USE_SMEM_STAGING ? 128 : 1];
  __shared__ float s_warp_max[8];

  const int kv_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int num_kv_tiles = static_cast<int>(gridDim.x);
  const int kv_base = kv_tile * BC;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  float w0 = 0.0F, w1 = 0.0F, w2 = 0.0F, w3 = 0.0F;
  if constexpr (LAYOUT == RopeLayout::SPLIT_HALF) {
    w0 = __bfloat162float(weight[lane]);
    w1 = __bfloat162float(weight[lane + 32]);
    w2 = __bfloat162float(weight[lane + 64]);
    w3 = __bfloat162float(weight[lane + 96]);
  } else {
    float2 wp0, wp1;
    load_bf16x4(reinterpret_cast<const uint2 *>(weight) + lane, wp0, wp1);
    w0 = wp0.x;
    w1 = wp0.y;
    w2 = wp1.x;
    w3 = wp1.y;
  }

  float k_reg[USE_SMEM_STAGING ? 1 : 8][4];
  float local_max = 0.0F;
#pragma unroll
  for (int r_in = 0; r_in < 8; ++r_in) {
    const int r = warp * 8 + r_in;
    const int tok = kv_base + r;
    if (tok >= tokens) {
      if constexpr (USE_SMEM_STAGING) {
        s_k[r][lane] = 0.0F;
        s_k[r][lane + 32] = 0.0F;
        s_k[r][lane + 64] = 0.0F;
        s_k[r][lane + 96] = 0.0F;
      } else {
        k_reg[r_in][0] = 0.0F;
        k_reg[r_in][1] = 0.0F;
        k_reg[r_in][2] = 0.0F;
        k_reg[r_in][3] = 0.0F;
      }
      continue;
    }

    const __nv_bfloat16 *ptr =
        k_bf16 + (static_cast<std::size_t>(tok) * num_kv_heads + head) * 128;

    if constexpr (USE_SMEM_STAGING) {
      const int i0 = lane;
      const int i1 = lane + 32;
      const int j0 = lane + 64;
      const int j1 = lane + 96;
      float a0 = __bfloat162float(ptr[i0]);
      float a1 = __bfloat162float(ptr[i1]);
      float b0 = __bfloat162float(ptr[j0]);
      float b1 = __bfloat162float(ptr[j1]);

      float sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
      }
      const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
      a0 *= inv_rms * w0;
      a1 *= inv_rms * w1;
      b0 *= inv_rms * w2;
      b1 *= inv_rms * w3;

      const float c0 = rope_cos[tok * 64 + i0];
      const float s0 = rope_sin[tok * 64 + i0];
      const float c1 = rope_cos[tok * 64 + i1];
      const float s1 = rope_sin[tok * 64 + i1];
      const float ra0 = a0 * c0 - b0 * s0;
      const float rb0 = b0 * c0 + a0 * s0;
      const float ra1 = a1 * c1 - b1 * s1;
      const float rb1 = b1 * c1 + a1 * s1;
      s_k[r][i0] = ra0;
      s_k[r][i1] = ra1;
      s_k[r][j0] = rb0;
      s_k[r][j1] = rb1;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(ra0), fabsf(ra1)),
                                         fmaxf(fabsf(rb0), fabsf(rb1))));
    } else {
      float2 p0, p1;
      load_bf16x4(reinterpret_cast<const uint2 *>(ptr) + lane, p0, p1);
      float sq = p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
      }
      const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
      p0.x *= inv_rms * w0;
      p0.y *= inv_rms * w1;
      p1.x *= inv_rms * w2;
      p1.y *= inv_rms * w3;
      if constexpr (LAYOUT == RopeLayout::INTERLEAVED) {
        const std::size_t r_off = static_cast<std::size_t>(tok) * 64U + lane * 2;
        const float2 cs = *reinterpret_cast<const float2 *>(rope_cos + r_off);
        const float2 sn = *reinterpret_cast<const float2 *>(rope_sin + r_off);
        const float r0x = p0.x * cs.x - p0.y * sn.x;
        const float r0y = p0.x * sn.x + p0.y * cs.x;
        const float r1x = p1.x * cs.y - p1.y * sn.y;
        const float r1y = p1.x * sn.y + p1.y * cs.y;
        p0 = make_float2(r0x, r0y);
        p1 = make_float2(r1x, r1y);
      }
      k_reg[r_in][0] = p0.x;
      k_reg[r_in][1] = p0.y;
      k_reg[r_in][2] = p1.x;
      k_reg[r_in][3] = p1.y;
      local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                         fmaxf(fabsf(p1.x), fabsf(p1.y))));
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
  }
  if (lane == 0) {
    s_warp_max[warp] = local_max;
  }
  __syncthreads();

  float tile_max = s_warp_max[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) {
    tile_max = fmaxf(tile_max, s_warp_max[i]);
  }
  const float sc = fmaxf(tile_max, 1.0e-8F) * (1.0F / QK_FP8_RANGE);
  const float inv_sc = 1.0F / sc;
  if (threadIdx.x == 0) {
    k_sc[static_cast<std::size_t>(head) * num_kv_tiles + kv_tile] = sc;
  }

#pragma unroll
  for (int r_in = 0; r_in < 8; ++r_in) {
    const int r = warp * 8 + r_in;
    const std::size_t dst_row =
        static_cast<std::size_t>(head) * static_cast<std::size_t>(padded_kv) +
        static_cast<std::size_t>(kv_base + r);
    float2 p0, p1;
    if constexpr (USE_SMEM_STAGING) {
      p0 = make_float2(s_k[r][lane * 4 + 0], s_k[r][lane * 4 + 1]);
      p1 = make_float2(s_k[r][lane * 4 + 2], s_k[r][lane * 4 + 3]);
    } else {
      p0 = make_float2(k_reg[r_in][0], k_reg[r_in][1]);
      p1 = make_float2(k_reg[r_in][2], k_reg[r_in][3]);
    }
    reinterpret_cast<std::uint32_t *>(k_fp8 + dst_row * 128)[lane] =
        quantize_fp8x4(p0, p1, inv_sc);
  }
}

__global__ void build_1d_rope_tables_kernel(float *__restrict__ cos_out,
                                            float *__restrict__ sin_out,
                                            int seq_len, int half_dim,
                                            float theta) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= seq_len * half_dim) {
    return;
  }
  const int tok = idx / half_dim;
  const int p = idx % half_dim;
  const double omega =
      1.0 / pow(static_cast<double>(theta),
                static_cast<double>(2 * p) / static_cast<double>(2 * half_dim));
  const double angle = static_cast<double>(tok) * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void sinusoidal_timestep_embed_kernel(
    float timestep_scaled, __nv_bfloat16 *__restrict__ out, int dim) {
  const int half = dim / 2;
  const int i = threadIdx.x;
  if (i >= half) {
    return;
  }
  const double freq =
      exp(-log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
  const double phase = static_cast<double>(timestep_scaled) * freq;
  out[i] = __float2bfloat16(static_cast<float>(cos(phase)));
  out[i + half] = __float2bfloat16(static_cast<float>(sin(phase)));
}

__global__ void sinusoidal_timestep_embed_ptr_kernel(
    const float *__restrict__ d_timestep_scaled,
    __nv_bfloat16 *__restrict__ out, int dim) {
  const int half = dim / 2;
  const int i = threadIdx.x;
  if (i >= half) {
    return;
  }
  const double t = static_cast<double>(d_timestep_scaled[0]);
  const double freq =
      exp(-log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
  const double phase = t * freq;
  out[i] = __float2bfloat16(static_cast<float>(cos(phase)));
  out[i + half] = __float2bfloat16(static_cast<float>(sin(phase)));
}

} // namespace

void bf16_linear_impl(cublasHandle_t blas, cudaStream_t stream,
                      const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                      const __nv_bfloat16 *bias, __nv_bfloat16 *output,
                      int rows, int in_features, int out_features,
                      bool accumulate) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0) {
    return;
  }
  dispatch_gpu_arch(current_device_arch(), [&]<GpuArch ARCH>() {
    if constexpr (ArchTraits<ARCH>::HAS_BF16_TC) {
      check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream");
      const float alpha = 1.0F;
      const float beta = accumulate ? 1.0F : 0.0F;
      // Row-major: Y[rows, out] = X[rows, in] @ W[out, in]^T (+ Y)
      // Col-major: Y^T[out, rows] = W[in, out]^T @ X^T (+ Y^T)
      check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features,
                                rows, in_features, &alpha, weights, CUDA_R_16BF,
                                in_features, input, CUDA_R_16BF, in_features,
                                &beta, output, CUDA_R_16BF, out_features,
                                CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   accumulate ? "BF16 linear accumulate GEMM"
                              : "BF16 linear GEMM");
      if (bias != nullptr) {
        const std::size_t total = static_cast<std::size_t>(rows) *
                                  static_cast<std::size_t>(out_features);
        const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
        add_bias_bf16_kernel<<<grid, THREADS, 0, stream>>>(output, bias, rows,
                                                           out_features);
        check_cuda(cudaPeekAtLastError(), "Launch add_bias_bf16_kernel");
      }
    } else {
      bf16_linear_fallback_arch<ARCH>(stream, input, weights, bias, output,
                                      rows, in_features, out_features,
                                      accumulate);
    }
  });
}

void bf16_linear(cublasHandle_t blas, cudaStream_t stream,
                 const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                 const __nv_bfloat16 *bias, __nv_bfloat16 *output, int rows,
                 int in_features, int out_features) {
  bf16_linear_impl(blas, stream, input, weights, bias, output, rows,
                   in_features, out_features, /*accumulate=*/false);
}

void bf16_linear_add(cublasHandle_t blas, cudaStream_t stream,
                     const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                     __nv_bfloat16 *output, int rows, int in_features,
                     int out_features) {
  bf16_linear_impl(blas, stream, input, weights, nullptr, output, rows,
                   in_features, out_features, /*accumulate=*/true);
}

void add_one_inplace(cudaStream_t stream, __nv_bfloat16 *w,
                          std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  add_one_bf16_kernel<<<grid, THREADS, 0, stream>>>(w, count);
  check_cuda(cudaPeekAtLastError(), "Launch add_one_bf16_kernel");
}

void rms_norm(cudaStream_t stream, const __nv_bfloat16 *x,
                   const __nv_bfloat16 *weight, __nv_bfloat16 *out, int rows,
                   int cols, float eps) {
  rms_norm_bf16_kernel<<<rows, THREADS, 0, stream>>>(x, weight, out, cols, eps);
  check_cuda(cudaPeekAtLastError(), "Launch rms_norm_bf16_kernel");
}

void fused_residual_rmsnorm_adaln_quant(
    cudaStream_t stream, ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate,
    const __nv_bfloat16 *norm_weight, const __nv_bfloat16 *mod_scale,
    const __nv_bfloat16 *mod_shift, QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *mod_scale_b,
    const __nv_bfloat16 *mod_shift_b) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  const bool has_res = residual != nullptr;
  const bool has_adaln = (mod_scale != nullptr && mod_shift != nullptr);

  auto launch = [&]<ActFormat F>() {
    if (has_res && has_adaln) {
      fused_rmsnorm_adaln_quant_kernel<F, true, true>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, residual, prev_gate, norm_weight, mod_scale, mod_shift,
              split_row, prev_gate_b, mod_scale_b, mod_shift_b, out_act.data,
              blk, out_act.row_scales, rows, hidden_dim, eps);
    } else if (!has_res && has_adaln) {
      fused_rmsnorm_adaln_quant_kernel<F, false, true>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, nullptr, nullptr, norm_weight, mod_scale, mod_shift, split_row,
              nullptr, mod_scale_b, mod_shift_b, out_act.data, blk,
              out_act.row_scales, rows, hidden_dim, eps);
    } else if (has_res && !has_adaln) {
      fused_rmsnorm_adaln_quant_kernel<F, true, false>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, residual, prev_gate, norm_weight, nullptr, nullptr, split_row,
              prev_gate_b, nullptr, nullptr, out_act.data, blk,
              out_act.row_scales, rows, hidden_dim, eps);
    } else {
      fused_rmsnorm_adaln_quant_kernel<F, false, false>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, nullptr, nullptr, norm_weight, nullptr, nullptr, -1, nullptr,
              nullptr, nullptr, out_act.data, blk, out_act.row_scales, rows,
              hidden_dim, eps);
    }
  };

  dispatch_act_format(format, launch);
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_rmsnorm_adaln_quant_kernel");
}

void fused_rmsnorm_quant(cudaStream_t stream, ActFormat format,
                         const __nv_bfloat16 *x,
                         const __nv_bfloat16 *norm_weight,
                         QuantizedActView out_act, int rows, int hidden_dim,
                         float eps) {
  fused_residual_rmsnorm_adaln_quant(
      stream, format, const_cast<__nv_bfloat16 *>(x), nullptr, nullptr,
      norm_weight, nullptr, nullptr, out_act, rows, hidden_dim, eps);
}

void gated_residual_add(cudaStream_t stream, __nv_bfloat16 *x,
                             const __nv_bfloat16 *out,
                             const __nv_bfloat16 *gate, int rows,
                             int hidden_dim) {
  gated_residual_add_bf16_kernel<<<rows, THREADS, 0, stream>>>(
      x, out, gate, rows, hidden_dim);
  check_cuda(cudaPeekAtLastError(), "Launch gated_residual_add_bf16_kernel");
}

void residual_add(cudaStream_t stream, __nv_bfloat16 *x,
                       const __nv_bfloat16 *out, std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  residual_add_bf16_kernel<<<grid, THREADS, 0, stream>>>(x, out, count);
  check_cuda(cudaPeekAtLastError(), "Launch residual_add_bf16_kernel");
}

void fused_swiglu_quant(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *gate_up, QuantizedActView out_act,
                        int rows, int mlp_dim) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(mlp_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  dispatch_act_format(format, [&]<ActFormat F>() {
    fused_swiglu_quant_kernel<F><<<rows, THREADS, smem_bytes, stream>>>(
        gate_up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  });
  check_cuda(cudaPeekAtLastError(), "Launch fused_swiglu_quant_kernel");
}

void fused_swiglu_quant_split(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *gate,
                              const __nv_bfloat16 *up, QuantizedActView out_act,
                              int rows, int mlp_dim) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(mlp_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  dispatch_act_format(format, [&]<ActFormat F>() {
    fused_swiglu_quant_split_kernel<F><<<rows, THREADS, smem_bytes, stream>>>(
        gate, up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  });
  check_cuda(cudaPeekAtLastError(), "Launch fused_swiglu_quant_split_kernel");
}

void per_head_rmsnorm_rope_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                                   const __nv_bfloat16 *weight,
                                   const float *rope_cos, const float *rope_sin,
                                   int tokens, int num_heads, int head_dim,
                                   float eps, RopeLayout layout) {
  if (head_dim != 128) {
    throw std::invalid_argument("per_head_rmsnorm_rope requires head_dim=128.");
  }
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int total_warps = tokens * num_heads;
  const int grid = (total_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  if (layout == RopeLayout::INTERLEAVED) {
    per_head_rmsnorm_rope_128_kernel<RopeLayout::INTERLEAVED>
        <<<grid, THREADS, 0, stream>>>(x, weight, rope_cos, rope_sin, tokens,
                                       num_heads, eps);
  } else if (layout == RopeLayout::SPLIT_HALF) {
    per_head_rmsnorm_rope_128_kernel<RopeLayout::SPLIT_HALF>
        <<<grid, THREADS, 0, stream>>>(x, weight, rope_cos, rope_sin, tokens,
                                       num_heads, eps);
  } else {
    per_head_rmsnorm_rope_128_kernel<RopeLayout::NONE>
        <<<grid, THREADS, 0, stream>>>(x, weight, nullptr, nullptr, tokens,
                                       num_heads, eps);
  }
  check_cuda(cudaPeekAtLastError(), "Launch per_head_rmsnorm_rope_128_kernel");
}

void per_head_rmsnorm_rope_to_fp8_k(cudaStream_t stream,
                                    const __nv_bfloat16 *k_bf16,
                                    const __nv_bfloat16 *weight,
                                    const float *rope_cos,
                                    const float *rope_sin, std::uint8_t *k_fp8,
                                    float *k_sc, int tokens, int num_kv_heads,
                                    int head_dim, float eps,
                                    RopeLayout layout) {
  if (head_dim != 128) {
    throw std::invalid_argument(
        "per_head_rmsnorm_rope_to_fp8_k requires head_dim=128.");
  }
  const int num_kv_tiles = (tokens + 63) / 64;
  const int padded_kv = num_kv_tiles * 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads));
  if (layout == RopeLayout::INTERLEAVED) {
    per_head_rmsnorm_rope_to_fp8_k_128_kernel<RopeLayout::INTERLEAVED>
        <<<grid, THREADS, 0, stream>>>(k_bf16, weight, rope_cos, rope_sin,
                                       k_fp8, k_sc, tokens, padded_kv,
                                       num_kv_heads, eps);
  } else if (layout == RopeLayout::SPLIT_HALF) {
    per_head_rmsnorm_rope_to_fp8_k_128_kernel<RopeLayout::SPLIT_HALF>
        <<<grid, THREADS, 0, stream>>>(k_bf16, weight, rope_cos, rope_sin,
                                       k_fp8, k_sc, tokens, padded_kv,
                                       num_kv_heads, eps);
  } else {
    per_head_rmsnorm_rope_to_fp8_k_128_kernel<RopeLayout::NONE>
        <<<grid, THREADS, 0, stream>>>(k_bf16, weight, nullptr, nullptr, k_fp8,
                                       k_sc, tokens, padded_kv, num_kv_heads,
                                       eps);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch per_head_rmsnorm_rope_to_fp8_k_128_kernel");
}

void rmsnorm_modulate(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *norm_weight,
                           const __nv_bfloat16 *scale,
                           const __nv_bfloat16 *shift, __nv_bfloat16 *out,
                           int rows, int hidden_dim, float eps) {
  rmsnorm_modulate_bf16_kernel<<<rows, THREADS, 0, stream>>>(
      x, norm_weight, scale, shift, out, hidden_dim, eps);
  check_cuda(cudaPeekAtLastError(), "Launch rmsnorm_modulate_bf16_kernel");
}

void gelu_tanh_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                            std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  gelu_tanh_bf16_inplace_kernel<<<grid, THREADS, 0, stream>>>(x, count);
  check_cuda(cudaPeekAtLastError(), "Launch gelu_tanh_bf16_inplace_kernel");
}

void silu_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                       std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  silu_bf16_inplace_kernel<<<grid, THREADS, 0, stream>>>(x, count);
  check_cuda(cudaPeekAtLastError(), "Launch silu_bf16_inplace_kernel");
}

void swiglu_concat(cudaStream_t stream, const __nv_bfloat16 *mlp_in,
                        __nv_bfloat16 *out, int rows, int mlp_dim) {
  if ((mlp_dim % 4) != 0) {
    throw std::invalid_argument("swiglu_concat requires mlp_dim % 4 == 0");
  }
  if ((mlp_dim % 8) == 0) {
    const int vec8_cols = mlp_dim >> 3;
    const dim3 grid(static_cast<unsigned>((vec8_cols + THREADS - 1) / THREADS),
                    static_cast<unsigned>(rows));
    swiglu_concat_bf16_vec8_kernel<<<grid, THREADS, 0, stream>>>(mlp_in, out,
                                                                 mlp_dim);
  } else {
    const std::size_t total = static_cast<std::size_t>(rows) * (mlp_dim >> 2);
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    swiglu_concat_bf16_kernel<<<grid, THREADS, 0, stream>>>(mlp_in, out, rows,
                                                            mlp_dim);
  }
  check_cuda(cudaPeekAtLastError(), "Launch swiglu_concat_bf16_kernel");
}

void swiglu_split(cudaStream_t stream, const __nv_bfloat16 *gate,
                       const __nv_bfloat16 *up, __nv_bfloat16 *out, int rows,
                       int mlp_dim) {
  if ((mlp_dim % 4) != 0) {
    throw std::invalid_argument("swiglu_split requires mlp_dim % 4 == 0");
  }
  const std::size_t total = static_cast<std::size_t>(rows) * (mlp_dim >> 2);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  swiglu_split_bf16_kernel<<<grid, THREADS, 0, stream>>>(gate, up, out, rows,
                                                         mlp_dim);
  check_cuda(cudaPeekAtLastError(), "Launch swiglu_split_bf16_kernel");
}

void nchw_to_nhwc(cudaStream_t stream, const float *in_nchw,
                           __nv_bfloat16 *out_nhwc, int channels, int h,
                           int w) {
  const int hw = h * w;
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  nchw_f32_to_nhwc_bf16_kernel<<<grid, THREADS, 0, stream>>>(in_nchw, out_nhwc,
                                                             channels, hw);
  check_cuda(cudaPeekAtLastError(), "Launch nchw_f32_to_nhwc_bf16_kernel");
}

void nhwc_to_nchw(cudaStream_t stream, const __nv_bfloat16 *in_nhwc,
                           float *out_nchw, int channels, int h, int w) {
  const int hw = h * w;
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  nhwc_bf16_to_nchw_f32_kernel<<<grid, THREADS, 0, stream>>>(in_nhwc, out_nchw,
                                                             channels, hw);
  check_cuda(cudaPeekAtLastError(), "Launch nhwc_bf16_to_nchw_f32_kernel");
}

void vec_add(cudaStream_t stream, const __nv_bfloat16 *a,
                  const __nv_bfloat16 *b, __nv_bfloat16 *out,
                  std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  vec_add_bf16_kernel<<<grid, THREADS, 0, stream>>>(a, b, out, count);
  check_cuda(cudaPeekAtLastError(), "Launch vec_add_bf16_kernel");
}

void build_1d_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                          int seq_len, int head_dim, float theta) {
  const int half_dim = head_dim / 2;
  const int total = seq_len * half_dim;
  const int grid = (total + THREADS - 1) / THREADS;
  build_1d_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, seq_len, half_dim, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_1d_rope_tables_kernel");
}

void build_1d_rope_tables_padded(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int seq_len, int valid_len,
                                 int head_dim, float theta) {
  const int half_dim = head_dim / 2;
  const int total = seq_len * half_dim;
  const int grid = (total + THREADS - 1) / THREADS;
  build_1d_rope_tables_padded_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, seq_len, valid_len, half_dim, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_1d_rope_tables_padded_kernel");
}

void sinusoidal_timestep_embed(cudaStream_t stream, float timestep_scaled,
                                    __nv_bfloat16 *out_bf16, int dim) {
  sinusoidal_timestep_embed_kernel<<<1, dim / 2, 0, stream>>>(timestep_scaled,
                                                              out_bf16, dim);
  check_cuda(cudaPeekAtLastError(), "Launch sinusoidal_timestep_embed_kernel");
}

void sinusoidal_timestep_embed_ptr(cudaStream_t stream,
                                        const float *d_timestep_scaled_f32,
                                        __nv_bfloat16 *out_bf16, int dim) {
  sinusoidal_timestep_embed_ptr_kernel<<<1, dim / 2, 0, stream>>>(
      d_timestep_scaled_f32, out_bf16, dim);
  check_cuda(cudaPeekAtLastError(),
             "Launch sinusoidal_timestep_embed_ptr_kernel");
}

} // namespace mdit::gpu
