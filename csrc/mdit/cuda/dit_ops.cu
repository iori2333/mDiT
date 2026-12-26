#include "cuda/dit_ops.hpp"
#include "cuda/mma_sm80.cuh"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;
constexpr float FP8_E4M3_MAX = 448.0F;
constexpr float FP8_ACT_RANGE = 16.0F;
constexpr float NVFP4_E2M1_MAX = 6.0F;
constexpr float QK_FP8_RANGE = 8.0F;

struct Maximum {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__device__ __forceinline__ float decode_e4m3_nonneg_scale(std::uint8_t bits) {
  const std::uint16_t h_bits = static_cast<std::uint16_t>(bits) << 7;
  return __half2float(__ushort_as_half(h_bits)) * 256.0F;
}

__device__ __forceinline__ std::uint32_t quantize_i8x4(float2 p0, float2 p1,
                                                       float inv_scale) {
  const int q0 = max(-127, min(127, __float2int_rn(p0.x * inv_scale)));
  const int q1 = max(-127, min(127, __float2int_rn(p0.y * inv_scale)));
  const int q2 = max(-127, min(127, __float2int_rn(p1.x * inv_scale)));
  const int q3 = max(-127, min(127, __float2int_rn(p1.y * inv_scale)));
  return (static_cast<std::uint32_t>(q0) & 0xFFU) |
         ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
         ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
         ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
}

__device__ __forceinline__ std::uint32_t quantize_fp8x4(float2 p0, float2 p1,
                                                        float inv_scale) {
  const __nv_fp8x2_storage_t lo =
      __nv_cvt_float2_to_fp8x2(make_float2(p0.x * inv_scale, p0.y * inv_scale),
                               __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi =
      __nv_cvt_float2_to_fp8x2(make_float2(p1.x * inv_scale, p1.y * inv_scale),
                               __NV_SATFINITE, __NV_E4M3);
  return static_cast<std::uint32_t>(lo) |
         (static_cast<std::uint32_t>(hi) << 16);
}

__device__ __forceinline__ std::uint16_t
quantize_nvfp4_group16(float2 p0, float2 p1, float row_scale_2, float inv_6_s2,
                       std::uint8_t &out_block_scale) {
  float bmax =
      fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFU, bmax, 1));
  bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFU, bmax, 2));

  std::uint8_t e4m3_bits = 0U;
  float inv_eff = 0.0F;
  if (bmax > 0.0F && row_scale_2 > 0.0F) {
    e4m3_bits = static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(bmax * inv_6_s2, __NV_SATFINITE, __NV_E4M3));
    const float eff_scale = decode_e4m3_nonneg_scale(e4m3_bits) * row_scale_2;
    if (eff_scale > 0.0F) {
      inv_eff = 1.0F / eff_scale;
    }
  }
  out_block_scale = e4m3_bits;

  const __nv_fp4x2_storage_t b0 = __nv_cvt_float2_to_fp4x2(
      make_float2(p0.x * inv_eff, p0.y * inv_eff), __NV_E2M1, cudaRoundNearest);
  const __nv_fp4x2_storage_t b1 = __nv_cvt_float2_to_fp4x2(
      make_float2(p1.x * inv_eff, p1.y * inv_eff), __NV_E2M1, cudaRoundNearest);
  return static_cast<std::uint16_t>(static_cast<std::uint8_t>(b0)) |
         (static_cast<std::uint16_t>(static_cast<std::uint8_t>(b1)) << 8);
}

__device__ __forceinline__ void
store_nvfp4_k128_scales(uint2 *__restrict__ out_blk_u2, int k128_idx,
                        std::size_t row, std::size_t rows,
                        std::uint8_t blk_scale) {
  const unsigned s = static_cast<unsigned>(blk_scale);
  const unsigned b0 = __shfl_sync(0xFFFFFFFFU, s, 0);
  const unsigned b1 = __shfl_sync(0xFFFFFFFFU, s, 4);
  const unsigned b2 = __shfl_sync(0xFFFFFFFFU, s, 8);
  const unsigned b3 = __shfl_sync(0xFFFFFFFFU, s, 12);
  const unsigned b4 = __shfl_sync(0xFFFFFFFFU, s, 16);
  const unsigned b5 = __shfl_sync(0xFFFFFFFFU, s, 20);
  const unsigned b6 = __shfl_sync(0xFFFFFFFFU, s, 24);
  const unsigned b7 = __shfl_sync(0xFFFFFFFFU, s, 28);
  if ((threadIdx.x & 31) == 0) {
    const std::size_t row_stride = (rows + 1U) & ~static_cast<std::size_t>(1U);
    const std::uint32_t lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const std::uint32_t hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    out_blk_u2[static_cast<std::size_t>(k128_idx) * row_stride + row] =
        make_uint2(lo, hi);
    if ((rows & 1U) != 0U && row + 1U == rows) {
      out_blk_u2[static_cast<std::size_t>(k128_idx) * row_stride + rows] =
          make_uint2(0U, 0U);
    }
  }
}

__device__ __forceinline__ float silu_f32(float x) {
  return x * __frcp_rn(1.0F + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float SQRT_2_OVER_PI = 0.7978845608028654F;
  constexpr float GELU_COEFF = 0.044715F;
  constexpr float NEG_TWO_LOG2_E = -2.8853900817779268F;
  const float inner = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
  const float u = fmaxf(-10.0F, fminf(10.0F, inner));
  float exp_term;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp_term) : "f"(NEG_TWO_LOG2_E * u));
  return x * __frcp_rn(1.0F + exp_term);
}

__device__ __forceinline__ void load_bf16x4(const uint2 *ptr, float2 &p0,
                                            float2 &p1) {
  const uint2 raw = *ptr;
  p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
  p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
}

__device__ __forceinline__ uint2 pack_bf16x4(float2 p0, float2 p1) {
  const __nv_bfloat162 b0 = __float22bfloat162_rn(p0);
  const __nv_bfloat162 b1 = __float22bfloat162_rn(p1);
  return make_uint2(*reinterpret_cast<const std::uint32_t *>(&b0),
                    *reinterpret_cast<const std::uint32_t *>(&b1));
}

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

__global__ void weighted_sum_axis1_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ weights, __nv_bfloat16 *__restrict__ out,
    int batch, int n, int dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  const std::size_t total =
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(dim);
  if (idx >= total) {
    return;
  }
  const int b = static_cast<int>(idx / dim);
  const int d = static_cast<int>(idx % dim);
  float acc = 0.0F;
  const __nv_bfloat16 *base =
      x + static_cast<std::size_t>(b) * static_cast<std::size_t>(n) * dim + d;
  for (int k = 0; k < n; ++k) {
    acc += __bfloat162float(base[static_cast<std::size_t>(k) * dim]) *
           __bfloat162float(weights[k]);
  }
  out[idx] = __float2bfloat16(acc);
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

// FLUX.3 4D RoPE (t, row, col, l), axes_dim = [32, 32, 32, 32] (16 pairs/axis).
// Image tokens first: (0, row * image_rope_scale, col * image_rope_scale, 0);
// Text tokens second: (0, 0, 0, tok_idx).
__global__ void build_flux3_rope_tables_kernel(float *__restrict__ cos_out,
                                               float *__restrict__ sin_out,
                                               int lat_h, int lat_w,
                                               int text_len, float theta,
                                               float image_rope_scale) {
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + text_len;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16; // 0:t, 1:row, 2:col, 3:l
  const int band = pair % 16;

  double coord = 0.0;
  if (tok < img_tokens) {
    if (axis == 1) {
      coord = static_cast<double>(tok / lat_w) *
              static_cast<double>(image_rope_scale);
    } else if (axis == 2) {
      coord = static_cast<double>(tok % lat_w) *
              static_cast<double>(image_rope_scale);
    }
  } else {
    if (axis == 3) {
      coord = static_cast<double>(tok - img_tokens);
    }
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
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

__global__ void flux_timestep_embed_ptr_kernel(
    const float *__restrict__ d_timestep, __nv_bfloat16 *__restrict__ out,
    int dim) {
  const int half = dim / 2;
  const int i = threadIdx.x;
  if (i >= half) {
    return;
  }
  const double t = static_cast<double>(d_timestep[0]);
  const double freq =
      exp(-log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
  const double phase = t * freq;
  out[i] = __float2bfloat16(static_cast<float>(cos(phase)));
  out[i + half] = __float2bfloat16(static_cast<float>(sin(phase)));
}

__global__ void build_flux3_rope_image_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int lat_h,
    int lat_w, float l_index, float theta, float image_rope_scale) {
  const int tokens = lat_h * lat_w;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16; // 0:t, 1:row, 2:col, 3:l
  const int band = pair % 16;

  double coord = 0.0;
  if (axis == 1) {
    coord = static_cast<double>(tok / lat_w) *
            static_cast<double>(image_rope_scale);
  } else if (axis == 2) {
    coord = static_cast<double>(tok % lat_w) *
            static_cast<double>(image_rope_scale);
  } else if (axis == 3) {
    coord = static_cast<double>(l_index);
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_flux3_rope_text_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int text_len,
    float theta) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= text_len * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair / 16;
  const int band = pair % 16;
  const double coord = (axis == 3) ? static_cast<double>(tok) : 0.0;
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * band) / 32.0);
  const double angle = coord * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_krea2_rope_image_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int h_patches,
    int w_patches, float index, float theta) {
  const int tokens = h_patches * w_patches;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  double angle = 0.0;
  if (pair < 16) {
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * pair) / 32.0);
    angle = static_cast<double>(index) * omega;
  } else if (pair < 40) {
    const int p = pair - 16;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(tok / w_patches) * omega;
  } else {
    const int p = pair - 40;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(tok % w_patches) * omega;
  }
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_krea2_rope_text_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int txt_len) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= txt_len * 64) {
    return;
  }
  cos_out[idx] = 1.0F;
  sin_out[idx] = 0.0F;
}

__global__ void flow_init_sdedit_f32_kernel(float *__restrict__ latent,
                                            const float *__restrict__ noise,
                                            std::size_t count, float sigma) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float one_minus = 1.0F - sigma;
    latent[idx] = sigma * noise[idx] + one_minus * latent[idx];
  }
}

__global__ void flow_euler_cfg_step_ptr_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, std::size_t count, float cfg_scale,
    const float *__restrict__ d_dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float vu = v_uncond[idx];
    const float v = vu + cfg_scale * (v_cond[idx] - vu);
    x[idx] += d_dt[0] * v;
  }
}

__global__ void flow_euler_step_ptr_f32_kernel(
    float *__restrict__ x, const float *__restrict__ model_out,
    std::size_t count, const float *__restrict__ d_dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] += d_dt[0] * model_out[idx];
  }
}

template <bool HAS_RESIDUAL>
__global__ void layernorm_adaln_spans_bf16_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate_a,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ scale_a,
    const __nv_bfloat16 *__restrict__ shift_a, int split_row,
    const __nv_bfloat16 *__restrict__ scale_b,
    const __nv_bfloat16 *__restrict__ shift_b, int split_row2,
    const __nv_bfloat16 *__restrict__ prev_gate_c,
    const __nv_bfloat16 *__restrict__ scale_c,
    const __nv_bfloat16 *__restrict__ shift_c,
    __nv_bfloat16 *__restrict__ out_bf16, int hidden_dim, float eps) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float mean_shared;
  __shared__ float inv_std_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const bool use_c =
      (scale_c != nullptr) && (split_row2 >= 0) &&
      (static_cast<int>(row) >= split_row2);
  const bool use_b = !use_c && (static_cast<int>(row) >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const __nv_bfloat16 *pg = nullptr;
  if constexpr (HAS_RESIDUAL) {
    if (use_c && prev_gate_c != nullptr) {
      pg = prev_gate_c;
    } else if (use_b && prev_gate_b != nullptr) {
      pg = prev_gate_b;
    } else {
      pg = prev_gate_a;
    }
  }
  const auto *pg_v = reinterpret_cast<const uint2 *>(pg);
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      use_c ? scale_c : ((scale_b != nullptr && use_b) ? scale_b : scale_a));
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      use_c ? shift_c : ((shift_b != nullptr && use_b) ? shift_b : shift_a));
  auto *out_v = reinterpret_cast<uint2 *>(out_bf16) + row * vec_cols;

  float sum = 0.0F;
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
      load_bf16x4(&updated, p0, p1);
    } else {
      s_staged[col4] = x_v[col4];
    }
    sum += p0.x + p0.y + p1.x + p1.y;
  }
  const float total_sum = BlockReduce(reduction).Sum(sum);
  if (threadIdx.x == 0) {
    mean_shared = total_sum / static_cast<float>(hidden_dim);
  }
  __syncthreads();
  const float mean = mean_shared;

  float var_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(s_staged + col4, p0, p1);
    const float d0 = p0.x - mean;
    const float d1 = p0.y - mean;
    const float d2 = p1.x - mean;
    const float d3 = p1.y - mean;
    var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
  const float total_var = BlockReduce(reduction).Sum(var_sum);
  if (threadIdx.x == 0) {
    inv_std_shared = rsqrtf(total_var / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_std = inv_std_shared;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * ((p0.x - mean) * inv_std) + shp0.x;
    p0.y = (1.0F + scp0.y) * ((p0.y - mean) * inv_std) + shp0.y;
    p1.x = (1.0F + scp1.x) * ((p1.x - mean) * inv_std) + shp1.x;
    p1.y = (1.0F + scp1.y) * ((p1.y - mean) * inv_std) + shp1.y;
    out_v[col4] = pack_bf16x4(p0, p1);
  }
}

template <ActFormat FORMAT, bool HAS_RESIDUAL>
__global__ void fused_layernorm_adaln_quant_spans_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate_a,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ scale_a,
    const __nv_bfloat16 *__restrict__ shift_a, int split_row,
    const __nv_bfloat16 *__restrict__ scale_b,
    const __nv_bfloat16 *__restrict__ shift_b, int split_row2,
    const __nv_bfloat16 *__restrict__ prev_gate_c,
    const __nv_bfloat16 *__restrict__ scale_c,
    const __nv_bfloat16 *__restrict__ shift_c, void *__restrict__ out_data,
    std::uint8_t *__restrict__ out_block_scales,
    float *__restrict__ out_row_scales, int rows, int hidden_dim, float eps) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float mean_shared;
  __shared__ float inv_std_shared;
  __shared__ float row_scale_shared;

  const int vec_cols = hidden_dim >> 2;
  const std::size_t row = blockIdx.x;
  const bool use_c =
      (scale_c != nullptr) && (split_row2 >= 0) &&
      (static_cast<int>(row) >= split_row2);
  const bool use_b = !use_c && (static_cast<int>(row) >= split_row);
  auto *x_v = reinterpret_cast<uint2 *>(x) + row * vec_cols;
  const auto *res_v =
      HAS_RESIDUAL ? (reinterpret_cast<const uint2 *>(residual) + row * vec_cols)
                   : nullptr;
  const __nv_bfloat16 *pg = nullptr;
  if constexpr (HAS_RESIDUAL) {
    if (use_c && prev_gate_c != nullptr) {
      pg = prev_gate_c;
    } else if (use_b && prev_gate_b != nullptr) {
      pg = prev_gate_b;
    } else {
      pg = prev_gate_a;
    }
  }
  const auto *pg_v = reinterpret_cast<const uint2 *>(pg);
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      use_c ? scale_c : ((scale_b != nullptr && use_b) ? scale_b : scale_a));
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      use_c ? shift_c : ((shift_b != nullptr && use_b) ? shift_b : shift_a));

  float sum = 0.0F;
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
      load_bf16x4(&updated, p0, p1);
    } else {
      s_staged[col4] = x_v[col4];
    }
    sum += p0.x + p0.y + p1.x + p1.y;
  }
  const float total_sum = BlockReduce(reduction).Sum(sum);
  if (threadIdx.x == 0) {
    mean_shared = total_sum / static_cast<float>(hidden_dim);
  }
  __syncthreads();
  const float mean = mean_shared;

  float var_sum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(s_staged + col4, p0, p1);
    const float d0 = p0.x - mean;
    const float d1 = p0.y - mean;
    const float d2 = p1.x - mean;
    const float d3 = p1.y - mean;
    var_sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
  }
  const float total_var = BlockReduce(reduction).Sum(var_sum);
  if (threadIdx.x == 0) {
    inv_std_shared = rsqrtf(total_var / static_cast<float>(hidden_dim) + eps);
  }
  __syncthreads();
  const float inv_std = inv_std_shared;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * ((p0.x - mean) * inv_std) + shp0.x;
    p0.y = (1.0F + scp0.y) * ((p0.y - mean) * inv_std) + shp0.y;
    p1.x = (1.0F + scp1.x) * ((p1.x - mean) * inv_std) + shp1.x;
    p1.y = (1.0F + scp1.y) * ((p1.y - mean) * inv_std) + shp1.y;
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

__global__ void quantize_rows_i8_vec4(const __nv_bfloat16 *__restrict__ input,
                                      std::int8_t *__restrict__ quantized,
                                      float *__restrict__ scales, int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec_cols = columns >> 2;
  const std::size_t row_vec_offset =
      static_cast<std::size_t>(blockIdx.x) * vec_cols;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row_vec_offset;
  auto *out_vec = reinterpret_cast<std::uint32_t *>(quantized) + row_vec_offset;

  // Single-pass DRAM read for common DiT hidden widths (<= 8192 -> <= 8 uint2/thread).
  constexpr int MAX_CACHED = 8;
  if (vec_cols <= THREADS * MAX_CACHED) {
    uint2 cached[MAX_CACHED];
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < MAX_CACHED; ++i) {
      const int col4 = static_cast<int>(threadIdx.x) + i * THREADS;
      if (col4 < vec_cols) {
        const uint2 raw = in_vec[col4];
        cached[i] = raw;
        float2 p0, p1;
        load_bf16x4(&raw, p0, p1);
        maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
        maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
      }
    }
    const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
    if (threadIdx.x == 0) {
      row_scale = fmaxf(row_maximum, 1.0e-8F) / 127.0F;
      scales[blockIdx.x] = row_scale;
    }
    __syncthreads();
    const float inv_s = 1.0F / row_scale;
#pragma unroll
    for (int i = 0; i < MAX_CACHED; ++i) {
      const int col4 = static_cast<int>(threadIdx.x) + i * THREADS;
      if (col4 < vec_cols) {
        float2 p0, p1;
        load_bf16x4(&cached[i], p0, p1);
        out_vec[col4] = quantize_i8x4(p0, p1, inv_s);
      }
    }
    return;
  }

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / 127.0F;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    out_vec[col4] = quantize_i8x4(p0, p1, inv_s);
  }
}

// Single-HBM-read row-wise FP8 quantization using uint4 (8 BF16s) + dynamic
// SMEM staging (for cols % 8 == 0 && cols <= 8192 -> 33% less HBM traffic).
__global__ void quantize_rows_fp8_vec8_smem(
    const __nv_bfloat16 *__restrict__ input, std::uint8_t *__restrict__ quantized,
    float *__restrict__ scales, int columns) {
  extern __shared__ uint4 s_row_u4[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec8_cols = columns >> 3;
  const std::size_t row_off = static_cast<std::size_t>(blockIdx.x) * vec8_cols;
  const auto *in_v8 = reinterpret_cast<const uint4 *>(input) + row_off;
  auto *out_v8 = reinterpret_cast<uint2 *>(quantized) + row_off;

  float maximum = 0.0F;
  for (int col8 = threadIdx.x; col8 < vec8_cols; col8 += THREADS) {
    const uint4 raw = in_v8[col8];
    s_row_u4[col8] = raw;
    const float2 p0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 p1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    const float2 p2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    const float2 p3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)),
                                   fmaxf(fabsf(p1.x), fabsf(p1.y))));
    maximum = fmaxf(maximum, fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)),
                                   fmaxf(fabsf(p3.x), fabsf(p3.y))));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / FP8_ACT_RANGE;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col8 = threadIdx.x; col8 < vec8_cols; col8 += THREADS) {
    const uint4 raw = s_row_u4[col8];
    const float2 p0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 p1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    const float2 p2 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    const float2 p3 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    out_v8[col8] =
        make_uint2(quantize_fp8x4(p0, p1, inv_s), quantize_fp8x4(p2, p3, inv_s));
  }
}

__global__ void quantize_rows_fp8_vec4(const __nv_bfloat16 *__restrict__ input,
                                       std::uint8_t *__restrict__ quantized,
                                       float *__restrict__ scales,
                                       int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale;

  const int vec_cols = columns >> 2;
  const std::size_t row_vec_offset =
      static_cast<std::size_t>(blockIdx.x) * vec_cols;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row_vec_offset;
  auto *out_vec = reinterpret_cast<std::uint32_t *>(quantized) + row_vec_offset;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale = fmaxf(row_maximum, 1.0e-8F) / FP8_ACT_RANGE;
    scales[blockIdx.x] = row_scale;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale;

  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    out_vec[col4] = quantize_fp8x4(p0, p1, inv_s);
  }
}

__global__ void quantize_rows_fp8_prescaled_vec8(
    const __nv_bfloat16 *__restrict__ input, std::uint8_t *__restrict__ quantized,
    const float *__restrict__ scales, int rows, int columns) {
  const int vec8_cols = columns >> 3;
  const std::size_t total = static_cast<std::size_t>(rows) * vec8_cols;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = static_cast<int>(idx / vec8_cols);
  const float s = fmaxf(scales[row], 1.0e-8F);
  const float inv_s = 1.0F / s;
  const uint4 raw = reinterpret_cast<const uint4 *>(input)[idx];
  const float2 p0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
  const float2 p1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
  const float2 p2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
  const float2 p3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
  const std::uint32_t lo = quantize_fp8x4(p0, p1, inv_s);
  const std::uint32_t hi = quantize_fp8x4(p2, p3, inv_s);
  reinterpret_cast<uint2 *>(quantized)[idx] = make_uint2(lo, hi);
}

__global__ void
quantize_rows_nvfp4_vec4(const __nv_bfloat16 *__restrict__ input,
                         std::uint8_t *__restrict__ quantized,
                         std::uint8_t *__restrict__ block_scales,
                         float *__restrict__ row_scales, int rows,
                         int columns) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_2_shared;

  const int vec_cols = columns >> 2;
  const int k128_groups = (columns + 127) >> 7;
  const std::size_t row = blockIdx.x;
  const auto *in_vec = reinterpret_cast<const uint2 *>(input) + row * vec_cols;
  auto *out_u16 = reinterpret_cast<std::uint16_t *>(quantized) + row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(block_scales);

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += THREADS) {
    float2 p0, p1;
    load_bf16x4(in_vec + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_maximum = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale_2_shared = (row_maximum > 0.0F)
                             ? (row_maximum / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    row_scales[row] = row_scale_2_shared;
  }
  __syncthreads();
  const float s2 = row_scale_2_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
  for (int base = 0; base < aligned_vec_cols; base += THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(in_vec + col4, p0, p1);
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

template <bool HAS_RESIDUAL>
__global__ void fused_rmsnorm_adaln_quant_dual_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ prev_gate,
    const __nv_bfloat16 *__restrict__ norm_weight,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, int split_row,
    const __nv_bfloat16 *__restrict__ prev_gate_b,
    const __nv_bfloat16 *__restrict__ mod_scale_b,
    const __nv_bfloat16 *__restrict__ mod_shift_b,
    void *__restrict__ out_nv4_data,
    std::uint8_t *__restrict__ out_nv4_block_scales,
    float *__restrict__ out_nv4_row_scales, void *__restrict__ out_fp8_data,
    float *__restrict__ out_fp8_row_scales, int rows, int hidden_dim,
    float eps) {
  extern __shared__ uint2 s_staged[];
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float inv_rms_shared;
  __shared__ float nv4_scale_shared;
  __shared__ float fp8_scale_shared;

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
  const auto *sc_v = reinterpret_cast<const uint2 *>(
      (use_b && mod_scale_b != nullptr) ? mod_scale_b : mod_scale);
  const auto *sh_v = reinterpret_cast<const uint2 *>(
      (use_b && mod_shift_b != nullptr) ? mod_shift_b : mod_shift);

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
    float2 p0, p1, wp0, wp1, scp0, scp1, shp0, shp1;
    load_bf16x4(s_staged + col4, p0, p1);
    load_bf16x4(w_v + col4, wp0, wp1);
    load_bf16x4(sc_v + col4, scp0, scp1);
    load_bf16x4(sh_v + col4, shp0, shp1);
    p0.x = (1.0F + scp0.x) * (p0.x * inv_rms * wp0.x) + shp0.x;
    p0.y = (1.0F + scp0.y) * (p0.y * inv_rms * wp0.y) + shp0.y;
    p1.x = (1.0F + scp1.x) * (p1.x * inv_rms * wp1.x) + shp1.x;
    p1.y = (1.0F + scp1.y) * (p1.y * inv_rms * wp1.y) + shp1.y;
    s_staged[col4] = pack_bf16x4(p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    nv4_scale_shared = (row_max > 0.0F)
                           ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                           : 1.0F;
    fp8_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    out_nv4_row_scales[row] = nv4_scale_shared;
    out_fp8_row_scales[row] = fp8_scale_shared;
  }
  __syncthreads();

  const float s2 = nv4_scale_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);
  const float inv_fp8 = 1.0F / fp8_scale_shared;
  const int k128_groups = (hidden_dim + 127) >> 7;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  auto *out_u16 =
      reinterpret_cast<std::uint16_t *>(out_nv4_data) + row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(out_nv4_block_scales);
  auto *out_fp8_v =
      reinterpret_cast<std::uint32_t *>(out_fp8_data) + row * vec_cols;

  const int aligned_vec_cols = ((vec_cols + THREADS - 1) / THREADS) * THREADS;
  for (int base = 0; base < aligned_vec_cols; base += THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(s_staged + col4, p0, p1);
      out_fp8_v[col4] = quantize_fp8x4(p0, p1, inv_fp8);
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

template <ActFormat FORMAT>
__global__ void split_quantize_rows_w4a8_kernel(
    const __nv_bfloat16 *__restrict__ src_bf16,
    std::uint8_t *__restrict__ dst_data_base,
    float *__restrict__ dst_scales_base, int rows, int total_splits,
    int split_begin, int split_cols) {
  constexpr int Q_THREADS = 64;
  using BlockReduce = cub::BlockReduce<float, Q_THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_shared;

  const std::size_t row = blockIdx.x;
  const int s_out = static_cast<int>(blockIdx.y);
  const int s_in = split_begin + s_out;
  const int vec_cols = split_cols >> 2;
  const std::size_t total_vec_cols =
      static_cast<std::size_t>(total_splits) * static_cast<std::size_t>(vec_cols);
  const auto *in_v = reinterpret_cast<const uint2 *>(src_bf16) +
                     row * total_vec_cols +
                     static_cast<std::size_t>(s_in) * vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    if constexpr (FORMAT == ActFormat::INT8) {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / 127.0F;
    } else {
      row_scale_shared = fmaxf(row_max, 1.0e-8F) / FP8_ACT_RANGE;
    }
    dst_scales_base[static_cast<std::size_t>(s_out) * rows + row] =
        row_scale_shared;
  }
  __syncthreads();
  const float inv_s = 1.0F / row_scale_shared;
  auto *out_v = reinterpret_cast<std::uint32_t *>(
                    dst_data_base +
                    static_cast<std::size_t>(s_out) * rows * split_cols) +
                row * vec_cols;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    if constexpr (FORMAT == ActFormat::INT8) {
      out_v[col4] = quantize_i8x4(p0, p1, inv_s);
    } else {
      out_v[col4] = quantize_fp8x4(p0, p1, inv_s);
    }
  }
}

__global__ void split_quantize_rows_nvfp4_kernel(
    const __nv_bfloat16 *__restrict__ src_bf16,
    std::uint8_t *__restrict__ dst_packed_base,
    std::uint8_t *__restrict__ dst_blk_scales_base,
    float *__restrict__ dst_row_scales_base, int rows, int total_splits,
    int split_begin, int split_cols) {
  constexpr int Q_THREADS = 64;
  using BlockReduce = cub::BlockReduce<float, Q_THREADS>;
  __shared__ BlockReduce::TempStorage reduction;
  __shared__ float row_scale_2_shared;

  const std::size_t row = blockIdx.x;
  const int s_out = static_cast<int>(blockIdx.y);
  const int s_in = split_begin + s_out;
  const int vec_cols = split_cols >> 2;
  const int k128_groups = split_cols >> 7;
  const std::size_t rows_even =
      (static_cast<std::size_t>(rows) + 1U) & ~static_cast<std::size_t>(1U);
  const std::size_t total_vec_cols =
      static_cast<std::size_t>(total_splits) * static_cast<std::size_t>(vec_cols);
  const auto *in_v = reinterpret_cast<const uint2 *>(src_bf16) +
                     row * total_vec_cols +
                     static_cast<std::size_t>(s_in) * vec_cols;

  float maximum = 0.0F;
  for (int col4 = threadIdx.x; col4 < vec_cols; col4 += Q_THREADS) {
    float2 p0, p1;
    load_bf16x4(in_v + col4, p0, p1);
    maximum = fmaxf(maximum, fmaxf(fabsf(p0.x), fabsf(p0.y)));
    maximum = fmaxf(maximum, fmaxf(fabsf(p1.x), fabsf(p1.y)));
  }
  const float row_max = BlockReduce(reduction).Reduce(maximum, Maximum{});
  if (threadIdx.x == 0) {
    row_scale_2_shared = (row_max > 0.0F)
                             ? (row_max / (FP8_E4M3_MAX * NVFP4_E2M1_MAX))
                             : 1.0F;
    dst_row_scales_base[static_cast<std::size_t>(s_out) * rows + row] =
        row_scale_2_shared;
  }
  __syncthreads();
  const float s2 = row_scale_2_shared;
  const float inv_6_s2 = 1.0F / (NVFP4_E2M1_MAX * s2);

  const int warp = static_cast<int>(threadIdx.x) >> 5;
  auto *out_u16 =
      reinterpret_cast<std::uint16_t *>(
          dst_packed_base +
          static_cast<std::size_t>(s_out) * rows * (split_cols >> 1)) +
      row * vec_cols;
  auto *out_blk_u2 = reinterpret_cast<uint2 *>(
      dst_blk_scales_base + static_cast<std::size_t>(s_out) *
                                static_cast<std::size_t>(k128_groups) *
                                rows_even * 8U);

  const int aligned_vec_cols = ((vec_cols + Q_THREADS - 1) / Q_THREADS) * Q_THREADS;
  for (int base = 0; base < aligned_vec_cols; base += Q_THREADS) {
    const int col4 = base + static_cast<int>(threadIdx.x);
    const bool active = col4 < vec_cols;
    float2 p0 = make_float2(0.0F, 0.0F);
    float2 p1 = make_float2(0.0F, 0.0F);
    if (active) {
      load_bf16x4(in_v + col4, p0, p1);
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

__global__ void krea2_patchify_kernel(const float *__restrict__ latent_nchw,
                                      __nv_bfloat16 *__restrict__ tokens_bf16,
                                      int h, int w) {
  const int hp = h / 2;
  const int wp = w / 2;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  const int total = hp * wp * 64;
  if (idx >= total) {
    return;
  }
  const int tok = idx / 64;
  const int feat = idx % 64;
  const int py = tok / wp;
  const int px = tok % wp;
  const int c = feat / 4;
  const int ph = (feat % 4) / 2;
  const int pw = feat % 2;
  const int y = py * 2 + ph;
  const int x = px * 2 + pw;
  tokens_bf16[idx] = __float2bfloat16(
      latent_nchw[(static_cast<std::size_t>(c) * h + y) * w + x]);
}

__global__ void krea2_unpatchify_kernel(
    const __nv_bfloat16 *__restrict__ tokens_bf16, float *__restrict__ out_nchw,
    int h, int w) {
  const int hp = h / 2;
  const int wp = w / 2;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  const int total = hp * wp * 64;
  if (idx >= total) {
    return;
  }
  const int tok = idx / 64;
  const int feat = idx % 64;
  const int py = tok / wp;
  const int px = tok % wp;
  const int c = feat / 4;
  const int ph = (feat % 4) / 2;
  const int pw = feat % 2;
  const int y = py * 2 + ph;
  const int x = px * 2 + pw;
  out_nchw[(static_cast<std::size_t>(c) * h + y) * w + x] =
      __bfloat162float(tokens_bf16[idx]);
}

__global__ void flow_euler_step_f32_kernel(float *__restrict__ x,
                                           const float *__restrict__ model_out,
                                           std::size_t count, float dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] += dt * model_out[idx];
  }
}

__global__ void flow_euler_cfg_step_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, std::size_t count, float cfg_scale,
    float dt) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    const float vu = v_uncond[idx];
    const float v = vu + cfg_scale * (v_cond[idx] - vu);
    x[idx] += dt * v;
  }
}

__device__ __forceinline__ uint4 philox4x32_10(std::uint32_t c0,
                                               std::uint32_t c1,
                                               std::uint32_t k0,
                                               std::uint32_t k1) {
  std::uint32_t ctr0 = c0, ctr1 = c1, ctr2 = 0U, ctr3 = 0U;
  constexpr std::uint32_t M0 = 0xD2511F53U;
  constexpr std::uint32_t M1 = 0xCD9E8D57U;
  constexpr std::uint32_t W0 = 0x9E3779B9U;
  constexpr std::uint32_t W1 = 0xBB67AE85U;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const std::uint32_t hi0 = __umulhi(M0, ctr0);
    const std::uint32_t lo0 = M0 * ctr0;
    const std::uint32_t hi1 = __umulhi(M1, ctr2);
    const std::uint32_t lo1 = M1 * ctr2;
    ctr0 = hi1 ^ ctr1 ^ k0;
    ctr1 = lo1;
    ctr2 = hi0 ^ ctr3 ^ k1;
    ctr3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return make_uint4(ctr0, ctr1, ctr2, ctr3);
}

__global__ void fill_seeded_normal_f32_kernel(float *__restrict__ output,
                                              std::size_t count,
                                              std::uint64_t seed) {
  const std::size_t q_idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  const std::size_t base = q_idx * 4U;
  if (base >= count) {
    return;
  }
  const std::uint32_t k0 = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
  const std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32);
  const uint4 r = philox4x32_10(static_cast<std::uint32_t>(q_idx),
                                static_cast<std::uint32_t>(q_idx >> 32), k0, k1);
  constexpr float INV_2P32 = 2.3283064365386963e-10F;
  constexpr float TWO_PI = 6.2831853071795865F;
  const float u0 = (static_cast<float>(r.x) + 0.5F) * INV_2P32;
  const float u1 = (static_cast<float>(r.y) + 0.5F) * INV_2P32;
  const float u2 = (static_cast<float>(r.z) + 0.5F) * INV_2P32;
  const float u3 = (static_cast<float>(r.w) + 0.5F) * INV_2P32;
  const float r0 = sqrtf(-2.0F * logf(u0));
  const float r1 = sqrtf(-2.0F * logf(u2));
  float s0, c0, s1, c1;
  sincosf(TWO_PI * u1, &s0, &c0);
  sincosf(TWO_PI * u3, &s1, &c1);
  if (base + 0 < count) output[base + 0] = r0 * c0;
  if (base + 1 < count) output[base + 1] = r0 * s0;
  if (base + 2 < count) output[base + 2] = r1 * c1;
  if (base + 3 < count) output[base + 3] = r1 * s1;
}

// Krea 2 3-axis RoPE: head_dim=128 -> axes [32, 48, 48] -> pairs [16, 24, 24] = 64.
__global__ void build_krea2_rope_tables_kernel(float *__restrict__ cos_out,
                                               float *__restrict__ sin_out,
                                               int txt_len, int h_patches,
                                               int w_patches, float theta) {
  const int total_tokens = txt_len + h_patches * w_patches;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  float pos0 = 0.0F;
  float pos1 = 0.0F;
  float pos2 = 0.0F;
  if (tok >= txt_len) {
    const int img_i = tok - txt_len;
    pos1 = static_cast<float>(img_i / w_patches);
    pos2 = static_cast<float>(img_i % w_patches);
  }
  double angle = 0.0;
  if (pair < 16) {
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * pair) / 32.0);
    angle = static_cast<double>(pos0) * omega;
  } else if (pair < 40) {
    const int p = pair - 16;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(pos1) * omega;
  } else {
    const int p = pair - 40;
    const double omega =
        1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 48.0);
    angle = static_cast<double>(pos2) * omega;
  }
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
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

__global__ void krea2_timestep_embed_kernel(float timestep,
                                            __nv_bfloat16 *__restrict__ out,
                                            int dim) {
  const int half = dim / 2;
  const int i = threadIdx.x;
  if (i >= half) {
    return;
  }
  // ComfyUI flux timestep_embedding: freqs = exp(-log(10000) * arange(half) / half)
  // args = (t * 1000.0) * freqs; out = [cos(args), sin(args)].
  const double freq =
      exp(-log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
  const double arg = static_cast<double>(timestep) * 1000.0 * freq;
  out[i] = __float2bfloat16(static_cast<float>(cos(arg)));
  out[i + half] = __float2bfloat16(static_cast<float>(sin(arg)));
}

} // namespace

QuantizedActScratch allocate_act_scratch(DeviceId device, ActFormat format,
                                         int max_rows, int max_cols) {
  QuantizedActScratch scratch;
  const std::size_t elems =
      static_cast<std::size_t>(max_rows) * static_cast<std::size_t>(max_cols);
  switch (format) {
  case ActFormat::INT8: {
    const std::size_t padded_rows =
        (static_cast<std::size_t>(max_rows) + 127U) &
        ~static_cast<std::size_t>(127U);
    scratch.data = DeviceBuffer<std::byte>(
        device, padded_rows * static_cast<std::size_t>(max_cols));
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    scratch.row_padded_128 = true;
    return scratch;
  }
  case ActFormat::FP8:
    scratch.data = DeviceBuffer<std::byte>(device, elems);
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    return scratch;
  case ActFormat::NVFP4: {
    if ((max_cols % 16) != 0) {
      throw std::invalid_argument(
          "NVFP4 activation scratch requires max_cols % 16 == 0.");
    }
    const std::size_t rows_even = (static_cast<std::size_t>(max_rows) + 1U) &
                                  ~static_cast<std::size_t>(1U);
    const std::size_t k128_groups =
        static_cast<std::size_t>((max_cols + 127) / 128);
    scratch.data = DeviceBuffer<std::byte>(device, elems / 2);
    scratch.block_scales =
        DeviceBuffer<std::byte>(device, k128_groups * rows_even * 8U);
    scratch.row_scales =
        DeviceBuffer<float>(device, static_cast<std::size_t>(max_rows));
    return scratch;
  }
  }
  throw std::invalid_argument("Unsupported ActFormat.");
}

void bf16_linear(cublasHandle_t blas, cudaStream_t stream,
                 const __nv_bfloat16 *input, const __nv_bfloat16 *weights,
                 const __nv_bfloat16 *bias, __nv_bfloat16 *output, int rows,
                 int in_features, int out_features) {
  check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream");
  const float alpha = 1.0F;
  const float beta = 0.0F;
  // Row-major: Y[rows, out] = X[rows, in] @ W[out, in]^T
  // Col-major: Y^T[out, rows] = W^T[out, in]^T @ X^T[in, rows] = W[in, out]^T @ X^T
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features, rows,
                            in_features, &alpha, weights, CUDA_R_16BF,
                            in_features, input, CUDA_R_16BF, in_features, &beta,
                            output, CUDA_R_16BF, out_features,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "BF16 linear GEMM");
  if (bias != nullptr) {
    const std::size_t total =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(out_features);
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    add_bias_bf16_kernel<<<grid, THREADS, 0, stream>>>(output, bias, rows,
                                                       out_features);
    check_cuda(cudaPeekAtLastError(), "Launch add_bias_bf16_kernel");
  }
}

void quantize_rows_bf16(cudaStream_t stream, ActFormat format,
                        const __nv_bfloat16 *input, QuantizedActView out_act,
                        int rows, int cols) {
  if (rows <= 0 || cols <= 0 || (cols % 16) != 0) {
    throw std::invalid_argument("quantize_rows_bf16 requires cols % 16 == 0.");
  }
  if (format == ActFormat::INT8) {
    quantize_rows_i8_vec4<<<rows, THREADS, 0, stream>>>(
        input, static_cast<std::int8_t *>(out_act.data), out_act.row_scales,
        cols);
  } else if (format == ActFormat::FP8) {
    if ((cols % 8) == 0 && cols <= 8192) {
      const std::size_t smem_bytes =
          static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
      quantize_rows_fp8_vec8_smem<<<rows, THREADS, smem_bytes, stream>>>(
          input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales,
          cols);
    } else {
      quantize_rows_fp8_vec4<<<rows, THREADS, 0, stream>>>(
          input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales,
          cols);
    }
  } else if (format == ActFormat::NVFP4) {
    quantize_rows_nvfp4_vec4<<<rows, THREADS, 0, stream>>>(
        input, static_cast<std::uint8_t *>(out_act.data),
        static_cast<std::uint8_t *>(out_act.block_scales), out_act.row_scales,
        rows, cols);
  } else {
    throw std::invalid_argument("Unsupported ActFormat in quantize_rows_bf16.");
  }
  check_cuda(cudaPeekAtLastError(), "Launch quantize_rows_bf16");
}

void quantize_rows_fp8_prescaled(cudaStream_t stream,
                                 const __nv_bfloat16 *input,
                                 QuantizedActView out_act, int rows, int cols) {
  if (rows <= 0 || cols <= 0 || (cols % 8) != 0) {
    throw std::invalid_argument(
        "quantize_rows_fp8_prescaled requires cols % 8 == 0.");
  }
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 3);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  quantize_rows_fp8_prescaled_vec8<<<grid, THREADS, 0, stream>>>(
      input, static_cast<std::uint8_t *>(out_act.data), out_act.row_scales, rows,
      cols);
  check_cuda(cudaPeekAtLastError(), "Launch quantize_rows_fp8_prescaled");
}

void add_one_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *w,
                          std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  add_one_bf16_kernel<<<grid, THREADS, 0, stream>>>(w, count);
  check_cuda(cudaPeekAtLastError(), "Launch add_one_bf16_kernel");
}

void rms_norm_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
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

  if (format == ActFormat::NVFP4) {
    launch.template operator()<ActFormat::NVFP4>();
  } else if (format == ActFormat::FP8) {
    launch.template operator()<ActFormat::FP8>();
  } else if (format == ActFormat::INT8) {
    launch.template operator()<ActFormat::INT8>();
  } else {
    throw std::invalid_argument("Unsupported ActFormat.");
  }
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

void fused_residual_rmsnorm_adaln_quant_dual(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate, const __nv_bfloat16 *norm_weight,
    const __nv_bfloat16 *mod_scale, const __nv_bfloat16 *mod_shift,
    QuantizedActView out_nvfp4, QuantizedActView out_fp8, int rows,
    int hidden_dim, float eps, int split_row,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *mod_scale_b,
    const __nv_bfloat16 *mod_shift_b) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *nv4_blk = static_cast<std::uint8_t *>(out_nvfp4.block_scales);
  if (residual != nullptr) {
    fused_rmsnorm_adaln_quant_dual_kernel<true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, residual, prev_gate, norm_weight, mod_scale, mod_shift,
            split_row, prev_gate_b, mod_scale_b, mod_shift_b, out_nvfp4.data,
            nv4_blk, out_nvfp4.row_scales, out_fp8.data, out_fp8.row_scales,
            rows, hidden_dim, eps);
  } else {
    fused_rmsnorm_adaln_quant_dual_kernel<false>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, nullptr, nullptr, norm_weight, mod_scale, mod_shift, split_row,
            nullptr, mod_scale_b, mod_shift_b, out_nvfp4.data, nv4_blk,
            out_nvfp4.row_scales, out_fp8.data,
            out_fp8.row_scales, rows, hidden_dim, eps);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_rmsnorm_adaln_quant_dual_kernel");
}

void gated_residual_add_bf16(cudaStream_t stream, __nv_bfloat16 *x,
                             const __nv_bfloat16 *out,
                             const __nv_bfloat16 *gate, int rows,
                             int hidden_dim) {
  gated_residual_add_bf16_kernel<<<rows, THREADS, 0, stream>>>(
      x, out, gate, rows, hidden_dim);
  check_cuda(cudaPeekAtLastError(), "Launch gated_residual_add_bf16_kernel");
}

void residual_add_bf16(cudaStream_t stream, __nv_bfloat16 *x,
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
  if (format == ActFormat::NVFP4) {
    fused_swiglu_quant_kernel<ActFormat::NVFP4>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate_up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else if (format == ActFormat::FP8) {
    fused_swiglu_quant_kernel<ActFormat::FP8>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate_up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else if (format == ActFormat::INT8) {
    fused_swiglu_quant_kernel<ActFormat::INT8>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate_up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else {
    throw std::invalid_argument("Unsupported ActFormat for fused_swiglu_quant");
  }
  check_cuda(cudaPeekAtLastError(), "Launch fused_swiglu_quant_kernel");
}

void fused_swiglu_quant_split(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *gate,
                              const __nv_bfloat16 *up, QuantizedActView out_act,
                              int rows, int mlp_dim) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(mlp_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  if (format == ActFormat::NVFP4) {
    fused_swiglu_quant_split_kernel<ActFormat::NVFP4>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate, up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else if (format == ActFormat::FP8) {
    fused_swiglu_quant_split_kernel<ActFormat::FP8>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate, up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else if (format == ActFormat::INT8) {
    fused_swiglu_quant_split_kernel<ActFormat::INT8>
        <<<rows, THREADS, smem_bytes, stream>>>(
            gate, up, out_act.data, blk, out_act.row_scales, rows, mlp_dim);
  } else {
    throw std::invalid_argument(
        "Unsupported ActFormat for fused_swiglu_quant_split");
  }
  check_cuda(cudaPeekAtLastError(), "Launch fused_swiglu_quant_split_kernel");
}

void split_quantize_rows_w4a8(cudaStream_t stream, ActFormat format,
                              const __nv_bfloat16 *src_bf16,
                              void *dst_data_base, float *dst_scales_base,
                              int rows, int total_splits, int split_begin,
                              int split_count, int split_cols) {
  if ((split_cols % 4) != 0) {
    throw std::invalid_argument(
        "split_quantize_rows_w4a8 requires split_cols % 4 == 0.");
  }
  const dim3 grid(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(split_count));
  auto *dst_u8 = static_cast<std::uint8_t *>(dst_data_base);
  if (format == ActFormat::INT8) {
    split_quantize_rows_w4a8_kernel<ActFormat::INT8><<<grid, 64, 0, stream>>>(
        src_bf16, dst_u8, dst_scales_base, rows, total_splits, split_begin,
        split_cols);
  } else if (format == ActFormat::FP8) {
    split_quantize_rows_w4a8_kernel<ActFormat::FP8><<<grid, 64, 0, stream>>>(
        src_bf16, dst_u8, dst_scales_base, rows, total_splits, split_begin,
        split_cols);
  } else {
    throw std::invalid_argument(
        "split_quantize_rows_w4a8 supports ActFormat::INT8 or ActFormat::FP8.");
  }
  check_cuda(cudaPeekAtLastError(), "Launch split_quantize_rows_w4a8_kernel");
}

void split_quantize_rows_nvfp4(cudaStream_t stream,
                               const __nv_bfloat16 *src_bf16,
                               std::uint8_t *dst_packed_base,
                               std::uint8_t *dst_blk_scales_base,
                               float *dst_row_scales_base, int rows,
                               int total_splits, int split_begin,
                               int split_count, int split_cols) {
  if ((split_cols % 128) != 0) {
    throw std::invalid_argument(
        "split_quantize_rows_nvfp4 requires split_cols % 128 == 0.");
  }
  const dim3 grid(static_cast<unsigned int>(rows),
                  static_cast<unsigned int>(split_count));
  split_quantize_rows_nvfp4_kernel<<<grid, 64, 0, stream>>>(
      src_bf16, dst_packed_base, dst_blk_scales_base, dst_row_scales_base, rows,
      total_splits, split_begin, split_cols);
  check_cuda(cudaPeekAtLastError(), "Launch split_quantize_rows_nvfp4_kernel");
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

void rmsnorm_modulate_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *norm_weight,
                           const __nv_bfloat16 *scale,
                           const __nv_bfloat16 *shift, __nv_bfloat16 *out,
                           int rows, int hidden_dim, float eps) {
  rmsnorm_modulate_bf16_kernel<<<rows, THREADS, 0, stream>>>(
      x, norm_weight, scale, shift, out, hidden_dim, eps);
  check_cuda(cudaPeekAtLastError(), "Launch rmsnorm_modulate_bf16_kernel");
}

void gelu_tanh_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                            std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  gelu_tanh_bf16_inplace_kernel<<<grid, THREADS, 0, stream>>>(x, count);
  check_cuda(cudaPeekAtLastError(), "Launch gelu_tanh_bf16_inplace_kernel");
}

void silu_bf16_inplace(cudaStream_t stream, __nv_bfloat16 *x,
                       std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  silu_bf16_inplace_kernel<<<grid, THREADS, 0, stream>>>(x, count);
  check_cuda(cudaPeekAtLastError(), "Launch silu_bf16_inplace_kernel");
}

void swiglu_concat_bf16(cudaStream_t stream, const __nv_bfloat16 *mlp_in,
                        __nv_bfloat16 *out, int rows, int mlp_dim) {
  if ((mlp_dim % 4) != 0) {
    throw std::invalid_argument("swiglu_concat_bf16 requires mlp_dim % 4 == 0");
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

void swiglu_split_bf16(cudaStream_t stream, const __nv_bfloat16 *gate,
                       const __nv_bfloat16 *up, __nv_bfloat16 *out, int rows,
                       int mlp_dim) {
  if ((mlp_dim % 4) != 0) {
    throw std::invalid_argument("swiglu_split_bf16 requires mlp_dim % 4 == 0");
  }
  const std::size_t total = static_cast<std::size_t>(rows) * (mlp_dim >> 2);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  swiglu_split_bf16_kernel<<<grid, THREADS, 0, stream>>>(gate, up, out, rows,
                                                         mlp_dim);
  check_cuda(cudaPeekAtLastError(), "Launch swiglu_split_bf16_kernel");
}

void layernorm_adaln_spans_bf16(
    cudaStream_t stream, __nv_bfloat16 *x, const __nv_bfloat16 *residual,
    const __nv_bfloat16 *prev_gate_a, const __nv_bfloat16 *prev_gate_b,
    const __nv_bfloat16 *scale_a, const __nv_bfloat16 *shift_a, int split_row,
    const __nv_bfloat16 *scale_b, const __nv_bfloat16 *shift_b,
    __nv_bfloat16 *out_bf16, int rows, int hidden_dim, float eps,
    int split_row2, const __nv_bfloat16 *prev_gate_c,
    const __nv_bfloat16 *scale_c, const __nv_bfloat16 *shift_c) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  if (residual != nullptr) {
    layernorm_adaln_spans_bf16_kernel<true>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, residual, prev_gate_a, prev_gate_b, scale_a, shift_a, split_row,
            scale_b, shift_b, split_row2, prev_gate_c, scale_c, shift_c,
            out_bf16, hidden_dim, eps);
  } else {
    layernorm_adaln_spans_bf16_kernel<false>
        <<<rows, THREADS, smem_bytes, stream>>>(
            x, nullptr, nullptr, nullptr, scale_a, shift_a, split_row, scale_b,
            shift_b, split_row2, nullptr, scale_c, shift_c, out_bf16,
            hidden_dim, eps);
  }
  check_cuda(cudaPeekAtLastError(), "Launch layernorm_adaln_spans_bf16_kernel");
}

void fused_layernorm_adaln_quant_spans(
    cudaStream_t stream, ActFormat format, __nv_bfloat16 *x,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *prev_gate_a,
    const __nv_bfloat16 *prev_gate_b, const __nv_bfloat16 *scale_a,
    const __nv_bfloat16 *shift_a, int split_row, const __nv_bfloat16 *scale_b,
    const __nv_bfloat16 *shift_b, QuantizedActView out_act, int rows,
    int hidden_dim, float eps, int split_row2,
    const __nv_bfloat16 *prev_gate_c, const __nv_bfloat16 *scale_c,
    const __nv_bfloat16 *shift_c) {
  const std::size_t smem_bytes =
      static_cast<std::size_t>(hidden_dim) * sizeof(__nv_bfloat16);
  auto *blk = static_cast<std::uint8_t *>(out_act.block_scales);
  const bool has_res = residual != nullptr;
  auto launch = [&]<ActFormat F>() {
    if (has_res) {
      fused_layernorm_adaln_quant_spans_kernel<F, true>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, residual, prev_gate_a, prev_gate_b, scale_a, shift_a,
              split_row, scale_b, shift_b, split_row2, prev_gate_c, scale_c,
              shift_c, out_act.data, blk, out_act.row_scales, rows, hidden_dim,
              eps);
    } else {
      fused_layernorm_adaln_quant_spans_kernel<F, false>
          <<<rows, THREADS, smem_bytes, stream>>>(
              x, nullptr, nullptr, nullptr, scale_a, shift_a, split_row,
              scale_b, shift_b, split_row2, nullptr, scale_c, shift_c,
              out_act.data, blk, out_act.row_scales, rows, hidden_dim, eps);
    }
  };
  if (format == ActFormat::NVFP4) {
    launch.template operator()<ActFormat::NVFP4>();
  } else if (format == ActFormat::FP8) {
    launch.template operator()<ActFormat::FP8>();
  } else if (format == ActFormat::INT8) {
    launch.template operator()<ActFormat::INT8>();
  } else {
    throw std::invalid_argument(
        "Unsupported ActFormat for fused_layernorm_adaln_quant_spans");
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch fused_layernorm_adaln_quant_spans_kernel");
}

void nchw_f32_to_nhwc_bf16(cudaStream_t stream, const float *in_nchw,
                           __nv_bfloat16 *out_nhwc, int channels, int h,
                           int w) {
  const int hw = h * w;
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  nchw_f32_to_nhwc_bf16_kernel<<<grid, THREADS, 0, stream>>>(in_nchw, out_nhwc,
                                                             channels, hw);
  check_cuda(cudaPeekAtLastError(), "Launch nchw_f32_to_nhwc_bf16_kernel");
}

void nhwc_bf16_to_nchw_f32(cudaStream_t stream, const __nv_bfloat16 *in_nhwc,
                           float *out_nchw, int channels, int h, int w) {
  const int hw = h * w;
  const std::size_t total = static_cast<std::size_t>(hw) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  nhwc_bf16_to_nchw_f32_kernel<<<grid, THREADS, 0, stream>>>(in_nhwc, out_nchw,
                                                             channels, hw);
  check_cuda(cudaPeekAtLastError(), "Launch nhwc_bf16_to_nchw_f32_kernel");
}

void build_flux3_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int lat_h, int lat_w, int text_len,
                             float theta, float image_rope_scale) {
  const int total = (lat_h * lat_w + text_len) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, text_len, theta, image_rope_scale);
  check_cuda(cudaPeekAtLastError(), "Launch build_flux3_rope_tables_kernel");
}

void build_flux3_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int lat_h, int lat_w,
                                    float l_index, float theta,
                                    float image_rope_scale) {
  const int total = lat_h * lat_w * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_image_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, l_index, theta, image_rope_scale);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_flux3_rope_image_segment_kernel");
}

void build_flux3_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int text_len, float theta) {
  const int total = text_len * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_flux3_rope_text_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, text_len, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_flux3_rope_text_segment_kernel");
}

void build_krea2_rope_image_segment(cudaStream_t stream, float *cos_out,
                                    float *sin_out, int h_patches,
                                    int w_patches, float index, float theta) {
  const int total = h_patches * w_patches * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_image_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, h_patches, w_patches, index, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_krea2_rope_image_segment_kernel");
}

void build_krea2_rope_text_segment(cudaStream_t stream, float *cos_out,
                                   float *sin_out, int txt_len) {
  const int total = txt_len * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_text_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, txt_len);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_krea2_rope_text_segment_kernel");
}

void flow_init_sdedit_f32(cudaStream_t stream, float *latent,
                          const float *noise, std::size_t count, float sigma) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_init_sdedit_f32_kernel<<<grid, THREADS, 0, stream>>>(latent, noise,
                                                            count, sigma);
  check_cuda(cudaPeekAtLastError(), "Launch flow_init_sdedit_f32_kernel");
}

void flow_euler_cfg_step_ptr_f32(cudaStream_t stream, float *x,
                                 const float *v_cond, const float *v_uncond,
                                 std::size_t count, float cfg_scale,
                                 const float *d_dt_f32) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_cfg_step_ptr_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, count, cfg_scale, d_dt_f32);
  check_cuda(cudaPeekAtLastError(),
             "Launch flow_euler_cfg_step_ptr_f32_kernel");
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

void flux_timestep_embed_ptr_bf16(cudaStream_t stream,
                                  const float *d_timestep_f32,
                                  __nv_bfloat16 *out_bf16, int dim) {
  flux_timestep_embed_ptr_kernel<<<1, dim / 2, 0, stream>>>(d_timestep_f32,
                                                            out_bf16, dim);
  check_cuda(cudaPeekAtLastError(), "Launch flux_timestep_embed_ptr_kernel");
}

void flow_euler_step_ptr_f32(cudaStream_t stream, float *x,
                             const float *model_out, std::size_t count,
                             const float *d_dt_f32) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_step_ptr_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, model_out, count, d_dt_f32);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_step_ptr_f32_kernel");
}

void vec_add_bf16(cudaStream_t stream, const __nv_bfloat16 *a,
                  const __nv_bfloat16 *b, __nv_bfloat16 *out,
                  std::size_t count) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  vec_add_bf16_kernel<<<grid, THREADS, 0, stream>>>(a, b, out, count);
  check_cuda(cudaPeekAtLastError(), "Launch vec_add_bf16_kernel");
}

void weighted_sum_axis1_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                             const __nv_bfloat16 *weights, __nv_bfloat16 *out,
                             int batch, int n, int dim) {
  const std::size_t total =
      static_cast<std::size_t>(batch) * static_cast<std::size_t>(dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  weighted_sum_axis1_bf16_kernel<<<grid, THREADS, 0, stream>>>(
      x, weights, out, batch, n, dim);
  check_cuda(cudaPeekAtLastError(), "Launch weighted_sum_axis1_bf16_kernel");
}

void krea2_patchify_f32_to_bf16(cudaStream_t stream, const float *latent_nchw,
                                __nv_bfloat16 *tokens_bf16, int h, int w) {
  const int total = (h / 2) * (w / 2) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  krea2_patchify_kernel<<<grid, THREADS, 0, stream>>>(latent_nchw, tokens_bf16,
                                                      h, w);
  check_cuda(cudaPeekAtLastError(), "Launch krea2_patchify_kernel");
}

void krea2_unpatchify_bf16_to_f32(cudaStream_t stream,
                                  const __nv_bfloat16 *tokens_bf16,
                                  float *out_nchw, int h, int w) {
  const int total = (h / 2) * (w / 2) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  krea2_unpatchify_kernel<<<grid, THREADS, 0, stream>>>(tokens_bf16, out_nchw,
                                                        h, w);
  check_cuda(cudaPeekAtLastError(), "Launch krea2_unpatchify_kernel");
}

void flow_euler_step_f32(cudaStream_t stream, float *x, const float *model_out,
                         std::size_t count, float dt) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_step_f32_kernel<<<grid, THREADS, 0, stream>>>(x, model_out, count,
                                                           dt);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_step_f32_kernel");
}

void flow_euler_cfg_step_f32(cudaStream_t stream, float *x,
                             const float *v_cond, const float *v_uncond,
                             std::size_t count, float cfg_scale, float dt) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_euler_cfg_step_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, count, cfg_scale, dt);
  check_cuda(cudaPeekAtLastError(), "Launch flow_euler_cfg_step_f32_kernel");
}

void fill_seeded_normal_f32(cudaStream_t stream, float *output,
                            std::size_t count, std::uint64_t seed) {
  const std::size_t quads = (count + 3U) / 4U;
  const int grid = static_cast<int>((quads + THREADS - 1) / THREADS);
  fill_seeded_normal_f32_kernel<<<grid, THREADS, 0, stream>>>(output, count,
                                                              seed);
  check_cuda(cudaPeekAtLastError(), "Launch fill_seeded_normal_f32_kernel");
}

void build_krea2_rope_tables(cudaStream_t stream, float *cos_out,
                             float *sin_out, int txt_len, int h_patches,
                             int w_patches, float theta) {
  const int total = (txt_len + h_patches * w_patches) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_krea2_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, txt_len, h_patches, w_patches, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_krea2_rope_tables_kernel");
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

void krea2_timestep_embed_bf16(cudaStream_t stream, float timestep,
                               __nv_bfloat16 *out_bf16, int dim) {
  krea2_timestep_embed_kernel<<<1, dim / 2, 0, stream>>>(timestep, out_bf16,
                                                         dim);
  check_cuda(cudaPeekAtLastError(), "Launch krea2_timestep_embed_kernel");
}

namespace {

__global__ void build_moss_rope_tables_kernel(float *__restrict__ cos_out,
                                              float *__restrict__ sin_out,
                                              int lat_h, int lat_w,
                                              int text_len, float theta) {
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + text_len;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (tok < img_tokens) {
    if (axis == 1) {
      pos = static_cast<double>(text_len);
    } else if (axis == 2) {
      const int y = tok / lat_w;
      pos = static_cast<double>(y) - 0.5 * static_cast<double>(lat_h - 1);
    } else if (axis == 3) {
      const int x = tok % lat_w;
      pos = static_cast<double>(x) - 0.5 * static_cast<double>(lat_w - 1);
    }
  } else {
    if (axis == 1) {
      pos = static_cast<double>(tok - img_tokens);
    }
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

__global__ void build_moss_rope_ref_segment_kernel(
    float *__restrict__ cos_out, float *__restrict__ sin_out, int rh, int rw,
    int r_index, float theta) {
  const int ref_tokens = rh * rw;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= ref_tokens * 64) {
    return;
  }
  const int tok = idx / 64;
  const int pair = idx % 64;
  const int axis = pair >> 4; // 0:r, 1:f, 2:h, 3:w
  const int p = pair & 15;    // 0..15

  double pos = 0.0;
  if (axis == 0) {
    pos = static_cast<double>(r_index);
  } else if (axis == 2) {
    const int y = tok / rw;
    pos = static_cast<double>(y) - 0.5 * static_cast<double>(rh - 1);
  } else if (axis == 3) {
    const int x = tok % rw;
    pos = static_cast<double>(x) - 0.5 * static_cast<double>(rw - 1);
  }
  const double omega =
      1.0 / pow(static_cast<double>(theta), static_cast<double>(2 * p) / 32.0);
  const double angle = pos * omega;
  cos_out[idx] = static_cast<float>(cos(angle));
  sin_out[idx] = static_cast<float>(sin(angle));
}

// Grid: (ceil(tokens * num_heads / 8), 3) -> blockIdx.y = 0 (Q), 1 (K), 2 (V).
// One warp handles 1 (token, head) = 128 dims.
__global__ void split_qkv_rmsnorm_rope_128_kernel(
    const __nv_bfloat16 *__restrict__ qkv_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out, int tokens, int num_heads, float eps) {
  const int warp_id =
      (static_cast<int>(blockIdx.x) * (THREADS / 32)) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_heads = tokens * num_heads;
  if (warp_id >= total_heads) {
    return;
  }
  const int kind = static_cast<int>(blockIdx.y); // 0=Q, 1=K, 2=V
  const int tok = warp_id / num_heads;
  const int head = warp_id % num_heads;
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  const __nv_bfloat16 *src = qkv_in + static_cast<std::size_t>(tok) * (3U * H) +
                             static_cast<std::size_t>(kind) * H +
                             static_cast<std::size_t>(head) * 128U;
  __nv_bfloat16 *dst =
      ((kind == 0) ? q_out : ((kind == 1) ? k_out : v_out)) +
      (static_cast<std::size_t>(tok) * num_heads + head) * 128U;

  if (kind == 2) {
    // Copy V directly with vectorized 8B (4 BF16) loads/stores.
    reinterpret_cast<uint2 *>(dst)[lane] =
        reinterpret_cast<const uint2 *>(src)[lane];
    return;
  }

  const __nv_bfloat16 *w = (kind == 0) ? q_norm_w : k_norm_w;
  const int i0 = lane;
  const int i1 = lane + 32;
  const int j0 = lane + 64;
  const int j1 = lane + 96;
  float a0 = __bfloat162float(src[i0]);
  float a1 = __bfloat162float(src[i1]);
  float b0 = __bfloat162float(src[j0]);
  float b1 = __bfloat162float(src[j1]);

  float sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
  a0 *= inv_rms * __bfloat162float(w[i0]);
  a1 *= inv_rms * __bfloat162float(w[i1]);
  b0 *= inv_rms * __bfloat162float(w[j0]);
  b1 *= inv_rms * __bfloat162float(w[j1]);

  const float c0 = rope_cos[static_cast<std::size_t>(tok) * 64U + i0];
  const float s0 = rope_sin[static_cast<std::size_t>(tok) * 64U + i0];
  const float c1 = rope_cos[static_cast<std::size_t>(tok) * 64U + i1];
  const float s1 = rope_sin[static_cast<std::size_t>(tok) * 64U + i1];

  dst[i0] = __float2bfloat16(a0 * c0 - b0 * s0);
  dst[j0] = __float2bfloat16(b0 * c0 + a0 * s0);
  dst[i1] = __float2bfloat16(a1 * c1 - b1 * s1);
  dst[j1] = __float2bfloat16(b1 * c1 + a1 * s1);
}

__global__ void situ_split_bf16_kernel(const __nv_bfloat16 *__restrict__ hidden,
                                       const __nv_bfloat16 *__restrict__ gate,
                                       __nv_bfloat16 *__restrict__ out,
                                       std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float h = __bfloat162float(hidden[idx]);
  const float g = __bfloat162float(gate[idx]);
  const float sig = 1.0F / (1.0F + __expf(-g));
  const float y = (4.0F * tanhf(g * 0.25F) * sig) * (25.0F * tanhf(h * 0.04F));
  out[idx] = __float2bfloat16(y);
}

__global__ void er_sde_cfg_step_f32_kernel(
    float *__restrict__ x, const float *__restrict__ v_cond,
    const float *__restrict__ v_uncond, float *__restrict__ old_denoised,
    float *__restrict__ old_denoised_d, const float *__restrict__ noise,
    std::size_t count, float sigma, float cfg_scale, bool is_final,
    int stage_used, float c_x, float c_d0, float c_d1, float inv_dl1,
    float c_d2, float inv_dl2_half, float c_noise) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float xi = x[idx];
  const float v =
      (v_uncond != nullptr)
          ? (v_uncond[idx] + cfg_scale * (v_cond[idx] - v_uncond[idx]))
          : v_cond[idx];
  const float d0 = xi - sigma * v;
  if (is_final) {
    x[idx] = d0;
    return;
  }
  float x_next = c_x * xi + c_d0 * d0;
  if (stage_used >= 2) {
    const float dd = (d0 - old_denoised[idx]) * inv_dl1;
    x_next += c_d1 * dd;
    if (stage_used >= 3) {
      const float du = (dd - old_denoised_d[idx]) * inv_dl2_half;
      x_next += c_d2 * du;
    }
    old_denoised_d[idx] = dd;
  }
  if (c_noise != 0.0F && noise != nullptr) {
    x_next += c_noise * noise[idx];
  }
  old_denoised[idx] = d0;
  x[idx] = x_next;
}

} // namespace

void build_moss_rope_tables(cudaStream_t stream, float *cos_out, float *sin_out,
                            int lat_h, int lat_w, int text_len, float theta) {
  const int total = (lat_h * lat_w + text_len) * 64;
  const int grid = (total + THREADS - 1) / THREADS;
  build_moss_rope_tables_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, lat_h, lat_w, text_len, theta);
  check_cuda(cudaPeekAtLastError(), "Launch build_moss_rope_tables_kernel");
}

void build_moss_rope_ref_segment(cudaStream_t stream, float *cos_out,
                                 float *sin_out, int rh, int rw, int r_index,
                                 float theta) {
  const int total = rh * rw * 64;
  if (total <= 0) {
    return;
  }
  const int grid = (total + THREADS - 1) / THREADS;
  build_moss_rope_ref_segment_kernel<<<grid, THREADS, 0, stream>>>(
      cos_out, sin_out, rh, rw, r_index, theta);
  check_cuda(cudaPeekAtLastError(),
             "Launch build_moss_rope_ref_segment_kernel");
}

void split_qkv_rmsnorm_rope_128_bf16(
    cudaStream_t stream, const __nv_bfloat16 *qkv_in,
    const __nv_bfloat16 *q_norm_w, const __nv_bfloat16 *k_norm_w,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    float eps) {
  const int total_heads = tokens * num_heads;
  if (total_heads <= 0) {
    return;
  }
  const int warps_per_cta = THREADS / 32;
  const dim3 grid(
      static_cast<unsigned>((total_heads + warps_per_cta - 1) / warps_per_cta),
      3U);
  split_qkv_rmsnorm_rope_128_kernel<<<grid, THREADS, 0, stream>>>(
      qkv_in, q_norm_w, k_norm_w, rope_cos, rope_sin, q_out, k_out, v_out,
      tokens, num_heads, eps);
  check_cuda(cudaPeekAtLastError(), "Launch split_qkv_rmsnorm_rope_128_kernel");
}

void situ_split_bf16(cudaStream_t stream, const __nv_bfloat16 *hidden,
                     const __nv_bfloat16 *gate, __nv_bfloat16 *out, int rows,
                     int ffn_dim) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(ffn_dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  situ_split_bf16_kernel<<<grid, THREADS, 0, stream>>>(hidden, gate, out,
                                                       total);
  check_cuda(cudaPeekAtLastError(), "Launch situ_split_bf16_kernel");
}

void er_sde_cfg_step_f32(cudaStream_t stream, float *x, const float *v_cond,
                         const float *v_uncond, float *old_denoised,
                         float *old_denoised_d, const float *noise,
                         std::size_t count, float sigma, float cfg_scale,
                         bool is_final, int stage_used, float c_x, float c_d0,
                         float c_d1, float inv_dl1, float c_d2,
                         float inv_dl2_half, float c_noise) {
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  er_sde_cfg_step_f32_kernel<<<grid, THREADS, 0, stream>>>(
      x, v_cond, v_uncond, old_denoised, old_denoised_d, noise, count, sigma,
      cfg_scale, is_final, stage_used, c_x, c_d0, c_d1, inv_dl1, c_d2,
      inv_dl2_half, c_noise);
  check_cuda(cudaPeekAtLastError(), "Launch er_sde_cfg_step_f32_kernel");
}

} // namespace mdit::gpu
