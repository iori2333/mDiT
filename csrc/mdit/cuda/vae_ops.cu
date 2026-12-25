#include "cuda/vae_ops.hpp"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__constant__ float WAN21_MEAN[16] = {
    -0.7571F, -0.7089F, -0.9113F, 0.1075F,  -0.1745F, 0.9653F,
    -0.1517F, 1.5508F,  0.4134F,  -0.0715F, 0.5517F,  -0.3632F,
    -0.1922F, -0.9497F, 0.2503F,  -0.2921F};

__constant__ float WAN21_STD[16] = {
    2.8184F, 1.4541F, 2.3275F, 2.6558F, 1.2196F, 1.7708F, 2.6052F, 2.0743F,
    3.2687F, 2.1526F, 2.8652F, 1.5579F, 1.6382F, 1.1253F, 2.8251F, 1.9160F};

__constant__ std::int8_t TAP2D_DH[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};
__constant__ std::int8_t TAP2D_DW[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};

__device__ __forceinline__ void
cp_async_16b(void *smem_dst, const void *gmem_src, bool in_bounds) {
  const std::uint32_t smem_addr =
      static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ int swizzle_k32(int row, int chunk4) {
  return chunk4 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ void
ldmatrix_x4(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
            std::uint32_t &r3, const void *smem_ptr) {
  const std::uint32_t addr =
      static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void
mma_m16n8k16_bf16_f32(float &d0, float &d1, float &d2, float &d3,
                      std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                      std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void wan_unscale_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, __nv_bfloat16 *__restrict__ out_nhwc,
    int h, int w) {
  const int hw = h * w;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= hw * 16) {
    return;
  }
  const int pix = idx >> 4;
  const int c = idx & 15;
  const float val = latent_nchw[static_cast<std::size_t>(c) * hw + pix] *
                        WAN21_STD[c] +
                    WAN21_MEAN[c];
  out_nhwc[idx] = __float2bfloat16(val);
}

// FLUX.2 VAE BatchNorm denorm + 2x2 unpatchify:
//   [128, lat_h, lat_w] FP32 -> [2*lat_h, 2*lat_w, 32] NHWC BF16
__global__ void flux2_bn_unpatchify_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, const float *__restrict__ bn_mean,
    const float *__restrict__ bn_var, float bn_eps,
    __nv_bfloat16 *__restrict__ out_nhwc, int lat_h, int lat_w) {
  const int out_h = lat_h * 2;
  const int out_w = lat_w * 2;
  const int total = out_h * out_w * 32;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c_out = idx & 31;
  const int pix = idx >> 5;
  const int oy = pix / out_w;
  const int ox = pix - oy * out_w;
  const int ly = oy >> 1;
  const int lx = ox >> 1;
  const int ph = oy & 1;
  const int pw = ox & 1;
  // PyTorch: z.reshape(b, 32, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, 32, 2h, 2w)
  const int c_in = (c_out * 2 + ph) * 2 + pw;
  const std::size_t in_off =
      (static_cast<std::size_t>(c_in) * lat_h + ly) * lat_w + lx;
  const float std_v = sqrtf(bn_var[c_in] + bn_eps);
  const float val = latent_nchw[in_off] * std_v + bn_mean[c_in];
  out_nhwc[idx] = __float2bfloat16(val);
}

// Pass 1 of GroupNorm32 on NHWC BF16: fast FP32 sum & sum_sq per group.
// Grid: (num_pix_tiles, 32), Block: 256.
// Channels in FLUX.2 VAE are {96, 192, 384} -> group_c in {3, 6, 12}.
__global__ void groupnorm32_stats_nhwc_kernel(
    const __nv_bfloat16 *__restrict__ x, float *__restrict__ stats_buf,
    int pixels, int channels) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage red_sum;
  __shared__ BlockReduce::TempStorage red_sq;

  const int g = static_cast<int>(blockIdx.y);
  const int group_c = channels >> 5; // 3, 6, or 12
  const int c0 = g * group_c;
  const int stride = static_cast<int>(gridDim.x) * THREADS;
  const int start = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;

  float local_sum = 0.0F;
  float local_sq = 0.0F;
  if ((group_c & 1) == 0) {
    const int pairs = group_c >> 1;
    for (int p = start; p < pixels; p += stride) {
      const __nv_bfloat162 *row2 = reinterpret_cast<const __nv_bfloat162 *>(
          x + static_cast<std::size_t>(p) * channels + c0);
#pragma unroll 4
      for (int i = 0; i < pairs; ++i) {
        const float2 f = __bfloat1622float2(row2[i]);
        local_sum += f.x + f.y;
        local_sq = __fmaf_rn(f.x, f.x, __fmaf_rn(f.y, f.y, local_sq));
      }
    }
  } else {
    for (int p = start; p < pixels; p += stride) {
      const __nv_bfloat16 *row =
          x + static_cast<std::size_t>(p) * channels + c0;
      for (int i = 0; i < group_c; ++i) {
        const float v = __bfloat162float(row[i]);
        local_sum += v;
        local_sq = __fmaf_rn(v, v, local_sq);
      }
    }
  }
  const float blk_sum = BlockReduce(red_sum).Sum(local_sum);
  const float blk_sq = BlockReduce(red_sq).Sum(local_sq);
  if (threadIdx.x == 0) {
    atomicAdd(&stats_buf[g], blk_sum);
    atomicAdd(&stats_buf[32 + g], blk_sq);
  }
}

// Pass 2 of GroupNorm32 on NHWC BF16: vectorized per-pixel apply + optional SiLU.
// Zero integer modulo/div per element; caches per-channel scale & bias in SMEM!
// Grid: ((pixels * (channels / 2) + 255) / 256), Block: 256.
template <bool APPLY_SILU>
__global__ void groupnorm32_apply_nhwc_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ weight,
    const __nv_bfloat16 *__restrict__ bias, const float *__restrict__ stats_buf,
    __nv_bfloat16 *__restrict__ out, int pixels, int channels, float eps) {
  __shared__ float s_scale[512];
  __shared__ float s_shift[512];

  const int group_c = channels >> 5;
  for (int c = static_cast<int>(threadIdx.x); c < channels; c += THREADS) {
    const int g = c / group_c;
    const float inv_n =
        1.0F / (static_cast<float>(pixels) * static_cast<float>(group_c));
    const float mean = stats_buf[g] * inv_n;
    const float var = fmaxf(stats_buf[32 + g] * inv_n - mean * mean, 0.0F);
    const float inv_std = rsqrtf(var + eps);
    const float w = __bfloat162float(weight[c]);
    const float b = __bfloat162float(bias[c]);
    s_scale[c] = inv_std * w;
    s_shift[c] = b - mean * inv_std * w;
  }
  __syncthreads();

  // Each thread processes one pixel's channel pair [2*i, 2*i+1] via 32-bit bf16x2 IO.
  const int c_pairs = channels >> 1;
  const std::size_t total_pairs = static_cast<std::size_t>(pixels) * c_pairs;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }
  const int cp = static_cast<int>(idx % c_pairs);
  const int c0 = cp << 1;
  const float2 f = __bfloat1622float2(
      reinterpret_cast<const __nv_bfloat162 *>(x)[idx]);
  float v0 = __fmaf_rn(f.x, s_scale[c0], s_shift[c0]);
  float v1 = __fmaf_rn(f.y, s_scale[c0 + 1], s_shift[c0 + 1]);
  if constexpr (APPLY_SILU) {
    v0 = v0 * __frcp_rn(1.0F + __expf(-v0));
    v1 = v1 * __frcp_rn(1.0F + __expf(-v1));
  }
  reinterpret_cast<__nv_bfloat162 *>(out)[idx] = __floats2bfloat162_rn(v0, v1);
}

// 1 warp (32 threads) per pixel for C <= 384 (Wan2.1 C in {96, 192, 384}).
template <bool APPLY_SILU>
__global__ void wan_rmsnorm_nhwc_kernel(const __nv_bfloat16 *__restrict__ x,
                                        const __nv_bfloat16 *__restrict__ gamma,
                                        __nv_bfloat16 *__restrict__ out,
                                        int pixels, int channels) {
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int pix =
      static_cast<int>(blockIdx.x) * WARPS_PER_CTA + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pix >= pixels) {
    return;
  }
  const __nv_bfloat16 *x_row = x + static_cast<std::size_t>(pix) * channels;
  __nv_bfloat16 *o_row = out + static_cast<std::size_t>(pix) * channels;

  float sq = 0.0F;
  for (int c = lane; c < channels; c += 32) {
    const float v = __bfloat162float(x_row[c]);
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  // Exact Wan2.1 RMS_norm: F.normalize(x, dim=1) * sqrt(C) * gamma
  const float norm = fmaxf(sqrtf(sq), 1.0e-12F);
  const float scale = sqrtf(static_cast<float>(channels)) / norm;

  for (int c = lane; c < channels; c += 32) {
    float v = __bfloat162float(x_row[c]) * scale * __bfloat162float(gamma[c]);
    if constexpr (APPLY_SILU) {
      v = v / (1.0F + __expf(-v));
    }
    o_row[c] = __float2bfloat16(v);
  }
}

__global__ void upsample2x_nearest_nhwc_kernel(
    const __nv_bfloat16 *__restrict__ in, __nv_bfloat16 *__restrict__ out,
    int h, int w, int channels) {
  const int out_h = h * 2;
  const int out_w = w * 2;
  const std::size_t total =
      static_cast<std::size_t>(out_h) * out_w * channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % channels);
  const int pix = static_cast<int>(idx / channels);
  const int oy = pix / out_w;
  const int ox = pix - oy * out_w;
  const int iy = oy >> 1;
  const int ix = ox >> 1;
  out[idx] =
      in[(static_cast<std::size_t>(iy) * w + ix) * channels + c];
}

// Tensor Core 2D 3x3 Implicit-GEMM Conv on NHWC BF16 (adapted from mltx).
// Tile: BM=128 pixels, BN=128 channels, BK=32, STAGES=2 (32 KiB SMEM/CTA).
// Requires in_channels % 32 == 0 and out_channels % 16 == 0.
template <bool HAS_RESIDUAL>
__global__ void __launch_bounds__(256, 2) conv2d_3x3_implicit_gemm_bf16_kernel(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ weight_ohwi,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    __nv_bfloat16 *__restrict__ output, int height, int width, int in_channels,
    int out_channels) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int STAGES = 2;
  constexpr int CTA_THREADS = 256;
  constexpr int WM_TILES = 2;
  constexpr int LD_ROWS_PER_PASS = CTA_THREADS / 4;
  constexpr int LD_ITERS = BM / LD_ROWS_PER_PASS;

  alignas(16) __shared__ __nv_bfloat16 sA[STAGES][BM][BK];
  alignas(16) __shared__ __nv_bfloat16 sB[STAGES][BN][BK];

  const int m_block = static_cast<int>(blockIdx.x) * BM;
  const int n_block = static_cast<int>(blockIdx.y) * BN;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const int ldm_mat = lane >> 3;
  const int ldm_row = lane & 7;

  const int m_total = height * width;
  const int k_total = 9 * in_channels;
  const int c_blocks = in_channels >> 5;
  const int total_k_steps = 9 * c_blocks;

  const int ld_r0 = tid >> 2;
  const int ld_c4 = tid & 3;
  const int ld_swiz_col = swizzle_k32(ld_r0, ld_c4) * 8;
  const int ld_c_off = ld_c4 * 8;

  int a_h[LD_ITERS];
  int a_w[LD_ITERS];
  bool a_m_valid[LD_ITERS];
#pragma unroll
  for (int i = 0; i < LD_ITERS; ++i) {
    const int gm = m_block + ld_r0 + i * LD_ROWS_PER_PASS;
    a_m_valid[i] = (gm < m_total);
    const int gm_c = a_m_valid[i] ? gm : 0;
    a_h[i] = gm_c / width;
    a_w[i] = gm_c - a_h[i] * width;
  }

  const __nv_bfloat16 *b_row_ptr[LD_ITERS];
  bool b_n_valid[LD_ITERS];
#pragma unroll
  for (int i = 0; i < LD_ITERS; ++i) {
    const int gn = n_block + ld_r0 + i * LD_ROWS_PER_PASS;
    b_n_valid[i] = (gn < out_channels);
    b_row_ptr[i] =
        b_n_valid[i]
            ? (weight_ohwi + static_cast<std::size_t>(gn) * k_total + ld_c_off)
            : weight_ohwi;
  }

  auto issue_load = [&](int tap, int c_blk, int stage) {
    const int dh = static_cast<int>(TAP2D_DH[tap]);
    const int dw = static_cast<int>(TAP2D_DW[tap]);
    const int c_base = c_blk * BK + ld_c_off;
    const int k_off = tap * in_channels + c_blk * BK;

#pragma unroll
    for (int i = 0; i < LD_ITERS; ++i) {
      const int ih = a_h[i] + dh;
      const int iw = a_w[i] + dw;
      const bool valid = a_m_valid[i] && (ih >= 0) && (ih < height) &&
                         (iw >= 0) && (iw < width);
      const __nv_bfloat16 *src_a =
          valid ? (input +
                   (static_cast<std::size_t>(ih) * width + iw) * in_channels +
                   c_base)
                : input;
      cp_async_16b(&sA[stage][ld_r0 + i * LD_ROWS_PER_PASS][ld_swiz_col], src_a,
                   valid);
    }
#pragma unroll
    for (int i = 0; i < LD_ITERS; ++i) {
      cp_async_16b(&sB[stage][ld_r0 + i * LD_ROWS_PER_PASS][ld_swiz_col],
                   b_row_ptr[i] + k_off, b_n_valid[i]);
    }
    cp_async_commit();
  };

  int pf_tap = 0;
  int pf_c = 0;
  auto advance_pf = [&]() {
    ++pf_tap;
    if (pf_tap == 9) {
      pf_tap = 0;
      ++pf_c;
    }
  };
  issue_load(pf_tap, pf_c, 0);
  advance_pf();

  float acc[WM_TILES][8][4];
#pragma unroll
  for (int m = 0; m < WM_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  const int a_row_base = warp_m * (WM_TILES * 16) + (ldm_mat & 1) * 8 + ldm_row;
  const int b_row_base = warp_n * 64 + (ldm_mat >> 1) * 8 + ldm_row;
  const int a_swiz_base = (ldm_mat >> 1) ^ ((ldm_row >> 1) & 3);
  const int b_swiz_base = (ldm_mat & 1) ^ ((ldm_row >> 1) & 3);

  int cur_stage = 0;
  for (int k_step = 0; k_step < total_k_steps; ++k_step) {
    cp_async_wait<0>();
    __syncthreads();
    if (k_step + 1 < total_k_steps) {
      issue_load(pf_tap, pf_c, cur_stage ^ 1);
      advance_pf();
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int k_c_off = kk * 2;
      const int a_col = (a_swiz_base ^ k_c_off) * 8;
      const int b_col = (b_swiz_base ^ k_c_off) * 8;

      std::uint32_t a_frag[WM_TILES][4];
#pragma unroll
      for (int m = 0; m < WM_TILES; ++m) {
        ldmatrix_x4(a_frag[m][0], a_frag[m][1], a_frag[m][2], a_frag[m][3],
                    &sA[cur_stage][a_row_base + m * 16][a_col]);
      }

      std::uint32_t b_buf[2][4];
      ldmatrix_x4(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3],
                  &sB[cur_stage][b_row_base][b_col]);
#pragma unroll
      for (int n2 = 0; n2 < 8; n2 += 2) {
        const int cur_b = (n2 >> 1) & 1;
        const int nxt_b = cur_b ^ 1;
        if (n2 + 2 < 8) {
          ldmatrix_x4(b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2],
                      b_buf[nxt_b][3],
                      &sB[cur_stage][b_row_base + (n2 + 2) * 8][b_col]);
        }
#pragma unroll
        for (int m = 0; m < WM_TILES; ++m) {
          mma_m16n8k16_bf16_f32(acc[m][n2][0], acc[m][n2][1], acc[m][n2][2],
                                acc[m][n2][3], a_frag[m][0], a_frag[m][1],
                                a_frag[m][2], a_frag[m][3], b_buf[cur_b][0],
                                b_buf[cur_b][1]);
          mma_m16n8k16_bf16_f32(acc[m][n2 + 1][0], acc[m][n2 + 1][1],
                                acc[m][n2 + 1][2], acc[m][n2 + 1][3],
                                a_frag[m][0], a_frag[m][1], a_frag[m][2],
                                a_frag[m][3], b_buf[cur_b][2],
                                b_buf[cur_b][3]);
        }
      }
    }
    cur_stage ^= 1;
  }

  // Epilogue: add bias + optional residual -> store BF16.
  const int wm_base = m_block + warp_m * (WM_TILES * 16);
  const int wn_base = n_block + warp_n * 64;
#pragma unroll
  for (int m = 0; m < WM_TILES; ++m) {
    const int row0 = wm_base + m * 16 + group;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int col0 = wn_base + n * 8 + lane_in_group * 2;
      if (col0 >= out_channels) {
        continue;
      }
      const float b0 = (bias != nullptr) ? __bfloat162float(bias[col0]) : 0.0F;
      const float b1 =
          (bias != nullptr) ? __bfloat162float(bias[col0 + 1]) : 0.0F;
      if (row0 < m_total) {
        float v0 = acc[m][n][0] + b0;
        float v1 = acc[m][n][1] + b1;
        const std::size_t off0 =
            static_cast<std::size_t>(row0) * out_channels + col0;
        if constexpr (HAS_RESIDUAL) {
          const float2 r = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162 *>(residual + off0));
          v0 += r.x;
          v1 += r.y;
        }
        *reinterpret_cast<__nv_bfloat162 *>(output + off0) =
            __floats2bfloat162_rn(v0, v1);
      }
      if (row1 < m_total) {
        float v2 = acc[m][n][2] + b0;
        float v3 = acc[m][n][3] + b1;
        const std::size_t off1 =
            static_cast<std::size_t>(row1) * out_channels + col0;
        if constexpr (HAS_RESIDUAL) {
          const float2 r = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162 *>(residual + off1));
          v2 += r.x;
          v3 += r.y;
        }
        *reinterpret_cast<__nv_bfloat162 *>(output + off1) =
            __floats2bfloat162_rn(v2, v3);
      }
    }
  }
}

// Generic direct 2D 3x3 Conv for small boundary layers (16->384, 96->3).
__global__ void conv2d_3x3_generic_bf16_kernel(
    const __nv_bfloat16 *__restrict__ input,
    const __nv_bfloat16 *__restrict__ weight_ohwi,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    __nv_bfloat16 *__restrict__ output, int height, int width, int in_channels,
    int out_channels) {
  const std::size_t total =
      static_cast<std::size_t>(height) * width * out_channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int oc = static_cast<int>(idx % out_channels);
  const int pix = static_cast<int>(idx / out_channels);
  const int y = pix / width;
  const int x = pix - y * width;

  const __nv_bfloat16 *w_oc =
      weight_ohwi + static_cast<std::size_t>(oc) * 9 * in_channels;
  float acc = (bias != nullptr) ? __bfloat162float(bias[oc]) : 0.0F;
  for (int tap = 0; tap < 9; ++tap) {
    const int iy = y + static_cast<int>(TAP2D_DH[tap]);
    const int ix = x + static_cast<int>(TAP2D_DW[tap]);
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
      const __nv_bfloat16 *in_p =
          input + (static_cast<std::size_t>(iy) * width + ix) * in_channels;
      const __nv_bfloat16 *w_p = w_oc + tap * in_channels;
      for (int ic = 0; ic < in_channels; ++ic) {
        acc = __fmaf_rn(__bfloat162float(in_p[ic]), __bfloat162float(w_p[ic]),
                        acc);
      }
    }
  }
  if (residual != nullptr) {
    acc += __bfloat162float(residual[idx]);
  }
  output[idx] = __float2bfloat16(acc);
}

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Row-wise in-place softmax on [rows, cols] BF16 (with FP32 accumulation).
__global__ void row_softmax_bf16_inplace_kernel(__nv_bfloat16 *__restrict__ x,
                                                int rows, int cols) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage red;
  __shared__ float s_val;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  __nv_bfloat16 *row_ptr = x + static_cast<std::size_t>(row) * cols;
  float mx = -1.0e30F;
  for (int c = threadIdx.x; c < cols; c += THREADS) {
    mx = fmaxf(mx, __bfloat162float(row_ptr[c]));
  }
  mx = BlockReduce(red).Reduce(mx, MaxOp{});
  if (threadIdx.x == 0) {
    s_val = mx;
  }
  __syncthreads();
  const float row_max = s_val;

  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += THREADS) {
    sum += __expf(__bfloat162float(row_ptr[c]) - row_max);
  }
  sum = BlockReduce(red).Sum(sum);
  if (threadIdx.x == 0) {
    s_val = 1.0F / fmaxf(sum, 1.0e-12F);
  }
  __syncthreads();
  const float inv_sum = s_val;

  for (int c = threadIdx.x; c < cols; c += THREADS) {
    const float p = __expf(__bfloat162float(row_ptr[c]) - row_max) * inv_sum;
    row_ptr[c] = __float2bfloat16(p);
  }
}

__global__ void accumulate_rgb_tile_f32_kernel(
    const __nv_bfloat16 *__restrict__ tile_rgb, float *__restrict__ rgb_accum,
    float *__restrict__ weight_accum, int full_h, int full_w, int y0, int x0,
    int tile_h, int tile_w, int feather_top, int feather_bottom,
    int feather_left, int feather_right) {
  const int total = tile_h * tile_w;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int ty = idx / tile_w;
  const int tx = idx - ty * tile_w;
  const int gy = y0 + ty;
  const int gx = x0 + tx;
  if (gy < 0 || gy >= full_h || gx < 0 || gx >= full_w) {
    return;
  }

  float wy = 1.0F;
  if (feather_top > 0 && ty < feather_top) {
    wy = fminf(wy, static_cast<float>(ty + 1) / static_cast<float>(feather_top + 1));
  }
  if (feather_bottom > 0 && (tile_h - 1 - ty) < feather_bottom) {
    wy = fminf(wy, static_cast<float>(tile_h - ty) /
                       static_cast<float>(feather_bottom + 1));
  }
  float wx = 1.0F;
  if (feather_left > 0 && tx < feather_left) {
    wx = fminf(wx, static_cast<float>(tx + 1) / static_cast<float>(feather_left + 1));
  }
  if (feather_right > 0 && (tile_w - 1 - tx) < feather_right) {
    wx = fminf(wx, static_cast<float>(tile_w - tx) /
                       static_cast<float>(feather_right + 1));
  }
  const float w = wy * wx;

  const std::size_t g_pix = static_cast<std::size_t>(gy) * full_w + gx;
  const std::size_t t_off = static_cast<std::size_t>(idx) * 3;
  rgb_accum[g_pix * 3 + 0] += __bfloat162float(tile_rgb[t_off + 0]) * w;
  rgb_accum[g_pix * 3 + 1] += __bfloat162float(tile_rgb[t_off + 1]) * w;
  rgb_accum[g_pix * 3 + 2] += __bfloat162float(tile_rgb[t_off + 2]) * w;
  weight_accum[g_pix] += w;
}

__global__ void finalize_rgb_f32_to_u8_kernel(
    const float *__restrict__ rgb_accum, const float *__restrict__ weight_accum,
    std::uint8_t *__restrict__ rgb_u8, int pixels) {
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= pixels) {
    return;
  }
  const float inv_w = 1.0F / fmaxf(weight_accum[idx], 1.0e-6F);
  const std::size_t off = static_cast<std::size_t>(idx) * 3;
  for (int c = 0; c < 3; ++c) {
    float v = rgb_accum[off + c] * inv_w;
    v = fminf(1.0F, fmaxf(-1.0F, v));
    const float scaled = (v * 0.5F + 0.5F) * 255.0F;
    rgb_u8[off + c] =
        static_cast<std::uint8_t>(fminf(255.0F, fmaxf(0.0F, rintf(scaled))));
  }
}

} // namespace

void wan_unscale_nchw_to_nhwc_bf16(cudaStream_t stream,
                                   const float *latent_nchw,
                                   __nv_bfloat16 *out_nhwc, int h, int w) {
  const int total = h * w * 16;
  const int grid = (total + THREADS - 1) / THREADS;
  wan_unscale_nchw_to_nhwc_kernel<<<grid, THREADS, 0, stream>>>(
      latent_nchw, out_nhwc, h, w);
  check_cuda(cudaPeekAtLastError(), "Launch wan_unscale_nchw_to_nhwc_kernel");
}

void flux2_bn_unpatchify_nchw_to_nhwc_bf16(
    cudaStream_t stream, const float *latent_nchw, const float *bn_mean,
    const float *bn_var, float bn_eps, __nv_bfloat16 *out_nhwc, int lat_h,
    int lat_w) {
  const int total = (lat_h * 2) * (lat_w * 2) * 32;
  const int grid = (total + THREADS - 1) / THREADS;
  flux2_bn_unpatchify_nchw_to_nhwc_kernel<<<grid, THREADS, 0, stream>>>(
      latent_nchw, bn_mean, bn_var, bn_eps, out_nhwc, lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(),
             "Launch flux2_bn_unpatchify_nchw_to_nhwc_kernel");
}

void groupnorm32_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *weight,
                           const __nv_bfloat16 *bias, __nv_bfloat16 *out,
                           float *stats_buf, int pixels, int channels,
                           float eps, bool apply_silu) {
  check_cuda(cudaMemsetAsync(stats_buf, 0, 64U * sizeof(float), stream),
             "Zero GroupNorm32 stats");
  const int pix_tiles =
      std::max(1, std::min(32, (pixels + THREADS - 1) / THREADS));
  const dim3 grid_stats(static_cast<unsigned>(pix_tiles), 32U);
  groupnorm32_stats_nhwc_kernel<<<grid_stats, THREADS, 0, stream>>>(
      x, stats_buf, pixels, channels);
  check_cuda(cudaPeekAtLastError(), "Launch groupnorm32_stats_nhwc_kernel");

  const std::size_t total_pairs =
      static_cast<std::size_t>(pixels) * static_cast<std::size_t>(channels >> 1);
  const int grid_apply = static_cast<int>((total_pairs + THREADS - 1) / THREADS);
  if (apply_silu) {
    groupnorm32_apply_nhwc_kernel<true><<<grid_apply, THREADS, 0, stream>>>(
        x, weight, bias, stats_buf, out, pixels, channels, eps);
  } else {
    groupnorm32_apply_nhwc_kernel<false><<<grid_apply, THREADS, 0, stream>>>(
        x, weight, bias, stats_buf, out, pixels, channels, eps);
  }
  check_cuda(cudaPeekAtLastError(), "Launch groupnorm32_apply_nhwc_kernel");
}

void wan_rmsnorm_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                           const __nv_bfloat16 *gamma, __nv_bfloat16 *out,
                           int pixels, int channels, bool apply_silu) {
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int grid = (pixels + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  if (apply_silu) {
    wan_rmsnorm_nhwc_kernel<true><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  } else {
    wan_rmsnorm_nhwc_kernel<false><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  }
  check_cuda(cudaPeekAtLastError(), "Launch wan_rmsnorm_nhwc_kernel");
}

void upsample2x_nearest_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *in,
                                  __nv_bfloat16 *out, int h, int w,
                                  int channels) {
  const std::size_t total =
      static_cast<std::size_t>(h * 2) * (w * 2) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  upsample2x_nearest_nhwc_kernel<<<grid, THREADS, 0, stream>>>(in, out, h, w,
                                                               channels);
  check_cuda(cudaPeekAtLastError(), "Launch upsample2x_nearest_nhwc_kernel");
}

void conv2d_3x3_nhwc_bf16(cudaStream_t stream, const __nv_bfloat16 *input,
                          const __nv_bfloat16 *weight_ohwi,
                          const __nv_bfloat16 *bias,
                          const __nv_bfloat16 *residual, __nv_bfloat16 *output,
                          int height, int width, int in_channels,
                          int out_channels) {
  if ((in_channels % 32) == 0 && (out_channels % 16) == 0) {
    const int m_total = height * width;
    const dim3 grid(static_cast<unsigned>((m_total + 127) / 128),
                    static_cast<unsigned>((out_channels + 127) / 128));
    if (residual != nullptr) {
      conv2d_3x3_implicit_gemm_bf16_kernel<true><<<grid, 256, 0, stream>>>(
          input, weight_ohwi, bias, residual, output, height, width,
          in_channels, out_channels);
    } else {
      conv2d_3x3_implicit_gemm_bf16_kernel<false><<<grid, 256, 0, stream>>>(
          input, weight_ohwi, bias, nullptr, output, height, width, in_channels,
          out_channels);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch conv2d_3x3_implicit_gemm_bf16_kernel");
  } else {
    const std::size_t total =
        static_cast<std::size_t>(height) * width * out_channels;
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    conv2d_3x3_generic_bf16_kernel<<<grid, THREADS, 0, stream>>>(
        input, weight_ohwi, bias, residual, output, height, width, in_channels,
        out_channels);
    check_cuda(cudaPeekAtLastError(), "Launch conv2d_3x3_generic_bf16_kernel");
  }
}

void wan_mid_attention_nhwc_bf16(cublasHandle_t blas, cudaStream_t stream,
                                 const __nv_bfloat16 *qkv_bf16,
                                 __nv_bfloat16 *scores_bf16,
                                 __nv_bfloat16 *out_bf16, int pixels,
                                 int channels) {
  check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream for VAE attn");
  // qkv_bf16 is row-major [pixels, 3 * channels] -> Q/K/V have ld = 3 * channels.
  const int ld_qkv = 3 * channels;
  const __nv_bfloat16 *q = qkv_bf16;
  const __nv_bfloat16 *k = qkv_bf16 + channels;
  const __nv_bfloat16 *v = qkv_bf16 + 2 * channels;

  // 1. S[pixels, pixels] = (Q @ K^T) * (1 / sqrt(channels))
  // Row-major S = Q @ K^T <=> Col-major S^T = K @ Q^T:
  // A=K (col-major [channels, pixels], ld=ld_qkv), op=T -> [pixels, channels]
  // B=Q (col-major [channels, pixels], ld=ld_qkv), op=N -> [channels, pixels]
  const float scale = 1.0F / std::sqrt(static_cast<float>(channels));
  const float beta = 0.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, pixels, pixels,
                            channels, &scale, k, CUDA_R_16BF, ld_qkv, q,
                            CUDA_R_16BF, ld_qkv, &beta, scores_bf16,
                            CUDA_R_16BF, pixels, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "VAE middle attention Q@K^T");

  // 2. Softmax along each row of S[pixels, pixels].
  row_softmax_bf16_inplace_kernel<<<pixels, THREADS, 0, stream>>>(
      scores_bf16, pixels, pixels);
  check_cuda(cudaPeekAtLastError(), "Launch VAE middle attention softmax");

  // 3. O[pixels, channels] = S[pixels, pixels] @ V[pixels, channels]
  // Row-major O = S @ V <=> Col-major O^T = V^T @ S^T:
  // A=V (col-major [channels, pixels], ld=ld_qkv), op=N -> [channels, pixels]
  // B=S (col-major [pixels, pixels], ld=pixels), op=N -> [pixels, pixels]
  const float alpha1 = 1.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, channels, pixels,
                            pixels, &alpha1, v, CUDA_R_16BF, ld_qkv,
                            scores_bf16, CUDA_R_16BF, pixels, &beta, out_bf16,
                            CUDA_R_16BF, channels, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "VAE middle attention P@V");
}

void accumulate_rgb_tile_f32(cudaStream_t stream, const __nv_bfloat16 *tile_rgb,
                             float *rgb_accum, float *weight_accum, int full_h,
                             int full_w, int y0, int x0, int tile_h, int tile_w,
                             int feather_top, int feather_bottom,
                             int feather_left, int feather_right) {
  const int total = tile_h * tile_w;
  const int grid = (total + THREADS - 1) / THREADS;
  accumulate_rgb_tile_f32_kernel<<<grid, THREADS, 0, stream>>>(
      tile_rgb, rgb_accum, weight_accum, full_h, full_w, y0, x0, tile_h, tile_w,
      feather_top, feather_bottom, feather_left, feather_right);
  check_cuda(cudaPeekAtLastError(), "Launch accumulate_rgb_tile_f32_kernel");
}

void finalize_rgb_f32_to_u8(cudaStream_t stream, const float *rgb_accum,
                            const float *weight_accum, std::uint8_t *rgb_u8,
                            int pixels) {
  const int grid = (pixels + THREADS - 1) / THREADS;
  finalize_rgb_f32_to_u8_kernel<<<grid, THREADS, 0, stream>>>(
      rgb_accum, weight_accum, rgb_u8, pixels);
  check_cuda(cudaPeekAtLastError(), "Launch finalize_rgb_f32_to_u8_kernel");
}

} // namespace mdit::gpu
