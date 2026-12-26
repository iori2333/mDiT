#include "cuda/vae_ops.hpp"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <atomic>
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

__device__ __forceinline__ std::uint32_t smem_addr_u32(const void *p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

template <bool USE_CG>
__device__ __forceinline__ void
cp_async_16b_addr(std::uint32_t smem_addr, const void *gmem_src,
                  bool in_bounds) {
  const int src_bytes = in_bounds ? 16 : 0;
  if constexpr (USE_CG) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
  }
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
ldmatrix_x4_addr(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
                 std::uint32_t &r3, std::uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

template <auto KernelFn> void ensure_vae_max_smem_carveout() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for VAE SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure VAE max shared memory carveout");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

template <typename HalfT>
__global__ void wan_unscale_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, HalfT *__restrict__ out_nhwc, int h,
    int w) {
  using HT = HalfTraits<HalfT>;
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
  out_nhwc[idx] = HT::from_float(val);
}

// FLUX.2 VAE BatchNorm denorm + 2x2 unpatchify:
//   [128, lat_h, lat_w] FP32 -> [2*lat_h, 2*lat_w, 32] NHWC HalfT
template <typename HalfT>
__global__ void flux2_bn_unpatchify_nchw_to_nhwc_kernel(
    const float *__restrict__ latent_nchw, const float *__restrict__ bn_mean,
    const float *__restrict__ bn_var, float bn_eps,
    HalfT *__restrict__ out_nhwc, int lat_h, int lat_w) {
  using HT = HalfTraits<HalfT>;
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
  out_nhwc[idx] = HT::from_float(val);
}

template <typename HalfT>
__device__ __forceinline__ void
unpack_half8(const uint4 &raw, float2 &f0, float2 &f1, float2 &f2, float2 &f3) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  f0 = HT::to_float2(*reinterpret_cast<const Vec2 *>(&raw.x));
  f1 = HT::to_float2(*reinterpret_cast<const Vec2 *>(&raw.y));
  f2 = HT::to_float2(*reinterpret_cast<const Vec2 *>(&raw.z));
  f3 = HT::to_float2(*reinterpret_cast<const Vec2 *>(&raw.w));
}

template <typename HalfT>
__device__ __forceinline__ uint4 pack_half8(float2 f0, float2 f1, float2 f2,
                                            float2 f3) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  const Vec2 v0 = HT::from_float2(f0.x, f0.y);
  const Vec2 v1 = HT::from_float2(f1.x, f1.y);
  const Vec2 v2 = HT::from_float2(f2.x, f2.y);
  const Vec2 v3 = HT::from_float2(f3.x, f3.y);
  uint4 out;
  out.x = *reinterpret_cast<const std::uint32_t *>(&v0);
  out.y = *reinterpret_cast<const std::uint32_t *>(&v1);
  out.z = *reinterpret_cast<const std::uint32_t *>(&v2);
  out.w = *reinterpret_cast<const std::uint32_t *>(&v3);
  return out;
}

// Fast coalesced Pass 1 of GroupNorm32 on NHWC HalfT (channels in {128, 256, 512}):
// Reads contiguous 16B uint4 chunks once with zero cache-line waste and keeps
// per-thread group accumulators in registers (256 % (channels/8) == 0).
template <typename HalfT>
__global__ void groupnorm32_stats_nhwc_vec8_kernel(
    const HalfT *__restrict__ x, float *__restrict__ stats_buf, int pixels,
    int channels) {
  __shared__ float s_sum[32];
  __shared__ float s_sq[32];

  const int tid = static_cast<int>(threadIdx.x);
  const int c_vec8 = channels >> 3;  // 16, 32, or 64
  const int group_c = channels >> 5; // 4, 8, or 16
  const int c8 = tid & (c_vec8 - 1);

  const auto *x_v8 = reinterpret_cast<const uint4 *>(x);
  const std::size_t total_v8 =
      static_cast<std::size_t>(pixels) * static_cast<std::size_t>(c_vec8);
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(THREADS);
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(THREADS) +
      static_cast<std::size_t>(tid);

  float sum0 = 0.0F;
  float sq0 = 0.0F;
  float sum1 = 0.0F;
  float sq1 = 0.0F;

  if (group_c == 4) {
    for (std::size_t idx = start; idx < total_v8; idx += stride) {
      float2 f0, f1, f2, f3;
      unpack_half8<HalfT>(x_v8[idx], f0, f1, f2, f3);
      sum0 += (f0.x + f0.y) + (f1.x + f1.y);
      sq0 = __fmaf_rn(f0.x, f0.x,
                      __fmaf_rn(f0.y, f0.y,
                                __fmaf_rn(f1.x, f1.x,
                                          __fmaf_rn(f1.y, f1.y, sq0))));
      sum1 += (f2.x + f2.y) + (f3.x + f3.y);
      sq1 = __fmaf_rn(f2.x, f2.x,
                      __fmaf_rn(f2.y, f2.y,
                                __fmaf_rn(f3.x, f3.x,
                                          __fmaf_rn(f3.y, f3.y, sq1))));
    }
  } else {
    for (std::size_t idx = start; idx < total_v8; idx += stride) {
      float2 f0, f1, f2, f3;
      unpack_half8<HalfT>(x_v8[idx], f0, f1, f2, f3);
      sum0 += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      sq0 = __fmaf_rn(
          f0.x, f0.x,
          __fmaf_rn(
              f0.y, f0.y,
              __fmaf_rn(
                  f1.x, f1.x,
                  __fmaf_rn(
                      f1.y, f1.y,
                      __fmaf_rn(
                          f2.x, f2.x,
                          __fmaf_rn(
                              f2.y, f2.y,
                              __fmaf_rn(f3.x, f3.x,
                                        __fmaf_rn(f3.y, f3.y, sq0))))))));
    }
  }

  if (tid < 32) {
    s_sum[tid] = 0.0F;
    s_sq[tid] = 0.0F;
  }
  __syncthreads();

  if (group_c == 4) {
    const int g0 = c8 << 1;
    atomicAdd(&s_sum[g0], sum0);
    atomicAdd(&s_sq[g0], sq0);
    atomicAdd(&s_sum[g0 + 1], sum1);
    atomicAdd(&s_sq[g0 + 1], sq1);
  } else {
    const int g = (c8 << 3) / group_c;
    atomicAdd(&s_sum[g], sum0);
    atomicAdd(&s_sq[g], sq0);
  }
  __syncthreads();

  if (tid < 32) {
    atomicAdd(&stats_buf[tid], s_sum[tid]);
    atomicAdd(&stats_buf[32 + tid], s_sq[tid]);
  }
}

// Generic fallback Pass 1 of GroupNorm32 on NHWC HalfT.
// Grid: (num_pix_tiles, 32), Block: 256.
template <typename HalfT>
__global__ void groupnorm32_stats_nhwc_kernel(const HalfT *__restrict__ x,
                                              float *__restrict__ stats_buf,
                                              int pixels, int channels) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage red_sum;
  __shared__ BlockReduce::TempStorage red_sq;

  const int g = static_cast<int>(blockIdx.y);
  const int group_c = channels >> 5;
  const int c0 = g * group_c;
  const int stride = static_cast<int>(gridDim.x) * THREADS;
  const int start = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;

  float local_sum = 0.0F;
  float local_sq = 0.0F;
  if ((group_c & 1) == 0) {
    const int pairs = group_c >> 1;
    for (int p = start; p < pixels; p += stride) {
      const Vec2 *row2 = reinterpret_cast<const Vec2 *>(
          x + static_cast<std::size_t>(p) * channels + c0);
#pragma unroll 4
      for (int i = 0; i < pairs; ++i) {
        const float2 f = HT::to_float2(row2[i]);
        local_sum += f.x + f.y;
        local_sq = __fmaf_rn(f.x, f.x, __fmaf_rn(f.y, f.y, local_sq));
      }
    }
  } else {
    for (int p = start; p < pixels; p += stride) {
      const HalfT *row = x + static_cast<std::size_t>(p) * channels + c0;
      for (int i = 0; i < group_c; ++i) {
        const float v = HT::to_float(row[i]);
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

// Pass 2 of GroupNorm32 on NHWC HalfT: 16B vectorized apply + optional SiLU.
template <typename HalfT, bool APPLY_SILU>
__global__ void groupnorm32_apply_nhwc_vec8_kernel(
    const HalfT *__restrict__ x, const HalfT *__restrict__ weight,
    const HalfT *__restrict__ bias, const float *__restrict__ stats_buf,
    HalfT *__restrict__ out, int pixels, int channels, float eps) {
  using HT = HalfTraits<HalfT>;
  __shared__ float s_scale[512];
  __shared__ float s_shift[512];

  const int group_c = channels >> 5;
  const float inv_n =
      1.0F / (static_cast<float>(pixels) * static_cast<float>(group_c));
  for (int c = static_cast<int>(threadIdx.x); c < channels; c += THREADS) {
    const int g = c / group_c;
    const float mean = stats_buf[g] * inv_n;
    const float var = fmaxf(stats_buf[32 + g] * inv_n - mean * mean, 0.0F);
    const float inv_std = rsqrtf(var + eps);
    const float w = HT::to_float(weight[c]);
    const float b = HT::to_float(bias[c]);
    s_scale[c] = inv_std * w;
    s_shift[c] = b - mean * inv_std * w;
  }
  __syncthreads();

  const int c_vec8 = channels >> 3;
  const bool pow2 = (c_vec8 & (c_vec8 - 1)) == 0;
  const std::size_t total_v8 =
      static_cast<std::size_t>(pixels) * static_cast<std::size_t>(c_vec8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_v8) {
    return;
  }
  const int c8 = pow2 ? (static_cast<int>(idx) & (c_vec8 - 1))
                      : static_cast<int>(idx % static_cast<std::size_t>(c_vec8));
  const int c0 = c8 << 3;

  float2 f0, f1, f2, f3;
  unpack_half8<HalfT>(reinterpret_cast<const uint4 *>(x)[idx], f0, f1, f2, f3);

  auto apply_elem = [&](float v, int c) -> float {
    float y = __fmaf_rn(v, s_scale[c], s_shift[c]);
    if constexpr (APPLY_SILU) {
      y = y * __frcp_rn(1.0F + __expf(-y));
    }
    return y;
  };
  f0.x = apply_elem(f0.x, c0 + 0);
  f0.y = apply_elem(f0.y, c0 + 1);
  f1.x = apply_elem(f1.x, c0 + 2);
  f1.y = apply_elem(f1.y, c0 + 3);
  f2.x = apply_elem(f2.x, c0 + 4);
  f2.y = apply_elem(f2.y, c0 + 5);
  f3.x = apply_elem(f3.x, c0 + 6);
  f3.y = apply_elem(f3.y, c0 + 7);

  reinterpret_cast<uint4 *>(out)[idx] = pack_half8<HalfT>(f0, f1, f2, f3);
}

// Generic Pass 2 fallback for channels not divisible by 8.
template <typename HalfT, bool APPLY_SILU>
__global__ void groupnorm32_apply_nhwc_kernel(
    const HalfT *__restrict__ x, const HalfT *__restrict__ weight,
    const HalfT *__restrict__ bias, const float *__restrict__ stats_buf,
    HalfT *__restrict__ out, int pixels, int channels, float eps) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  __shared__ float s_scale[512];
  __shared__ float s_shift[512];

  const int group_c = channels >> 5;
  const float inv_n =
      1.0F / (static_cast<float>(pixels) * static_cast<float>(group_c));
  for (int c = static_cast<int>(threadIdx.x); c < channels; c += THREADS) {
    const int g = c / group_c;
    const float mean = stats_buf[g] * inv_n;
    const float var = fmaxf(stats_buf[32 + g] * inv_n - mean * mean, 0.0F);
    const float inv_std = rsqrtf(var + eps);
    const float w = HT::to_float(weight[c]);
    const float b = HT::to_float(bias[c]);
    s_scale[c] = inv_std * w;
    s_shift[c] = b - mean * inv_std * w;
  }
  __syncthreads();

  const int c_pairs = channels >> 1;
  const std::size_t total_pairs = static_cast<std::size_t>(pixels) * c_pairs;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_pairs) {
    return;
  }
  const int cp = static_cast<int>(idx % c_pairs);
  const int c0 = cp << 1;
  const float2 f = HT::to_float2(reinterpret_cast<const Vec2 *>(x)[idx]);
  float v0 = __fmaf_rn(f.x, s_scale[c0], s_shift[c0]);
  float v1 = __fmaf_rn(f.y, s_scale[c0 + 1], s_shift[c0 + 1]);
  if constexpr (APPLY_SILU) {
    v0 = v0 * __frcp_rn(1.0F + __expf(-v0));
    v1 = v1 * __frcp_rn(1.0F + __expf(-v1));
  }
  reinterpret_cast<Vec2 *>(out)[idx] = HT::from_float2(v0, v1);
}

// 1 warp (32 threads) per pixel for Wan2.1 C in {96, 192, 384}.
// Single-read register-cached Vec2 path with shared-memory gamma.
template <typename HalfT, bool APPLY_SILU>
__global__ void wan_rmsnorm_nhwc_kernel(const HalfT *__restrict__ x,
                                        const HalfT *__restrict__ gamma,
                                        HalfT *__restrict__ out, int pixels,
                                        int channels) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;
  __shared__ float s_gamma[512];
  for (int c = static_cast<int>(threadIdx.x); c < channels; c += THREADS) {
    s_gamma[c] = HT::to_float(gamma[c]);
  }
  __syncthreads();

  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int pix =
      static_cast<int>(blockIdx.x) * WARPS_PER_CTA + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (pix >= pixels) {
    return;
  }
  const HalfT *x_row = x + static_cast<std::size_t>(pix) * channels;
  HalfT *o_row = out + static_cast<std::size_t>(pix) * channels;

  if ((channels & 1) == 0 && channels <= 384) {
    const int c_pairs = channels >> 1;
    const auto *x2 = reinterpret_cast<const Vec2 *>(x_row);
    auto *o2 = reinterpret_cast<Vec2 *>(o_row);
    float2 vals[6];
    float sq = 0.0F;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int p = lane + i * 32;
      if (p < c_pairs) {
        const float2 f = HT::to_float2(x2[p]);
        vals[i] = f;
        sq = __fmaf_rn(f.x, f.x, __fmaf_rn(f.y, f.y, sq));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    const float norm = fmaxf(sqrtf(sq), 1.0e-12F);
    const float scale = sqrtf(static_cast<float>(channels)) / norm;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      const int p = lane + i * 32;
      if (p < c_pairs) {
        const int c0 = p << 1;
        float v0 = vals[i].x * scale * s_gamma[c0];
        float v1 = vals[i].y * scale * s_gamma[c0 + 1];
        if constexpr (APPLY_SILU) {
          v0 = v0 * __frcp_rn(1.0F + __expf(-v0));
          v1 = v1 * __frcp_rn(1.0F + __expf(-v1));
        }
        o2[p] = HT::from_float2(v0, v1);
      }
    }
    return;
  }

  float sq = 0.0F;
  for (int c = lane; c < channels; c += 32) {
    const float v = HT::to_float(x_row[c]);
    sq = __fmaf_rn(v, v, sq);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float norm = fmaxf(sqrtf(sq), 1.0e-12F);
  const float scale = sqrtf(static_cast<float>(channels)) / norm;

  for (int c = lane; c < channels; c += 32) {
    float v = HT::to_float(x_row[c]) * scale * s_gamma[c];
    if constexpr (APPLY_SILU) {
      v = v * __frcp_rn(1.0F + __expf(-v));
    }
    o_row[c] = HT::from_float(v);
  }
}

template <typename HalfT>
__global__ void upsample2x_nearest_nhwc_vec8_kernel(const HalfT *__restrict__ in,
                                                    HalfT *__restrict__ out,
                                                    int w, int c_vec8) {
  const int oy = static_cast<int>(blockIdx.y);
  const int out_w = w << 1;
  const int row_elems = out_w * c_vec8;
  const int col =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (col >= row_elems) {
    return;
  }
  const int ox = col / c_vec8;
  const int ch8 = col - ox * c_vec8;
  const int iy = oy >> 1;
  const int ix = ox >> 1;
  const auto *in_v8 = reinterpret_cast<const uint4 *>(in);
  auto *out_v8 = reinterpret_cast<uint4 *>(out);
  out_v8[static_cast<std::size_t>(oy) * row_elems + col] =
      in_v8[(static_cast<std::size_t>(iy) * w + ix) * c_vec8 + ch8];
}

template <typename HalfT>
__global__ void upsample2x_nearest_nhwc_kernel(const HalfT *__restrict__ in,
                                               HalfT *__restrict__ out, int h,
                                               int w, int channels) {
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
  out[idx] = in[(static_cast<std::size_t>(iy) * w + ix) * channels + c];
}

template <typename HalfT>
__global__ void add_bias_half_vec8_kernel(HalfT *__restrict__ x,
                                          const HalfT *__restrict__ bias,
                                          int rows, int cols) {
  using HT = HalfTraits<HalfT>;
  __shared__ float s_bias[512];
  for (int c = static_cast<int>(threadIdx.x); c < cols; c += THREADS) {
    s_bias[c] = HT::to_float(bias[c]);
  }
  __syncthreads();

  const int c_vec8 = cols >> 3;
  const std::size_t total_v8 =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(c_vec8);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total_v8) {
    return;
  }
  const int c8 = static_cast<int>(idx % static_cast<std::size_t>(c_vec8));
  const int c0 = c8 << 3;
  auto *x_v8 = reinterpret_cast<uint4 *>(x);
  float2 f0, f1, f2, f3;
  unpack_half8<HalfT>(x_v8[idx], f0, f1, f2, f3);
  f0.x += s_bias[c0 + 0];
  f0.y += s_bias[c0 + 1];
  f1.x += s_bias[c0 + 2];
  f1.y += s_bias[c0 + 3];
  f2.x += s_bias[c0 + 4];
  f2.y += s_bias[c0 + 5];
  f3.x += s_bias[c0 + 6];
  f3.y += s_bias[c0 + 7];
  x_v8[idx] = pack_half8<HalfT>(f0, f1, f2, f3);
}

template <typename HalfT>
__global__ void add_bias_half_kernel(HalfT *__restrict__ x,
                                     const HalfT *__restrict__ bias, int rows,
                                     int cols) {
  using HT = HalfTraits<HalfT>;
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    const int c = static_cast<int>(idx % static_cast<std::size_t>(cols));
    x[idx] = HT::from_float(HT::to_float(x[idx]) + HT::to_float(bias[c]));
  }
}

template <typename HalfT>
__global__ void residual_add_half_vec8_kernel(HalfT *__restrict__ x,
                                              const HalfT *__restrict__ out,
                                              std::size_t count_v8) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= count_v8) {
    return;
  }
  auto *xv = reinterpret_cast<uint4 *>(x);
  const auto *ov = reinterpret_cast<const uint4 *>(out);
  float2 a0, a1, a2, a3, b0, b1, b2, b3;
  unpack_half8<HalfT>(xv[idx], a0, a1, a2, a3);
  unpack_half8<HalfT>(ov[idx], b0, b1, b2, b3);
  a0.x += b0.x;
  a0.y += b0.y;
  a1.x += b1.x;
  a1.y += b1.y;
  a2.x += b2.x;
  a2.y += b2.y;
  a3.x += b3.x;
  a3.y += b3.y;
  xv[idx] = pack_half8<HalfT>(a0, a1, a2, a3);
}

template <typename HalfT>
__global__ void residual_add_half_kernel(HalfT *__restrict__ x,
                                         const HalfT *__restrict__ out,
                                         std::size_t count) {
  using HT = HalfTraits<HalfT>;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] = HT::from_float(HT::to_float(x[idx]) + HT::to_float(out[idx]));
  }
}

// Tensor Core 2D 3x3 Implicit-GEMM Conv on NHWC HalfT (BF16 or FP16, FP32 acc).
// Tile: BM=128 pixels, BN in {96, 128} channels, BK=32, STAGES=3 (42/48 KiB
// SMEM/CTA -> 2 CTAs/SM with MaxShared carveout, 0 spills).
// Uses c_blk-inner / tap-outer iteration with precomputed 9-bit spatial valid
// masks, cp.async.ca (input) + cp.async.cg (weights), mid-step async prefetch,
// and 1D M-grouped L2 CTA swizzling.
// STRIDE == 1: symmetric pad=1 (out_h = in_h, out_w = in_w).
// STRIDE == 2: asymmetric pad=(0, 1, 0, 1) (out_h = in_h/2, out_w = in_w/2).
// Requires in_channels % 32 == 0 and out_channels % 16 == 0.
template <typename HalfT, bool HAS_RESIDUAL, int STRIDE, int BN>
__global__ void __launch_bounds__(256, 2) conv2d_3x3_implicit_gemm_kernel(
    const HalfT *__restrict__ input, const HalfT *__restrict__ weight_ohwi,
    const HalfT *__restrict__ bias, const HalfT *__restrict__ residual,
    HalfT *__restrict__ output, int in_height, int in_width, int in_channels,
    int out_channels) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;

  constexpr int BM = 128;
  constexpr int BK = 32;
  constexpr int STAGES = 3;
  constexpr int WM_TILES = 2;
  constexpr int WN_TILES = (BN / 2) / 8; // 8 for BN=128, 6 for BN=96
  constexpr int LD_ROWS_PER_PASS = 64;
  constexpr int SWIZZLE_GROUP_M = 8;
  constexpr std::uint32_t STAGE_A_BYTES = BM * BK * sizeof(HalfT);
  constexpr std::uint32_t STAGE_B_BYTES = BN * BK * sizeof(HalfT);
  constexpr std::uint32_t HALF_STAGE_BYTES =
      LD_ROWS_PER_PASS * BK * sizeof(HalfT);

  alignas(16) __shared__ HalfT sA[STAGES][BM][BK];
  alignas(16) __shared__ HalfT sB[STAGES][BN][BK];

  const int out_height = (STRIDE == 2) ? (in_height >> 1) : in_height;
  const int out_width = (STRIDE == 2) ? (in_width >> 1) : in_width;
  const int m_total = out_height * out_width;
  const int k_total = 9 * in_channels;
  const int c_blocks = in_channels >> 5;
  const int total_k_steps = 9 * c_blocks;

  const int tiles_m = (m_total + BM - 1) >> 7;
  const int tiles_n = (out_channels + BN - 1) / BN;
  const int linear = static_cast<int>(blockIdx.x);
  const int group_size = SWIZZLE_GROUP_M * tiles_n;
  const int group_id = linear / group_size;
  const int first_m = group_id * SWIZZLE_GROUP_M;
  const int group_m = min(tiles_m - first_m, SWIZZLE_GROUP_M);
  const int in_group = linear - group_id * group_size;
  const int m_block = (first_m + (in_group % group_m)) << 7;
  const int n_block = (in_group / group_m) * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int ld_r0 = tid >> 2;
  const int ld_c4 = tid & 3;
  const int ld_swiz_col = swizzle_k32(ld_r0, ld_c4) * 8;
  const int ld_c_off = ld_c4 * 8;

  const HalfT *a_center[2];
  std::uint32_t a_tap_mask[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int gm = m_block + ld_r0 + i * LD_ROWS_PER_PASS;
    const bool m_valid = (gm < m_total);
    const int gm_c = m_valid ? gm : 0;
    const int ah = gm_c / out_width;
    const int aw = gm_c - ah * out_width;
    const int h0 = (STRIDE == 2) ? ((ah << 1) + 1) : ah;
    const int w0 = (STRIDE == 2) ? ((aw << 1) + 1) : aw;
    std::uint32_t mask = 0U;
    if (m_valid) {
#pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        const int ih = h0 + static_cast<int>(TAP2D_DH[tap]);
        const int iw = w0 + static_cast<int>(TAP2D_DW[tap]);
        if (static_cast<unsigned>(ih) < static_cast<unsigned>(in_height) &&
            static_cast<unsigned>(iw) < static_cast<unsigned>(in_width)) {
          mask |= (1U << tap);
        }
      }
    }
    a_tap_mask[i] = mask;
    a_center[i] =
        input +
        (static_cast<std::size_t>(h0) * in_width + w0) * in_channels + ld_c_off;
  }

  const HalfT *b_ptr[2];
  bool b_n_valid[2];
  {
    const int gn0 = n_block + ld_r0;
    b_n_valid[0] = (gn0 < out_channels);
    b_ptr[0] =
        b_n_valid[0]
            ? (weight_ohwi + static_cast<std::size_t>(gn0) * k_total + ld_c_off)
            : weight_ohwi;
    const int gn1 = n_block + ld_r0 + LD_ROWS_PER_PASS;
    b_n_valid[1] = (ld_r0 + LD_ROWS_PER_PASS < BN) && (gn1 < out_channels);
    b_ptr[1] =
        b_n_valid[1]
            ? (weight_ohwi + static_cast<std::size_t>(gn1) * k_total + ld_c_off)
            : weight_ohwi;
  }

  const std::uint32_t sA_ld_base = smem_addr_u32(&sA[0][ld_r0][ld_swiz_col]);
  const std::uint32_t sB_ld_base = smem_addr_u32(&sB[0][ld_r0][ld_swiz_col]);

  const HalfT *a_ptr[2];
  bool a_valid[2];
  int pf_tap = 0;
  int pf_c = 0;

  auto set_a_for_tap = [&](int tap) {
    const std::int64_t tap_delta =
        (static_cast<std::int64_t>(TAP2D_DH[tap]) * in_width +
         static_cast<std::int64_t>(TAP2D_DW[tap])) *
        static_cast<std::int64_t>(in_channels);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      a_valid[i] = ((a_tap_mask[i] >> tap) & 1U) != 0U;
      a_ptr[i] = a_valid[i] ? (a_center[i] + tap_delta) : input;
    }
  };
  set_a_for_tap(0);

  auto issue_and_advance = [&](std::uint32_t st_a, std::uint32_t st_b) {
    const std::uint32_t dst_a = sA_ld_base + st_a;
    const std::uint32_t dst_b = sB_ld_base + st_b;
    cp_async_16b_addr<false>(dst_a, a_ptr[0], a_valid[0]);
    cp_async_16b_addr<false>(dst_a + HALF_STAGE_BYTES, a_ptr[1], a_valid[1]);
    cp_async_16b_addr<true>(dst_b, b_ptr[0], b_n_valid[0]);
    if constexpr (BN == 128) {
      cp_async_16b_addr<true>(dst_b + HALF_STAGE_BYTES, b_ptr[1], b_n_valid[1]);
    } else {
      if (ld_r0 < (BN - LD_ROWS_PER_PASS)) {
        cp_async_16b_addr<true>(dst_b + HALF_STAGE_BYTES, b_ptr[1],
                                b_n_valid[1]);
      }
    }
    cp_async_commit();

    if (b_n_valid[0]) {
      b_ptr[0] += BK;
    }
    if (b_n_valid[1]) {
      b_ptr[1] += BK;
    }
    ++pf_c;
    if (pf_c == c_blocks) {
      pf_c = 0;
      ++pf_tap;
      if (pf_tap < 9) {
        set_a_for_tap(pf_tap);
      }
    } else {
      if (a_valid[0]) {
        a_ptr[0] += BK;
      }
      if (a_valid[1]) {
        a_ptr[1] += BK;
      }
    }
  };

  // Preload stages 0 and 1 (total_k_steps = 9 * c_blocks >= 9 >= 2).
  issue_and_advance(0U, 0U);
  issue_and_advance(STAGE_A_BYTES, STAGE_B_BYTES);

  float acc[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int m = 0; m < WM_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < WN_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int ldm_mat = lane >> 3;
  const int ldm_row = lane & 7;
  const int a_row_base = warp_m * (WM_TILES * 16) + (ldm_mat & 1) * 8 + ldm_row;
  const int b_row_base = warp_n * (BN / 2) + (ldm_mat >> 1) * 8 + ldm_row;
  const int a_swiz_base = (ldm_mat >> 1) ^ ((ldm_row >> 1) & 3);
  const int b_swiz_base = (ldm_mat & 1) ^ ((ldm_row >> 1) & 3);

  const std::uint32_t sA_ldm0 =
      smem_addr_u32(&sA[0][a_row_base][a_swiz_base * 8]);
  const std::uint32_t sA_ldm1 =
      smem_addr_u32(&sA[0][a_row_base][(a_swiz_base ^ 2) * 8]);
  const std::uint32_t sB_ldm0 =
      smem_addr_u32(&sB[0][b_row_base][b_swiz_base * 8]);
  const std::uint32_t sB_ldm1 =
      smem_addr_u32(&sB[0][b_row_base][(b_swiz_base ^ 2) * 8]);

  cp_async_wait<1>();
  __syncthreads();

  std::uint32_t st_cur_a = 0U;
  std::uint32_t st_wr_a = 2U * STAGE_A_BYTES;
  std::uint32_t st_cur_b = 0U;
  std::uint32_t st_wr_b = 2U * STAGE_B_BYTES;

#pragma unroll 1
  for (int k_step = 0; k_step < total_k_steps; ++k_step) {
    auto run_kk = [&](std::uint32_t a_base, std::uint32_t b_base) {
      std::uint32_t a_frag[WM_TILES][4];
      ldmatrix_x4_addr(a_frag[0][0], a_frag[0][1], a_frag[0][2], a_frag[0][3],
                       a_base);
      ldmatrix_x4_addr(a_frag[1][0], a_frag[1][1], a_frag[1][2], a_frag[1][3],
                       a_base + 1024U);
      std::uint32_t b_buf[2][4];
      ldmatrix_x4_addr(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3],
                       b_base);
#pragma unroll
      for (int n2 = 0; n2 < WN_TILES; n2 += 2) {
        const int cur_b = (n2 >> 1) & 1;
        const int nxt_b = cur_b ^ 1;
        if (n2 + 2 < WN_TILES) {
          ldmatrix_x4_addr(
              b_buf[nxt_b][0], b_buf[nxt_b][1], b_buf[nxt_b][2],
              b_buf[nxt_b][3],
              b_base + static_cast<std::uint32_t>((n2 + 2) * 512));
        }
#pragma unroll
        for (int m = 0; m < WM_TILES; ++m) {
          HT::mma_m16n8k16_f32(acc[m][n2][0], acc[m][n2][1], acc[m][n2][2],
                               acc[m][n2][3], a_frag[m][0], a_frag[m][1],
                               a_frag[m][2], a_frag[m][3], b_buf[cur_b][0],
                               b_buf[cur_b][1]);
          HT::mma_m16n8k16_f32(acc[m][n2 + 1][0], acc[m][n2 + 1][1],
                               acc[m][n2 + 1][2], acc[m][n2 + 1][3],
                               a_frag[m][0], a_frag[m][1], a_frag[m][2],
                               a_frag[m][3], b_buf[cur_b][2], b_buf[cur_b][3]);
        }
      }
    };

    run_kk(sA_ldm0 + st_cur_a, sB_ldm0 + st_cur_b);
    if (k_step + 2 < total_k_steps) {
      issue_and_advance(st_wr_a, st_wr_b);
    }
    run_kk(sA_ldm1 + st_cur_a, sB_ldm1 + st_cur_b);

    if (k_step + 1 < total_k_steps) {
      if (k_step + 2 < total_k_steps) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      const std::uint32_t nxt_wr_a = st_cur_a;
      const std::uint32_t nxt_wr_b = st_cur_b;
      st_cur_a =
          (st_cur_a == 2U * STAGE_A_BYTES) ? 0U : (st_cur_a + STAGE_A_BYTES);
      st_cur_b =
          (st_cur_b == 2U * STAGE_B_BYTES) ? 0U : (st_cur_b + STAGE_B_BYTES);
      st_wr_a = nxt_wr_a;
      st_wr_b = nxt_wr_b;
    }
  }

  // Epilogue: add bias + optional residual -> store HalfT.
  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const int wm_base = m_block + warp_m * (WM_TILES * 16);
  const int wn_base = n_block + warp_n * (BN / 2);
#pragma unroll
  for (int m = 0; m < WM_TILES; ++m) {
    const int row0 = wm_base + m * 16 + group;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < WN_TILES; ++n) {
      const int col0 = wn_base + n * 8 + lane_in_group * 2;
      if (col0 >= out_channels) {
        continue;
      }
      const float b0 = (bias != nullptr) ? HT::to_float(bias[col0]) : 0.0F;
      const float b1 = (bias != nullptr) ? HT::to_float(bias[col0 + 1]) : 0.0F;
      if (row0 < m_total) {
        float v0 = acc[m][n][0] + b0;
        float v1 = acc[m][n][1] + b1;
        const std::size_t off0 =
            static_cast<std::size_t>(row0) * out_channels + col0;
        if constexpr (HAS_RESIDUAL) {
          const float2 r =
              HT::to_float2(*reinterpret_cast<const Vec2 *>(residual + off0));
          v0 += r.x;
          v1 += r.y;
        }
        *reinterpret_cast<Vec2 *>(output + off0) = HT::from_float2(v0, v1);
      }
      if (row1 < m_total) {
        float v2 = acc[m][n][2] + b0;
        float v3 = acc[m][n][3] + b1;
        const std::size_t off1 =
            static_cast<std::size_t>(row1) * out_channels + col0;
        if constexpr (HAS_RESIDUAL) {
          const float2 r =
              HT::to_float2(*reinterpret_cast<const Vec2 *>(residual + off1));
          v2 += r.x;
          v3 += r.y;
        }
        *reinterpret_cast<Vec2 *>(output + off1) = HT::from_float2(v2, v3);
      }
    }
  }
}

// Fast shared-memory + register-reused 3x3 Conv for in_channels == 3
// (encoder conv_in: 3->96 / 3->128). Each thread holds one out_channel's 27
// weights in registers and computes 8 horizontal pixels with coalesced writes.
template <typename HalfT>
__global__ void conv2d_3x3_in3_kernel(const HalfT *__restrict__ input,
                                      const HalfT *__restrict__ weight_ohwi,
                                      const HalfT *__restrict__ bias,
                                      HalfT *__restrict__ output, int height,
                                      int width, int out_channels) {
  using HT = HalfTraits<HalfT>;
  constexpr int PW = 16;
  __shared__ float s_in[3][PW + 2][3];

  const int ox0 = static_cast<int>(blockIdx.x) * PW;
  const int oy = static_cast<int>(blockIdx.y);
  const int tx = static_cast<int>(threadIdx.x); // 0..127 -> out_channel
  const int ty = static_cast<int>(threadIdx.y); // 0..1   -> 8 pixels each
  const int tid = ty * 128 + tx;

  if (tid < 3 * (PW + 2)) {
    const int ry = tid / (PW + 2);
    const int rx = tid - ry * (PW + 2);
    const int iy = oy + ry - 1;
    const int ix = ox0 + rx - 1;
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
      const HalfT *p =
          input + (static_cast<std::size_t>(iy) * width + ix) * 3U;
      s_in[ry][rx][0] = HT::to_float(p[0]);
      s_in[ry][rx][1] = HT::to_float(p[1]);
      s_in[ry][rx][2] = HT::to_float(p[2]);
    } else {
      s_in[ry][rx][0] = 0.0F;
      s_in[ry][rx][1] = 0.0F;
      s_in[ry][rx][2] = 0.0F;
    }
  }
  __syncthreads();

  if (oy >= height) {
    return;
  }

  for (int oc = tx; oc < out_channels; oc += 128) {
    const HalfT *w_oc = weight_ohwi + static_cast<std::size_t>(oc) * 27U;
    float w[27];
#pragma unroll
    for (int k = 0; k < 27; ++k) {
      w[k] = HT::to_float(w_oc[k]);
    }
    const float b = (bias != nullptr) ? HT::to_float(bias[oc]) : 0.0F;

    const int px_base = ty * 8;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const int ox = ox0 + px_base + p;
      if (ox < width) {
        float acc = b;
#pragma unroll
        for (int ry = 0; ry < 3; ++ry) {
#pragma unroll
          for (int rx = 0; rx < 3; ++rx) {
            const int base_w = (ry * 3 + rx) * 3;
            acc = __fmaf_rn(s_in[ry][px_base + p + rx][0], w[base_w + 0], acc);
            acc = __fmaf_rn(s_in[ry][px_base + p + rx][1], w[base_w + 1], acc);
            acc = __fmaf_rn(s_in[ry][px_base + p + rx][2], w[base_w + 2], acc);
          }
        }
        output[(static_cast<std::size_t>(oy) * width + ox) * out_channels +
               oc] = HT::from_float(acc);
      }
    }
  }
}

// Fast coalesced vectorized 3x3 Conv for out_channels == 3 (decoder conv_out:
// 96->3 / 128->3). Loads all 3*9*in_channels weights into SMEM once per CTA;
// each 16-thread sub-warp reads 16B coalesced uint4 slices along in_channels
// across the 9 spatial taps and produces all 3 RGB channels simultaneously.
template <typename HalfT>
__global__ void conv2d_3x3_out3_kernel(const HalfT *__restrict__ input,
                                       const HalfT *__restrict__ weight_ohwi,
                                       const HalfT *__restrict__ bias,
                                       HalfT *__restrict__ output, int height,
                                       int width, int in_channels) {
  using HT = HalfTraits<HalfT>;
  __shared__ alignas(16) uint4 s_w[3][9 * 16]; // max in_channels = 128 -> 6.75 KiB
  __shared__ float s_b[3];

  const int tid = static_cast<int>(threadIdx.x);
  const int in_v8 = in_channels >> 3;
  const int w_v8_per_oc = 9 * in_v8;
  const int total_w_v8 = 3 * w_v8_per_oc;
  const auto *w_src = reinterpret_cast<const uint4 *>(weight_ohwi);
  for (int i = tid; i < total_w_v8; i += THREADS) {
    const int oc = i / w_v8_per_oc;
    const int rem = i - oc * w_v8_per_oc;
    s_w[oc][rem] = w_src[i];
  }
  if (tid < 3) {
    s_b[tid] = (bias != nullptr) ? HT::to_float(bias[tid]) : 0.0F;
  }
  __syncthreads();

  const int sub_warp = tid >> 4; // 0..15 (16 pixels per CTA)
  const int slane = tid & 15;    // 0..15 -> uint4 channel chunk
  const int pix = static_cast<int>(blockIdx.x) * 16 + sub_warp;
  const int total_pix = height * width;
  if (pix >= total_pix) {
    return;
  }
  const int y = pix / width;
  const int x = pix - y * width;
  const bool active_c = (slane < in_v8);

  float acc0 = 0.0F;
  float acc1 = 0.0F;
  float acc2 = 0.0F;
  const auto *in_v8_ptr = reinterpret_cast<const uint4 *>(input);

#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const int iy = y + static_cast<int>(TAP2D_DH[tap]);
    const int ix = x + static_cast<int>(TAP2D_DW[tap]);
    if (active_c && iy >= 0 && iy < height && ix >= 0 && ix < width) {
      const uint4 x_raw =
          in_v8_ptr[(static_cast<std::size_t>(iy) * width + ix) * in_v8 +
                    slane];
      float2 x0, x1, x2, x3;
      unpack_half8<HalfT>(x_raw, x0, x1, x2, x3);

      const int w_idx = tap * in_v8 + slane;
      auto mac_oc = [&](int oc, float acc) -> float {
        float2 w0, w1, w2, w3;
        unpack_half8<HalfT>(s_w[oc][w_idx], w0, w1, w2, w3);
        acc = __fmaf_rn(x0.x, w0.x, acc);
        acc = __fmaf_rn(x0.y, w0.y, acc);
        acc = __fmaf_rn(x1.x, w1.x, acc);
        acc = __fmaf_rn(x1.y, w1.y, acc);
        acc = __fmaf_rn(x2.x, w2.x, acc);
        acc = __fmaf_rn(x2.y, w2.y, acc);
        acc = __fmaf_rn(x3.x, w3.x, acc);
        acc = __fmaf_rn(x3.y, w3.y, acc);
        return acc;
      };
      acc0 = mac_oc(0, acc0);
      acc1 = mac_oc(1, acc1);
      acc2 = mac_oc(2, acc2);
    }
  }

#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    acc0 += __shfl_xor_sync(0xFFFFFFFFU, acc0, off, 16);
    acc1 += __shfl_xor_sync(0xFFFFFFFFU, acc1, off, 16);
    acc2 += __shfl_xor_sync(0xFFFFFFFFU, acc2, off, 16);
  }
  if (slane == 0) {
    HalfT *out_p = output + static_cast<std::size_t>(pix) * 3U;
    out_p[0] = HT::from_float(acc0 + s_b[0]);
    out_p[1] = HT::from_float(acc1 + s_b[1]);
    out_p[2] = HT::from_float(acc2 + s_b[2]);
  }
}

// Generic direct 2D 3x3 Conv for small boundary layers (16->384, 96->3, 128->3).
template <typename HalfT>
__global__ void conv2d_3x3_generic_kernel(
    const HalfT *__restrict__ input, const HalfT *__restrict__ weight_ohwi,
    const HalfT *__restrict__ bias, const HalfT *__restrict__ residual,
    HalfT *__restrict__ output, int height, int width, int in_channels,
    int out_channels) {
  using HT = HalfTraits<HalfT>;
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

  const HalfT *w_oc =
      weight_ohwi + static_cast<std::size_t>(oc) * 9 * in_channels;
  float acc = (bias != nullptr) ? HT::to_float(bias[oc]) : 0.0F;
  for (int tap = 0; tap < 9; ++tap) {
    const int iy = y + static_cast<int>(TAP2D_DH[tap]);
    const int ix = x + static_cast<int>(TAP2D_DW[tap]);
    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
      const HalfT *in_p =
          input + (static_cast<std::size_t>(iy) * width + ix) * in_channels;
      const HalfT *w_p = w_oc + tap * in_channels;
      for (int ic = 0; ic < in_channels; ++ic) {
        acc = __fmaf_rn(HT::to_float(in_p[ic]), HT::to_float(w_p[ic]), acc);
      }
    }
  }
  if (residual != nullptr) {
    acc += HT::to_float(residual[idx]);
  }
  output[idx] = HT::from_float(acc);
}

// Generic fallback 2D 3x3 stride-2 asymmetric pad (0, 1, 0, 1) conv.
template <typename HalfT>
__global__ void conv2d_3x3_stride2_asym_generic_kernel(
    const HalfT *__restrict__ input, const HalfT *__restrict__ weight_ohwi,
    const HalfT *__restrict__ bias, HalfT *__restrict__ output, int in_height,
    int in_width, int in_channels, int out_channels) {
  using HT = HalfTraits<HalfT>;
  const int out_h = in_height >> 1;
  const int out_w = in_width >> 1;
  const std::size_t total =
      static_cast<std::size_t>(out_h) * out_w * out_channels;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int oc = static_cast<int>(idx % out_channels);
  const int pix = static_cast<int>(idx / out_channels);
  const int oy = pix / out_w;
  const int ox = pix - oy * out_w;

  const HalfT *w_oc =
      weight_ohwi + static_cast<std::size_t>(oc) * 9 * in_channels;
  float acc = (bias != nullptr) ? HT::to_float(bias[oc]) : 0.0F;
  for (int tap = 0; tap < 9; ++tap) {
    const int iy = (oy << 1) + static_cast<int>(TAP2D_DH[tap]) + 1;
    const int ix = (ox << 1) + static_cast<int>(TAP2D_DW[tap]) + 1;
    if (iy >= 0 && iy < in_height && ix >= 0 && ix < in_width) {
      const HalfT *in_p =
          input + (static_cast<std::size_t>(iy) * in_width + ix) * in_channels;
      const HalfT *w_p = w_oc + tap * in_channels;
      for (int ic = 0; ic < in_channels; ++ic) {
        acc = __fmaf_rn(HT::to_float(in_p[ic]), HT::to_float(w_p[ic]), acc);
      }
    }
  }
  output[idx] = HT::from_float(acc);
}

template <typename HalfT>
__global__ void rgb_u8_tile_to_nhwc_half_kernel(
    const std::uint8_t *__restrict__ rgb_u8, HalfT *__restrict__ out_nhwc,
    int full_h, int full_w, int y0, int x0, int tile_h, int tile_w) {
  using HT = HalfTraits<HalfT>;
  const int total = tile_h * tile_w * 3;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c = idx % 3;
  const int pix = idx / 3;
  const int ty = pix / tile_w;
  const int tx = pix - ty * tile_w;
  const int gy = min(max(y0 + ty, 0), full_h - 1);
  const int gx = min(max(x0 + tx, 0), full_w - 1);
  const std::uint8_t u =
      rgb_u8[(static_cast<std::size_t>(gy) * full_w + gx) * 3U + c];
  const float val = static_cast<float>(u) * (2.0F / 255.0F) - 1.0F;
  out_nhwc[idx] = HT::from_float(val);
}

template <typename HalfT>
__global__ void accumulate_latent_tile_f32_kernel(
    const HalfT *__restrict__ tile_nhwc, int total_channels, int mu_channels,
    float *__restrict__ lat_accum_nchw, float *__restrict__ weight_accum,
    int full_h, int full_w, int y0, int x0, int tile_h, int tile_w,
    int feather_top, int feather_bottom, int feather_left, int feather_right) {
  using HT = HalfTraits<HalfT>;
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
    wy = fminf(wy, static_cast<float>(ty + 1) /
                       static_cast<float>(feather_top + 1));
  }
  if (feather_bottom > 0 && (tile_h - 1 - ty) < feather_bottom) {
    wy = fminf(wy, static_cast<float>(tile_h - ty) /
                       static_cast<float>(feather_bottom + 1));
  }
  float wx = 1.0F;
  if (feather_left > 0 && tx < feather_left) {
    wx = fminf(wx, static_cast<float>(tx + 1) /
                       static_cast<float>(feather_left + 1));
  }
  if (feather_right > 0 && (tile_w - 1 - tx) < feather_right) {
    wx = fminf(wx, static_cast<float>(tile_w - tx) /
                       static_cast<float>(feather_right + 1));
  }
  const float w = wy * wx;

  const std::size_t hw = static_cast<std::size_t>(full_h) * full_w;
  const std::size_t g_pix = static_cast<std::size_t>(gy) * full_w + gx;
  const HalfT *src_row =
      tile_nhwc + static_cast<std::size_t>(idx) * total_channels;
  for (int c = 0; c < mu_channels; ++c) {
    lat_accum_nchw[static_cast<std::size_t>(c) * hw + g_pix] +=
        HT::to_float(src_row[c]) * w;
  }
  weight_accum[g_pix] += w;
}

__global__ void finalize_wan_latent_f32_kernel(
    const float *__restrict__ lat_accum_nchw,
    const float *__restrict__ weight_accum, float *__restrict__ latent_nchw_out,
    int lat_h, int lat_w) {
  const int hw = lat_h * lat_w;
  const int total = hw * 16;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c = idx / hw;
  const int pix = idx - c * hw;
  const float inv_w = 1.0F / fmaxf(weight_accum[pix], 1.0e-6F);
  const float mu = lat_accum_nchw[idx] * inv_w;
  latent_nchw_out[idx] = (mu - WAN21_MEAN[c]) / WAN21_STD[c];
}

__global__ void finalize_flux2_latent_f32_kernel(
    const float *__restrict__ unp_accum_nchw,
    const float *__restrict__ weight_accum, const float *__restrict__ bn_mean,
    const float *__restrict__ bn_var, float bn_eps,
    float *__restrict__ latent_nchw_out, int lat_h, int lat_w) {
  const int hw = lat_h * lat_w;
  const int total = hw * 128;
  const int idx =
      static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x);
  if (idx >= total) {
    return;
  }
  const int c_out = idx / hw;
  const int lpix = idx - c_out * hw;
  const int ly = lpix / lat_w;
  const int lx = lpix - ly * lat_w;

  // Inverse of unpatchify: c_out = (c_in * 2 + ph) * 2 + pw
  const int pw = c_out & 1;
  const int ph = (c_out >> 1) & 1;
  const int c_in = c_out >> 2;

  const int unp_h = lat_h * 2;
  const int unp_w = lat_w * 2;
  const int uy = (ly << 1) + ph;
  const int ux = (lx << 1) + pw;
  const std::size_t unp_hw = static_cast<std::size_t>(unp_h) * unp_w;
  const std::size_t upix = static_cast<std::size_t>(uy) * unp_w + ux;
  const float inv_w = 1.0F / fmaxf(weight_accum[upix], 1.0e-6F);
  const float mu =
      unp_accum_nchw[static_cast<std::size_t>(c_in) * unp_hw + upix] * inv_w;
  const float inv_std = rsqrtf(bn_var[c_out] + bn_eps);
  latent_nchw_out[idx] = (mu - bn_mean[c_out]) * inv_std;
}

struct SoftmaxOnlineState {
  float m;
  float d;
};

struct SoftmaxOnlineOp {
  __device__ __forceinline__ SoftmaxOnlineState
  operator()(const SoftmaxOnlineState &a, const SoftmaxOnlineState &b) const {
    if (a.d == 0.0F) {
      return b;
    }
    if (b.d == 0.0F) {
      return a;
    }
    const float mx = fmaxf(a.m, b.m);
    return {mx, a.d * __expf(a.m - mx) + b.d * __expf(b.m - mx)};
  }
};

// Fast 2-pass vectorized 16B online softmax on [rows, cols] HalfT (cols % 8 == 0).
template <typename HalfT>
__global__ void row_softmax_inplace_vec8_kernel(HalfT *__restrict__ x, int rows,
                                                int cols) {
  using BlockReduce = cub::BlockReduce<SoftmaxOnlineState, THREADS>;
  __shared__ BlockReduce::TempStorage red;
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int cols_v8 = cols >> 3;
  auto *row_v8 =
      reinterpret_cast<uint4 *>(x + static_cast<std::size_t>(row) * cols);

  SoftmaxOnlineState st{-1.0e30F, 0.0F};
  for (int c = static_cast<int>(threadIdx.x); c < cols_v8; c += THREADS) {
    float2 f0, f1, f2, f3;
    unpack_half8<HalfT>(row_v8[c], f0, f1, f2, f3);
    const float cm =
        fmaxf(fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)),
              fmaxf(fmaxf(f2.x, f2.y), fmaxf(f3.x, f3.y)));
    const float new_m = fmaxf(st.m, cm);
    const float rescale = (st.d > 0.0F) ? __expf(st.m - new_m) : 0.0F;
    const float sum8 =
        (__expf(f0.x - new_m) + __expf(f0.y - new_m)) +
        (__expf(f1.x - new_m) + __expf(f1.y - new_m)) +
        (__expf(f2.x - new_m) + __expf(f2.y - new_m)) +
        (__expf(f3.x - new_m) + __expf(f3.y - new_m));
    st.d = __fmaf_rn(st.d, rescale, sum8);
    st.m = new_m;
  }
  const SoftmaxOnlineState total =
      BlockReduce(red).Reduce(st, SoftmaxOnlineOp{});
  if (threadIdx.x == 0) {
    s_max = total.m;
    s_inv_sum = 1.0F / fmaxf(total.d, 1.0e-12F);
  }
  __syncthreads();
  const float row_max = s_max;
  const float inv_sum = s_inv_sum;

  for (int c = static_cast<int>(threadIdx.x); c < cols_v8; c += THREADS) {
    float2 f0, f1, f2, f3;
    unpack_half8<HalfT>(row_v8[c], f0, f1, f2, f3);
    f0.x = __expf(f0.x - row_max) * inv_sum;
    f0.y = __expf(f0.y - row_max) * inv_sum;
    f1.x = __expf(f1.x - row_max) * inv_sum;
    f1.y = __expf(f1.y - row_max) * inv_sum;
    f2.x = __expf(f2.x - row_max) * inv_sum;
    f2.y = __expf(f2.y - row_max) * inv_sum;
    f3.x = __expf(f3.x - row_max) * inv_sum;
    f3.y = __expf(f3.y - row_max) * inv_sum;
    row_v8[c] = pack_half8<HalfT>(f0, f1, f2, f3);
  }
}

struct MaxOp {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Generic fallback row-wise in-place softmax on [rows, cols] HalfT.
template <typename HalfT>
__global__ void row_softmax_inplace_kernel(HalfT *__restrict__ x, int rows,
                                           int cols) {
  using HT = HalfTraits<HalfT>;
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage red;
  __shared__ float s_val;
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  HalfT *row_ptr = x + static_cast<std::size_t>(row) * cols;
  float mx = -1.0e30F;
  for (int c = threadIdx.x; c < cols; c += THREADS) {
    mx = fmaxf(mx, HT::to_float(row_ptr[c]));
  }
  mx = BlockReduce(red).Reduce(mx, MaxOp{});
  if (threadIdx.x == 0) {
    s_val = mx;
  }
  __syncthreads();
  const float row_max = s_val;

  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += THREADS) {
    sum += __expf(HT::to_float(row_ptr[c]) - row_max);
  }
  sum = BlockReduce(red).Sum(sum);
  if (threadIdx.x == 0) {
    s_val = 1.0F / fmaxf(sum, 1.0e-12F);
  }
  __syncthreads();
  const float inv_sum = s_val;

  for (int c = threadIdx.x; c < cols; c += THREADS) {
    const float p = __expf(HT::to_float(row_ptr[c]) - row_max) * inv_sum;
    row_ptr[c] = HT::from_float(p);
  }
}

template <typename HalfT>
__global__ void accumulate_rgb_tile_f32_kernel(
    const HalfT *__restrict__ tile_rgb, float *__restrict__ rgb_accum,
    float *__restrict__ weight_accum, int full_h, int full_w, int y0, int x0,
    int tile_h, int tile_w, int feather_top, int feather_bottom,
    int feather_left, int feather_right) {
  using HT = HalfTraits<HalfT>;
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
    wy = fminf(wy, static_cast<float>(ty + 1) /
                       static_cast<float>(feather_top + 1));
  }
  if (feather_bottom > 0 && (tile_h - 1 - ty) < feather_bottom) {
    wy = fminf(wy, static_cast<float>(tile_h - ty) /
                       static_cast<float>(feather_bottom + 1));
  }
  float wx = 1.0F;
  if (feather_left > 0 && tx < feather_left) {
    wx = fminf(wx, static_cast<float>(tx + 1) /
                       static_cast<float>(feather_left + 1));
  }
  if (feather_right > 0 && (tile_w - 1 - tx) < feather_right) {
    wx = fminf(wx, static_cast<float>(tile_w - tx) /
                       static_cast<float>(feather_right + 1));
  }
  const float w = wy * wx;

  const std::size_t g_pix = static_cast<std::size_t>(gy) * full_w + gx;
  const std::size_t t_off = static_cast<std::size_t>(idx) * 3;
  rgb_accum[g_pix * 3 + 0] += HT::to_float(tile_rgb[t_off + 0]) * w;
  rgb_accum[g_pix * 3 + 1] += HT::to_float(tile_rgb[t_off + 1]) * w;
  rgb_accum[g_pix * 3 + 2] += HT::to_float(tile_rgb[t_off + 2]) * w;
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

template <typename HalfT>
void wan_unscale_nchw_to_nhwc(cudaStream_t stream, const float *latent_nchw,
                              HalfT *out_nhwc, int h, int w) {
  const int total = h * w * 16;
  const int grid = (total + THREADS - 1) / THREADS;
  wan_unscale_nchw_to_nhwc_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      latent_nchw, out_nhwc, h, w);
  check_cuda(cudaPeekAtLastError(), "Launch wan_unscale_nchw_to_nhwc_kernel");
}

template <typename HalfT>
void flux2_bn_unpatchify_nchw_to_nhwc(cudaStream_t stream,
                                      const float *latent_nchw,
                                      const float *bn_mean, const float *bn_var,
                                      float bn_eps, HalfT *out_nhwc, int lat_h,
                                      int lat_w) {
  const int total = (lat_h * 2) * (lat_w * 2) * 32;
  const int grid = (total + THREADS - 1) / THREADS;
  flux2_bn_unpatchify_nchw_to_nhwc_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      latent_nchw, bn_mean, bn_var, bn_eps, out_nhwc, lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(),
             "Launch flux2_bn_unpatchify_nchw_to_nhwc_kernel");
}

template <typename HalfT>
void groupnorm32_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *weight,
                      const HalfT *bias, HalfT *out, float *stats_buf,
                      int pixels, int channels, float eps, bool apply_silu) {
  check_cuda(cudaMemsetAsync(stats_buf, 0, 64U * sizeof(float), stream),
             "Zero GroupNorm32 stats");
  const int c_vec8 = channels >> 3;
  const int group_c = channels >> 5;
  if ((channels & 7) == 0 && group_c >= 4 && c_vec8 > 0 &&
      (THREADS % c_vec8) == 0) {
    const std::size_t total_v8 =
        static_cast<std::size_t>(pixels) * static_cast<std::size_t>(c_vec8);
    const int num_blocks = static_cast<int>(
        std::min<std::size_t>(256U, (total_v8 + THREADS - 1) / THREADS));
    groupnorm32_stats_nhwc_vec8_kernel<HalfT>
        <<<std::max(1, num_blocks), THREADS, 0, stream>>>(x, stats_buf, pixels,
                                                          channels);
    check_cuda(cudaPeekAtLastError(),
               "Launch groupnorm32_stats_nhwc_vec8_kernel");
  } else {
    const int pix_tiles =
        std::max(1, std::min(32, (pixels + THREADS - 1) / THREADS));
    const dim3 grid_stats(static_cast<unsigned>(pix_tiles), 32U);
    groupnorm32_stats_nhwc_kernel<HalfT><<<grid_stats, THREADS, 0, stream>>>(
        x, stats_buf, pixels, channels);
    check_cuda(cudaPeekAtLastError(), "Launch groupnorm32_stats_nhwc_kernel");
  }

  if ((channels & 7) == 0 && channels <= 512) {
    const std::size_t total_v8 =
        static_cast<std::size_t>(pixels) * static_cast<std::size_t>(c_vec8);
    const int grid_apply =
        static_cast<int>((total_v8 + THREADS - 1) / THREADS);
    if (apply_silu) {
      groupnorm32_apply_nhwc_vec8_kernel<HalfT, true>
          <<<grid_apply, THREADS, 0, stream>>>(x, weight, bias, stats_buf, out,
                                               pixels, channels, eps);
    } else {
      groupnorm32_apply_nhwc_vec8_kernel<HalfT, false>
          <<<grid_apply, THREADS, 0, stream>>>(x, weight, bias, stats_buf, out,
                                               pixels, channels, eps);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch groupnorm32_apply_nhwc_vec8_kernel");
  } else {
    const std::size_t total_pairs = static_cast<std::size_t>(pixels) *
                                    static_cast<std::size_t>(channels >> 1);
    const int grid_apply =
        static_cast<int>((total_pairs + THREADS - 1) / THREADS);
    if (apply_silu) {
      groupnorm32_apply_nhwc_kernel<HalfT, true>
          <<<grid_apply, THREADS, 0, stream>>>(x, weight, bias, stats_buf, out,
                                               pixels, channels, eps);
    } else {
      groupnorm32_apply_nhwc_kernel<HalfT, false>
          <<<grid_apply, THREADS, 0, stream>>>(x, weight, bias, stats_buf, out,
                                               pixels, channels, eps);
    }
    check_cuda(cudaPeekAtLastError(), "Launch groupnorm32_apply_nhwc_kernel");
  }
}

template <typename HalfT>
void wan_rmsnorm_nhwc(cudaStream_t stream, const HalfT *x, const HalfT *gamma,
                      HalfT *out, int pixels, int channels, bool apply_silu) {
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const int grid = (pixels + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  if (apply_silu) {
    wan_rmsnorm_nhwc_kernel<HalfT, true><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  } else {
    wan_rmsnorm_nhwc_kernel<HalfT, false><<<grid, THREADS, 0, stream>>>(
        x, gamma, out, pixels, channels);
  }
  check_cuda(cudaPeekAtLastError(), "Launch wan_rmsnorm_nhwc_kernel");
}

template <typename HalfT>
void upsample2x_nearest_nhwc(cudaStream_t stream, const HalfT *in, HalfT *out,
                             int h, int w, int channels) {
  if ((channels & 7) == 0) {
    const int c_vec8 = channels >> 3;
    const int row_elems = (w * 2) * c_vec8;
    const dim3 grid(static_cast<unsigned>((row_elems + THREADS - 1) / THREADS),
                    static_cast<unsigned>(h * 2));
    upsample2x_nearest_nhwc_vec8_kernel<HalfT>
        <<<grid, THREADS, 0, stream>>>(in, out, w, c_vec8);
    check_cuda(cudaPeekAtLastError(),
               "Launch upsample2x_nearest_nhwc_vec8_kernel");
    return;
  }
  const std::size_t total =
      static_cast<std::size_t>(h * 2) * (w * 2) * channels;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  upsample2x_nearest_nhwc_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      in, out, h, w, channels);
  check_cuda(cudaPeekAtLastError(), "Launch upsample2x_nearest_nhwc_kernel");
}

template <typename HalfT>
void vae_linear_nhwc(cublasHandle_t blas, cudaStream_t stream,
                     const HalfT *input, const HalfT *weights,
                     const HalfT *bias, HalfT *output, int rows,
                     int in_features, int out_features) {
  constexpr cudaDataType_t DT = HalfTraits<HalfT>::CUDA_DTYPE;
  check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream for VAE");
  const float alpha = 1.0F;
  const float beta = 0.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features, rows,
                            in_features, &alpha, weights, DT, in_features,
                            input, DT, in_features, &beta, output, DT,
                            out_features, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "VAE 1x1 linear GEMM");
  if (bias != nullptr) {
    if ((out_features & 7) == 0 && out_features <= 512) {
      const std::size_t total_v8 =
          static_cast<std::size_t>(rows) *
          static_cast<std::size_t>(out_features >> 3);
      const int grid = static_cast<int>((total_v8 + THREADS - 1) / THREADS);
      add_bias_half_vec8_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
          output, bias, rows, out_features);
      check_cuda(cudaPeekAtLastError(), "Launch add_bias_half_vec8_kernel");
    } else {
      const std::size_t total = static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(out_features);
      const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
      add_bias_half_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
          output, bias, rows, out_features);
      check_cuda(cudaPeekAtLastError(), "Launch add_bias_half_kernel");
    }
  }
}

template <typename HalfT>
void vae_residual_add(cudaStream_t stream, HalfT *x, const HalfT *out,
                      std::size_t count) {
  if ((count & 7U) == 0U) {
    const std::size_t count_v8 = count >> 3;
    const int grid = static_cast<int>((count_v8 + THREADS - 1) / THREADS);
    residual_add_half_vec8_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
        x, out, count_v8);
    check_cuda(cudaPeekAtLastError(), "Launch residual_add_half_vec8_kernel");
    return;
  }
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  residual_add_half_kernel<HalfT><<<grid, THREADS, 0, stream>>>(x, out, count);
  check_cuda(cudaPeekAtLastError(), "Launch residual_add_half_kernel");
}

template <typename HalfT>
void conv2d_3x3_nhwc(cudaStream_t stream, const HalfT *input,
                     const HalfT *weight_ohwi, const HalfT *bias,
                     const HalfT *residual, HalfT *output, int height,
                     int width, int in_channels, int out_channels) {
  if ((in_channels % 32) == 0 && (out_channels % 16) == 0) {
    const int m_total = height * width;
    const int tiles_m = (m_total + 127) / 128;
    const bool use_bn96 = ((out_channels % 128) != 0) &&
                          (((out_channels % 96) == 0) || (out_channels <= 96));
    if (use_bn96) {
      const int grid = tiles_m * ((out_channels + 95) / 96);
      if (residual != nullptr) {
        ensure_vae_max_smem_carveout<
            conv2d_3x3_implicit_gemm_kernel<HalfT, true, 1, 96>>();
        conv2d_3x3_implicit_gemm_kernel<HalfT, true, 1, 96>
            <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, residual,
                                       output, height, width, in_channels,
                                       out_channels);
      } else {
        ensure_vae_max_smem_carveout<
            conv2d_3x3_implicit_gemm_kernel<HalfT, false, 1, 96>>();
        conv2d_3x3_implicit_gemm_kernel<HalfT, false, 1, 96>
            <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr,
                                       output, height, width, in_channels,
                                       out_channels);
      }
    } else {
      const int grid = tiles_m * ((out_channels + 127) / 128);
      if (residual != nullptr) {
        ensure_vae_max_smem_carveout<
            conv2d_3x3_implicit_gemm_kernel<HalfT, true, 1, 128>>();
        conv2d_3x3_implicit_gemm_kernel<HalfT, true, 1, 128>
            <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, residual,
                                       output, height, width, in_channels,
                                       out_channels);
      } else {
        ensure_vae_max_smem_carveout<
            conv2d_3x3_implicit_gemm_kernel<HalfT, false, 1, 128>>();
        conv2d_3x3_implicit_gemm_kernel<HalfT, false, 1, 128>
            <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr,
                                       output, height, width, in_channels,
                                       out_channels);
      }
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch conv2d_3x3_implicit_gemm_kernel");
  } else if (in_channels == 3 && residual == nullptr) {
    const dim3 block(128U, 2U);
    const dim3 grid(static_cast<unsigned>((width + 15) / 16),
                    static_cast<unsigned>(height));
    conv2d_3x3_in3_kernel<HalfT><<<grid, block, 0, stream>>>(
        input, weight_ohwi, bias, output, height, width, out_channels);
    check_cuda(cudaPeekAtLastError(), "Launch conv2d_3x3_in3_kernel");
  } else if (out_channels == 3 && (in_channels & 7) == 0 &&
             in_channels <= 128 && residual == nullptr) {
    const int total_pix = height * width;
    const int grid = (total_pix + 15) / 16;
    conv2d_3x3_out3_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
        input, weight_ohwi, bias, output, height, width, in_channels);
    check_cuda(cudaPeekAtLastError(), "Launch conv2d_3x3_out3_kernel");
  } else {
    const std::size_t total =
        static_cast<std::size_t>(height) * width * out_channels;
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    conv2d_3x3_generic_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
        input, weight_ohwi, bias, residual, output, height, width, in_channels,
        out_channels);
    check_cuda(cudaPeekAtLastError(), "Launch conv2d_3x3_generic_kernel");
  }
}

template <typename HalfT>
void conv2d_3x3_stride2_asym_nhwc(cudaStream_t stream, const HalfT *input,
                                  const HalfT *weight_ohwi, const HalfT *bias,
                                  HalfT *output, int in_height, int in_width,
                                  int in_channels, int out_channels) {
  if ((in_channels % 32) == 0 && (out_channels % 16) == 0) {
    const int m_total = (in_height >> 1) * (in_width >> 1);
    const int tiles_m = (m_total + 127) / 128;
    const bool use_bn96 = ((out_channels % 128) != 0) &&
                          (((out_channels % 96) == 0) || (out_channels <= 96));
    if (use_bn96) {
      const int grid = tiles_m * ((out_channels + 95) / 96);
      ensure_vae_max_smem_carveout<
          conv2d_3x3_implicit_gemm_kernel<HalfT, false, 2, 96>>();
      conv2d_3x3_implicit_gemm_kernel<HalfT, false, 2, 96>
          <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                     in_height, in_width, in_channels,
                                     out_channels);
    } else {
      const int grid = tiles_m * ((out_channels + 127) / 128);
      ensure_vae_max_smem_carveout<
          conv2d_3x3_implicit_gemm_kernel<HalfT, false, 2, 128>>();
      conv2d_3x3_implicit_gemm_kernel<HalfT, false, 2, 128>
          <<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                     in_height, in_width, in_channels,
                                     out_channels);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch conv2d_3x3_implicit_gemm_kernel(stride2)");
  } else {
    const std::size_t total =
        static_cast<std::size_t>(in_height >> 1) * (in_width >> 1) *
        out_channels;
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    conv2d_3x3_stride2_asym_generic_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
        input, weight_ohwi, bias, output, in_height, in_width, in_channels,
        out_channels);
    check_cuda(cudaPeekAtLastError(),
               "Launch conv2d_3x3_stride2_asym_generic_kernel");
  }
}

template <typename HalfT>
void rgb_u8_tile_to_nhwc_half(cudaStream_t stream, const std::uint8_t *rgb_u8,
                              HalfT *out_nhwc, int full_h, int full_w, int y0,
                              int x0, int tile_h, int tile_w) {
  const int total = tile_h * tile_w * 3;
  const int grid = (total + THREADS - 1) / THREADS;
  rgb_u8_tile_to_nhwc_half_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      rgb_u8, out_nhwc, full_h, full_w, y0, x0, tile_h, tile_w);
  check_cuda(cudaPeekAtLastError(), "Launch rgb_u8_tile_to_nhwc_half_kernel");
}

template <typename HalfT>
void accumulate_latent_tile_f32(cudaStream_t stream, const HalfT *tile_nhwc,
                                int total_channels, int mu_channels,
                                float *lat_accum_nchw, float *weight_accum,
                                int full_h, int full_w, int y0, int x0,
                                int tile_h, int tile_w, int feather_top,
                                int feather_bottom, int feather_left,
                                int feather_right) {
  const int total = tile_h * tile_w;
  const int grid = (total + THREADS - 1) / THREADS;
  accumulate_latent_tile_f32_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
      tile_nhwc, total_channels, mu_channels, lat_accum_nchw, weight_accum,
      full_h, full_w, y0, x0, tile_h, tile_w, feather_top, feather_bottom,
      feather_left, feather_right);
  check_cuda(cudaPeekAtLastError(),
             "Launch accumulate_latent_tile_f32_kernel");
}

void finalize_wan_latent_f32(cudaStream_t stream, const float *lat_accum_nchw,
                             const float *weight_accum, float *latent_nchw_out,
                             int lat_h, int lat_w) {
  const int total = lat_h * lat_w * 16;
  const int grid = (total + THREADS - 1) / THREADS;
  finalize_wan_latent_f32_kernel<<<grid, THREADS, 0, stream>>>(
      lat_accum_nchw, weight_accum, latent_nchw_out, lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(), "Launch finalize_wan_latent_f32_kernel");
}

void finalize_flux2_latent_f32(cudaStream_t stream, const float *unp_accum_nchw,
                               const float *weight_accum, const float *bn_mean,
                               const float *bn_var, float bn_eps,
                               float *latent_nchw_out, int lat_h, int lat_w) {
  const int total = lat_h * lat_w * 128;
  const int grid = (total + THREADS - 1) / THREADS;
  finalize_flux2_latent_f32_kernel<<<grid, THREADS, 0, stream>>>(
      unp_accum_nchw, weight_accum, bn_mean, bn_var, bn_eps, latent_nchw_out,
      lat_h, lat_w);
  check_cuda(cudaPeekAtLastError(), "Launch finalize_flux2_latent_f32_kernel");
}

template <typename HalfT>
void wan_mid_attention_nhwc(cublasHandle_t blas, cudaStream_t stream,
                            const HalfT *qkv_buf, HalfT *scores_buf,
                            HalfT *out_buf, int pixels, int channels) {
  constexpr cudaDataType_t DT = HalfTraits<HalfT>::CUDA_DTYPE;
  check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream for VAE attn");
  const int ld_qkv = 3 * channels;
  const HalfT *q = qkv_buf;
  const HalfT *k = qkv_buf + channels;
  const HalfT *v = qkv_buf + 2 * channels;

  const float scale = 1.0F / std::sqrt(static_cast<float>(channels));
  const float beta = 0.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, pixels, pixels,
                            channels, &scale, k, DT, ld_qkv, q, DT, ld_qkv,
                            &beta, scores_buf, DT, pixels, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "VAE middle attention Q@K^T");

  if ((pixels & 7) == 0) {
    row_softmax_inplace_vec8_kernel<HalfT><<<pixels, THREADS, 0, stream>>>(
        scores_buf, pixels, pixels);
  } else {
    row_softmax_inplace_kernel<HalfT><<<pixels, THREADS, 0, stream>>>(
        scores_buf, pixels, pixels);
  }
  check_cuda(cudaPeekAtLastError(), "Launch VAE middle attention softmax");

  const float alpha1 = 1.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, channels, pixels,
                            pixels, &alpha1, v, DT, ld_qkv, scores_buf, DT,
                            pixels, &beta, out_buf, DT, channels,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
               "VAE middle attention P@V");
}

template <typename HalfT>
void accumulate_rgb_tile_f32(cudaStream_t stream, const HalfT *tile_rgb,
                             float *rgb_accum, float *weight_accum, int full_h,
                             int full_w, int y0, int x0, int tile_h, int tile_w,
                             int feather_top, int feather_bottom,
                             int feather_left, int feather_right) {
  const int total = tile_h * tile_w;
  const int grid = (total + THREADS - 1) / THREADS;
  accumulate_rgb_tile_f32_kernel<HalfT><<<grid, THREADS, 0, stream>>>(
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

#define MDIT_INSTANTIATE_VAE_OPS(T)                                            \
  template void wan_unscale_nchw_to_nhwc<T>(cudaStream_t, const float *, T *,  \
                                            int, int);                         \
  template void flux2_bn_unpatchify_nchw_to_nhwc<T>(                           \
      cudaStream_t, const float *, const float *, const float *, float, T *,   \
      int, int);                                                               \
  template void groupnorm32_nhwc<T>(cudaStream_t, const T *, const T *,        \
                                    const T *, T *, float *, int, int, float,  \
                                    bool);                                     \
  template void wan_rmsnorm_nhwc<T>(cudaStream_t, const T *, const T *, T *,   \
                                    int, int, bool);                           \
  template void upsample2x_nearest_nhwc<T>(cudaStream_t, const T *, T *, int,  \
                                           int, int);                          \
  template void vae_linear_nhwc<T>(cublasHandle_t, cudaStream_t, const T *,    \
                                   const T *, const T *, T *, int, int, int);  \
  template void vae_residual_add<T>(cudaStream_t, T *, const T *,              \
                                    std::size_t);                              \
  template void conv2d_3x3_nhwc<T>(cudaStream_t, const T *, const T *,         \
                                   const T *, const T *, T *, int, int, int,   \
                                   int);                                       \
  template void conv2d_3x3_stride2_asym_nhwc<T>(                               \
      cudaStream_t, const T *, const T *, const T *, T *, int, int, int, int); \
  template void rgb_u8_tile_to_nhwc_half<T>(                                   \
      cudaStream_t, const std::uint8_t *, T *, int, int, int, int, int, int);  \
  template void accumulate_latent_tile_f32<T>(                                 \
      cudaStream_t, const T *, int, int, float *, float *, int, int, int, int, \
      int, int, int, int, int, int);                                           \
  template void wan_mid_attention_nhwc<T>(cublasHandle_t, cudaStream_t,        \
                                          const T *, T *, T *, int, int);      \
  template void accumulate_rgb_tile_f32<T>(                                    \
      cudaStream_t, const T *, float *, float *, int, int, int, int, int, int, \
      int, int, int, int);

MDIT_INSTANTIATE_VAE_OPS(__nv_bfloat16)
MDIT_INSTANTIATE_VAE_OPS(__half)
#undef MDIT_INSTANTIATE_VAE_OPS

} // namespace mdit::gpu
