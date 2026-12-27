#include "cuda/arch/sm75/mma.cuh"
#include "cuda/attention.hpp"
#include "cuda/runtime.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace sm75 {

constexpr float LOG2_E = 1.4426950408889634F;
constexpr float LOG2_255 = 7.994353436858858F;
constexpr int SAGE_MIN_KV_TOKENS = 256;

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0F / (1.0F + __expf(-x));
}

__device__ __forceinline__ std::uint32_t pack_bf162(float lo, float hi) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t *>(&pair);
}

__device__ __forceinline__ std::uint32_t pack_f162(float lo, float hi) {
  const __half2 pair = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t *>(&pair);
}

__device__ __forceinline__ std::uint32_t pack_s8x4(float a, float b, float c,
                                                   float d) {
  const int ia = max(-127, min(127, __float2int_rn(a)));
  const int ib = max(-127, min(127, __float2int_rn(b)));
  const int ic = max(-127, min(127, __float2int_rn(c)));
  const int id = max(-127, min(127, __float2int_rn(d)));
  return (static_cast<std::uint32_t>(ia) & 0xFFU) |
         ((static_cast<std::uint32_t>(ib) & 0xFFU) << 8) |
         ((static_cast<std::uint32_t>(ic) & 0xFFU) << 16) |
         ((static_cast<std::uint32_t>(id) & 0xFFU) << 24);
}

__device__ __forceinline__ std::uint16_t pack_u8x2(float a, float b) {
  std::uint32_t ua = 0U;
  std::uint32_t ub = 0U;
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(ua) : "f"(a));
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(ub) : "f"(b));
  return static_cast<std::uint16_t>(ua | (ub << 8));
}

__device__ __forceinline__ std::uint32_t
pack_u8x4_cvt_prmt(float a, float b, float c, float d) {
  std::uint32_t ua = 0U, ub = 0U, uc = 0U, ud = 0U;
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(ua) : "f"(a));
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(ub) : "f"(b));
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(uc) : "f"(c));
  asm("cvt.rni.sat.u8.f32 %0, %1;" : "=r"(ud) : "f"(d));
  const std::uint32_t ab = __byte_perm(ua, ub, 0x0040U);
  const std::uint32_t cd = __byte_perm(uc, ud, 0x0040U);
  return __byte_perm(ab, cd, 0x5410U);
}

__device__ __forceinline__ int read_tid_s2r() {
  int t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t;
}

__device__ __forceinline__ int swiz128(int row, int chunk16) {
  return chunk16 ^ (row & 7);
}

__device__ __forceinline__ int swiz64(int row, int chunk16) {
  return chunk16 ^ ((row >> 1) & 3);
}

template <auto KernelFn> void ensure_max_shared_carveout() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM75 FA2 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM75 max shared memory carveout for FA2");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// 1. SM75 Full-INT8 SageAttention (m8n8k16.s8.s8 + m8n8k16.u8.s8)
//    `ws.v_sc` packs [v_sc | k_mean | v_mean], each [batch * num_kv_heads, 128].
// ============================================================================
constexpr int KV_STATS_SPLIT_T = 8;

template <bool FUSE_K_ROPE>
__global__ void compute_kv_stats_split_kernel(
    __nv_bfloat16 *__restrict__ K, const __nv_bfloat16 *__restrict__ V,
    const __nv_bfloat16 *__restrict__ k_norm,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    float norm_eps, float *__restrict__ partial_buf, int kv_tokens,
    int num_kv_heads) {
  constexpr int D = 128;
  constexpr int WARPS = 8;
  __shared__ float s_sum[WARPS][D];
  __shared__ float s_min[WARPS][D];
  __shared__ float s_max[WARPS][D];

  const int head = static_cast<int>(blockIdx.x);
  const int part_and_kv = static_cast<int>(blockIdx.y);
  const bool is_v = (part_and_kv >= KV_STATS_SPLIT_T);
  const int part = is_v ? (part_and_kv - KV_STATS_SPLIT_T) : part_and_kv;
  const int batch_idx = static_cast<int>(blockIdx.z);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d_base = lane * 4;

  const int chunk = (kv_tokens + KV_STATS_SPLIT_T - 1) / KV_STATS_SPLIT_T;
  const int t_begin = part * chunk;
  const int t_end = min(kv_tokens, t_begin + chunk);

  const std::size_t hidden_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t batch_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * hidden_stride;
  const std::size_t batch_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;
  __nv_bfloat16 *k_base =
      K + batch_off + static_cast<std::size_t>(head) * D + d_base;
  const __nv_bfloat16 *v_base =
      V + batch_off + static_cast<std::size_t>(head) * D + d_base;

  float kn0 = 1.0F, kn1 = 1.0F, kn2 = 1.0F, kn3 = 1.0F;
  if constexpr (FUSE_K_ROPE) {
    if (!is_v) {
      const uint2 kw_raw =
          *reinterpret_cast<const uint2 *>(k_norm + d_base);
      const float2 kw0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&kw_raw.x));
      const float2 kw1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&kw_raw.y));
      kn0 = kw0.x;
      kn1 = kw0.y;
      kn2 = kw1.x;
      kn3 = kw1.y;
    }
  }

  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float vmin[4] = {1.0e30F, 1.0e30F, 1.0e30F, 1.0e30F};
  float vmax[4] = {-1.0e30F, -1.0e30F, -1.0e30F, -1.0e30F};
  for (int t = t_begin + warp; t < t_end; t += WARPS) {
    const std::size_t t_off = static_cast<std::size_t>(t) * hidden_stride;
    const uint2 raw = *reinterpret_cast<const uint2 *>(
        is_v ? (v_base + t_off) : (k_base + t_off));
    float2 f0 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    float2 f1 =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));

    if constexpr (FUSE_K_ROPE) {
      if (!is_v) {
        float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
        }
        const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + norm_eps);
        const float p0x = f0.x * inv_rms * kn0;
        const float p0y = f0.y * inv_rms * kn1;
        const float p1x = f1.x * inv_rms * kn2;
        const float p1y = f1.y * inv_rms * kn3;
        const int r_off = t * 64 + lane * 2;
        const float2 cs0 = *reinterpret_cast<const float2 *>(rope_cos + r_off);
        const float2 sn0 = *reinterpret_cast<const float2 *>(rope_sin + r_off);
        const float r0x = p0x * cs0.x - p0y * sn0.x;
        const float r0y = p0x * sn0.x + p0y * cs0.x;
        const float r1x = p1x * cs0.y - p1y * sn0.y;
        const float r1y = p1x * sn0.y + p1y * cs0.y;
        uint2 packed;
        packed.x = pack_bf162(r0x, r0y);
        packed.y = pack_bf162(r1x, r1y);
        *reinterpret_cast<uint2 *>(k_base + t_off) = packed;
        f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&packed.x));
        f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&packed.y));
      }
    }

    acc[0] += f0.x;
    acc[1] += f0.y;
    acc[2] += f1.x;
    acc[3] += f1.y;
    if (is_v) {
      vmin[0] = fminf(vmin[0], f0.x);
      vmin[1] = fminf(vmin[1], f0.y);
      vmin[2] = fminf(vmin[2], f1.x);
      vmin[3] = fminf(vmin[3], f1.y);
      vmax[0] = fmaxf(vmax[0], f0.x);
      vmax[1] = fmaxf(vmax[1], f0.y);
      vmax[2] = fmaxf(vmax[2], f1.x);
      vmax[3] = fmaxf(vmax[3], f1.y);
    }
  }
  s_sum[warp][d_base + 0] = acc[0];
  s_sum[warp][d_base + 1] = acc[1];
  s_sum[warp][d_base + 2] = acc[2];
  s_sum[warp][d_base + 3] = acc[3];
  if (is_v) {
    s_min[warp][d_base + 0] = vmin[0];
    s_min[warp][d_base + 1] = vmin[1];
    s_min[warp][d_base + 2] = vmin[2];
    s_min[warp][d_base + 3] = vmin[3];
    s_max[warp][d_base + 0] = vmax[0];
    s_max[warp][d_base + 1] = vmax[1];
    s_max[warp][d_base + 2] = vmax[2];
    s_max[warp][d_base + 3] = vmax[3];
  }
  __syncthreads();

  if (tid < D) {
    float total = 0.0F;
    float g_min = 1.0e30F;
    float g_max = -1.0e30F;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      total += s_sum[w][tid];
      if (is_v) {
        g_min = fminf(g_min, s_min[w][tid]);
        g_max = fmaxf(g_max, s_max[w][tid]);
      }
    }
    const std::size_t bh_base =
        batch_head * static_cast<std::size_t>(4 * KV_STATS_SPLIT_T * D);
    const std::size_t p_off = static_cast<std::size_t>(part) * D + tid;
    if (!is_v) {
      partial_buf[bh_base + p_off] = total;
    } else {
      partial_buf[bh_base + static_cast<std::size_t>(1 * KV_STATS_SPLIT_T * D) +
                  p_off] = total;
      partial_buf[bh_base + static_cast<std::size_t>(2 * KV_STATS_SPLIT_T * D) +
                  p_off] = g_min;
      partial_buf[bh_base + static_cast<std::size_t>(3 * KV_STATS_SPLIT_T * D) +
                  p_off] = g_max;
    }
  }
}

__global__ void reduce_kv_stats_kernel(
    const float *__restrict__ partial_buf, float *__restrict__ V_sc,
    float *__restrict__ K_mean, float *__restrict__ V_mean, int kv_tokens,
    int num_kv_heads) {
  constexpr int D = 128;
  const int head = static_cast<int>(blockIdx.x);
  const int batch_idx = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const std::size_t batch_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;
  const std::size_t bh_base =
      batch_head * static_cast<std::size_t>(4 * KV_STATS_SPLIT_T * D);
  const float inv_t = 1.0F / static_cast<float>(kv_tokens);

  float k_sum = 0.0F;
  float v_sum = 0.0F;
  float v_min = 1.0e30F;
  float v_max = -1.0e30F;
#pragma unroll
  for (int p = 0; p < KV_STATS_SPLIT_T; ++p) {
    const std::size_t off = static_cast<std::size_t>(p) * D + d;
    k_sum += partial_buf[bh_base + off];
    v_sum += partial_buf[bh_base +
                         static_cast<std::size_t>(1 * KV_STATS_SPLIT_T * D) +
                         off];
    v_min = fminf(
        v_min,
        partial_buf[bh_base +
                    static_cast<std::size_t>(2 * KV_STATS_SPLIT_T * D) + off]);
    v_max = fmaxf(
        v_max,
        partial_buf[bh_base +
                    static_cast<std::size_t>(3 * KV_STATS_SPLIT_T * D) + off]);
  }
  const std::size_t out_off = batch_head * D + d;
  K_mean[out_off] = k_sum * inv_t;
  const float vm = v_sum * inv_t;
  V_mean[out_off] = vm;
  const float amax = fmaxf(v_max - vm, vm - v_min);
  V_sc[out_off] = fmaxf(amax, 1.0e-8F) * (1.0F / 127.0F);
}

__global__ void prequant_kv_sage_kernel(
    const __nv_bfloat16 *__restrict__ K, const __nv_bfloat16 *__restrict__ V,
    const float *__restrict__ V_sc, const float *__restrict__ K_mean,
    const float *__restrict__ V_mean, std::int8_t *__restrict__ K_i8,
    float *__restrict__ K_tile_sc, std::int8_t *__restrict__ V_i8_t,
    int kv_tokens, int num_kv_heads) {
  constexpr int BC = 64;
  constexpr int D = 128;
  __shared__ float s_k_mean[D];
  __shared__ float s_v_mean[D];
  __shared__ float s_v_inv[D];
  __shared__ float s_k_warp_max[4];

  const int kv_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const int kv_base = kv_tile * BC;
  const int num_kv_tiles = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const std::size_t hidden_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t batch_bf16_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * hidden_stride;
  const std::size_t batch_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;
  const std::size_t stats_off = batch_head * D;
  const std::size_t tile_idx = batch_head * num_kv_tiles + kv_tile;

  s_k_mean[tid] = K_mean[stats_off + tid];
  s_v_mean[tid] = V_mean[stats_off + tid];
  s_v_inv[tid] = 1.0F / V_sc[stats_off + tid];
  __syncthreads();

  {
    const int r = tid >> 1;
    const int half = tid & 1;
    const int g_kv = kv_base + r;
    const std::size_t dst_row = tile_idx * BC + static_cast<std::size_t>(r);
    const int col_base = half * 64;
    uint4 raw[8];
    float amax = 0.0F;
    if (g_kv < kv_tokens) {
      const uint4 *src =
          reinterpret_cast<const uint4 *>(
              K + batch_bf16_off +
              static_cast<std::size_t>(g_kv) * hidden_stride + head_off) +
          half * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        raw[i] = src[i];
        const int c = col_base + i * 8;
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].w));
        amax = fmaxf(amax, fmaxf(fabsf(f0.x - s_k_mean[c + 0]),
                                 fabsf(f0.y - s_k_mean[c + 1])));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x - s_k_mean[c + 2]),
                                 fabsf(f1.y - s_k_mean[c + 3])));
        amax = fmaxf(amax, fmaxf(fabsf(f2.x - s_k_mean[c + 4]),
                                 fabsf(f2.y - s_k_mean[c + 5])));
        amax = fmaxf(amax, fmaxf(fabsf(f3.x - s_k_mean[c + 6]),
                                 fabsf(f3.y - s_k_mean[c + 7])));
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
    }
    if (lane == 0) {
      s_k_warp_max[warp] = amax;
    }
    __syncthreads();

    const float tile_max = fmaxf(fmaxf(s_k_warp_max[0], s_k_warp_max[1]),
                                 fmaxf(s_k_warp_max[2], s_k_warp_max[3]));
    const float k_sc = fmaxf(tile_max, 1.0e-8F) * (1.0F / 127.0F);
    const float inv_k = 1.0F / k_sc;
    if (tid == 0) {
      K_tile_sc[tile_idx] = k_sc;
    }
    uint4 *dst = reinterpret_cast<uint4 *>(K_i8 + dst_row * D) + half * 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint4 out_v = make_uint4(0U, 0U, 0U, 0U);
      if (g_kv < kv_tokens) {
        const uint4 r0 = raw[c * 2 + 0];
        const uint4 r1 = raw[c * 2 + 1];
        const int c0 = col_base + c * 16;
        const float2 a0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r0.x));
        const float2 a1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r0.y));
        const float2 a2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r0.z));
        const float2 a3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r0.w));
        const float2 b0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r1.x));
        const float2 b1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r1.y));
        const float2 b2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r1.z));
        const float2 b3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&r1.w));
        out_v.x = pack_s8x4((a0.x - s_k_mean[c0 + 0]) * inv_k,
                            (a0.y - s_k_mean[c0 + 1]) * inv_k,
                            (a1.x - s_k_mean[c0 + 2]) * inv_k,
                            (a1.y - s_k_mean[c0 + 3]) * inv_k);
        out_v.y = pack_s8x4((a2.x - s_k_mean[c0 + 4]) * inv_k,
                            (a2.y - s_k_mean[c0 + 5]) * inv_k,
                            (a3.x - s_k_mean[c0 + 6]) * inv_k,
                            (a3.y - s_k_mean[c0 + 7]) * inv_k);
        out_v.z = pack_s8x4((b0.x - s_k_mean[c0 + 8]) * inv_k,
                            (b0.y - s_k_mean[c0 + 9]) * inv_k,
                            (b1.x - s_k_mean[c0 + 10]) * inv_k,
                            (b1.y - s_k_mean[c0 + 11]) * inv_k);
        out_v.w = pack_s8x4((b2.x - s_k_mean[c0 + 12]) * inv_k,
                            (b2.y - s_k_mean[c0 + 13]) * inv_k,
                            (b3.x - s_k_mean[c0 + 14]) * inv_k,
                            (b3.y - s_k_mean[c0 + 15]) * inv_k);
      }
      dst[c] = out_v;
    }
  }

  {
    const int d_base = lane * 4;
    const int kv_warp_base = warp * 16;
    const float vm0 = s_v_mean[d_base + 0];
    const float vm1 = s_v_mean[d_base + 1];
    const float vm2 = s_v_mean[d_base + 2];
    const float vm3 = s_v_mean[d_base + 3];
    const float inv_v0 = s_v_inv[d_base + 0];
    const float inv_v1 = s_v_inv[d_base + 1];
    const float inv_v2 = s_v_inv[d_base + 2];
    const float inv_v3 = s_v_inv[d_base + 3];

    auto load_v_scaled = [&](int r) -> float4 {
      const int g_kv = kv_base + kv_warp_base + r;
      if (g_kv >= kv_tokens) {
        return make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      }
      const uint2 raw = *reinterpret_cast<const uint2 *>(
          V + batch_bf16_off + static_cast<std::size_t>(g_kv) * hidden_stride +
          head_off + d_base);
      const float2 f0 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
      const float2 f1 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
      return make_float4((f0.x - vm0) * inv_v0, (f0.y - vm1) * inv_v1,
                         (f1.x - vm2) * inv_v2, (f1.y - vm3) * inv_v3);
    };

    uint4 out_c[4];
    auto pack_word = [&](int r0, int r1, int r2, int r3, int widx) {
      const float4 a = load_v_scaled(r0);
      const float4 b = load_v_scaled(r1);
      const float4 c = load_v_scaled(r2);
      const float4 d = load_v_scaled(r3);
      const std::uint32_t w0 = pack_s8x4(a.x, b.x, c.x, d.x);
      const std::uint32_t w1 = pack_s8x4(a.y, b.y, c.y, d.y);
      const std::uint32_t w2 = pack_s8x4(a.z, b.z, c.z, d.z);
      const std::uint32_t w3 = pack_s8x4(a.w, b.w, c.w, d.w);
      if (widx == 0) {
        out_c[0].x = w0;
        out_c[1].x = w1;
        out_c[2].x = w2;
        out_c[3].x = w3;
      } else if (widx == 1) {
        out_c[0].y = w0;
        out_c[1].y = w1;
        out_c[2].y = w2;
        out_c[3].y = w3;
      } else if (widx == 2) {
        out_c[0].z = w0;
        out_c[1].z = w1;
        out_c[2].z = w2;
        out_c[3].z = w3;
      } else {
        out_c[0].w = w0;
        out_c[1].w = w1;
        out_c[2].w = w2;
        out_c[3].w = w3;
      }
    };
    pack_word(0, 1, 8, 9, 0);
    pack_word(2, 3, 10, 11, 1);
    pack_word(4, 5, 12, 13, 2);
    pack_word(6, 7, 14, 15, 3);
    uint4 *v_dst = reinterpret_cast<uint4 *>(V_i8_t + tile_idx * (D * BC));
    v_dst[(d_base + 0) * 4 + warp] = out_c[0];
    v_dst[(d_base + 1) * 4 + warp] = out_c[1];
    v_dst[(d_base + 2) * 4 + warp] = out_c[2];
    v_dst[(d_base + 3) * 4 + warp] = out_c[3];
  }
}

// ============================================================================
// 1a. General / Ultra-Long / Causal SM75 SageAttention (BR=64, BC=64, 4 warps)
//     Single-buffered 16 KiB SMEM (sK 8 KiB + sV 8 KiB) -> 3 CTAs/SM in SM75
//     64 KiB carveout (48 KiB SMEM, 168 regs/thread, 0 spills) with FP32 O acc.
// ============================================================================
template <GateMode GATE, bool CAUSAL, bool KV_ALIGNED, bool FUSED_Q_ROPE = false>
__global__ __launch_bounds__(128, 3) void gated_sage_attention_d128_kernel(
    const __nv_bfloat16 *__restrict__ Q, const std::int8_t *__restrict__ K_i8,
    const float *__restrict__ K_tile_sc, const std::int8_t *__restrict__ V_i8_t,
    const float *__restrict__ V_sc, const float *__restrict__ V_mean,
    const __nv_bfloat16 *__restrict__ gate_logits,
    __nv_bfloat16 *__restrict__ O, int q_tokens, int kv_tokens, int num_heads,
    int num_kv_heads, int gqa_ratio,
    const __nv_bfloat16 *__restrict__ q_norm = nullptr,
    const float *__restrict__ rope_cos = nullptr,
    const float *__restrict__ rope_sin = nullptr, float norm_eps = 1.0e-6F) {
  constexpr int BR = 64;
  constexpr int BC = 64;
  constexpr int D = 128;
  constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845F * LOG2_E;

  // 16.3 KiB static SMEM/CTA (sQ 8 KiB kept live + union sK/sV 8 KiB +
  // s_q_sc 256 B) -> 3 CTAs/SM in SM75 64 KiB carveout, frees 16 q_reg regs ->
  // strictly <=168 regs/thread (STACK:0, LOCAL:0) across all variants.
  __shared__ alignas(16) uint4 sQ[BR][8]; // 8 KiB (also epilogue V_mean / V_sc)
  union alignas(16) KvUnion {
    uint4 sK[BC][8]; // 8 KiB
    uint4 sV[D][4];  // 8 KiB
  };
  __shared__ KvUnion kv;
  __shared__ float s_q_sc[BR]; // 256 B
  __shared__ int s_meta[2];    // 8 B: [0]=head_tile_base, [1]=active_kv_tiles

  {
    const int tid = read_tid_s2r();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_block_row = static_cast<int>(blockIdx.x) * BR;
    const int head = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (tid == 0) {
      const int total_kv_tiles = (kv_tokens + BC - 1) / BC;
      int active_kv_tiles = total_kv_tiles;
      if constexpr (CAUSAL) {
        const int max_q = min(q_block_row + BR - 1, kv_tokens - 1);
        active_kv_tiles = min(total_kv_tiles, max_q / BC + 1);
      }
      s_meta[0] = (batch_idx * num_kv_heads + head / gqa_ratio) * total_kv_tiles;
      s_meta[1] = active_kv_tiles;
    }
    const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
    const std::size_t q_base_off =
        static_cast<std::size_t>(batch_idx) * q_tokens * hidden_stride +
        static_cast<std::size_t>(head) * D;
    const int warp_q_row = warp * 16;
    float qn0 = 1.0F, qn1 = 1.0F, qn2 = 1.0F, qn3 = 1.0F;
    if constexpr (FUSED_Q_ROPE) {
      const uint2 qw_raw =
          *reinterpret_cast<const uint2 *>(q_norm + lane * 4);
      const float2 qw0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&qw_raw.x));
      const float2 qw1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&qw_raw.y));
      qn0 = qw0.x;
      qn1 = qw0.y;
      qn2 = qw1.x;
      qn3 = qw1.y;
    }
    for (int r = 0; r < 16; ++r) {
      const int g_row = q_block_row + warp_q_row + r;
      float vals[4] = {0.0F, 0.0F, 0.0F, 0.0F};
      if (g_row < q_tokens) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(
            Q + q_base_off + static_cast<std::size_t>(g_row) * hidden_stride +
            lane * 4);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        vals[0] = f0.x;
        vals[1] = f0.y;
        vals[2] = f1.x;
        vals[3] = f1.y;
        if constexpr (FUSED_Q_ROPE) {
          float sq = vals[0] * vals[0] + vals[1] * vals[1] +
                     vals[2] * vals[2] + vals[3] * vals[3];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
          }
          const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + norm_eps);
          const float p0x = vals[0] * inv_rms * qn0;
          const float p0y = vals[1] * inv_rms * qn1;
          const float p1x = vals[2] * inv_rms * qn2;
          const float p1y = vals[3] * inv_rms * qn3;
          const int r_off = g_row * 64 + lane * 2;
          const float2 cs0 =
              *reinterpret_cast<const float2 *>(rope_cos + r_off);
          const float2 sn0 =
              *reinterpret_cast<const float2 *>(rope_sin + r_off);
          vals[0] = p0x * cs0.x - p0y * sn0.x;
          vals[1] = p0x * sn0.x + p0y * cs0.x;
          vals[2] = p1x * cs0.y - p1y * sn0.y;
          vals[3] = p1x * sn0.y + p1y * cs0.y;
        }
      }
      float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                         fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
      }
      const float sc = fmaxf(amax, 1.0e-8F) * (1.0F / 127.0F);
      const float inv = 1.0F / sc;
      const int q_r = warp_q_row + r;
      if (lane == 0) {
        s_q_sc[q_r] = sc * INV_SQRT_D_LOG2E;
      }
      reinterpret_cast<std::uint32_t *>(
          &sQ[q_r][swiz128(q_r, lane >> 2)])[lane & 3] =
          pack_s8x4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
    }
  }
  __syncthreads();

  float o_acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_acc[n][0] = 0.0F;
    o_acc[n][1] = 0.0F;
    o_acc[n][2] = 0.0F;
    o_acc[n][3] = 0.0F;
  }
  float m0 = -1.0e30F;
  float m1 = -1.0e30F;
  float l0 = 0.0F;
  float l1 = 0.0F;

#pragma unroll 1
  for (int kv_tile = 0; kv_tile < s_meta[1]; ++kv_tile) {
    {
      const int tid_l = read_tid_s2r();
      const std::size_t tidx =
          static_cast<std::size_t>(s_meta[0] + kv_tile);
      const std::int8_t *kp = K_i8 + tidx * (BC * D);
      const int k_r0 = tid_l >> 3; // 0..15
      const int k_c = tid_l & 7;
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        const int kr = k_r0 + p * 16;
        kv.sK[kr][swiz128(kr, k_c)] =
            __ldg(reinterpret_cast<const uint4 *>(kp + kr * D + k_c * 16));
      }
    }
    __syncthreads();

    const int tid_k = read_tid_s2r();
    const int warp_k = tid_k >> 5;
    const int lane_k = tid_k & 31;
    const int grp_k = lane_k >> 2;
    const int t_k = lane_k & 3;
    const int qr = warp_k * 16 + (lane_k & 15);
    const int la_c = lane_k >> 4;
    const int lb_r = (lane_k & 7) + ((lane_k >> 4) * 8);
    const int lb_c = (lane_k >> 3) & 1;

    std::int32_t s_i32[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s_i32[n][0] = 0;
      s_i32[n][1] = 0;
      s_i32[n][2] = 0;
      s_i32[n][3] = 0;
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t qa0, qa1, qa2, qa3;
      ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[qr][swiz128(qr, ks * 2 + la_c)]);
#pragma unroll
      for (int n2 = 0; n2 < 8; n2 += 2) {
        const int kr = n2 * 8 + lb_r;
        std::uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                    &kv.sK[kr][swiz128(kr, ks * 2 + lb_c)]);
        mma_m16n8k32_s8_s32(s_i32[n2][0], s_i32[n2][1], s_i32[n2][2],
                            s_i32[n2][3], qa0, qa1, qa2, qa3, b0_0, b1_0);
        mma_m16n8k32_s8_s32(s_i32[n2 + 1][0], s_i32[n2 + 1][1],
                            s_i32[n2 + 1][2], s_i32[n2 + 1][3], qa0, qa1, qa2,
                            qa3, b0_1, b1_1);
        asm volatile("" : "+r"(s_i32[n2 + 1][3]) :: "memory");
      }
    }

    const float k_sc = K_tile_sc[s_meta[0] + kv_tile];
    const int q_row_local = warp_k * 16 + grp_k;
    const float sc0 = s_q_sc[q_row_local] * k_sc;
    const float sc1 = s_q_sc[q_row_local + 8] * k_sc;
    std::int32_t mi0 = -2147483647;
    std::int32_t mi1 = -2147483647;
    if constexpr (KV_ALIGNED && !CAUSAL) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        mi0 = max(mi0, max(s_i32[n][0], s_i32[n][1]));
        mi1 = max(mi1, max(s_i32[n][2], s_i32[n][3]));
      }
    } else if constexpr (!CAUSAL) {
      const int kv_base = kv_tile * BC;
      const bool partial = (kv_base + BC > kv_tokens);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        if (partial) {
          const int col0 = kv_base + n * 8 + t_k * 2;
          if (col0 >= kv_tokens) {
            s_i32[n][0] = -1000000000;
            s_i32[n][2] = -1000000000;
          }
          if (col0 + 1 >= kv_tokens) {
            s_i32[n][1] = -1000000000;
            s_i32[n][3] = -1000000000;
          }
        }
        mi0 = max(mi0, max(s_i32[n][0], s_i32[n][1]));
        mi1 = max(mi1, max(s_i32[n][2], s_i32[n][3]));
      }
    } else {
      const int q_block_row_c = static_cast<int>(blockIdx.x) * BR;
      const int kv_base = kv_tile * BC;
      const int g_row0 = q_block_row_c + warp_k * 16 + grp_k;
      const int g_row1 = g_row0 + 8;
      const bool partial = !KV_ALIGNED && (kv_base + BC > kv_tokens);
      const bool need_causal = (kv_base + BC > q_block_row_c);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        if (partial || need_causal) {
          const int col0 = kv_base + n * 8 + t_k * 2;
          if ((partial && col0 >= kv_tokens) || (need_causal && col0 > g_row0))
            s_i32[n][0] = -1000000000;
          if ((partial && col0 + 1 >= kv_tokens) ||
              (need_causal && col0 + 1 > g_row0))
            s_i32[n][1] = -1000000000;
          if ((partial && col0 >= kv_tokens) || (need_causal && col0 > g_row1))
            s_i32[n][2] = -1000000000;
          if ((partial && col0 + 1 >= kv_tokens) ||
              (need_causal && col0 + 1 > g_row1))
            s_i32[n][3] = -1000000000;
        }
        mi0 = max(mi0, max(s_i32[n][0], s_i32[n][1]));
        mi1 = max(mi1, max(s_i32[n][2], s_i32[n][3]));
      }
    }
    mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 1));
    mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 2));
    mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 1));
    mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 2));
    const float tile_m0 =
        (!CAUSAL || mi0 > -1000000000) ? (__int2float_rn(mi0) * sc0) : -1.0e30F;
    const float tile_m1 =
        (!CAUSAL || mi1 > -1000000000) ? (__int2float_rn(mi1) * sc1) : -1.0e30F;

    const float new_m0 = fmaxf(m0, tile_m0);
    const float new_m1 = fmaxf(m1, tile_m1);
    if (kv_tile > 0 &&
        !__all_sync(0xFFFFFFFFU, (new_m0 == m0) && (new_m1 == m1))) {
      const float scale_prev0 = fast_exp2f(m0 - new_m0);
      const float scale_prev1 = fast_exp2f(m1 - new_m1);
      l0 *= scale_prev0;
      l1 *= scale_prev1;
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_acc[n][0] *= scale_prev0;
        o_acc[n][1] *= scale_prev0;
        o_acc[n][2] *= scale_prev1;
        o_acc[n][3] *= scale_prev1;
      }
    }
    m0 = new_m0;
    m1 = new_m1;

    const float bias0 = LOG2_255 - tile_m0;
    const float bias1 = LOG2_255 - tile_m1;
    const float w0 = (!CAUSAL || mi0 > -1000000000)
                         ? (fast_exp2f(tile_m0 - new_m0) * (1.0F / 255.0F))
                         : 0.0F;
    const float w1 = (!CAUSAL || mi1 > -1000000000)
                         ? (fast_exp2f(tile_m1 - new_m1) * (1.0F / 255.0F))
                         : 0.0F;
    float tile_l0 = 0.0F;
    float tile_l1 = 0.0F;

    std::uint32_t pa0[4];
    std::uint32_t pa1[4];
    {
      auto eval_half = [&](int base_n, std::uint32_t pa_out[4]) {
        std::uint16_t lo[4];
        std::uint16_t hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int n = base_n + j;
          float p0 = 0.0F, p1 = 0.0F, p2 = 0.0F, p3 = 0.0F;
          if constexpr (KV_ALIGNED && !CAUSAL) {
            p0 = fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n][0]), sc0, bias0));
            p1 = fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n][1]), sc0, bias0));
            p2 = fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n][2]), sc1, bias1));
            p3 = fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n][3]), sc1, bias1));
          } else if constexpr (!CAUSAL) {
            const int col0 = kv_tile * BC + n * 8 + t_k * 2;
            if (col0 < kv_tokens) {
              p0 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][0]), sc0, bias0));
              p2 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][2]), sc1, bias1));
            }
            if (col0 + 1 < kv_tokens) {
              p1 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][1]), sc0, bias0));
              p3 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][3]), sc1, bias1));
            }
          } else {
            if (s_i32[n][0] > -1000000000) {
              p0 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][0]), sc0, bias0));
            }
            if (s_i32[n][1] > -1000000000) {
              p1 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][1]), sc0, bias0));
            }
            if (s_i32[n][2] > -1000000000) {
              p2 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][2]), sc1, bias1));
            }
            if (s_i32[n][3] > -1000000000) {
              p3 = fast_exp2f(
                  __fmaf_rn(__int2float_rn(s_i32[n][3]), sc1, bias1));
            }
          }
          tile_l0 += p0 + p1;
          tile_l1 += p2 + p3;
          lo[j] = pack_u8x2(p0, p1);
          hi[j] = pack_u8x2(p2, p3);
        }
        pa_out[0] = static_cast<std::uint32_t>(lo[0]) |
                    (static_cast<std::uint32_t>(lo[1]) << 16);
        pa_out[1] = static_cast<std::uint32_t>(hi[0]) |
                    (static_cast<std::uint32_t>(hi[1]) << 16);
        pa_out[2] = static_cast<std::uint32_t>(lo[2]) |
                    (static_cast<std::uint32_t>(lo[3]) << 16);
        pa_out[3] = static_cast<std::uint32_t>(hi[2]) |
                    (static_cast<std::uint32_t>(hi[3]) << 16);
      };
      eval_half(0, pa0);
      asm volatile(""
                   : "+r"(s_i32[4][0]), "+f"(tile_l0), "+f"(tile_l1)
                   : "r"(pa0[0]), "r"(pa0[1]), "r"(pa0[2]), "r"(pa0[3]));
      eval_half(4, pa1);
      asm volatile("" : "+r"(pa1[3]), "+f"(tile_l0), "+f"(tile_l1));
    }

    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
    l0 += tile_l0 * w0;
    l1 += tile_l1 * w1;

    // All warps done reading kv.sK -> load V into union kv.sV.
    __syncthreads();
    {
      const int tid_v = read_tid_s2r();
      const std::size_t tidx =
          static_cast<std::size_t>(s_meta[0] + kv_tile);
      const std::int8_t *vp = V_i8_t + tidx * (D * BC);
      const int v_r0 = tid_v >> 2; // 0..31
      const int v_c = tid_v & 3;
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        const int vr = v_r0 + p * 32;
        kv.sV[vr][swiz64(vr, v_c)] =
            __ldg(reinterpret_cast<const uint4 *>(vp + vr * BC + v_c * 16));
      }
    }
    __syncthreads();

    std::uint32_t vb[4];
#pragma unroll
    for (int n2 = 0; n2 < 16; n2 += 2) {
      std::int32_t ot[2][4];
      ot[0][0] = ot[0][1] = ot[0][2] = ot[0][3] = 0;
      ot[1][0] = ot[1][1] = ot[1][2] = ot[1][3] = 0;
      const int vr = n2 * 8 + lb_r;
      ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], &kv.sV[vr][swiz64(vr, lb_c)]);
      mma_m16n8k32_u8_s8_s32(ot[0][0], ot[0][1], ot[0][2], ot[0][3], pa0[0],
                             pa0[1], pa0[2], pa0[3], vb[0], vb[1]);
      mma_m16n8k32_u8_s8_s32(ot[1][0], ot[1][1], ot[1][2], ot[1][3], pa0[0],
                             pa0[1], pa0[2], pa0[3], vb[2], vb[3]);
      ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], &kv.sV[vr][swiz64(vr, 2 + lb_c)]);
      mma_m16n8k32_u8_s8_s32(ot[0][0], ot[0][1], ot[0][2], ot[0][3], pa1[0],
                             pa1[1], pa1[2], pa1[3], vb[0], vb[1]);
      mma_m16n8k32_u8_s8_s32(ot[1][0], ot[1][1], ot[1][2], ot[1][3], pa1[0],
                             pa1[1], pa1[2], pa1[3], vb[2], vb[3]);
      o_acc[n2 + 0][0] =
          __fmaf_rn(__int2float_rn(ot[0][0]), w0, o_acc[n2 + 0][0]);
      o_acc[n2 + 0][1] =
          __fmaf_rn(__int2float_rn(ot[0][1]), w0, o_acc[n2 + 0][1]);
      o_acc[n2 + 0][2] =
          __fmaf_rn(__int2float_rn(ot[0][2]), w1, o_acc[n2 + 0][2]);
      o_acc[n2 + 0][3] =
          __fmaf_rn(__int2float_rn(ot[0][3]), w1, o_acc[n2 + 0][3]);
      o_acc[n2 + 1][0] =
          __fmaf_rn(__int2float_rn(ot[1][0]), w0, o_acc[n2 + 1][0]);
      o_acc[n2 + 1][1] =
          __fmaf_rn(__int2float_rn(ot[1][1]), w0, o_acc[n2 + 1][1]);
      o_acc[n2 + 1][2] =
          __fmaf_rn(__int2float_rn(ot[1][2]), w1, o_acc[n2 + 1][2]);
      o_acc[n2 + 1][3] =
          __fmaf_rn(__int2float_rn(ot[1][3]), w1, o_acc[n2 + 1][3]);
      asm volatile("" : "+f"(o_acc[n2 + 1][3]) :: "memory");
    }
    asm volatile("" : "+f"(o_acc[15][3]) :: "memory");

    if (kv_tile + 1 < s_meta[1]) {
      __syncthreads();
    }
  }

  __syncthreads();
  int ep_bx = static_cast<int>(blockIdx.x);
  int ep_by = static_cast<int>(blockIdx.y);
  int ep_bz = static_cast<int>(blockIdx.z);
  asm volatile("" : "+r"(ep_bx), "+r"(ep_by), "+r"(ep_bz) :: "memory");
  const int tid_e = read_tid_s2r();
  const int warp_e = tid_e >> 5;
  const int lane_e = tid_e & 31;
  const int grp_e = lane_e >> 2;
  const int t_e = lane_e & 3;
  auto *s_epilogue_v = reinterpret_cast<float(*)[D]>(sQ);
  const std::size_t stats_off =
      static_cast<std::size_t>(ep_bz * num_kv_heads + ep_by / gqa_ratio) * D;
  s_epilogue_v[0][tid_e] = V_mean[stats_off + tid_e];
  s_epilogue_v[1][tid_e] = V_sc[stats_off + tid_e];
  __syncthreads();

  const std::size_t ep_hidden_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t ep_q_base_off =
      static_cast<std::size_t>(ep_bz) * q_tokens * ep_hidden_stride +
      static_cast<std::size_t>(ep_by) * D;
  const int g_row0 = ep_bx * BR + warp_e * 16 + grp_e;
  const int g_row1 = g_row0 + 8;
  const float inv_l0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
  const float inv_l1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;

  auto emit_row = [&](int local_row, float inv_l, int row_slot) {
    if (local_row >= q_tokens) {
      return;
    }
    __nv_bfloat16 *dst =
        O + ep_q_base_off +
        static_cast<std::size_t>(local_row) * ep_hidden_stride;
    const __nv_bfloat16 *gate_row = nullptr;
    if constexpr (GATE == GateMode::PER_ELEMENT) {
      gate_row = gate_logits + ep_q_base_off +
                 static_cast<std::size_t>(local_row) * ep_hidden_stride;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = n * 8 + t_e * 2;
      float y0 = o_acc[n][row_slot * 2 + 0] * inv_l * s_epilogue_v[1][d + 0] +
                 s_epilogue_v[0][d + 0];
      float y1 = o_acc[n][row_slot * 2 + 1] * inv_l * s_epilogue_v[1][d + 1] +
                 s_epilogue_v[0][d + 1];
      if constexpr (GATE == GateMode::PER_ELEMENT) {
        const float2 g01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(gate_row + d));
        y0 *= fast_sigmoid(g01.x);
        y1 *= fast_sigmoid(g01.y);
      }
      *reinterpret_cast<__nv_bfloat162 *>(dst + d) =
          __floats2bfloat162_rn(y0, y1);
    }
  };
  emit_row(g_row0, inv_l0, 0);
  emit_row(g_row1, inv_l1, 1);
}

// ============================================================================
// 1b. Primary High-Throughput Non-Causal SM75 SageAttention:
//     BR=128, BC=64, 256 threads (8 warps), EXACT 32,768 B static SMEM
//     (sK[2] 16 KiB + sV[2] 16 KiB, q_sc held in 2 regs/thread instead of SMEM)
//     => 2 CTAs/SM (16 warps/SM) in SM75 64 KiB carveout, 0 spills.
// ============================================================================
template <GateMode GATE, bool KV_ALIGNED, bool FUSED_Q_ROPE = false>
__global__ __launch_bounds__(256, 2) void gated_sage_attention_br128_kernel(
    const __nv_bfloat16 *__restrict__ Q, const std::int8_t *__restrict__ K_i8,
    const float *__restrict__ K_tile_sc, const std::int8_t *__restrict__ V_i8_t,
    const float *__restrict__ V_sc, const float *__restrict__ V_mean,
    const __nv_bfloat16 *__restrict__ gate_logits,
    __nv_bfloat16 *__restrict__ O, int q_tokens, int kv_tokens, int num_heads,
    int num_kv_heads, int gqa_ratio,
    const __nv_bfloat16 *__restrict__ q_norm = nullptr,
    const float *__restrict__ rope_cos = nullptr,
    const float *__restrict__ rope_sin = nullptr, float norm_eps = 1.0e-6F) {
  constexpr int BR = 128;
  constexpr int BC = 64;
  constexpr int D = 128;
  constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845F * LOG2_E;

  // 25.5 KiB static SMEM (sQ 16 KiB kept live + union sK/sV 8 KiB +
  // s_q_sc/s_m/s_l/s_meta 1.5 KiB) -> 2 CTAs/SM in SM75 64 KiB carveout with
  // 12+ KiB L1 free and strictly <= 128 regs/thread (STACK:0, LOCAL:0).
  __shared__ alignas(16) uint4 sQ[BR][8]; // 16 KiB (also epilogue V_mean / V_sc)
  union alignas(16) KvUnionBr128 {
    uint4 sK[BC][8]; // 8 KiB
    uint4 sV[D][4];  // 8 KiB
  };
  __shared__ KvUnionBr128 kv;
  __shared__ float s_q_sc[BR]; // 512 B
  __shared__ float s_m[BR];    // 512 B
  __shared__ float s_l[BR];    // 512 B
  __shared__ int s_meta[4];    // [0]=total_kv_tiles, [1]=full_kv_tiles, [2]=head_tile_base

  {
    const int tid = read_tid_s2r();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_block_row = static_cast<int>(blockIdx.x) * BR;
    const int head = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    if (tid < BR) {
      s_m[tid] = -1.0e30F;
      s_l[tid] = 0.0F;
    }
    if (tid == 0) {
      const int total_kv_tiles = (kv_tokens + BC - 1) / BC;
      s_meta[0] = total_kv_tiles;
      s_meta[1] = KV_ALIGNED ? total_kv_tiles : (kv_tokens / BC);
      s_meta[2] =
          (batch_idx * num_kv_heads + head / gqa_ratio) * total_kv_tiles;
    }
    const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
    const std::size_t q_base_off =
        static_cast<std::size_t>(batch_idx) * q_tokens * hidden_stride +
        static_cast<std::size_t>(head) * D;
    const int warp_q_row = warp * 16;
    float qn0 = 1.0F, qn1 = 1.0F, qn2 = 1.0F, qn3 = 1.0F;
    if constexpr (FUSED_Q_ROPE) {
      const uint2 qw_raw =
          *reinterpret_cast<const uint2 *>(q_norm + lane * 4);
      const float2 qw0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&qw_raw.x));
      const float2 qw1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&qw_raw.y));
      qn0 = qw0.x;
      qn1 = qw0.y;
      qn2 = qw1.x;
      qn3 = qw1.y;
    }
    for (int r = 0; r < 16; ++r) {
      const int g_row = q_block_row + warp_q_row + r;
      float vals[4] = {0.0F, 0.0F, 0.0F, 0.0F};
      if (g_row < q_tokens) {
        const uint2 raw = *reinterpret_cast<const uint2 *>(
            Q + q_base_off + static_cast<std::size_t>(g_row) * hidden_stride +
            lane * 4);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        vals[0] = f0.x;
        vals[1] = f0.y;
        vals[2] = f1.x;
        vals[3] = f1.y;
        if constexpr (FUSED_Q_ROPE) {
          float sq = vals[0] * vals[0] + vals[1] * vals[1] +
                     vals[2] * vals[2] + vals[3] * vals[3];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
          }
          const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + norm_eps);
          const float p0x = vals[0] * inv_rms * qn0;
          const float p0y = vals[1] * inv_rms * qn1;
          const float p1x = vals[2] * inv_rms * qn2;
          const float p1y = vals[3] * inv_rms * qn3;
          const int r_off = g_row * 64 + lane * 2;
          const float2 cs0 =
              *reinterpret_cast<const float2 *>(rope_cos + r_off);
          const float2 sn0 =
              *reinterpret_cast<const float2 *>(rope_sin + r_off);
          vals[0] = p0x * cs0.x - p0y * sn0.x;
          vals[1] = p0x * sn0.x + p0y * cs0.x;
          vals[2] = p1x * cs0.y - p1y * sn0.y;
          vals[3] = p1x * sn0.y + p1y * cs0.y;
        }
      }
      float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                         fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
      }
      const float sc = fmaxf(amax, 1.0e-8F) * (1.0F / 127.0F);
      const float inv = 1.0F / sc;
      const int q_r = warp_q_row + r;
      if (lane == 0) {
        s_q_sc[q_r] = sc * INV_SQRT_D_LOG2E;
      }
      reinterpret_cast<std::uint32_t *>(
          &sQ[q_r][swiz128(q_r, lane >> 2)])[lane & 3] =
          pack_s8x4(vals[0] * inv, vals[1] * inv, vals[2] * inv, vals[3] * inv);
    }
  }
  __syncthreads();

  auto load_k = [&](int kv_tile) {
    const int tid = read_tid_s2r();
    const std::size_t tidx = static_cast<std::size_t>(s_meta[2] + kv_tile);
    const std::int8_t *kp = K_i8 + tidx * (BC * D);
    const int k_r0 = tid >> 3;
    const int k_c = tid & 7;
    kv.sK[k_r0][swiz128(k_r0, k_c)] =
        __ldg(reinterpret_cast<const uint4 *>(kp + k_r0 * D + k_c * 16));
    kv.sK[k_r0 + 32][swiz128(k_r0 + 32, k_c)] =
        __ldg(reinterpret_cast<const uint4 *>(kp + (k_r0 + 32) * D + k_c * 16));
  };
  auto load_v = [&](int kv_tile) {
    const int tid = read_tid_s2r();
    const std::size_t tidx = static_cast<std::size_t>(s_meta[2] + kv_tile);
    const std::int8_t *vp = V_i8_t + tidx * (D * BC);
    const int v_r0 = tid >> 2;
    const int v_c = tid & 3;
    kv.sV[v_r0][swiz64(v_r0, v_c)] =
        __ldg(reinterpret_cast<const uint4 *>(vp + v_r0 * BC + v_c * 16));
    kv.sV[v_r0 + 64][swiz64(v_r0 + 64, v_c)] = __ldg(
        reinterpret_cast<const uint4 *>(vp + (v_r0 + 64) * BC + v_c * 16));
  };

  std::int32_t o_i32[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_i32[n][0] = 0;
    o_i32[n][1] = 0;
    o_i32[n][2] = 0;
    o_i32[n][3] = 0;
  }

  auto run_qk = [&](std::int32_t s_i32[8][4]) {
    const int tid_q = read_tid_s2r();
    const int warp_q = tid_q >> 5;
    const int lane_q = tid_q & 31;
    const int qr = warp_q * 16 + (lane_q & 15);
    const int la_c = lane_q >> 4;
    const int lb_r = (lane_q & 7) + ((lane_q >> 4) * 8);
    const int lb_c = (lane_q >> 3) & 1;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      std::uint32_t qa0, qa1, qa2, qa3;
      ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[qr][swiz128(qr, ks * 2 + la_c)]);
#pragma unroll
      for (int n2 = 0; n2 < 8; n2 += 2) {
        const int kr = n2 * 8 + lb_r;
        std::uint32_t kb0, kb1, kb2, kb3;
        ldmatrix_x4(kb0, kb1, kb2, kb3, &kv.sK[kr][swiz128(kr, ks * 2 + lb_c)]);
        mma_m16n8k32_s8_s32(s_i32[n2][0], s_i32[n2][1], s_i32[n2][2],
                            s_i32[n2][3], qa0, qa1, qa2, qa3, kb0, kb1);
        mma_m16n8k32_s8_s32(s_i32[n2 + 1][0], s_i32[n2 + 1][1],
                            s_i32[n2 + 1][2], s_i32[n2 + 1][3], qa0, qa1, qa2,
                            qa3, kb2, kb3);
        asm volatile("" : "+r"(s_i32[n2 + 1][3]) :: "memory");
      }
    }
  };

  auto run_pv = [&](const std::uint32_t pa0[4], const std::uint32_t pa1[4]) {
    const int lane = read_tid_s2r() & 31;
    const int lb_r = (lane & 7) + ((lane >> 4) * 8);
    const int lb_c = (lane >> 3) & 1;
    std::uint32_t vb[4];
#pragma unroll
    for (int n2 = 0; n2 < 16; n2 += 2) {
      const int vr = n2 * 8 + lb_r;
      ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], &kv.sV[vr][swiz64(vr, lb_c)]);
      mma_m16n8k32_u8_s8_s32(o_i32[n2 + 0][0], o_i32[n2 + 0][1],
                             o_i32[n2 + 0][2], o_i32[n2 + 0][3], pa0[0], pa0[1],
                             pa0[2], pa0[3], vb[0], vb[1]);
      mma_m16n8k32_u8_s8_s32(o_i32[n2 + 1][0], o_i32[n2 + 1][1],
                             o_i32[n2 + 1][2], o_i32[n2 + 1][3], pa0[0], pa0[1],
                             pa0[2], pa0[3], vb[2], vb[3]);
      ldmatrix_x4(vb[0], vb[1], vb[2], vb[3], &kv.sV[vr][swiz64(vr, 2 + lb_c)]);
      mma_m16n8k32_u8_s8_s32(o_i32[n2 + 0][0], o_i32[n2 + 0][1],
                             o_i32[n2 + 0][2], o_i32[n2 + 0][3], pa1[0], pa1[1],
                             pa1[2], pa1[3], vb[0], vb[1]);
      mma_m16n8k32_u8_s8_s32(o_i32[n2 + 1][0], o_i32[n2 + 1][1],
                             o_i32[n2 + 1][2], o_i32[n2 + 1][3], pa1[0], pa1[1],
                             pa1[2], pa1[3], vb[2], vb[3]);
      asm volatile("" : "+r"(o_i32[n2 + 1][3]) :: "memory");
    }
  };

#pragma unroll 1
  for (int kv_tile = 0; kv_tile < s_meta[1]; ++kv_tile) {
    load_k(kv_tile);
    __syncthreads();

    std::int32_t s_i32[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s_i32[n][0] = 0;
      s_i32[n][1] = 0;
      s_i32[n][2] = 0;
      s_i32[n][3] = 0;
    }
    run_qk(s_i32);

    const int tid_s = read_tid_s2r();
    const int row_base = (tid_s >> 5) * 16 + ((tid_s & 31) >> 2);
    const float k_sc = K_tile_sc[s_meta[2] + kv_tile];
    const float sc0 = s_q_sc[row_base] * k_sc;
    const float sc1 = s_q_sc[row_base + 8] * k_sc;
    std::int32_t mi0 = -2147483647;
    std::int32_t mi1 = -2147483647;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      mi0 = max(mi0, max(s_i32[n][0], s_i32[n][1]));
      mi1 = max(mi1, max(s_i32[n][2], s_i32[n][3]));
    }
    mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 1));
    mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 2));
    mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 1));
    mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 2));
    const float tile_m0 = __int2float_rn(mi0) * sc0;
    const float tile_m1 = __int2float_rn(mi1) * sc1;

    const float prev_m0 = s_m[row_base];
    const float prev_m1 = s_m[row_base + 8];
    const float new_m0 = fmaxf(prev_m0, tile_m0);
    const float new_m1 = fmaxf(prev_m1, tile_m1);
    float cur_l0 = s_l[row_base];
    float cur_l1 = s_l[row_base + 8];
    if (kv_tile > 0 &&
        !__all_sync(0xFFFFFFFFU, (new_m0 == prev_m0) && (new_m1 == prev_m1))) {
      const float sp0 = fast_exp2f(prev_m0 - new_m0);
      const float sp1 = fast_exp2f(prev_m1 - new_m1);
      cur_l0 *= sp0;
      cur_l1 *= sp1;
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_i32[n][0] = __float2int_rn(__int2float_rn(o_i32[n][0]) * sp0);
        o_i32[n][1] = __float2int_rn(__int2float_rn(o_i32[n][1]) * sp0);
        o_i32[n][2] = __float2int_rn(__int2float_rn(o_i32[n][2]) * sp1);
        o_i32[n][3] = __float2int_rn(__int2float_rn(o_i32[n][3]) * sp1);
      }
    }
    if ((tid_s & 3) == 0) {
      s_m[row_base] = new_m0;
      s_m[row_base + 8] = new_m1;
    }

    const float bias0 = LOG2_255 - new_m0;
    const float bias1 = LOG2_255 - new_m1;
    float tile_l0 = 0.0F;
    float tile_l1 = 0.0F;
    auto eval_pair = [&](int n_a, int n_b, std::uint32_t &pa_lo,
                         std::uint32_t &pa_hi) {
      const float a0 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_a][0]), sc0, bias0));
      const float a1 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_a][1]), sc0, bias0));
      const float a2 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_a][2]), sc1, bias1));
      const float a3 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_a][3]), sc1, bias1));
      const float b0 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_b][0]), sc0, bias0));
      const float b1 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_b][1]), sc0, bias0));
      const float b2 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_b][2]), sc1, bias1));
      const float b3 =
          fast_exp2f(__fmaf_rn(__int2float_rn(s_i32[n_b][3]), sc1, bias1));
      tile_l0 += (a0 + a1) + (b0 + b1);
      tile_l1 += (a2 + a3) + (b2 + b3);
      pa_lo = pack_u8x4_cvt_prmt(a0, a1, b0, b1);
      pa_hi = pack_u8x4_cvt_prmt(a2, a3, b2, b3);
    };

    std::uint32_t pa0[4];
    std::uint32_t pa1[4];
    eval_pair(0, 1, pa0[0], pa0[1]);
    eval_pair(2, 3, pa0[2], pa0[3]);
    asm volatile(""
                 : "+r"(s_i32[4][0]), "+f"(tile_l0), "+f"(tile_l1)
                 : "r"(pa0[0]), "r"(pa0[1]), "r"(pa0[2]), "r"(pa0[3]));
    eval_pair(4, 5, pa1[0], pa1[1]);
    eval_pair(6, 7, pa1[2], pa1[3]);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
    if ((tid_s & 3) == 0) {
      s_l[row_base] = cur_l0 + tile_l0;
      s_l[row_base + 8] = cur_l1 + tile_l1;
    }

    // s_i32 (32 regs) is now dead; sync and load V into kv.sV union.
    __syncthreads();
    load_v(kv_tile);
    __syncthreads();
    run_pv(pa0, pa1);
    asm volatile("" : "+r"(o_i32[15][3]) :: "memory");
    __syncthreads();
  }

  asm volatile("" ::: "memory");
  if constexpr (!KV_ALIGNED) {
    const int tail_full = s_meta[1];
    const int tail_total = s_meta[0];
    if (tail_full < tail_total) {
      const int kv_tile = tail_full;
      load_k(kv_tile);
      __syncthreads();
      const int tid_t = read_tid_s2r();
      const int t = tid_t & 3;
      const int row_base = (tid_t >> 5) * 16 + ((tid_t & 31) >> 2);
      std::int32_t s_i32[8][4];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        s_i32[n][0] = 0;
        s_i32[n][1] = 0;
        s_i32[n][2] = 0;
        s_i32[n][3] = 0;
      }
      run_qk(s_i32);

      const float k_sc = K_tile_sc[s_meta[2] + kv_tile];
      const float sc0 = s_q_sc[row_base] * k_sc;
      const float sc1 = s_q_sc[row_base + 8] * k_sc;
      const int kv_base = kv_tile * BC;
      std::int32_t mi0 = -2147483647;
      std::int32_t mi1 = -2147483647;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int col0 = kv_base + n * 8 + t * 2;
        if (col0 >= kv_tokens) {
          s_i32[n][0] = -1000000000;
          s_i32[n][2] = -1000000000;
        }
        if (col0 + 1 >= kv_tokens) {
          s_i32[n][1] = -1000000000;
          s_i32[n][3] = -1000000000;
        }
        mi0 = max(mi0, max(s_i32[n][0], s_i32[n][1]));
        mi1 = max(mi1, max(s_i32[n][2], s_i32[n][3]));
      }
      mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 1));
      mi0 = max(mi0, __shfl_xor_sync(0xFFFFFFFFU, mi0, 2));
      mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 1));
      mi1 = max(mi1, __shfl_xor_sync(0xFFFFFFFFU, mi1, 2));
      const float tile_m0 = __int2float_rn(mi0) * sc0;
      const float tile_m1 = __int2float_rn(mi1) * sc1;
      const float prev_m0 = s_m[row_base];
      const float prev_m1 = s_m[row_base + 8];
      const float new_m0 = fmaxf(prev_m0, tile_m0);
      const float new_m1 = fmaxf(prev_m1, tile_m1);
      if (kv_tile > 0 &&
          !__all_sync(0xFFFFFFFFU, (new_m0 == prev_m0) && (new_m1 == prev_m1))) {
        const float sp0 = fast_exp2f(prev_m0 - new_m0);
        const float sp1 = fast_exp2f(prev_m1 - new_m1);
        if ((tid_t & 3) == 0) {
          s_l[row_base] *= sp0;
          s_l[row_base + 8] *= sp1;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          o_i32[n][0] = __float2int_rn(__int2float_rn(o_i32[n][0]) * sp0);
          o_i32[n][1] = __float2int_rn(__int2float_rn(o_i32[n][1]) * sp0);
          o_i32[n][2] = __float2int_rn(__int2float_rn(o_i32[n][2]) * sp1);
          o_i32[n][3] = __float2int_rn(__int2float_rn(o_i32[n][3]) * sp1);
        }
      }
      const float bias0 = LOG2_255 - new_m0;
      const float bias1 = LOG2_255 - new_m1;
      float tile_l0 = 0.0F;
      float tile_l1 = 0.0F;
      auto eval_tail_pair = [&](int n_a, int n_b, std::uint32_t &pa_lo,
                                std::uint32_t &pa_hi) {
        auto eval_col = [&](int n, float &p0, float &p1, float &p2, float &p3) {
          p0 = (s_i32[n][0] > -1000000000)
                   ? fast_exp2f(
                         __fmaf_rn(__int2float_rn(s_i32[n][0]), sc0, bias0))
                   : 0.0F;
          p1 = (s_i32[n][1] > -1000000000)
                   ? fast_exp2f(
                         __fmaf_rn(__int2float_rn(s_i32[n][1]), sc0, bias0))
                   : 0.0F;
          p2 = (s_i32[n][2] > -1000000000)
                   ? fast_exp2f(
                         __fmaf_rn(__int2float_rn(s_i32[n][2]), sc1, bias1))
                   : 0.0F;
          p3 = (s_i32[n][3] > -1000000000)
                   ? fast_exp2f(
                         __fmaf_rn(__int2float_rn(s_i32[n][3]), sc1, bias1))
                   : 0.0F;
        };
        float a0, a1, a2, a3, b0, b1, b2, b3;
        eval_col(n_a, a0, a1, a2, a3);
        eval_col(n_b, b0, b1, b2, b3);
        tile_l0 += (a0 + a1) + (b0 + b1);
        tile_l1 += (a2 + a3) + (b2 + b3);
        pa_lo = pack_u8x4_cvt_prmt(a0, a1, b0, b1);
        pa_hi = pack_u8x4_cvt_prmt(a2, a3, b2, b3);
      };
      std::uint32_t pa0[4];
      std::uint32_t pa1[4];
      eval_tail_pair(0, 1, pa0[0], pa0[1]);
      eval_tail_pair(2, 3, pa0[2], pa0[3]);
      asm volatile(""
                   : "+r"(s_i32[4][0]), "+f"(tile_l0), "+f"(tile_l1)
                   : "r"(pa0[0]), "r"(pa0[1]), "r"(pa0[2]), "r"(pa0[3]));
      eval_tail_pair(4, 5, pa1[0], pa1[1]);
      eval_tail_pair(6, 7, pa1[2], pa1[3]);
      asm volatile("" : "+r"(pa1[3]), "+f"(tile_l0), "+f"(tile_l1));
      tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
      tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
      tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
      tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
      if ((tid_t & 3) == 0) {
        s_l[row_base] += tile_l0;
        s_l[row_base + 8] += tile_l1;
      }
      __syncthreads();
      load_v(kv_tile);
      __syncthreads();
      run_pv(pa0, pa1);
      __syncthreads();
    }
  }

  int ep_bx = static_cast<int>(blockIdx.x);
  int ep_by = static_cast<int>(blockIdx.y);
  int ep_bz = static_cast<int>(blockIdx.z);
  asm volatile("" : "+r"(ep_bx), "+r"(ep_by), "+r"(ep_bz) :: "memory");
  const int tid = read_tid_s2r();
  auto *s_epilogue_v = reinterpret_cast<float(*)[D]>(sQ);
  const std::size_t stats_off =
      static_cast<std::size_t>(ep_bz * num_kv_heads + ep_by / gqa_ratio) * D;
  if (tid < D) {
    s_epilogue_v[0][tid] = V_mean[stats_off + tid];
    s_epilogue_v[1][tid] = V_sc[stats_off + tid];
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;
  const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t q_base_off =
      static_cast<std::size_t>(ep_bz) * q_tokens * hidden_stride +
      static_cast<std::size_t>(ep_by) * D;
  const int row_base_e = warp * 16 + grp;
  const int g_row0 = ep_bx * BR + row_base_e;
  const int g_row1 = g_row0 + 8;
  const float l0_final = s_l[row_base_e];
  const float l1_final = s_l[row_base_e + 8];
  const float inv_l0 = (l0_final > 0.0F) ? (1.0F / l0_final) : 0.0F;
  const float inv_l1 = (l1_final > 0.0F) ? (1.0F / l1_final) : 0.0F;

  auto emit_row = [&](int local_row, float inv_l, int row_slot) {
    if (local_row >= q_tokens) {
      return;
    }
    __nv_bfloat16 *dst =
        O + q_base_off + static_cast<std::size_t>(local_row) * hidden_stride;
    const __nv_bfloat16 *gate_row = nullptr;
    if constexpr (GATE == GateMode::PER_ELEMENT) {
      gate_row = gate_logits + q_base_off +
                 static_cast<std::size_t>(local_row) * hidden_stride;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = n * 8 + t * 2;
      float y0 = __int2float_rn(o_i32[n][row_slot * 2 + 0]) * inv_l *
                     s_epilogue_v[1][d + 0] +
                 s_epilogue_v[0][d + 0];
      float y1 = __int2float_rn(o_i32[n][row_slot * 2 + 1]) * inv_l *
                     s_epilogue_v[1][d + 1] +
                 s_epilogue_v[0][d + 1];
      if constexpr (GATE == GateMode::PER_ELEMENT) {
        const float2 g01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(gate_row + d));
        y0 *= fast_sigmoid(g01.x);
        y1 *= fast_sigmoid(g01.y);
      }
      *reinterpret_cast<__nv_bfloat162 *>(dst + d) =
          __floats2bfloat162_rn(y0, y1);
    }
  };
  emit_row(g_row0, inv_l0, 0);
  emit_row(g_row1, inv_l1, 1);
}

// ============================================================================
// 2. SM75 Exact FP16->FP32 Tensor Core FlashAttention-2 (used for kv_tokens <
//    256: Qwen3-VL prompts, Krea2 TxtFusion, MOSS TextBlocks).
//    Converts BF16 Q/K/V -> FP16 on SMEM load, runs m16n8k8 FP16->FP32 TC,
//    32 KiB SMEM -> 2 CTAs/SM.
// ============================================================================
template <GateMode GATE, bool CAUSAL>
__global__ __launch_bounds__(128, 2) void gated_flash_attention_d128_f16_kernel(
    const __nv_bfloat16 *__restrict__ Q, const __nv_bfloat16 *__restrict__ K,
    const __nv_bfloat16 *__restrict__ V,
    const __nv_bfloat16 *__restrict__ gate_logits,
    __nv_bfloat16 *__restrict__ O, int q_tokens, int kv_tokens, int num_heads,
    int num_kv_heads, int gqa_ratio) {
  constexpr int BR = 64;
  constexpr int BC = 64;
  constexpr int D = 128;
  constexpr int CHUNKS_PER_ROW = D / 8;
  constexpr float SCALE_LOG2E = 0.08838834764831845F * LOG2_E;

  alignas(16) __shared__ __half sQ[BR][D];  // 16 KiB
  alignas(16) __shared__ __half sKV[BC][D]; // 16 KiB (total 32 KiB -> 2 CTAs/SM)

  const int q_block_row = static_cast<int>(blockIdx.x) * BR;
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const int kv_head = head / gqa_ratio;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const int ldm_mat = lane >> 3;
  const int ldm_row = lane & 7;

  const std::size_t q_hidden_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t kv_hidden_stride =
      static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t q_head_off = static_cast<std::size_t>(head) * D;
  const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * D;
  const std::size_t q_batch_off =
      static_cast<std::size_t>(batch_idx) * q_tokens * q_hidden_stride;
  const std::size_t kv_batch_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * kv_hidden_stride;

  const __nv_bfloat16 *Q_head = Q + q_batch_off + q_head_off;
  const __nv_bfloat16 *K_head = K + kv_batch_off + kv_head_off;
  const __nv_bfloat16 *V_head = V + kv_batch_off + kv_head_off;

  const int cp_r0 = tid >> 4;
  const int cp_chunk = tid & 15;
  const int cp_swiz_col = swizzle_chunk_16b(cp_r0, cp_chunk) * 8;

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const int r = cp_r0 + iter * 8;
    const int g_row = q_block_row + r;
    const bool valid = g_row < q_tokens;
    const __nv_bfloat16 *src =
        valid ? (Q_head + static_cast<std::size_t>(g_row) * q_hidden_stride +
                 cp_chunk * 8)
              : Q_head;
    *reinterpret_cast<uint4 *>(&sQ[r][cp_swiz_col]) =
        bf16x8_to_f16x8_sat(ldg_128_pred(src, valid));
  }

  float o_acc[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_acc[n][0] = 0.0F;
    o_acc[n][1] = 0.0F;
    o_acc[n][2] = 0.0F;
    o_acc[n][3] = 0.0F;
  }
  float m0 = -1.0e30F;
  float m1 = -1.0e30F;
  float l0 = 0.0F;
  float l1 = 0.0F;

  const int warp_q_row = warp * 16;
  const int g_row0 = q_block_row + warp_q_row + group;
  const int g_row1 = g_row0 + 8;

  const int q_ldm_row = warp_q_row + (ldm_mat & 1) * 8 + ldm_row;
  const int q_base_swiz = (ldm_mat >> 1) ^ ldm_row;
  const int k_base_swiz = (ldm_mat & 1) ^ ldm_row;
  const int v_base_swiz = (ldm_mat >> 1) ^ ldm_row;
  const int v_row_in_step = (ldm_mat & 1) * 8 + ldm_row;

  const int total_kv_tiles = (kv_tokens + BC - 1) / BC;
  int active_kv_tiles = total_kv_tiles;
  if constexpr (CAUSAL) {
    const int max_q = min(q_block_row + BR - 1, kv_tokens - 1);
    active_kv_tiles = min(total_kv_tiles, max_q / BC + 1);
  }

  for (int kv_tile = 0; kv_tile < active_kv_tiles; ++kv_tile) {
    const int kv_base = kv_tile * BC;
    const bool is_full_tile = (kv_base + BC) <= kv_tokens;
    const bool need_causal = CAUSAL && (kv_base + BC > q_block_row);

#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
      const int r = cp_r0 + iter * 8;
      const int g_row = kv_base + r;
      const bool valid = g_row < kv_tokens;
      const __nv_bfloat16 *src =
          valid ? (K_head + static_cast<std::size_t>(g_row) * kv_hidden_stride +
                   cp_chunk * 8)
                : K_head;
      *reinterpret_cast<uint4 *>(&sKV[r][cp_swiz_col]) =
          bf16x8_to_f16x8_sat(ldg_128_pred(src, valid));
    }
    __syncthreads();

    union {
      float f32;
      std::uint32_t u32;
    } s[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      s[n][0].f32 = 0.0F;
      s[n][1].f32 = 0.0F;
      s[n][2].f32 = 0.0F;
      s[n][3].f32 = 0.0F;
    }

#pragma unroll
    for (int k_chunk = 0; k_chunk < CHUNKS_PER_ROW; k_chunk += 2) {
      std::uint32_t a0, a1, a2, a3;
      const int q_col = (q_base_swiz ^ k_chunk) * 8;
      ldmatrix_x4(a0, a1, a2, a3, &sQ[q_ldm_row][q_col]);

      const int k_col = (k_base_swiz ^ k_chunk) * 8;
#pragma unroll
      for (int n2 = 0; n2 < 8; n2 += 2) {
        const int k_ldm_row = (n2 + (ldm_mat >> 1)) * 8 + ldm_row;
        std::uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sKV[k_ldm_row][k_col]);
        mma_m16n8k16_f16_f32(s[n2][0].f32, s[n2][1].f32, s[n2][2].f32,
                             s[n2][3].f32, a0, a1, a2, a3, b0_0, b1_0);
        mma_m16n8k16_f16_f32(s[n2 + 1][0].f32, s[n2 + 1][1].f32,
                             s[n2 + 1][2].f32, s[n2 + 1][3].f32, a0, a1, a2, a3,
                             b0_1, b1_1);
      }
    }
    __syncthreads();

#pragma unroll 1
    for (int iter = 0; iter < 8; ++iter) {
      const int r = cp_r0 + iter * 8;
      const int g_row = kv_base + r;
      const bool valid = g_row < kv_tokens;
      const __nv_bfloat16 *src =
          valid ? (V_head + static_cast<std::size_t>(g_row) * kv_hidden_stride +
                   cp_chunk * 8)
                : V_head;
      *reinterpret_cast<uint4 *>(&sKV[r][cp_swiz_col]) =
          bf16x8_to_f16x8_sat(ldg_128_pred(src, valid));
    }

    float tile_m0 = -1.0e30F;
    float tile_m1 = -1.0e30F;
    if (is_full_tile && !need_causal) {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        tile_m0 = fmaxf(tile_m0, fmaxf(s[n][0].f32, s[n][1].f32));
        tile_m1 = fmaxf(tile_m1, fmaxf(s[n][2].f32, s[n][3].f32));
      }
      tile_m0 *= SCALE_LOG2E;
      tile_m1 *= SCALE_LOG2E;
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int col0 = kv_base + n * 8 + lane_in_group * 2;
        const int col1 = col0 + 1;
        const bool m00 =
            (col0 >= kv_tokens) || (need_causal && col0 > g_row0);
        const bool m01 =
            (col1 >= kv_tokens) || (need_causal && col1 > g_row0);
        const bool m10 =
            (col0 >= kv_tokens) || (need_causal && col0 > g_row1);
        const bool m11 =
            (col1 >= kv_tokens) || (need_causal && col1 > g_row1);
        if (m00) s[n][0].f32 = -1.0e20F;
        if (m01) s[n][1].f32 = -1.0e20F;
        if (m10) s[n][2].f32 = -1.0e20F;
        if (m11) s[n][3].f32 = -1.0e20F;
        if (!m00) tile_m0 = fmaxf(tile_m0, s[n][0].f32 * SCALE_LOG2E);
        if (!m01) tile_m0 = fmaxf(tile_m0, s[n][1].f32 * SCALE_LOG2E);
        if (!m10) tile_m1 = fmaxf(tile_m1, s[n][2].f32 * SCALE_LOG2E);
        if (!m11) tile_m1 = fmaxf(tile_m1, s[n][3].f32 * SCALE_LOG2E);
      }
    }
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFU, tile_m0, 1));
    tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFU, tile_m0, 2));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFU, tile_m1, 1));
    tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFU, tile_m1, 2));

    const float new_m0 = fmaxf(m0, tile_m0);
    const float new_m1 = fmaxf(m1, tile_m1);
    const float scale_prev0 = (kv_tile == 0) ? 0.0F : fast_exp2f(m0 - new_m0);
    const float scale_prev1 = (kv_tile == 0) ? 0.0F : fast_exp2f(m1 - new_m1);

    l0 *= scale_prev0;
    l1 *= scale_prev1;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      o_acc[n][0] *= scale_prev0;
      o_acc[n][1] *= scale_prev0;
      o_acc[n][2] *= scale_prev1;
      o_acc[n][3] *= scale_prev1;
    }

    float tile_l0 = 0.0F;
    float tile_l1 = 0.0F;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      float p0 = 0.0F, p1 = 0.0F, p2 = 0.0F, p3 = 0.0F;
      if (is_full_tile && !need_causal) {
        p0 = fast_exp2f(__fmaf_rn(s[n][0].f32, SCALE_LOG2E, -new_m0));
        p1 = fast_exp2f(__fmaf_rn(s[n][1].f32, SCALE_LOG2E, -new_m0));
        p2 = fast_exp2f(__fmaf_rn(s[n][2].f32, SCALE_LOG2E, -new_m1));
        p3 = fast_exp2f(__fmaf_rn(s[n][3].f32, SCALE_LOG2E, -new_m1));
      } else {
        const int col0 = kv_base + n * 8 + lane_in_group * 2;
        const int col1 = col0 + 1;
        if (col0 < kv_tokens && (!need_causal || col0 <= g_row0)) {
          p0 = fast_exp2f(__fmaf_rn(s[n][0].f32, SCALE_LOG2E, -new_m0));
        }
        if (col1 < kv_tokens && (!need_causal || col1 <= g_row0)) {
          p1 = fast_exp2f(__fmaf_rn(s[n][1].f32, SCALE_LOG2E, -new_m0));
        }
        if (col0 < kv_tokens && (!need_causal || col0 <= g_row1)) {
          p2 = fast_exp2f(__fmaf_rn(s[n][2].f32, SCALE_LOG2E, -new_m1));
        }
        if (col1 < kv_tokens && (!need_causal || col1 <= g_row1)) {
          p3 = fast_exp2f(__fmaf_rn(s[n][3].f32, SCALE_LOG2E, -new_m1));
        }
      }
      tile_l0 += p0 + p1;
      tile_l1 += p2 + p3;
      s[n][0].u32 = pack_f162(p0, p1);
      s[n][1].u32 = pack_f162(p2, p3);
    }
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
    l0 += tile_l0;
    l1 += tile_l1;
    m0 = new_m0;
    m1 = new_m1;

    __syncthreads();

#pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
      const int v_ldm_row = k_step * 16 + v_row_in_step;
      const std::uint32_t a0 = s[k_step * 2][0].u32;
      const std::uint32_t a1 = s[k_step * 2][1].u32;
      const std::uint32_t a2 = s[k_step * 2 + 1][0].u32;
      const std::uint32_t a3 = s[k_step * 2 + 1][1].u32;

#pragma unroll
      for (int n2 = 0; n2 < 16; n2 += 2) {
        const int v_col = (v_base_swiz ^ n2) * 8;
        std::uint32_t b0_0, b1_0, b0_1, b1_1;
        ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &sKV[v_ldm_row][v_col]);
        mma_m16n8k16_f16_f32(o_acc[n2][0], o_acc[n2][1], o_acc[n2][2],
                             o_acc[n2][3], a0, a1, a2, a3, b0_0, b1_0);
        mma_m16n8k16_f16_f32(o_acc[n2 + 1][0], o_acc[n2 + 1][1],
                             o_acc[n2 + 1][2], o_acc[n2 + 1][3], a0, a1, a2, a3,
                             b0_1, b1_1);
      }
    }
    __syncthreads();
  }

  const float factor0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
  const float factor1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;

  auto emit_row = [&](int local_row, float factor, int row_slot) {
    if (local_row >= q_tokens) {
      return;
    }
    __nv_bfloat16 *dst = O + q_batch_off +
                         static_cast<std::size_t>(local_row) * q_hidden_stride +
                         q_head_off;
    const __nv_bfloat16 *gate_row = nullptr;
    if constexpr (GATE == GateMode::PER_ELEMENT) {
      gate_row = gate_logits + q_batch_off +
                 static_cast<std::size_t>(local_row) * q_hidden_stride +
                 q_head_off;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = n * 8 + lane_in_group * 2;
      float v0 = o_acc[n][row_slot * 2 + 0] * factor;
      float v1 = o_acc[n][row_slot * 2 + 1] * factor;
      if constexpr (GATE == GateMode::PER_ELEMENT) {
        const float2 g01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(gate_row + d));
        v0 *= fast_sigmoid(g01.x);
        v1 *= fast_sigmoid(g01.y);
      }
      *reinterpret_cast<__nv_bfloat162 *>(dst + d) =
          __floats2bfloat162_rn(v0, v1);
    }
  };
  emit_row(g_row0, factor0, 0);
  emit_row(g_row1, factor1, 1);
}

template <GateMode GATE, bool CAUSAL, bool FUSED_Q_ROPE = false>
void launch_sage(const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *gate_logits,
                 __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws,
                 int batch, int q_tokens, int kv_tokens, int num_heads,
                 int num_kv_heads, cudaStream_t stream,
                 const __nv_bfloat16 *q_norm = nullptr,
                 const float *rope_cos = nullptr,
                 const float *rope_sin = nullptr, float norm_eps = 1.0e-6F) {
  const int gqa_ratio = num_heads / num_kv_heads;
  const std::size_t bh = static_cast<std::size_t>(batch) *
                         static_cast<std::size_t>(num_kv_heads);
  const float *v_sc = ws.v_sc;
  const float *v_mean = ws.v_sc + 2U * bh * 128U;
  const auto *k_i8 = reinterpret_cast<const std::int8_t *>(ws.k_fp8);
  const auto *v_i8_t = reinterpret_cast<const std::int8_t *>(ws.v_fp8_t);

  if constexpr (!CAUSAL) {
    const int q_tiles_128 = (q_tokens + 127) / 128;
    if (kv_tokens <= 65536 && q_tiles_128 * num_heads * batch >= 80) {
      const dim3 grid(static_cast<unsigned>(q_tiles_128),
                      static_cast<unsigned>(num_heads),
                      static_cast<unsigned>(batch));
      constexpr auto fn_aligned =
          gated_sage_attention_br128_kernel<GATE, true, FUSED_Q_ROPE>;
      constexpr auto fn_unaligned =
          gated_sage_attention_br128_kernel<GATE, false, FUSED_Q_ROPE>;
      ensure_max_shared_carveout<fn_aligned>();
      ensure_max_shared_carveout<fn_unaligned>();
      if ((kv_tokens & 63) == 0) {
        fn_aligned<<<grid, 256, 0, stream>>>(
            q_bf16, k_i8, ws.k_sc, v_i8_t, v_sc, v_mean, gate_logits, out_bf16,
            q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
            rope_cos, rope_sin, norm_eps);
      } else {
        fn_unaligned<<<grid, 256, 0, stream>>>(
            q_bf16, k_i8, ws.k_sc, v_i8_t, v_sc, v_mean, gate_logits, out_bf16,
            q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
            rope_cos, rope_sin, norm_eps);
      }
      check_cuda(cudaPeekAtLastError(),
                 "Launch SM75 INT8 SageAttention (BR128)");
      return;
    }
  }

  const dim3 grid(static_cast<unsigned>((q_tokens + 63) / 64),
                  static_cast<unsigned>(num_heads),
                  static_cast<unsigned>(batch));
  constexpr auto fn_aligned =
      gated_sage_attention_d128_kernel<GATE, CAUSAL, true, FUSED_Q_ROPE>;
  constexpr auto fn_unaligned =
      gated_sage_attention_d128_kernel<GATE, CAUSAL, false, FUSED_Q_ROPE>;
  ensure_max_shared_carveout<fn_aligned>();
  ensure_max_shared_carveout<fn_unaligned>();
  if ((kv_tokens & 63) == 0) {
    fn_aligned<<<grid, 128, 0, stream>>>(
        q_bf16, k_i8, ws.k_sc, v_i8_t, v_sc, v_mean, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps);
  } else {
    fn_unaligned<<<grid, 128, 0, stream>>>(
        q_bf16, k_i8, ws.k_sc, v_i8_t, v_sc, v_mean, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps);
  }
  check_cuda(cudaPeekAtLastError(), "Launch SM75 INT8 SageAttention");
}

template <GateMode GATE, bool CAUSAL>
void launch_f16_fa2(const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
                    const __nv_bfloat16 *v_bf16,
                    const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
                    int batch, int q_tokens, int kv_tokens, int num_heads,
                    int num_kv_heads, cudaStream_t stream) {
  const int gqa_ratio = num_heads / num_kv_heads;
  const dim3 grid(static_cast<unsigned>((q_tokens + 63) / 64),
                  static_cast<unsigned>(num_heads),
                  static_cast<unsigned>(batch));
  constexpr auto fn = gated_flash_attention_d128_f16_kernel<GATE, CAUSAL>;
  ensure_max_shared_carveout<fn>();
  fn<<<grid, 128, 0, stream>>>(q_bf16, k_bf16, v_bf16, gate_logits, out_bf16,
                               q_tokens, kv_tokens, num_heads, num_kv_heads,
                               gqa_ratio);
  check_cuda(cudaPeekAtLastError(), "Launch SM75 FP16 FlashAttention-2");
}

struct Bf16AttentionKVCache {
  std::size_t layer_elems = 0;
  DeviceBuffer<__nv_bfloat16> k;
  DeviceBuffer<__nv_bfloat16> v;

  const __nv_bfloat16 *k_layer(int layer) const noexcept {
    return k.data() + static_cast<std::size_t>(layer) * layer_elems;
  }
  const __nv_bfloat16 *v_layer(int layer) const noexcept {
    return v.data() + static_cast<std::size_t>(layer) * layer_elems;
  }
  __nv_bfloat16 *k_layer_mut(int layer) noexcept {
    return k.data() + static_cast<std::size_t>(layer) * layer_elems;
  }
  __nv_bfloat16 *v_layer_mut(int layer) noexcept {
    return v.data() + static_cast<std::size_t>(layer) * layer_elems;
  }
};

__global__ void split_qkv_rmsnorm_rope_128_kernel(
    const __nv_bfloat16 *__restrict__ qkv_in,
    const __nv_bfloat16 *__restrict__ q_norm_w,
    const __nv_bfloat16 *__restrict__ k_norm_w,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out, int tokens, int num_heads, float eps) {
  constexpr int THREADS = 256;
  const int warp_id =
      (static_cast<int>(blockIdx.x) * (THREADS / 32)) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_heads = tokens * num_heads;
  if (warp_id >= total_heads) {
    return;
  }
  const int kind = static_cast<int>(blockIdx.y);
  if (kind == 0 && q_out == nullptr) {
    return;
  }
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

void split_qkv_rmsnorm_rope_128_local(
    cudaStream_t stream, const __nv_bfloat16 *qkv_in,
    const __nv_bfloat16 *q_norm_w, const __nv_bfloat16 *k_norm_w,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    float eps) {
  const int total_heads = tokens * num_heads;
  if (total_heads <= 0) {
    return;
  }
  constexpr int THREADS = 256;
  constexpr int WARPS_PER_CTA = THREADS / 32;
  const dim3 grid(
      static_cast<unsigned>((total_heads + WARPS_PER_CTA - 1) / WARPS_PER_CTA),
      3U);
  split_qkv_rmsnorm_rope_128_kernel<<<grid, THREADS, 0, stream>>>(
      qkv_in, q_norm_w, k_norm_w, rope_cos, rope_sin, q_out, k_out, v_out,
      tokens, num_heads, eps);
  check_cuda(cudaPeekAtLastError(),
             "Launch SM75 split_qkv_rmsnorm_rope_128_kernel");
}

struct Sm75QkvScratch {
  __nv_bfloat16 *q_buf = nullptr;
  __nv_bfloat16 *k_buf = nullptr;
  __nv_bfloat16 *v_buf = nullptr;
  AttentionWorkspace attn_ws{};
};

Sm75QkvScratch slice_qkv_scratch(void *scratch, int tokens, int kv_tokens,
                                 int num_heads) {
  auto *p = static_cast<std::byte *>(scratch);
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  const std::size_t q_b =
      align_up_256(static_cast<std::size_t>(tokens) * H * sizeof(__nv_bfloat16));
  const std::size_t kv_b = align_up_256(static_cast<std::size_t>(kv_tokens) *
                                        H * sizeof(__nv_bfloat16));
  const std::size_t k_fp8_b =
      align_up_256(AttentionWorkspace::k_fp8_bytes(1, kv_tokens, num_heads));
  const std::size_t k_sc_b =
      align_up_256(AttentionWorkspace::k_sc_bytes(1, kv_tokens, num_heads));
  const std::size_t v_fp8_b =
      align_up_256(AttentionWorkspace::v_fp8_t_bytes(1, kv_tokens, num_heads));

  Sm75QkvScratch s;
  s.q_buf = reinterpret_cast<__nv_bfloat16 *>(p);
  s.k_buf = reinterpret_cast<__nv_bfloat16 *>(p + q_b);
  s.v_buf = reinterpret_cast<__nv_bfloat16 *>(p + q_b + kv_b);
  std::byte *ws_p = p + q_b + 2U * kv_b;
  s.attn_ws = AttentionWorkspace{
      reinterpret_cast<std::uint8_t *>(ws_p),
      reinterpret_cast<float *>(ws_p + k_fp8_b),
      reinterpret_cast<std::uint8_t *>(ws_p + k_fp8_b + k_sc_b),
      reinterpret_cast<float *>(ws_p + k_fp8_b + k_sc_b + v_fp8_b)};
  return s;
}

} // namespace sm75

using namespace sm75;

template <>
void prequant_kv_fp8_arch<GpuArch::SM75>(
    const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const AttentionWorkspace &ws, int batch, int kv_tokens, int num_kv_heads,
    cudaStream_t stream) {
  const std::size_t bh = static_cast<std::size_t>(batch) *
                         static_cast<std::size_t>(num_kv_heads);
  float *v_sc = ws.v_sc;
  float *k_mean = ws.v_sc + bh * 128U;
  float *v_mean = ws.v_sc + 2U * bh * 128U;
  auto *k_i8 = reinterpret_cast<std::int8_t *>(ws.k_fp8);
  auto *v_i8_t = reinterpret_cast<std::int8_t *>(ws.v_fp8_t);

  float *partial_buf = reinterpret_cast<float *>(ws.k_fp8);
  compute_kv_stats_split_kernel<false><<<
      dim3(static_cast<unsigned>(num_kv_heads),
           static_cast<unsigned>(2 * KV_STATS_SPLIT_T),
           static_cast<unsigned>(batch)),
      256, 0, stream>>>(const_cast<__nv_bfloat16 *>(k_bf16), v_bf16, nullptr,
                        nullptr, nullptr, 0.0F, partial_buf, kv_tokens,
                        num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM75 SageAttention KV stats split");
  reduce_kv_stats_kernel<<<
      dim3(static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(batch)),
      128, 0, stream>>>(partial_buf, v_sc, k_mean, v_mean, kv_tokens,
                        num_kv_heads);
  check_cuda(cudaPeekAtLastError(),
             "Launch SM75 SageAttention KV stats reduce");

  const int num_kv_tiles = (kv_tokens + 63) / 64;
  prequant_kv_sage_kernel<<<
      dim3(static_cast<unsigned>(num_kv_tiles),
           static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(batch)),
      128, 0, stream>>>(k_bf16, v_bf16, v_sc, k_mean, v_mean, k_i8, ws.k_sc,
                        v_i8_t, kv_tokens, num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM75 SageAttention KV prequant");
}

template <>
std::size_t attention_v_sc_bytes_arch<GpuArch::SM75>(int batch,
                                                     int /*kv_tokens*/,
                                                     int num_kv_heads) {
  constexpr std::size_t SAGE_V_SC_VECS = 3U;
  return SAGE_V_SC_VECS * static_cast<std::size_t>(batch) *
         static_cast<std::size_t>(num_kv_heads) * 128U * sizeof(float);
}

template <>
void flash_attention_d128_arch<GpuArch::SM75>(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (causal && gate_mode != GateMode::NONE) {
    throw std::invalid_argument(
        "SM 75 FlashAttention-2 does not support causal + gated attention.");
  }

  if (!prequantized_kv && kv_tokens < SAGE_MIN_KV_TOKENS) {
    if (causal) {
      launch_f16_fa2<GateMode::NONE, true>(q_bf16, k_bf16, v_bf16, gate_logits,
                                           out_bf16, batch, q_tokens, kv_tokens,
                                           num_heads, num_kv_heads, stream);
    } else if (gate_mode == GateMode::PER_ELEMENT) {
      launch_f16_fa2<GateMode::PER_ELEMENT, false>(
          q_bf16, k_bf16, v_bf16, gate_logits, out_bf16, batch, q_tokens,
          kv_tokens, num_heads, num_kv_heads, stream);
    } else {
      launch_f16_fa2<GateMode::NONE, false>(
          q_bf16, k_bf16, v_bf16, gate_logits, out_bf16, batch, q_tokens,
          kv_tokens, num_heads, num_kv_heads, stream);
    }
    return;
  }

  if (!prequantized_kv) {
    prequant_kv_fp8_arch<GpuArch::SM75>(k_bf16, v_bf16, ws, batch, kv_tokens,
                                        num_kv_heads, stream);
  }

  if (causal) {
    launch_sage<GateMode::NONE, true>(q_bf16, gate_logits, out_bf16, ws, batch,
                                      q_tokens, kv_tokens, num_heads,
                                      num_kv_heads, stream);
  } else if (gate_mode == GateMode::PER_ELEMENT) {
    launch_sage<GateMode::PER_ELEMENT, false>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  } else {
    launch_sage<GateMode::NONE, false>(q_bf16, gate_logits, out_bf16, ws, batch,
                                       q_tokens, kv_tokens, num_heads,
                                       num_kv_heads, stream);
  }
}

template <>
void flash_attention_d128_qk_rope_arch<GpuArch::SM75>(
    __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    RopeLayout rope_layout, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, cudaStream_t stream) {
  if (!causal && kv_tokens >= SAGE_MIN_KV_TOKENS &&
      rope_layout == RopeLayout::INTERLEAVED) {
    const std::size_t bh = static_cast<std::size_t>(batch) *
                           static_cast<std::size_t>(num_kv_heads);
    float *v_sc = ws.v_sc;
    float *k_mean = ws.v_sc + bh * 128U;
    float *v_mean = ws.v_sc + 2U * bh * 128U;
    auto *k_i8 = reinterpret_cast<std::int8_t *>(ws.k_fp8);
    auto *v_i8_t = reinterpret_cast<std::int8_t *>(ws.v_fp8_t);

    float *partial_buf = reinterpret_cast<float *>(ws.k_fp8);
    compute_kv_stats_split_kernel<true><<<
        dim3(static_cast<unsigned>(num_kv_heads),
             static_cast<unsigned>(2 * KV_STATS_SPLIT_T),
             static_cast<unsigned>(batch)),
        256, 0, stream>>>(k_bf16, v_bf16, k_norm, rope_cos, rope_sin, norm_eps,
                          partial_buf, kv_tokens, num_kv_heads);
    check_cuda(cudaPeekAtLastError(),
               "Launch SM75 SageAttention fused K-RoPE KV stats split");
    reduce_kv_stats_kernel<<<
        dim3(static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(batch)),
        128, 0, stream>>>(partial_buf, v_sc, k_mean, v_mean, kv_tokens,
                          num_kv_heads);
    check_cuda(cudaPeekAtLastError(),
               "Launch SM75 SageAttention fused K-RoPE KV stats reduce");

    const int num_kv_tiles = (kv_tokens + 63) / 64;
    prequant_kv_sage_kernel<<<
        dim3(static_cast<unsigned>(num_kv_tiles),
             static_cast<unsigned>(num_kv_heads), static_cast<unsigned>(batch)),
        128, 0, stream>>>(k_bf16, v_bf16, v_sc, k_mean, v_mean, k_i8, ws.k_sc,
                          v_i8_t, kv_tokens, num_kv_heads);
    check_cuda(cudaPeekAtLastError(), "Launch SM75 SageAttention KV prequant");

    if (gate_mode == GateMode::PER_ELEMENT) {
      launch_sage<GateMode::PER_ELEMENT, false, true>(
          q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
          num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin,
          norm_eps);
    } else {
      launch_sage<GateMode::NONE, false, true>(
          q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
          num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin,
          norm_eps);
    }
    return;
  }

  per_head_rmsnorm_rope_inplace(stream, q_bf16, q_norm, rope_cos, rope_sin,
                                q_tokens, num_heads, 128, norm_eps,
                                rope_layout);
  per_head_rmsnorm_rope_inplace(stream, k_bf16, k_norm, rope_cos, rope_sin,
                                kv_tokens, num_kv_heads, 128, norm_eps,
                                rope_layout);
  flash_attention_d128_arch<GpuArch::SM75>(
      q_bf16, k_bf16, v_bf16, gate_logits, out_bf16, ws, batch, q_tokens,
      kv_tokens, num_heads, num_kv_heads, gate_mode, causal,
      /*prequantized_kv=*/false, stream);
}

template <>
AttentionKVCache allocate_attention_kv_cache_arch<GpuArch::SM75>(
    DeviceId device, int num_layers, int kv_tokens, int num_kv_heads) {
  auto impl = std::make_unique<Bf16AttentionKVCache>();
  impl->layer_elems = static_cast<std::size_t>(kv_tokens) *
                      static_cast<std::size_t>(num_kv_heads) * 128U;
  const std::size_t total =
      static_cast<std::size_t>(num_layers) * impl->layer_elems;
  impl->k = DeviceBuffer<__nv_bfloat16>(device, total);
  impl->v = DeviceBuffer<__nv_bfloat16>(device, total);
  const std::size_t bytes = impl->k.bytes() + impl->v.bytes();
  return AttentionKVCache::make(std::move(impl), num_layers, kv_tokens,
                                num_kv_heads, bytes);
}

template <>
std::size_t flash_attention_d128_qkv_scratch_bytes_arch<GpuArch::SM75>(
    int max_tokens, int max_ref_tokens, int num_heads) {
  const int max_kv = max_tokens + max_ref_tokens;
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  const std::size_t q_b = align_up_256(static_cast<std::size_t>(max_tokens) *
                                       H * sizeof(__nv_bfloat16));
  const std::size_t kv_b = align_up_256(static_cast<std::size_t>(max_kv) * H *
                                        sizeof(__nv_bfloat16));
  const std::size_t ws_b =
      align_up_256(AttentionWorkspace::k_fp8_bytes(1, max_kv, num_heads)) +
      align_up_256(AttentionWorkspace::k_sc_bytes(1, max_kv, num_heads)) +
      align_up_256(AttentionWorkspace::v_fp8_t_bytes(1, max_kv, num_heads)) +
      align_up_256(
          attention_v_sc_bytes_arch<GpuArch::SM75>(1, max_kv, num_heads));
  return q_b + 2U * kv_b + ws_b;
}

template <>
void cache_qkv_attention_layer_d128_arch<GpuArch::SM75>(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout /*rope_layout*/, AttentionKVCache &cache,
    int layer, __nv_bfloat16 *self_attn_out, void *scratch, int tokens,
    int num_heads, cudaStream_t stream) {
  auto *impl = static_cast<Bf16AttentionKVCache *>(cache.payload_mut());
  const Sm75QkvScratch sc = slice_qkv_scratch(scratch, tokens, tokens, num_heads);
  split_qkv_rmsnorm_rope_128_local(
      stream, qkv_bf16, q_norm, k_norm, rope_cos, rope_sin,
      (self_attn_out != nullptr) ? sc.q_buf : nullptr, impl->k_layer_mut(layer),
      impl->v_layer_mut(layer), tokens, num_heads, norm_eps);
  if (self_attn_out != nullptr) {
    flash_attention_d128_arch<GpuArch::SM75>(
        sc.q_buf, impl->k_layer(layer), impl->v_layer(layer), nullptr,
        self_attn_out, sc.attn_ws, 1, tokens, tokens, num_heads, num_heads,
        GateMode::NONE, /*causal=*/false, /*prequantized_kv=*/false, stream);
  }
}

template <>
void flash_attention_d128_qkv_arch<GpuArch::SM75>(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout /*rope_layout*/, __nv_bfloat16 *out_bf16,
    void *scratch, const AttentionKVCache *ref_cache, int ref_layer, int tokens,
    int num_heads, cudaStream_t stream) {
  const int ref_tokens =
      (ref_cache != nullptr && !ref_cache->empty()) ? ref_cache->kv_tokens() : 0;
  const int kv_tokens = tokens + ref_tokens;
  const Sm75QkvScratch sc =
      slice_qkv_scratch(scratch, tokens, kv_tokens, num_heads);
  split_qkv_rmsnorm_rope_128_local(stream, qkv_bf16, q_norm, k_norm, rope_cos,
                                   rope_sin, sc.q_buf, sc.k_buf, sc.v_buf,
                                   tokens, num_heads, norm_eps);
  if (ref_tokens > 0) {
    const auto *impl =
        static_cast<const Bf16AttentionKVCache *>(ref_cache->payload());
    const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
    const std::size_t ref_bytes =
        static_cast<std::size_t>(ref_tokens) * H * sizeof(__nv_bfloat16);
    check_cuda(
        cudaMemcpyAsync(sc.k_buf + static_cast<std::size_t>(tokens) * H,
                        impl->k_layer(ref_layer), ref_bytes,
                        cudaMemcpyDeviceToDevice, stream),
        "Append SM75 ref KV cache K");
    check_cuda(
        cudaMemcpyAsync(sc.v_buf + static_cast<std::size_t>(tokens) * H,
                        impl->v_layer(ref_layer), ref_bytes,
                        cudaMemcpyDeviceToDevice, stream),
        "Append SM75 ref KV cache V");
  }
  flash_attention_d128_arch<GpuArch::SM75>(
      sc.q_buf, sc.k_buf, sc.v_buf, nullptr, out_bf16, sc.attn_ws, 1, tokens,
      kv_tokens, num_heads, num_heads, GateMode::NONE, /*causal=*/false,
      /*prequantized_kv=*/false, stream);
}

} // namespace mdit::gpu
