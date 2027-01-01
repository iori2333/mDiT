#include "cuda/arch/sm120/mma.cuh"
#include "cuda/attention.hpp"
#include "cuda/autotune.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace mdit::gpu {
namespace sm120 {

constexpr float LOG2_E = 1.4426950408889634F;
constexpr float QK_FP8_RANGE = 8.0F;
constexpr float LOG2_P_SCALE = 4.0F; // P_FP8_SCALE = 16.0F (2^4) folded into -m
// Per-head V_FP8_RANGE = 16.0F guarantees |P_tile @ V_tile| <= 64*16*16 = 16384
// << 65504 (overflow-free FP16 per-tile MMA accumulation before FP32 promotion).
constexpr float V_FP8_RANGE = 16.0F;

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0F / (1.0F + __expf(-x));
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float *addr, float val) {
  atomicMax(reinterpret_cast<unsigned int *>(addr), __float_as_uint(val));
}

__device__ __forceinline__ std::uint16_t f2_to_e4m3x2(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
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
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM120 FA2 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM120 max shared memory carveout for FA2");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// 1a. Compute per-KV-head per-channel V_sc[batch * num_kv_heads, 128].
//     256 threads/CTA: 16 threads x uint4 (8 BF16s) across D=128, 16 token
//     lanes per CTA over contiguous token chunks + BF16x2 vector max.
// ============================================================================
__global__ void reduce_v_head_scale_kernel(
    const __nv_bfloat16 *__restrict__ V, float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads, std::size_t row_stride) {
  constexpr int D = 128;
  __shared__ alignas(16) uint4 s_max[16][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int tok_lane = tid >> 4; // 0..15
  const int d_chunk = tid & 15;  // 0..15 (each covers 8 BF16 = 16 B)
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t batch_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * row_stride;
  const std::size_t batch_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;

  const int num_blocks = static_cast<int>(gridDim.x);
  const int chunk_tokens = (kv_tokens + num_blocks - 1) / num_blocks;
  const int t_start = static_cast<int>(blockIdx.x) * chunk_tokens;
  const int t_end = min(kv_tokens, t_start + chunk_tokens);

  const __nv_bfloat162 zero2 = __float2bfloat162_rn(0.0F);
  __nv_bfloat162 mx0 = zero2, mx1 = zero2, mx2 = zero2, mx3 = zero2;

  const __nv_bfloat16 *v_base = V + batch_off + head_off + d_chunk * 8;
  for (int tok = t_start + tok_lane; tok < t_end; tok += 16) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(
        v_base + static_cast<std::size_t>(tok) * row_stride);
    mx0 = __hmax2(mx0, __habs2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x)));
    mx1 = __hmax2(mx1, __habs2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y)));
    mx2 = __hmax2(mx2, __habs2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.z)));
    mx3 = __hmax2(mx3, __habs2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.w)));
  }

  uint4 packed_mx;
  packed_mx.x = *reinterpret_cast<const std::uint32_t *>(&mx0);
  packed_mx.y = *reinterpret_cast<const std::uint32_t *>(&mx1);
  packed_mx.z = *reinterpret_cast<const std::uint32_t *>(&mx2);
  packed_mx.w = *reinterpret_cast<const std::uint32_t *>(&mx3);
  s_max[tok_lane][d_chunk] = packed_mx;
  __syncthreads();

  if (tid < D) {
    const auto *s_bf16 = reinterpret_cast<const __nv_bfloat16 *>(s_max);
    float amax = 0.0F;
#pragma unroll
    for (int lane_i = 0; lane_i < 16; ++lane_i) {
      amax = fmaxf(amax, __bfloat162float(s_bf16[lane_i * D + tid]));
    }
    const float vsc = fmaxf(amax, 1.0e-8F) * (1.0F / V_FP8_RANGE);
    atomic_max_nonneg_f32(&V_sc[batch_head * D + tid], vsc);
  }
}

// ============================================================================
// 1b. Pre-quantize K (optional, per-KV-tile scalar scale) and V (per-head
//     per-channel scale V_sc already computed by reduce_v_head_scale).
//     100% coalesced uint4 loads -> 8.25 KiB padded SMEM staging -> 4x4 prmt
//     + 4-lane warp shuffle transpose -> 100% coalesced uint4 stores.
// ============================================================================
template <bool DO_K>
__global__ void prequant_kv_fp8_kernel(
    const __nv_bfloat16 *__restrict__ K, const __nv_bfloat16 *__restrict__ V,
    std::uint8_t *__restrict__ K_fp8, float *__restrict__ K_sc,
    std::uint8_t *__restrict__ V_fp8_t, const float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads) {
  constexpr int BC = 64;
  constexpr int D = 128;
  __shared__ float warp_max[4];
  __shared__ std::uint32_t s_vq[BC][33]; // 8.25 KiB padded FP8 staging (0 conflicts)

  const int kv_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const int kv_base = kv_tile * BC;
  const int num_kv_tiles = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);

  const std::size_t hidden_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t batch_bf16_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * hidden_stride;
  const std::size_t batch_head_idx =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;

  if constexpr (DO_K) {
    const int r = tid >> 1;
    const int half = tid & 1;
    const int g_kv = kv_base + r;
    const std::size_t dst_row =
        batch_head_idx * (static_cast<std::size_t>(num_kv_tiles) * BC) +
        static_cast<std::size_t>(kv_base + r);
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
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw[i].w));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)),
                                 fmaxf(fabsf(f1.x), fabsf(f1.y))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)),
                                 fmaxf(fabsf(f3.x), fabsf(f3.y))));
      }
    }
    // Two lanes per row, four warps per tile. Publish only warp maxima:
    // reusing the row slots let warp 1 overwrite row 1 before warp 0 read it.
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
    }
    if ((tid & 31) == 0) {
      warp_max[tid >> 5] = amax;
    }
    __syncthreads();
    const float tile_max = fmaxf(fmaxf(warp_max[0], warp_max[1]),
                                 fmaxf(warp_max[2], warp_max[3]));
    const float k_sc = fmaxf(tile_max, 1.0e-8F) * (1.0F / QK_FP8_RANGE);
    const float inv_k = 1.0F / k_sc;
    if (tid == 0) {
      K_sc[batch_head_idx * num_kv_tiles + kv_tile] = k_sc;
    }
    uint4 *dst = reinterpret_cast<uint4 *>(K_fp8 + dst_row * D) + half * 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint4 out_v = make_uint4(0U, 0U, 0U, 0U);
      if (g_kv < kv_tokens) {
        const uint4 r0 = raw[c * 2 + 0];
        const uint4 r1 = raw[c * 2 + 1];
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
        out_v.x = static_cast<std::uint32_t>(
                      f2_to_e4m3x2(a0.x * inv_k, a0.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2(a1.x * inv_k, a1.y * inv_k))
                   << 16);
        out_v.y = static_cast<std::uint32_t>(
                      f2_to_e4m3x2(a2.x * inv_k, a2.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2(a3.x * inv_k, a3.y * inv_k))
                   << 16);
        out_v.z = static_cast<std::uint32_t>(
                      f2_to_e4m3x2(b0.x * inv_k, b0.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2(b1.x * inv_k, b1.y * inv_k))
                   << 16);
        out_v.w = static_cast<std::uint32_t>(
                      f2_to_e4m3x2(b2.x * inv_k, b2.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2(b3.x * inv_k, b3.y * inv_k))
                   << 16);
      }
      dst[c] = out_v;
    }
  }

  // Coalesced uint4 load of V [64, 128] -> quantize FP8 into padded SMEM ->
  // 4-lane warp-shuffle byte transpose -> 100% coalesced uint4 store to V_fp8_t.
  {
    const int d_chunk = tid & 15; // 0..15 -> 8 channels each
    const int r_lane = tid >> 4;  // 0..7  -> 8 rows in parallel
    const float *v_sc_ptr = V_sc + batch_head_idx * D + d_chunk * 8;
    const float4 sc0 = *reinterpret_cast<const float4 *>(v_sc_ptr + 0);
    const float4 sc1 = *reinterpret_cast<const float4 *>(v_sc_ptr + 4);
    const float inv0 = 1.0F / fmaxf(sc0.x, 1.0e-8F);
    const float inv1 = 1.0F / fmaxf(sc0.y, 1.0e-8F);
    const float inv2 = 1.0F / fmaxf(sc0.z, 1.0e-8F);
    const float inv3 = 1.0F / fmaxf(sc0.w, 1.0e-8F);
    const float inv4 = 1.0F / fmaxf(sc1.x, 1.0e-8F);
    const float inv5 = 1.0F / fmaxf(sc1.y, 1.0e-8F);
    const float inv6 = 1.0F / fmaxf(sc1.z, 1.0e-8F);
    const float inv7 = 1.0F / fmaxf(sc1.w, 1.0e-8F);

    const __nv_bfloat16 *v_base_p = V + batch_bf16_off + head_off + d_chunk * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r_lane + it * 8;
      const int g_kv = kv_base + r;
      std::uint32_t q_lo = 0U;
      std::uint32_t q_hi = 0U;
      if (g_kv < kv_tokens) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(
            v_base_p + static_cast<std::size_t>(g_kv) * hidden_stride);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
        q_lo = static_cast<std::uint32_t>(
                   f2_to_e4m3x2(f0.x * inv0, f0.y * inv1)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2(f1.x * inv2, f1.y * inv3))
                << 16);
        q_hi = static_cast<std::uint32_t>(
                   f2_to_e4m3x2(f2.x * inv4, f2.y * inv5)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2(f3.x * inv6, f3.y * inv7))
                << 16);
      }
      s_vq[r][d_chunk * 2 + 0] = q_lo;
      s_vq[r][d_chunk * 2 + 1] = q_hi;
    }
    __syncthreads();

    const std::size_t tile_idx = batch_head_idx * num_kv_tiles + kv_tile;
    uint4 *v_dst = reinterpret_cast<uint4 *>(V_fp8_t + tile_idx * (D * BC));
    const int d_grp_local = tid >> 4; // 0..7
    const int sub_d = (tid >> 2) & 3; // 0..3
    const int w = tid & 3;            // 0..3
    const int r_base = w * 16 + sub_d * 2;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      const int d_word = pass * 8 + d_grp_local;
      const std::uint32_t w0 = s_vq[r_base + 0][d_word];
      const std::uint32_t w1 = s_vq[r_base + 1][d_word];
      const std::uint32_t w2 = s_vq[r_base + 8][d_word];
      const std::uint32_t w3 = s_vq[r_base + 9][d_word];

      const std::uint32_t p01_lo = __byte_perm(w0, w1, 0x5140U);
      const std::uint32_t p01_hi = __byte_perm(w0, w1, 0x7362U);
      const std::uint32_t p23_lo = __byte_perm(w2, w3, 0x5140U);
      const std::uint32_t p23_hi = __byte_perm(w2, w3, 0x7362U);
      std::uint32_t t[4];
      t[0] = __byte_perm(p01_lo, p23_lo, 0x5410U);
      t[1] = __byte_perm(p01_lo, p23_lo, 0x7632U);
      t[2] = __byte_perm(p01_hi, p23_hi, 0x5410U);
      t[3] = __byte_perm(p01_hi, p23_hi, 0x7632U);

      const std::uint32_t v0 = t[sub_d];
      const std::uint32_t v1 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 1], 4);
      const std::uint32_t v2 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 2], 8);
      const std::uint32_t v3 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 3], 12);

      uint4 out_v;
      out_v.x = (sub_d == 0) ? v0 : (sub_d == 1) ? v1 : (sub_d == 2) ? v2 : v3;
      out_v.y = (sub_d == 0) ? v1 : (sub_d == 1) ? v0 : (sub_d == 2) ? v3 : v2;
      out_v.z = (sub_d == 0) ? v2 : (sub_d == 1) ? v3 : (sub_d == 2) ? v0 : v1;
      out_v.w = (sub_d == 0) ? v3 : (sub_d == 1) ? v2 : (sub_d == 2) ? v1 : v0;
      v_dst[pass * 128 + tid] = out_v;
    }
  }
}

// ============================================================================
// 1c. Fused packed-QKV Split-Half K RMSNorm + RoPE -> K_fp8/K_sc +
//     V -> transposed V_fp8_t directly from strided qkv_bf16[tokens, 3*H].
// ============================================================================
__global__ void prequant_qkv_split_half_fp8_kernel(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ k_norm,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    float norm_eps, std::uint8_t *__restrict__ K_fp8, float *__restrict__ K_sc,
    std::uint8_t *__restrict__ V_fp8_t, const float *__restrict__ V_sc,
    int tokens, int num_heads) {
  constexpr int BC = 64;
  constexpr int D = 128;
  __shared__ float s_k_max[8];
  __shared__ std::uint32_t s_vq[BC][33];

  const int kv_tile = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int kv_base = kv_tile * BC;
  const int num_kv_tiles = static_cast<int>(gridDim.x);
  const int tid = static_cast<int>(threadIdx.x);

  const std::size_t H = static_cast<std::size_t>(num_heads) * D;
  const std::size_t row_stride = 3U * H;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t tile_idx =
      static_cast<std::size_t>(head) * num_kv_tiles + kv_tile;

  // Phase 1: K per-head RMSNorm + Split-Half RoPE -> tile FP8 (pure registers)
  {
    const int hw = tid >> 4;
    const int sl = tid & 15;
    const unsigned half_mask = ((tid & 31) < 16) ? 0x0000FFFFU : 0xFFFF0000U;
    const uint2 wn_lo = *reinterpret_cast<const uint2 *>(k_norm + sl * 4);
    const uint2 wn_hi = *reinterpret_cast<const uint2 *>(k_norm + 64 + sl * 4);
    const float2 wl0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&wn_lo.x));
    const float2 wl1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&wn_lo.y));
    const float2 wh0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&wn_hi.x));
    const float2 wh1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&wn_hi.y));

    float ka[4][4];
    float kb[4][4];
    float local_max = 0.0F;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tok = kv_base + hw * 4 + i;
      if (tok < tokens) {
        const __nv_bfloat16 *k_ptr =
            qkv + static_cast<std::size_t>(tok) * row_stride + H + head_off;
        const uint2 a_raw = *reinterpret_cast<const uint2 *>(k_ptr + sl * 4);
        const uint2 b_raw =
            *reinterpret_cast<const uint2 *>(k_ptr + 64 + sl * 4);
        const float2 fa0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&a_raw.x));
        const float2 fa1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&a_raw.y));
        const float2 fb0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&b_raw.x));
        const float2 fb1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&b_raw.y));

        float sq = fa0.x * fa0.x + fa0.y * fa0.y + fa1.x * fa1.x +
                   fa1.y * fa1.y + fb0.x * fb0.x + fb0.y * fb0.y +
                   fb1.x * fb1.x + fb1.y * fb1.y;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(half_mask, sq, off, 16);
        }
        const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + norm_eps);
        const float a0 = fa0.x * inv_rms * wl0.x;
        const float a1 = fa0.y * inv_rms * wl0.y;
        const float a2 = fa1.x * inv_rms * wl1.x;
        const float a3 = fa1.y * inv_rms * wl1.y;
        const float b0 = fb0.x * inv_rms * wh0.x;
        const float b1 = fb0.y * inv_rms * wh0.y;
        const float b2 = fb1.x * inv_rms * wh1.x;
        const float b3 = fb1.y * inv_rms * wh1.y;

        const std::size_t r_off =
            static_cast<std::size_t>(tok) * 64U + sl * 4;
        const float4 cs = *reinterpret_cast<const float4 *>(rope_cos + r_off);
        const float4 sn = *reinterpret_cast<const float4 *>(rope_sin + r_off);

        ka[i][0] = a0 * cs.x - b0 * sn.x;
        kb[i][0] = b0 * cs.x + a0 * sn.x;
        ka[i][1] = a1 * cs.y - b1 * sn.y;
        kb[i][1] = b1 * cs.y + a1 * sn.y;
        ka[i][2] = a2 * cs.z - b2 * sn.z;
        kb[i][2] = b2 * cs.z + a2 * sn.z;
        ka[i][3] = a3 * cs.w - b3 * sn.w;
        kb[i][3] = b3 * cs.w + a3 * sn.w;

        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(ka[i][0]), fabsf(ka[i][1])),
                                           fmaxf(fabsf(ka[i][2]), fabsf(ka[i][3]))));
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(kb[i][0]), fabsf(kb[i][1])),
                                           fmaxf(fabsf(kb[i][2]), fabsf(kb[i][3]))));
      } else {
        ka[i][0] = ka[i][1] = ka[i][2] = ka[i][3] = 0.0F;
        kb[i][0] = kb[i][1] = kb[i][2] = kb[i][3] = 0.0F;
      }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFU, local_max, off));
    }
    if ((tid & 31) == 0) {
      s_k_max[tid >> 5] = local_max;
    }
    __syncthreads();

    float tile_max = s_k_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      tile_max = fmaxf(tile_max, s_k_max[w]);
    }
    const float k_sc = fmaxf(tile_max, 1.0e-8F) * (1.0F / QK_FP8_RANGE);
    const float inv_k = 1.0F / k_sc;
    if (tid == 0) {
      K_sc[tile_idx] = k_sc;
    }

    std::uint8_t *k_tile_dst = K_fp8 + tile_idx * (BC * D);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = hw * 4 + i;
      auto *dst_row = reinterpret_cast<std::uint32_t *>(
          k_tile_dst + static_cast<std::size_t>(r) * D);
      dst_row[sl] =
          static_cast<std::uint32_t>(
              f2_to_e4m3x2(ka[i][0] * inv_k, ka[i][1] * inv_k)) |
          (static_cast<std::uint32_t>(
               f2_to_e4m3x2(ka[i][2] * inv_k, ka[i][3] * inv_k))
           << 16);
      dst_row[16 + sl] =
          static_cast<std::uint32_t>(
              f2_to_e4m3x2(kb[i][0] * inv_k, kb[i][1] * inv_k)) |
          (static_cast<std::uint32_t>(
               f2_to_e4m3x2(kb[i][2] * inv_k, kb[i][3] * inv_k))
           << 16);
    }
  }

  // Phase 2: V from qkv + 2*H -> padded SMEM -> coalesced transposed V_fp8_t
  {
    const int d_chunk = tid & 15;
    const int r_lane = tid >> 4;
    const float *v_sc_ptr =
        V_sc + static_cast<std::size_t>(head) * D + d_chunk * 8;
    const float4 sc0 = *reinterpret_cast<const float4 *>(v_sc_ptr + 0);
    const float4 sc1 = *reinterpret_cast<const float4 *>(v_sc_ptr + 4);
    const float inv0 = 1.0F / fmaxf(sc0.x, 1.0e-8F);
    const float inv1 = 1.0F / fmaxf(sc0.y, 1.0e-8F);
    const float inv2 = 1.0F / fmaxf(sc0.z, 1.0e-8F);
    const float inv3 = 1.0F / fmaxf(sc0.w, 1.0e-8F);
    const float inv4 = 1.0F / fmaxf(sc1.x, 1.0e-8F);
    const float inv5 = 1.0F / fmaxf(sc1.y, 1.0e-8F);
    const float inv6 = 1.0F / fmaxf(sc1.z, 1.0e-8F);
    const float inv7 = 1.0F / fmaxf(sc1.w, 1.0e-8F);

    const __nv_bfloat16 *v_base_p = qkv + 2U * H + head_off + d_chunk * 8;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = r_lane + it * 16;
      const int g_kv = kv_base + r;
      std::uint32_t q_lo = 0U;
      std::uint32_t q_hi = 0U;
      if (g_kv < tokens) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(
            v_base_p + static_cast<std::size_t>(g_kv) * row_stride);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        const float2 f2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
        const float2 f3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
        q_lo = static_cast<std::uint32_t>(
                   f2_to_e4m3x2(f0.x * inv0, f0.y * inv1)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2(f1.x * inv2, f1.y * inv3))
                << 16);
        q_hi = static_cast<std::uint32_t>(
                   f2_to_e4m3x2(f2.x * inv4, f2.y * inv5)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2(f3.x * inv6, f3.y * inv7))
                << 16);
      }
      s_vq[r][d_chunk * 2 + 0] = q_lo;
      s_vq[r][d_chunk * 2 + 1] = q_hi;
    }
    __syncthreads();

    uint4 *v_dst = reinterpret_cast<uint4 *>(V_fp8_t + tile_idx * (D * BC));
    const int d_grp_local = tid >> 4;
    const int sub_d = (tid >> 2) & 3;
    const int w = tid & 3;
    const int r_base = w * 16 + sub_d * 2;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int d_word = pass * 16 + d_grp_local;
      const std::uint32_t w0 = s_vq[r_base + 0][d_word];
      const std::uint32_t w1 = s_vq[r_base + 1][d_word];
      const std::uint32_t w2 = s_vq[r_base + 8][d_word];
      const std::uint32_t w3 = s_vq[r_base + 9][d_word];

      const std::uint32_t p01_lo = __byte_perm(w0, w1, 0x5140U);
      const std::uint32_t p01_hi = __byte_perm(w0, w1, 0x7362U);
      const std::uint32_t p23_lo = __byte_perm(w2, w3, 0x5140U);
      const std::uint32_t p23_hi = __byte_perm(w2, w3, 0x7362U);
      std::uint32_t t[4];
      t[0] = __byte_perm(p01_lo, p23_lo, 0x5410U);
      t[1] = __byte_perm(p01_lo, p23_lo, 0x7632U);
      t[2] = __byte_perm(p01_hi, p23_hi, 0x5410U);
      t[3] = __byte_perm(p01_hi, p23_hi, 0x7632U);

      const std::uint32_t v0 = t[sub_d];
      const std::uint32_t v1 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 1], 4);
      const std::uint32_t v2 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 2], 8);
      const std::uint32_t v3 =
          __shfl_xor_sync(0xFFFFFFFFU, t[sub_d ^ 3], 12);

      uint4 out_v;
      out_v.x = (sub_d == 0) ? v0 : (sub_d == 1) ? v1 : (sub_d == 2) ? v2 : v3;
      out_v.y = (sub_d == 0) ? v1 : (sub_d == 1) ? v0 : (sub_d == 2) ? v3 : v2;
      out_v.z = (sub_d == 0) ? v2 : (sub_d == 1) ? v3 : (sub_d == 2) ? v0 : v1;
      out_v.w = (sub_d == 0) ? v3 : (sub_d == 1) ? v2 : (sub_d == 2) ? v1 : v0;
      v_dst[pass * 256 + tid] = out_v;
    }
  }
}

// ============================================================================
// 2. SM120 FP8->FP16 TC GQA + Gated + Causal FlashAttention-2
//    - Q_ROPE_MODE: 0=NONE, 1=INTERLEAVED, 2=SPLIT_HALF directly from 3*H qkv.
//    - HAS_REF_KV: streams pre-quantized FP8 reference KV tiles before current
//      KV tiles with an overflow-free (0 < ref_V_sc / cur_V_sc <= 1) bridge.
// ============================================================================
template <GateMode GATE, bool CAUSAL, bool KV_ALIGNED, int Q_ROPE_MODE = 0,
          bool HAS_REF_KV = false>
__global__ __launch_bounds__(256, 2) void flash_attention_fp8_d128_kernel(
    const __nv_bfloat16 *__restrict__ Q, const std::uint8_t *__restrict__ K_fp8,
    const float *__restrict__ K_sc, const std::uint8_t *__restrict__ V_fp8_t,
    const float *__restrict__ V_sc,
    const __nv_bfloat16 *__restrict__ gate_logits,
    __nv_bfloat16 *__restrict__ O, int q_tokens, int kv_tokens, int num_heads,
    int num_kv_heads, int gqa_ratio,
    const __nv_bfloat16 *__restrict__ q_norm = nullptr,
    const float *__restrict__ rope_cos = nullptr,
    const float *__restrict__ rope_sin = nullptr, float norm_eps = 1.0e-6F,
    const std::uint8_t *__restrict__ ref_K_fp8 = nullptr,
    const float *__restrict__ ref_K_sc = nullptr,
    const std::uint8_t *__restrict__ ref_V_fp8_t = nullptr,
    const float *__restrict__ ref_V_sc = nullptr, int ref_tokens = 0) {
  constexpr int BR = 128;
  constexpr int BC = 64;
  constexpr int D = 128;
  constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845F * LOG2_E;

  // Exactly 32.01 KiB SMEM when !HAS_REF_KV (33,800 B -> 3 CTAs/SM <= 102.4 KiB);
  // +36 B SegDesc when HAS_REF_KV (33,836 B -> 3 CTAs/SM = 101,508 B <= 102.4 KiB).
  __shared__ alignas(16) uint4 sK[2][BC][8]; // reused as [128][8] for Q prolog
  __shared__ alignas(16) uint4 sV[2][D][4];  // reused as sQ_sc[128] in prolog
  __shared__ float s_k_tile_scale[2];
  struct SegDesc {
    const std::uint8_t *k_fp8;
    const float *k_sc;
    const std::uint8_t *v_fp8_t;
    int head_tile_base;
    int tokens;
    int active_tiles;
  };
  __shared__ std::conditional_t<HAS_REF_KV, SegDesc, std::uint32_t> s_seg;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  // Prolog: quantize 128 Q rows (with optional fused RMSNorm + RoPE) into sK
  // and hoist Q scales into registers.
  float q_sc0_eff = 0.0F;
  float q_sc1_eff = 0.0F;
  {
    const int q_block_row = static_cast<int>(blockIdx.x) * BR;
    const int head = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
    const std::size_t q_row_stride =
        (Q_ROPE_MODE == 2) ? (3U * hidden_stride) : hidden_stride;
    const std::size_t head_off = static_cast<std::size_t>(head) * D;
    const std::size_t q_batch_off =
        static_cast<std::size_t>(batch_idx) * q_tokens * q_row_stride;
    auto *sQ_flat = reinterpret_cast<uint4(*)[8]>(sK);
    auto *sQ_sc = reinterpret_cast<float *>(sV);
    const int warp_q_row = warp * 16;
    float qn0 = 1.0F, qn1 = 1.0F, qn2 = 1.0F, qn3 = 1.0F;
    if constexpr (Q_ROPE_MODE != 0) {
      const uint2 qw_raw = *reinterpret_cast<const uint2 *>(q_norm + lane * 4);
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
            Q + q_batch_off +
            static_cast<std::size_t>(g_row) * q_row_stride + head_off +
            lane * 4);
        const float2 f0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
        const float2 f1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
        vals[0] = f0.x;
        vals[1] = f0.y;
        vals[2] = f1.x;
        vals[3] = f1.y;
        if constexpr (Q_ROPE_MODE != 0) {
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
          if constexpr (Q_ROPE_MODE == 1) {
            const std::size_t r_off =
                static_cast<std::size_t>(g_row) * 64U + lane * 2;
            const float2 cs0 =
                *reinterpret_cast<const float2 *>(rope_cos + r_off);
            const float2 sn0 =
                *reinterpret_cast<const float2 *>(rope_sin + r_off);
            vals[0] = p0x * cs0.x - p0y * sn0.x;
            vals[1] = p0x * sn0.x + p0y * cs0.x;
            vals[2] = p1x * cs0.y - p1y * sn0.y;
            vals[3] = p1x * sn0.y + p1y * cs0.y;
          } else {
            const float o0 = __shfl_xor_sync(0xFFFFFFFFU, p0x, 16);
            const float o1 = __shfl_xor_sync(0xFFFFFFFFU, p0y, 16);
            const float o2 = __shfl_xor_sync(0xFFFFFFFFU, p1x, 16);
            const float o3 = __shfl_xor_sync(0xFFFFFFFFU, p1y, 16);
            const std::size_t r_off =
                static_cast<std::size_t>(g_row) * 64U + (lane & 15) * 4;
            const float4 cs =
                *reinterpret_cast<const float4 *>(rope_cos + r_off);
            const float4 sn =
                *reinterpret_cast<const float4 *>(rope_sin + r_off);
            const float sgn = (lane < 16) ? -1.0F : 1.0F;
            vals[0] = p0x * cs.x + sgn * o0 * sn.x;
            vals[1] = p0y * cs.y + sgn * o1 * sn.y;
            vals[2] = p1x * cs.z + sgn * o2 * sn.z;
            vals[3] = p1y * cs.w + sgn * o3 * sn.w;
          }
        }
      }
      float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])),
                         fmaxf(fabsf(vals[2]), fabsf(vals[3])));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
      }
      const float sc = fmaxf(amax, 1.0e-8F) * (1.0F / QK_FP8_RANGE);
      const float inv = 1.0F / sc;
      if (lane == 0) {
        sQ_sc[warp_q_row + r] = sc * INV_SQRT_D_LOG2E;
      }
      const std::uint16_t p0 = f2_to_e4m3x2(vals[0] * inv, vals[1] * inv);
      const std::uint16_t p1 = f2_to_e4m3x2(vals[2] * inv, vals[3] * inv);
      const int q_r = warp_q_row + r;
      reinterpret_cast<std::uint32_t *>(
          &sQ_flat[q_r][swiz128(q_r, lane >> 2)])[lane & 3] =
          static_cast<std::uint32_t>(p0) |
          (static_cast<std::uint32_t>(p1) << 16);
    }
    __syncwarp();
    q_sc0_eff = sQ_sc[warp_q_row + grp];
    q_sc1_eff = sQ_sc[warp_q_row + grp + 8];
  }

  std::uint32_t q_reg[4][4];
  {
    auto *sQ_flat = reinterpret_cast<uint4(*)[8]>(sK);
    const int qr = warp * 16 + (lane & 15);
    const int la_c = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                  &sQ_flat[qr][swiz128(qr, ks * 2 + la_c)]);
    }
  }
  __syncthreads();

  const int lb_r = (lane & 7) + ((lane >> 4) * 8);
  const int lb_c = (lane >> 3) & 1;

  // Direct FP16 MMA output accumulator (32 regs instead of 64!)
  std::uint32_t o_h[16][2];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_h[n][0] = 0U;
    o_h[n][1] = 0U;
  }
  float m0 = -1.0e30F;
  float m1 = -1.0e30F;
  float l0 = 0.0F;
  float l1 = 0.0F;

  const int cur_total_tiles = (kv_tokens + BC - 1) / BC;
  int cur_active_tiles = cur_total_tiles;
  if constexpr (CAUSAL) {
    const int max_q =
        min(static_cast<int>(blockIdx.x) * BR + BR - 1, kv_tokens - 1);
    cur_active_tiles = min(cur_total_tiles, max_q / BC + 1);
  }
  const int cur_head_tile_base =
      (static_cast<int>(blockIdx.z) * num_kv_heads +
       static_cast<int>(blockIdx.y) / gqa_ratio) *
      cur_total_tiles;

  auto issue_tile_from_seg = [&](int st, int kv_tile) {
    const int k_r0 = static_cast<int>(threadIdx.x) >> 3;
    const int k_c = static_cast<int>(threadIdx.x) & 7;
    const int v_r0 = static_cast<int>(threadIdx.x) >> 2;
    const int v_c = static_cast<int>(threadIdx.x) & 3;
    std::size_t tidx;
    const std::uint8_t *kp;
    const std::uint8_t *vp;
    const float *ksc_p;
    if constexpr (HAS_REF_KV) {
      tidx = static_cast<std::size_t>(s_seg.head_tile_base + kv_tile);
      kp = s_seg.k_fp8 + tidx * (BC * D);
      vp = s_seg.v_fp8_t + tidx * (D * BC);
      ksc_p = s_seg.k_sc;
    } else {
      tidx = static_cast<std::size_t>(cur_head_tile_base + kv_tile);
      kp = K_fp8 + tidx * (BC * D);
      vp = V_fp8_t + tidx * (D * BC);
      ksc_p = K_sc;
    }
    cp_async_cg_16(&sK[st][k_r0][swiz128(k_r0, k_c)], kp + k_r0 * D + k_c * 16);
    cp_async_cg_16(&sK[st][k_r0 + 32][swiz128(k_r0 + 32, k_c)],
                   kp + (k_r0 + 32) * D + k_c * 16);
    cp_async_cg_16(&sV[st][v_r0][swiz64(v_r0, v_c)], vp + v_r0 * BC + v_c * 16);
    cp_async_cg_16(&sV[st][v_r0 + 64][swiz64(v_r0 + 64, v_c)],
                   vp + (v_r0 + 64) * BC + v_c * 16);
    if (threadIdx.x == 0) {
      s_k_tile_scale[st] = ksc_p[tidx];
    }
    cp_async_commit();
  };

  auto load_seg_desc = [&](bool is_ref) {
    if constexpr (HAS_REF_KV) {
      if (threadIdx.x == 0) {
        const int batch_kv_head = static_cast<int>(blockIdx.z) * num_kv_heads +
                                  static_cast<int>(blockIdx.y) / gqa_ratio;
        const int seg_tok = is_ref ? ref_tokens : kv_tokens;
        const int seg_tiles = (seg_tok + BC - 1) / BC;
        s_seg.k_fp8 = is_ref ? ref_K_fp8 : K_fp8;
        s_seg.k_sc = is_ref ? ref_K_sc : K_sc;
        s_seg.v_fp8_t = is_ref ? ref_V_fp8_t : V_fp8_t;
        s_seg.head_tile_base = batch_kv_head * seg_tiles;
        s_seg.tokens = seg_tok;
        s_seg.active_tiles = seg_tiles;
      }
      __syncthreads();
    }
  };

  load_seg_desc(HAS_REF_KV);
  {
    int first_tiles = cur_active_tiles;
    if constexpr (HAS_REF_KV) {
      first_tiles = s_seg.active_tiles;
    }
    if (first_tiles > 0) {
      issue_tile_from_seg(0, 0);
      cp_async_wait<0>();
      __syncthreads();
    }
  }

#pragma unroll 1
  for (int seg = (HAS_REF_KV ? 0 : 1); seg < 2; ++seg) {
    int active_tiles = cur_active_tiles;
    int seg_tokens = kv_tokens;
    if constexpr (HAS_REF_KV) {
      active_tiles = s_seg.active_tiles;
      seg_tokens = s_seg.tokens;
    }
#pragma unroll 1
    for (int kv_tile = 0; kv_tile < active_tiles; ++kv_tile) {
      const int cur = kv_tile & 1;
      const int nxt = cur ^ 1;
      const bool has_next = (kv_tile + 1) < active_tiles;
      if (has_next) {
        issue_tile_from_seg(nxt, kv_tile + 1);
      }

      // 1. Q @ K^T (32 full-rate FP8->FP16 MMAs)
      std::uint32_t s_h[8][2];
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        s_h[n][0] = 0U;
        s_h[n][1] = 0U;
      }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 8; n2 += 2) {
          const int kr = n2 * 8 + lb_r;
          std::uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, &sK[cur][kr][swiz128(kr, ks * 2 + lb_c)]);
          mma_m16n8k32_e4m3_f16(s_h[n2][0], s_h[n2][1], q_reg[ks][0],
                                q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0,
                                b1);
          mma_m16n8k32_e4m3_f16(s_h[n2 + 1][0], s_h[n2 + 1][1], q_reg[ks][0],
                                q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2,
                                b3);
        }
      }

      // 2. Online Softmax (FP16 __hmax2 tile max + FP16 o_h rescale)
      const int kv_base = kv_tile * BC;
      const bool check_kv_tail = !KV_ALIGNED && (kv_tile >= (seg_tokens >> 6));
      const bool need_causal_mask =
          CAUSAL && (kv_base + BC > static_cast<int>(blockIdx.x) * BR);
      const float k_sc = s_k_tile_scale[cur];
      const float qk_sc0 = q_sc0_eff * k_sc;
      const float qk_sc1 = q_sc1_eff * k_sc;

      float tile_m0 = -1.0e30F;
      float tile_m1 = -1.0e30F;
      if (!check_kv_tail && !need_causal_mask) {
        __half2 hm0 = *reinterpret_cast<const __half2 *>(&s_h[0][0]);
        __half2 hm1 = *reinterpret_cast<const __half2 *>(&s_h[0][1]);
#pragma unroll
        for (int n = 1; n < 8; ++n) {
          hm0 = __hmax2(hm0, *reinterpret_cast<const __half2 *>(&s_h[n][0]));
          hm1 = __hmax2(hm1, *reinterpret_cast<const __half2 *>(&s_h[n][1]));
        }
        const float2 fm0 = __half22float2(hm0);
        const float2 fm1 = __half22float2(hm1);
        tile_m0 = fmaxf(fm0.x, fm0.y) * qk_sc0;
        tile_m1 = fmaxf(fm1.x, fm1.y) * qk_sc1;
      } else {
        const __half neg_inf_h = __float2half(-60000.0F);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          __half2 h0 = *reinterpret_cast<const __half2 *>(&s_h[n][0]);
          __half2 h1 = *reinterpret_cast<const __half2 *>(&s_h[n][1]);
          const int col0 = kv_base + n * 8 + t * 2;
          bool m00 = check_kv_tail && (col0 >= seg_tokens);
          bool m01 = check_kv_tail && (col0 + 1 >= seg_tokens);
          bool m10 = m00;
          bool m11 = m01;
          if constexpr (CAUSAL) {
            if (need_causal_mask) {
              const int g_row0 =
                  static_cast<int>(blockIdx.x) * BR + warp * 16 + grp;
              const int g_row1 = g_row0 + 8;
              m00 = m00 || (col0 > g_row0);
              m01 = m01 || (col0 + 1 > g_row0);
              m10 = m10 || (col0 > g_row1);
              m11 = m11 || (col0 + 1 > g_row1);
            }
          }
          h0 = __halves2half2(m00 ? neg_inf_h : __low2half(h0),
                              m01 ? neg_inf_h : __high2half(h0));
          h1 = __halves2half2(m10 ? neg_inf_h : __low2half(h1),
                              m11 ? neg_inf_h : __high2half(h1));
          s_h[n][0] = *reinterpret_cast<const std::uint32_t *>(&h0);
          s_h[n][1] = *reinterpret_cast<const std::uint32_t *>(&h1);
          const float2 p0 = __half22float2(h0);
          const float2 p1 = __half22float2(h1);
          tile_m0 = fmaxf(tile_m0, fmaxf(p0.x, p0.y));
          tile_m1 = fmaxf(tile_m1, fmaxf(p1.x, p1.y));
        }
        tile_m0 *= qk_sc0;
        tile_m1 *= qk_sc1;
      }

      tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFU, tile_m0, 1));
      tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFU, tile_m0, 2));
      tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFU, tile_m1, 1));
      tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFU, tile_m1, 2));

      const float new_m0 = fmaxf(m0, tile_m0);
      const float new_m1 = fmaxf(m1, tile_m1);
      const bool first_tile =
          (kv_tile == 0) && (!HAS_REF_KV || (seg == 0));
      if (!first_tile &&
          !__all_sync(0xFFFFFFFFU, (new_m0 == m0) && (new_m1 == m1))) {
        const float sp0 = fast_exp2f(m0 - new_m0);
        const float sp1 = fast_exp2f(m1 - new_m1);
        l0 *= sp0;
        l1 *= sp1;
        const __half2 hsp0 = __float2half2_rn(sp0);
        const __half2 hsp1 = __float2half2_rn(sp1);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          const __half2 a =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][0]), hsp0);
          const __half2 b =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][1]), hsp1);
          o_h[n][0] = *reinterpret_cast<const std::uint32_t *>(&a);
          o_h[n][1] = *reinterpret_cast<const std::uint32_t *>(&b);
        }
      }
      m0 = new_m0;
      m1 = new_m1;

      const float bias0 = LOG2_P_SCALE - new_m0;
      const float bias1 = LOG2_P_SCALE - new_m1;
      float tile_l0 = 0.0F;
      float tile_l1 = 0.0F;

      // 3. Direct FP16 o_h MMA accumulation (ks-outer for long MMA chains).
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        std::uint16_t lo[4], hi[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = ks * 4 + j;
          const float2 h0 =
              __half22float2(*reinterpret_cast<const __half2 *>(&s_h[idx][0]));
          const float2 h1 =
              __half22float2(*reinterpret_cast<const __half2 *>(&s_h[idx][1]));
          const float p0 = fast_exp2f(__fmaf_rn(h0.x, qk_sc0, bias0));
          const float p1 = fast_exp2f(__fmaf_rn(h0.y, qk_sc0, bias0));
          const float p2 = fast_exp2f(__fmaf_rn(h1.x, qk_sc1, bias1));
          const float p3 = fast_exp2f(__fmaf_rn(h1.y, qk_sc1, bias1));
          tile_l0 += p0 + p1;
          tile_l1 += p2 + p3;
          lo[j] = f2_to_e4m3x2(p0, p1);
          hi[j] = f2_to_e4m3x2(p2, p3);
        }
        const std::uint32_t pa0 = static_cast<std::uint32_t>(lo[0]) |
                                  (static_cast<std::uint32_t>(lo[1]) << 16);
        const std::uint32_t pa1 = static_cast<std::uint32_t>(hi[0]) |
                                  (static_cast<std::uint32_t>(hi[1]) << 16);
        const std::uint32_t pa2 = static_cast<std::uint32_t>(lo[2]) |
                                  (static_cast<std::uint32_t>(lo[3]) << 16);
        const std::uint32_t pa3 = static_cast<std::uint32_t>(hi[2]) |
                                  (static_cast<std::uint32_t>(hi[3]) << 16);
#pragma unroll
        for (int n2 = 0; n2 < 16; n2 += 2) {
          const int vr = n2 * 8 + lb_r;
          std::uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, &sV[cur][vr][swiz64(vr, ks * 2 + lb_c)]);
          mma_m16n8k32_e4m3_f16(o_h[n2][0], o_h[n2][1], pa0, pa1, pa2, pa3, b0,
                                b1);
          mma_m16n8k32_e4m3_f16(o_h[n2 + 1][0], o_h[n2 + 1][1], pa0, pa1, pa2,
                                pa3, b2, b3);
        }
      }

      tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
      tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
      tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
      tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
      l0 += tile_l0;
      l1 += tile_l1;

      // Overflow-free self-normalizing guard: keeps l <= 2048 => |o_h| <= 49152 < 65504.
      if (__any_sync(0xFFFFFFFFU, (l0 > 2048.0F) || (l1 > 2048.0F))) {
        const bool s0 = (l0 > 2048.0F);
        const bool s1 = (l1 > 2048.0F);
        const __half2 hr0 = __float2half2_rn(s0 ? 0.25F : 1.0F);
        const __half2 hr1 = __float2half2_rn(s1 ? 0.25F : 1.0F);
        if (s0) {
          l0 *= 0.25F;
          m0 += 2.0F;
        }
        if (s1) {
          l1 *= 0.25F;
          m1 += 2.0F;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          const __half2 a =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][0]), hr0);
          const __half2 b =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][1]), hr1);
          o_h[n][0] = *reinterpret_cast<const std::uint32_t *>(&a);
          o_h[n][1] = *reinterpret_cast<const std::uint32_t *>(&b);
        }
      }

      if (has_next) {
        cp_async_wait<0>();
        __syncthreads();
      }
    }

    // Ref -> Cur transition (outside inner loop): prefetch cur tile 0 into
    // slot 0 while executing the overflow-free FP16 V_sc scale bridge.
    if constexpr (HAS_REF_KV) {
      if (seg == 0) {
        __syncthreads();
        load_seg_desc(false);
        if (s_seg.active_tiles > 0) {
          issue_tile_from_seg(0, 0);
        }
        const int bkh = static_cast<int>(blockIdx.z) * num_kv_heads +
                        static_cast<int>(blockIdx.y) / gqa_ratio;
        const float *ref_vh_sc = ref_V_sc + static_cast<std::size_t>(bkh) * D;
        const float *cur_vh_sc = V_sc + static_cast<std::size_t>(bkh) * D;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          const int d = n * 8 + t * 2;
          const float2 rvs = *reinterpret_cast<const float2 *>(&ref_vh_sc[d]);
          const float2 cvs = *reinterpret_cast<const float2 *>(&cur_vh_sc[d]);
          const __half2 hratio = __floats2half2_rn(rvs.x / cvs.x, rvs.y / cvs.y);
          const __half2 a =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][0]), hratio);
          const __half2 b =
              __hmul2(*reinterpret_cast<const __half2 *>(&o_h[n][1]), hratio);
          o_h[n][0] = *reinterpret_cast<const std::uint32_t *>(&a);
          o_h[n][1] = *reinterpret_cast<const std::uint32_t *>(&b);
        }
        if (s_seg.active_tiles > 0) {
          cp_async_wait<0>();
          __syncthreads();
        }
      }
    }
  }

  // Epilogue: multiply ONCE by per-head per-channel V_sc[batch_kv_head, d].
  const int q_block_row = static_cast<int>(blockIdx.x) * BR;
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const int batch_kv_head = batch_idx * num_kv_heads + head / gqa_ratio;
  const int g_row0 = q_block_row + warp * 16 + grp;
  const int g_row1 = g_row0 + 8;
  const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t q_batch_off =
      static_cast<std::size_t>(batch_idx) * q_tokens * hidden_stride;
  const float *v_head_sc =
      V_sc + static_cast<std::size_t>(batch_kv_head) * D;
  const float factor0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
  const float factor1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;

  auto emit_bf16_row = [&](int local_row, float factor, int row_slot) {
    if (local_row >= q_tokens) {
      return;
    }
    __nv_bfloat16 *dst = O + q_batch_off +
                         static_cast<std::size_t>(local_row) * hidden_stride +
                         head_off;
    const __nv_bfloat16 *gate_row = nullptr;
    if constexpr (GATE == GateMode::PER_ELEMENT) {
      gate_row = gate_logits + q_batch_off +
                 static_cast<std::size_t>(local_row) * hidden_stride + head_off;
    }
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int d = n * 8 + t * 2;
      const float2 p = __half22float2(
          *reinterpret_cast<const __half2 *>(&o_h[n][row_slot]));
      const float2 vs = *reinterpret_cast<const float2 *>(&v_head_sc[d]);
      float v0 = p.x * (factor * vs.x);
      float v1 = p.y * (factor * vs.y);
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
  emit_bf16_row(g_row0, factor0, 0);
  emit_bf16_row(g_row1, factor1, 1);
}

template <GateMode GATE, bool CAUSAL, bool FUSED_Q_ROPE = false>
void launch_fa2(const __nv_bfloat16 *q_bf16,
                      const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
                      const AttentionWorkspace &ws, int batch, int q_tokens,
                      int kv_tokens, int num_heads, int num_kv_heads,
                      cudaStream_t stream,
                      const __nv_bfloat16 *q_norm = nullptr,
                      const float *rope_cos = nullptr,
                      const float *rope_sin = nullptr,
                      float norm_eps = 1.0e-6F) {
  constexpr int Q_ROPE_MODE = FUSED_Q_ROPE ? 1 : 0;
  const int gqa_ratio = num_heads / num_kv_heads;
  const dim3 grid(static_cast<unsigned>((q_tokens + 127) / 128),
                  static_cast<unsigned>(num_heads),
                  static_cast<unsigned>(batch));
  constexpr auto fn_aligned =
      flash_attention_fp8_d128_kernel<GATE, CAUSAL, true, Q_ROPE_MODE, false>;
  constexpr auto fn_unaligned =
      flash_attention_fp8_d128_kernel<GATE, CAUSAL, false, Q_ROPE_MODE, false>;
  ensure_max_shared_carveout<fn_aligned>();
  ensure_max_shared_carveout<fn_unaligned>();
  if ((kv_tokens & 63) == 0) {
    fn_aligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps, nullptr, nullptr, nullptr, nullptr, 0);
  } else {
    fn_unaligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps, nullptr, nullptr, nullptr, nullptr, 0);
  }
  check_cuda(cudaPeekAtLastError(), "Launch SM120 FP8 FlashAttention-2");
}

void compute_v_head_scales(const __nv_bfloat16 *v_bf16, float *v_sc,
                           int batch, int kv_tokens, int num_kv_heads,
                           cudaStream_t stream, std::size_t row_stride = 0U,
                           const float *init_v_sc = nullptr) {
  const std::size_t stride =
      (row_stride != 0U) ? row_stride
                         : (static_cast<std::size_t>(num_kv_heads) * 128U);
  const std::size_t sc_bytes = AttentionWorkspace::v_sc_bytes(
      batch, kv_tokens, num_kv_heads, GpuArch::SM120);
  if (init_v_sc != nullptr) {
    check_cuda(cudaMemcpyAsync(v_sc, init_v_sc, sc_bytes,
                               cudaMemcpyDeviceToDevice, stream),
               "Init V_head_sc from reference KV cache");
  } else {
    check_cuda(cudaMemsetAsync(v_sc, 0, sc_bytes, stream),
               "Zero V_head_sc before reduction");
  }
  const AttentionConfig cfg =
      autotune_select_attention(kv_tokens, kv_tokens, num_kv_heads, 0U, stream);
  const int max_red = std::max(1, static_cast<int>(cfg.v_red_blocks));
  const int chunks = (kv_tokens + 63) / 64;
  const int red_blocks = (chunks < 1) ? 1 : ((chunks > max_red) ? max_red : chunks);
  const dim3 grid(static_cast<unsigned>(red_blocks),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  reduce_v_head_scale_kernel<<<grid, 256, 0, stream>>>(
      v_bf16, v_sc, kv_tokens, num_kv_heads, stride);
  check_cuda(cudaPeekAtLastError(), "Launch reduce_v_head_scale_kernel");
}

struct Fp8AttentionKVCache {
  std::size_t layer_k_fp8_elems = 0;
  std::size_t layer_k_sc_elems = 0;
  std::size_t layer_v_fp8_elems = 0;
  std::size_t layer_v_sc_elems = 0;
  DeviceBuffer<std::uint8_t> k_fp8;
  DeviceBuffer<float> k_sc;
  DeviceBuffer<std::uint8_t> v_fp8_t;
  DeviceBuffer<float> v_sc;

  AttentionWorkspace layer_ws(int layer) const noexcept {
    const auto l = static_cast<std::size_t>(layer);
    return AttentionWorkspace{
        const_cast<std::uint8_t *>(k_fp8.data() + l * layer_k_fp8_elems),
        const_cast<float *>(k_sc.data() + l * layer_k_sc_elems),
        const_cast<std::uint8_t *>(v_fp8_t.data() + l * layer_v_fp8_elems),
        const_cast<float *>(v_sc.data() + l * layer_v_sc_elems)};
  }
};

AttentionWorkspace slice_qkv_scratch(void *scratch, int tokens, int num_heads) {
  auto *p = static_cast<std::byte *>(scratch);
  const std::size_t k_fp8_b =
      align_up_256(AttentionWorkspace::k_fp8_bytes(1, tokens, num_heads));
  const std::size_t k_sc_b =
      align_up_256(AttentionWorkspace::k_sc_bytes(1, tokens, num_heads));
  const std::size_t v_fp8_b =
      align_up_256(AttentionWorkspace::v_fp8_t_bytes(1, tokens, num_heads));
  return AttentionWorkspace{
      reinterpret_cast<std::uint8_t *>(p),
      reinterpret_cast<float *>(p + k_fp8_b),
      reinterpret_cast<std::uint8_t *>(p + k_fp8_b + k_sc_b),
      reinterpret_cast<float *>(p + k_fp8_b + k_sc_b + v_fp8_b)};
}

void prequant_qkv_split_half_fp8_local(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    const AttentionWorkspace &ws, int tokens, int num_heads,
    cudaStream_t stream, const float *init_v_sc = nullptr) {
  const std::size_t H = static_cast<std::size_t>(num_heads) * 128U;
  compute_v_head_scales(qkv_bf16 + 2U * H, ws.v_sc, 1, tokens, num_heads,
                        stream, 3U * H, init_v_sc);
  const int num_kv_tiles = (tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_heads), 1U);
  prequant_qkv_split_half_fp8_kernel<<<grid, 256, 0, stream>>>(
      qkv_bf16, k_norm, rope_cos, rope_sin, norm_eps, ws.k_fp8, ws.k_sc,
      ws.v_fp8_t, ws.v_sc, tokens, num_heads);
  check_cuda(cudaPeekAtLastError(),
             "Launch SM120 prequant_qkv_split_half_fp8_kernel");
}

void launch_fa2_qkv_split_half(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &cur_ws,
    const AttentionWorkspace *ref_ws, int tokens, int ref_tokens, int num_heads,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((tokens + 127) / 128),
                  static_cast<unsigned>(num_heads), 1U);
  if (ref_ws != nullptr && ref_tokens > 0) {
    constexpr auto fn_aligned =
        flash_attention_fp8_d128_kernel<GateMode::NONE, false, true, 2, true>;
    constexpr auto fn_unaligned =
        flash_attention_fp8_d128_kernel<GateMode::NONE, false, false, 2, true>;
    ensure_max_shared_carveout<fn_aligned>();
    ensure_max_shared_carveout<fn_unaligned>();
    if (((tokens & 63) == 0) && ((ref_tokens & 63) == 0)) {
      fn_aligned<<<grid, 256, 0, stream>>>(
          qkv_bf16, cur_ws.k_fp8, cur_ws.k_sc, cur_ws.v_fp8_t, cur_ws.v_sc,
          nullptr, out_bf16, tokens, tokens, num_heads, num_heads, 1, q_norm,
          rope_cos, rope_sin, norm_eps, ref_ws->k_fp8, ref_ws->k_sc,
          ref_ws->v_fp8_t, ref_ws->v_sc, ref_tokens);
    } else {
      fn_unaligned<<<grid, 256, 0, stream>>>(
          qkv_bf16, cur_ws.k_fp8, cur_ws.k_sc, cur_ws.v_fp8_t, cur_ws.v_sc,
          nullptr, out_bf16, tokens, tokens, num_heads, num_heads, 1, q_norm,
          rope_cos, rope_sin, norm_eps, ref_ws->k_fp8, ref_ws->k_sc,
          ref_ws->v_fp8_t, ref_ws->v_sc, ref_tokens);
    }
  } else {
    constexpr auto fn_aligned =
        flash_attention_fp8_d128_kernel<GateMode::NONE, false, true, 2, false>;
    constexpr auto fn_unaligned =
        flash_attention_fp8_d128_kernel<GateMode::NONE, false, false, 2, false>;
    ensure_max_shared_carveout<fn_aligned>();
    ensure_max_shared_carveout<fn_unaligned>();
    if ((tokens & 63) == 0) {
      fn_aligned<<<grid, 256, 0, stream>>>(
          qkv_bf16, cur_ws.k_fp8, cur_ws.k_sc, cur_ws.v_fp8_t, cur_ws.v_sc,
          nullptr, out_bf16, tokens, tokens, num_heads, num_heads, 1, q_norm,
          rope_cos, rope_sin, norm_eps, nullptr, nullptr, nullptr, nullptr, 0);
    } else {
      fn_unaligned<<<grid, 256, 0, stream>>>(
          qkv_bf16, cur_ws.k_fp8, cur_ws.k_sc, cur_ws.v_fp8_t, cur_ws.v_sc,
          nullptr, out_bf16, tokens, tokens, num_heads, num_heads, 1, q_norm,
          rope_cos, rope_sin, norm_eps, nullptr, nullptr, nullptr, nullptr, 0);
    }
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch SM120 FP8 FlashAttention-2 (QKV split-half)");
}

} // namespace sm120

using namespace sm120;

template <>
void prequant_kv_fp8_arch<GpuArch::SM120>(
    const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const AttentionWorkspace &ws, int batch, int kv_tokens, int num_kv_heads,
    cudaStream_t stream) {
  compute_v_head_scales(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                              stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_kernel<true><<<grid, 128, 0, stream>>>(
      k_bf16, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM120 prequant_kv_fp8");
}

template <>
std::size_t attention_v_sc_bytes_arch<GpuArch::SM120>(int batch,
                                                      int /*kv_tokens*/,
                                                      int num_kv_heads) {
  return static_cast<std::size_t>(batch) *
         static_cast<std::size_t>(num_kv_heads) * 128U * sizeof(float);
}

static void prequant_v_fp8_local(const __nv_bfloat16 *v_bf16,
                                 const AttentionWorkspace &ws, int batch,
                                 int kv_tokens, int num_kv_heads,
                                 cudaStream_t stream) {
  compute_v_head_scales(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                              stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_kernel<false><<<grid, 128, 0, stream>>>(
      nullptr, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM120 prequant_v_fp8");
}

template <>
void flash_attention_d128_arch<GpuArch::SM120>(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (causal && gate_mode != GateMode::NONE) {
    throw std::invalid_argument(
        "SM 120 FlashAttention-2 does not support causal + gated attention.");
  }
  if (!prequantized_kv) {
    prequant_kv_fp8_arch<GpuArch::SM120>(k_bf16, v_bf16, ws, batch, kv_tokens,
                                         num_kv_heads, stream);
  }
  if (causal) {
    launch_fa2<GateMode::NONE, true>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  } else if (gate_mode == GateMode::PER_ELEMENT) {
    launch_fa2<GateMode::PER_ELEMENT, false>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  } else {
    launch_fa2<GateMode::NONE, false>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  }
}

template <>
void flash_attention_d128_qk_rope_arch<GpuArch::SM120>(
    __nv_bfloat16 *q_bf16, __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    RopeLayout rope_layout, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, cudaStream_t stream) {
  per_head_rmsnorm_rope_to_fp8_k(stream, k_bf16, k_norm, rope_cos, rope_sin,
                                 ws.k_fp8, ws.k_sc, kv_tokens, num_kv_heads,
                                 128, norm_eps, rope_layout, batch);
  prequant_v_fp8_local(v_bf16, ws, batch, kv_tokens, num_kv_heads, stream);
  if (!causal && rope_layout == RopeLayout::INTERLEAVED) {
    if (gate_mode == GateMode::PER_ELEMENT) {
      launch_fa2<GateMode::PER_ELEMENT, false, true>(
          q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
          num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin,
          norm_eps);
    } else {
      launch_fa2<GateMode::NONE, false, true>(
          q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
          num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin,
          norm_eps);
    }
    return;
  }
  per_head_rmsnorm_rope_inplace(stream, q_bf16, q_norm, rope_cos, rope_sin,
                                q_tokens, num_heads, 128, norm_eps, rope_layout,
                                batch);
  flash_attention_d128_arch<GpuArch::SM120>(
      q_bf16, nullptr, nullptr, gate_logits, out_bf16, ws, batch, q_tokens,
      kv_tokens, num_heads, num_kv_heads, gate_mode, causal,
      /*prequantized_kv=*/true, stream);
}

template <>
AttentionKVCache allocate_attention_kv_cache_arch<GpuArch::SM120>(
    DeviceId device, int num_layers, int kv_tokens, int num_kv_heads) {
  auto impl = std::make_unique<Fp8AttentionKVCache>();
  impl->layer_k_fp8_elems =
      AttentionWorkspace::k_fp8_bytes(1, kv_tokens, num_kv_heads);
  impl->layer_k_sc_elems =
      AttentionWorkspace::k_sc_bytes(1, kv_tokens, num_kv_heads) /
      sizeof(float);
  impl->layer_v_fp8_elems =
      AttentionWorkspace::v_fp8_t_bytes(1, kv_tokens, num_kv_heads);
  impl->layer_v_sc_elems =
      attention_v_sc_bytes_arch<GpuArch::SM120>(1, kv_tokens, num_kv_heads) /
      sizeof(float);
  const auto nl = static_cast<std::size_t>(num_layers);
  impl->k_fp8 = DeviceBuffer<std::uint8_t>(device, nl * impl->layer_k_fp8_elems);
  impl->k_sc = DeviceBuffer<float>(device, nl * impl->layer_k_sc_elems);
  impl->v_fp8_t =
      DeviceBuffer<std::uint8_t>(device, nl * impl->layer_v_fp8_elems);
  impl->v_sc = DeviceBuffer<float>(device, nl * impl->layer_v_sc_elems);
  const std::size_t bytes = impl->k_fp8.bytes() + impl->k_sc.bytes() +
                            impl->v_fp8_t.bytes() + impl->v_sc.bytes();
  return AttentionKVCache::make(std::move(impl), num_layers, kv_tokens,
                                num_kv_heads, bytes);
}

template <>
std::size_t flash_attention_d128_qkv_scratch_bytes_arch<GpuArch::SM120>(
    int max_tokens, int /*max_ref_tokens*/, int num_heads) {
  return align_up_256(AttentionWorkspace::k_fp8_bytes(1, max_tokens, num_heads)) +
         align_up_256(AttentionWorkspace::k_sc_bytes(1, max_tokens, num_heads)) +
         align_up_256(
             AttentionWorkspace::v_fp8_t_bytes(1, max_tokens, num_heads)) +
         align_up_256(
             attention_v_sc_bytes_arch<GpuArch::SM120>(1, max_tokens, num_heads));
}

template <>
void cache_qkv_attention_layer_d128_arch<GpuArch::SM120>(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout /*rope_layout*/, AttentionKVCache &cache,
    int layer, __nv_bfloat16 *self_attn_out, void * /*scratch*/, int tokens,
    int num_heads, cudaStream_t stream) {
  const auto *impl = static_cast<const Fp8AttentionKVCache *>(cache.payload());
  const AttentionWorkspace layer_ws = impl->layer_ws(layer);
  prequant_qkv_split_half_fp8_local(qkv_bf16, k_norm, rope_cos, rope_sin,
                                    norm_eps, layer_ws, tokens, num_heads,
                                    stream);
  if (self_attn_out != nullptr) {
    launch_fa2_qkv_split_half(qkv_bf16, q_norm, rope_cos, rope_sin, norm_eps,
                              self_attn_out, layer_ws, nullptr, tokens, 0,
                              num_heads, stream);
  }
}

template <>
void flash_attention_d128_qkv_arch<GpuArch::SM120>(
    const __nv_bfloat16 *qkv_bf16, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    float norm_eps, RopeLayout /*rope_layout*/, __nv_bfloat16 *out_bf16,
    void *scratch, const AttentionKVCache *ref_cache, int ref_layer, int tokens,
    int num_heads, cudaStream_t stream) {
  const AttentionWorkspace cur_ws = slice_qkv_scratch(scratch, tokens, num_heads);
  AttentionWorkspace ref_ws{};
  const AttentionWorkspace *ref_ws_ptr = nullptr;
  int ref_tokens = 0;
  if (ref_cache != nullptr && !ref_cache->empty()) {
    const auto *impl =
        static_cast<const Fp8AttentionKVCache *>(ref_cache->payload());
    ref_ws = impl->layer_ws(ref_layer);
    ref_ws_ptr = &ref_ws;
    ref_tokens = ref_cache->kv_tokens();
  }
  prequant_qkv_split_half_fp8_local(
      qkv_bf16, k_norm, rope_cos, rope_sin, norm_eps, cur_ws, tokens, num_heads,
      stream, (ref_ws_ptr != nullptr) ? ref_ws_ptr->v_sc : nullptr);
  launch_fa2_qkv_split_half(qkv_bf16, q_norm, rope_cos, rope_sin, norm_eps,
                            out_bf16, cur_ws, ref_ws_ptr, tokens, ref_tokens,
                            num_heads, stream);
}

} // namespace mdit::gpu
