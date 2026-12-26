#include "cuda/arch/sm89/mma.cuh"
#include "cuda/attention.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr float LOG2_E = 1.4426950408889634F;
constexpr float QK_FP8_RANGE = 8.0F;
constexpr float LOG2_P_SCALE = 4.0F; // P_FP8_SCALE = 16.0F (2^4) folded into -m
// Per-head V_FP8_RANGE = 16.0F guarantees |delta o_h| <= 16 * tile_l <= 16384,
// so with l <= 2048 self-normalizing guard, |o_h| <= 49152 < 65504 (zero FP16 overflow).
constexpr float V_FP8_RANGE = 16.0F;

__device__ __forceinline__ float fast_sigmoid_sm89(float x) {
  return 1.0F / (1.0F + __expf(-x));
}

__device__ __forceinline__ void atomic_max_nonneg_f32_sm89(float *addr,
                                                           float val) {
  atomicMax(reinterpret_cast<unsigned int *>(addr), __float_as_uint(val));
}

__device__ __forceinline__ std::uint16_t f2_to_e4m3x2_sm89(float a, float b) {
  return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ int swiz128_sm89(int row, int chunk16) {
  return chunk16 ^ (row & 7);
}

__device__ __forceinline__ int swiz64_sm89(int row, int chunk16) {
  return chunk16 ^ ((row >> 1) & 3);
}

template <auto KernelFn> void ensure_max_shared_carveout_sm89() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM89 FA2 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM89 max shared memory carveout for FA2");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// 1a. Compute per-KV-head per-channel V_sc[batch * num_kv_heads, 128].
//     256 threads/CTA: 16 threads x uint4 (8 BF16s) across D=128, 16 token
//     lanes per CTA over contiguous token chunks + BF16x2 vector max.
// ============================================================================
__global__ void reduce_v_head_scale_sm89_kernel(
    const __nv_bfloat16 *__restrict__ V, float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads) {
  constexpr int D = 128;
  __shared__ alignas(16) uint4 s_max[16][16];

  const int tid = static_cast<int>(threadIdx.x);
  const int tok_lane = tid >> 4; // 0..15
  const int d_chunk = tid & 15;  // 0..15 (each covers 8 BF16 = 16 B)
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const std::size_t hidden_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t batch_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * hidden_stride;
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
        v_base + static_cast<std::size_t>(tok) * hidden_stride);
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
    atomic_max_nonneg_f32_sm89(&V_sc[batch_head * D + tid], vsc);
  }
}

// ============================================================================
// 1b. Pre-quantize K (optional, per-KV-tile scalar scale) and V (per-head
//     per-channel scale V_sc).
// ============================================================================
template <bool DO_K>
__global__ void prequant_kv_fp8_sm89_kernel(
    const __nv_bfloat16 *__restrict__ K, const __nv_bfloat16 *__restrict__ V,
    std::uint8_t *__restrict__ K_fp8, float *__restrict__ K_sc,
    std::uint8_t *__restrict__ V_fp8_t, const float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads) {
  constexpr int BC = 64;
  constexpr int D = 128;
  __shared__ float s_k_max[BC];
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
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
    if (half == 0) {
      s_k_max[r] = amax;
    }
    __syncthreads();
    float tile_max = (tid < BC) ? s_k_max[tid] : 0.0F;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFU, tile_max, off));
    }
    if (tid == 0) s_k_max[0] = tile_max;
    if (tid == 32) s_k_max[1] = tile_max;
    __syncthreads();
    const float k_sc =
        fmaxf(fmaxf(s_k_max[0], s_k_max[1]), 1.0e-8F) * (1.0F / QK_FP8_RANGE);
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
                      f2_to_e4m3x2_sm89(a0.x * inv_k, a0.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2_sm89(a1.x * inv_k, a1.y * inv_k))
                   << 16);
        out_v.y = static_cast<std::uint32_t>(
                      f2_to_e4m3x2_sm89(a2.x * inv_k, a2.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2_sm89(a3.x * inv_k, a3.y * inv_k))
                   << 16);
        out_v.z = static_cast<std::uint32_t>(
                      f2_to_e4m3x2_sm89(b0.x * inv_k, b0.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2_sm89(b1.x * inv_k, b1.y * inv_k))
                   << 16);
        out_v.w = static_cast<std::uint32_t>(
                      f2_to_e4m3x2_sm89(b2.x * inv_k, b2.y * inv_k)) |
                  (static_cast<std::uint32_t>(
                       f2_to_e4m3x2_sm89(b3.x * inv_k, b3.y * inv_k))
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
                   f2_to_e4m3x2_sm89(f0.x * inv0, f0.y * inv1)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2_sm89(f1.x * inv2, f1.y * inv3))
                << 16);
        q_hi = static_cast<std::uint32_t>(
                   f2_to_e4m3x2_sm89(f2.x * inv4, f2.y * inv5)) |
               (static_cast<std::uint32_t>(
                    f2_to_e4m3x2_sm89(f3.x * inv6, f3.y * inv7))
                << 16);
      }
      s_vq[r][d_chunk * 2 + 0] = q_lo;
      s_vq[r][d_chunk * 2 + 1] = q_hi;
    }
    __syncthreads();

    // 4 passes x 128 threads = 512 coalesced uint4 writes to V_fp8_t[128][4].
    // Within each pass (32 channels = 8 d_grp x 4 sub_d, 4 w-blocks):
    // thread (d_grp, sub_d, w) reads 4 rows for row-set `sub_d` across all 4
    // channels in `d_grp`, transposes 4x4 bytes via prmt, then runs a 4-lane
    // XOR shuffle across `sub_d` so each thread writes 1 coalesced uint4.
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

      // 4x4 byte transpose: t[ch] = {w0[ch], w1[ch], w2[ch], w3[ch]}
      const std::uint32_t p01_lo = __byte_perm(w0, w1, 0x5140U);
      const std::uint32_t p01_hi = __byte_perm(w0, w1, 0x7362U);
      const std::uint32_t p23_lo = __byte_perm(w2, w3, 0x5140U);
      const std::uint32_t p23_hi = __byte_perm(w2, w3, 0x7362U);
      std::uint32_t t[4];
      t[0] = __byte_perm(p01_lo, p23_lo, 0x5410U);
      t[1] = __byte_perm(p01_lo, p23_lo, 0x7632U);
      t[2] = __byte_perm(p01_hi, p23_hi, 0x5410U);
      t[3] = __byte_perm(p01_hi, p23_hi, 0x7632U);

      // 4-lane transpose across sub_d (stride 4 in warp):
      // lane `sub_d` receives (rset = sub_d ^ s, ch = sub_d) from lane `sub_d ^ s`.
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
// 2. SM89 FP8->FP16 TC GQA + Gated + Causal FlashAttention-2
//    - Both Q@K^T and per-tile P@V run on full-rate SM89 FP8->FP16 Tensor
//      Cores (`mma.m16n8k32.f16.e4m3.e4m3.f16`, 2x Ada throughput vs f32),
//      where |P_tile @ V_tile| <= 64 * 16 * 16 = 16384 << 65504 (overflow-free).
//    - Per-tile FP16 results promote into FP32 `o_f[16][4]` after each BC=64
//      tile, preserving full FP32 online-softmax accuracy across 32K+ tokens
//      without FP16 drift or l-clamping underflow.
// ============================================================================
template <GateMode GATE, bool CAUSAL, bool KV_ALIGNED, bool FUSED_Q_ROPE = false>
__global__ __launch_bounds__(256, 2) void flash_attention_fp8_d128_sm89_kernel(
    const __nv_bfloat16 *__restrict__ Q, const std::uint8_t *__restrict__ K_fp8,
    const float *__restrict__ K_sc, const std::uint8_t *__restrict__ V_fp8_t,
    const float *__restrict__ V_sc,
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

  __shared__ alignas(16) uint4 sK[2][BC][8];
  __shared__ alignas(16) uint4 sV[2][D][4];
  __shared__ float s_q_sc[BR];
  __shared__ float s_k_tile_scale[2];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int q_block_row = static_cast<int>(blockIdx.x) * BR;
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const int kv_head = head / gqa_ratio;

  {
    const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
    const std::size_t head_off = static_cast<std::size_t>(head) * D;
    const std::size_t q_batch_off =
        static_cast<std::size_t>(batch_idx) * q_tokens * hidden_stride;
    auto *sQ_flat = reinterpret_cast<uint4(*)[8]>(sK);
    const int warp_q_row = warp * 16;
    float qn0 = 1.0F, qn1 = 1.0F, qn2 = 1.0F, qn3 = 1.0F;
    if constexpr (FUSED_Q_ROPE) {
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
            static_cast<std::size_t>(g_row) * hidden_stride + head_off +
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
        s_q_sc[warp_q_row + r] = sc * INV_SQRT_D_LOG2E;
      }
      const std::uint16_t p0 =
          f2_to_e4m3x2_sm89(vals[0] * inv, vals[1] * inv);
      const std::uint16_t p1 =
          f2_to_e4m3x2_sm89(vals[2] * inv, vals[3] * inv);
      const int q_r = warp_q_row + r;
      reinterpret_cast<std::uint32_t *>(
          &sQ_flat[q_r][swiz128_sm89(q_r, lane >> 2)])[lane & 3] =
          static_cast<std::uint32_t>(p0) |
          (static_cast<std::uint32_t>(p1) << 16);
    }
  }

  std::uint32_t q_reg[4][4];
  {
    auto *sQ_flat = reinterpret_cast<uint4(*)[8]>(sK);
    const int qr = warp * 16 + (lane & 15);
    const int la_c = lane >> 4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                  &sQ_flat[qr][swiz128_sm89(qr, ks * 2 + la_c)]);
    }
  }
  __syncthreads();

  const int total_kv_tiles = (kv_tokens + BC - 1) / BC;
  int active_kv_tiles = total_kv_tiles;
  if constexpr (CAUSAL) {
    const int max_q = min(q_block_row + BR - 1, kv_tokens - 1);
    active_kv_tiles = min(total_kv_tiles, max_q / BC + 1);
  }
  const int batch_kv_head = batch_idx * num_kv_heads + kv_head;
  const int head_tile_base = batch_kv_head * total_kv_tiles;

  const int k_r0 = tid >> 3;
  const int k_c = tid & 7;
  const int v_r0 = tid >> 2;
  const int v_c = tid & 3;

  auto issue_kv = [&](int st, int kv_tile) {
    const std::size_t tidx =
        static_cast<std::size_t>(head_tile_base + kv_tile);
    const std::uint8_t *kp = K_fp8 + tidx * (BC * D);
    cp_async_cg_16(&sK[st][k_r0][swiz128_sm89(k_r0, k_c)],
                   kp + k_r0 * D + k_c * 16);
    cp_async_cg_16(&sK[st][k_r0 + 32][swiz128_sm89(k_r0 + 32, k_c)],
                   kp + (k_r0 + 32) * D + k_c * 16);
    const std::uint8_t *vp = V_fp8_t + tidx * (D * BC);
    cp_async_cg_16(&sV[st][v_r0][swiz64_sm89(v_r0, v_c)],
                   vp + v_r0 * BC + v_c * 16);
    cp_async_cg_16(&sV[st][v_r0 + 64][swiz64_sm89(v_r0 + 64, v_c)],
                   vp + (v_r0 + 64) * BC + v_c * 16);
    if (tid == 0) {
      s_k_tile_scale[st] = K_sc[tidx];
    }
    cp_async_commit();
  };

  const int lb_r = (lane & 7) + ((lane >> 4) * 8);
  const int lb_c = (lane >> 3) & 1;

  float o_f[16][4];
#pragma unroll
  for (int n = 0; n < 16; ++n) {
    o_f[n][0] = 0.0F;
    o_f[n][1] = 0.0F;
    o_f[n][2] = 0.0F;
    o_f[n][3] = 0.0F;
  }
  float m0 = -1.0e30F;
  float m1 = -1.0e30F;
  float l0 = 0.0F;
  float l1 = 0.0F;

  if (active_kv_tiles > 0) {
    issue_kv(0, 0);
    cp_async_wait<0>();
    __syncthreads();
  }

  auto process_kv_tile = [&](int kv_tile, bool check_kv_tail) {
    const int cur = kv_tile & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (kv_tile + 1) < active_kv_tiles;

    if (has_next) {
      issue_kv(nxt, kv_tile + 1);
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
        ldmatrix_x4(b0, b1, b2, b3,
                    &sK[cur][kr][swiz128_sm89(kr, ks * 2 + lb_c)]);
        mma_m16n8k32_e4m3_f16_sm89(s_h[n2][0], s_h[n2][1], q_reg[ks][0],
                                   q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0,
                                   b1);
        mma_m16n8k32_e4m3_f16_sm89(s_h[n2 + 1][0], s_h[n2 + 1][1], q_reg[ks][0],
                                   q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2,
                                   b3);
      }
    }

    // 2. Online Softmax (FP16 __hmax2 tile max + full FP32 o_f rescale)
    const int kv_base = kv_tile * BC;
    const bool need_causal_mask = CAUSAL && (kv_base + BC > q_block_row);
    const float k_sc = s_k_tile_scale[cur];
    const float qk_sc0 = s_q_sc[warp * 16 + grp] * k_sc;
    const float qk_sc1 = s_q_sc[warp * 16 + grp + 8] * k_sc;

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
        bool m00 = check_kv_tail && (col0 >= kv_tokens);
        bool m01 = check_kv_tail && (col0 + 1 >= kv_tokens);
        bool m10 = m00;
        bool m11 = m01;
        if constexpr (CAUSAL) {
          if (need_causal_mask) {
            const int g_row0 = q_block_row + warp * 16 + grp;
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
    if (kv_tile > 0 &&
        !__all_sync(0xFFFFFFFFU, (new_m0 == m0) && (new_m1 == m1))) {
      const float sp0 = fast_exp2f(m0 - new_m0);
      const float sp1 = fast_exp2f(m1 - new_m1);
      l0 *= sp0;
      l1 *= sp1;
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o_f[n][0] *= sp0;
        o_f[n][1] *= sp0;
        o_f[n][2] *= sp1;
        o_f[n][3] *= sp1;
      }
    }
    m0 = new_m0;
    m1 = new_m1;

    const float bias0 = LOG2_P_SCALE - new_m0;
    const float bias1 = LOG2_P_SCALE - new_m1;
    float tile_l0 = 0.0F;
    float tile_l1 = 0.0F;

    std::uint32_t pa[2][4];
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
        lo[j] = f2_to_e4m3x2_sm89(p0, p1);
        hi[j] = f2_to_e4m3x2_sm89(p2, p3);
      }
      pa[ks][0] = static_cast<std::uint32_t>(lo[0]) |
                  (static_cast<std::uint32_t>(lo[1]) << 16);
      pa[ks][1] = static_cast<std::uint32_t>(hi[0]) |
                  (static_cast<std::uint32_t>(hi[1]) << 16);
      pa[ks][2] = static_cast<std::uint32_t>(lo[2]) |
                  (static_cast<std::uint32_t>(lo[3]) << 16);
      pa[ks][3] = static_cast<std::uint32_t>(hi[2]) |
                  (static_cast<std::uint32_t>(hi[3]) << 16);
    }

    // 3. Per-tile P @ V on full-rate FP8->FP16 TC, promoted to FP32 o_f once
    //    per BC=64 tile (|tile sum| <= 64*16*16 = 16384 << 65504, zero overflow).
#pragma unroll
    for (int n2 = 0; n2 < 16; n2 += 2) {
      const int vr = n2 * 8 + lb_r;
      std::uint32_t d0 = 0U, d1 = 0U, d2 = 0U, d3 = 0U;
      std::uint32_t b0, b1, b2, b3;
      ldmatrix_x4(b0, b1, b2, b3, &sV[cur][vr][swiz64_sm89(vr, lb_c)]);
      mma_m16n8k32_e4m3_f16_sm89(d0, d1, pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                 b0, b1);
      mma_m16n8k32_e4m3_f16_sm89(d2, d3, pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                 b2, b3);
      ldmatrix_x4(b0, b1, b2, b3, &sV[cur][vr][swiz64_sm89(vr, 2 + lb_c)]);
      mma_m16n8k32_e4m3_f16_sm89(d0, d1, pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                 b0, b1);
      mma_m16n8k32_e4m3_f16_sm89(d2, d3, pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                 b2, b3);
      const float2 f00 =
          __half22float2(*reinterpret_cast<const __half2 *>(&d0));
      const float2 f01 =
          __half22float2(*reinterpret_cast<const __half2 *>(&d1));
      const float2 f10 =
          __half22float2(*reinterpret_cast<const __half2 *>(&d2));
      const float2 f11 =
          __half22float2(*reinterpret_cast<const __half2 *>(&d3));
      o_f[n2][0] += f00.x;
      o_f[n2][1] += f00.y;
      o_f[n2][2] += f01.x;
      o_f[n2][3] += f01.y;
      o_f[n2 + 1][0] += f10.x;
      o_f[n2 + 1][1] += f10.y;
      o_f[n2 + 1][2] += f11.x;
      o_f[n2 + 1][3] += f11.y;
    }

    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 1);
    tile_l0 += __shfl_xor_sync(0xFFFFFFFFU, tile_l0, 2);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 1);
    tile_l1 += __shfl_xor_sync(0xFFFFFFFFU, tile_l1, 2);
    l0 += tile_l0;
    l1 += tile_l1;

    if (has_next) {
      cp_async_wait<0>();
      __syncthreads();
    }
  };

  for (int kv_tile = 0; kv_tile < active_kv_tiles; ++kv_tile) {
    const bool check_kv_tail = !KV_ALIGNED && (kv_tile >= (kv_tokens >> 6));
    process_kv_tile(kv_tile, check_kv_tail);
  }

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
      const float2 vs = *reinterpret_cast<const float2 *>(&v_head_sc[d]);
      float v0 = o_f[n][row_slot * 2 + 0] * (factor * vs.x);
      float v1 = o_f[n][row_slot * 2 + 1] * (factor * vs.y);
      if constexpr (GATE == GateMode::PER_ELEMENT) {
        const float2 g01 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(gate_row + d));
        v0 *= fast_sigmoid_sm89(g01.x);
        v1 *= fast_sigmoid_sm89(g01.y);
      }
      *reinterpret_cast<__nv_bfloat162 *>(dst + d) =
          __floats2bfloat162_rn(v0, v1);
    }
  };
  emit_bf16_row(g_row0, factor0, 0);
  emit_bf16_row(g_row1, factor1, 1);
}

template <GateMode GATE, bool CAUSAL, bool FUSED_Q_ROPE = false>
void launch_fa2_sm89(const __nv_bfloat16 *q_bf16,
                     const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
                     const AttentionWorkspace &ws, int batch, int q_tokens,
                     int kv_tokens, int num_heads, int num_kv_heads,
                     cudaStream_t stream,
                     const __nv_bfloat16 *q_norm = nullptr,
                     const float *rope_cos = nullptr,
                     const float *rope_sin = nullptr,
                     float norm_eps = 1.0e-6F) {
  const int gqa_ratio = num_heads / num_kv_heads;
  const dim3 grid(static_cast<unsigned>((q_tokens + 127) / 128),
                  static_cast<unsigned>(num_heads),
                  static_cast<unsigned>(batch));
  constexpr auto fn_aligned =
      flash_attention_fp8_d128_sm89_kernel<GATE, CAUSAL, true, FUSED_Q_ROPE>;
  constexpr auto fn_unaligned =
      flash_attention_fp8_d128_sm89_kernel<GATE, CAUSAL, false, FUSED_Q_ROPE>;
  ensure_max_shared_carveout_sm89<fn_aligned>();
  ensure_max_shared_carveout_sm89<fn_unaligned>();
  if ((kv_tokens & 63) == 0) {
    fn_aligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps);
  } else {
    fn_unaligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        q_tokens, kv_tokens, num_heads, num_kv_heads, gqa_ratio, q_norm,
        rope_cos, rope_sin, norm_eps);
  }
  check_cuda(cudaPeekAtLastError(), "Launch SM89 FP8 FlashAttention-2");
}

void compute_v_head_scales_sm89(const __nv_bfloat16 *v_bf16, float *v_sc,
                                int batch, int kv_tokens, int num_kv_heads,
                                cudaStream_t stream) {
  const std::size_t sc_bytes =
      AttentionWorkspace::v_sc_bytes(batch, kv_tokens, num_kv_heads);
  check_cuda(cudaMemsetAsync(v_sc, 0, sc_bytes, stream),
             "Zero V_head_sc before reduction");
  const int chunks = (kv_tokens + 63) / 64;
  const int red_blocks = (chunks < 1) ? 1 : ((chunks > 32) ? 32 : chunks);
  const dim3 grid(static_cast<unsigned>(red_blocks),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  reduce_v_head_scale_sm89_kernel<<<grid, 256, 0, stream>>>(
      v_bf16, v_sc, kv_tokens, num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch reduce_v_head_scale_sm89_kernel");
}

} // namespace

template <>
void prequant_kv_fp8_arch<GpuArch::SM89>(
    const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const AttentionWorkspace &ws, int batch, int kv_tokens, int num_kv_heads,
    cudaStream_t stream) {
  compute_v_head_scales_sm89(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                             stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_sm89_kernel<true><<<grid, 128, 0, stream>>>(
      k_bf16, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM89 prequant_kv_fp8");
}

template <>
void prequant_v_fp8_arch<GpuArch::SM89>(const __nv_bfloat16 *v_bf16,
                                        const AttentionWorkspace &ws, int batch,
                                        int kv_tokens, int num_kv_heads,
                                        cudaStream_t stream) {
  compute_v_head_scales_sm89(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                             stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_sm89_kernel<false><<<grid, 128, 0, stream>>>(
      nullptr, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM89 prequant_v_fp8");
}

template <>
void flash_attention_d128_arch<GpuArch::SM89>(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, const AttentionWorkspace &ws, int batch,
    int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    GateMode gate_mode, bool causal, bool prequantized_kv,
    cudaStream_t stream) {
  if (causal && gate_mode != GateMode::NONE) {
    throw std::invalid_argument(
        "SM 89 FlashAttention-2 does not support causal + gated attention.");
  }
  if (!prequantized_kv) {
    prequant_kv_fp8_arch<GpuArch::SM89>(k_bf16, v_bf16, ws, batch, kv_tokens,
                                        num_kv_heads, stream);
  }
  if (causal) {
    launch_fa2_sm89<GateMode::NONE, true>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  } else if (gate_mode == GateMode::PER_ELEMENT) {
    launch_fa2_sm89<GateMode::PER_ELEMENT, false>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  } else {
    launch_fa2_sm89<GateMode::NONE, false>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream);
  }
}

void flash_attention_d128_rope_sm89(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *q_norm,
    const float *rope_cos, const float *rope_sin, float norm_eps,
    const __nv_bfloat16 *gate_logits, __nv_bfloat16 *out_bf16,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, GateMode gate_mode, cudaStream_t stream) {
  if (gate_mode == GateMode::PER_ELEMENT) {
    launch_fa2_sm89<GateMode::PER_ELEMENT, false, true>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin, norm_eps);
  } else {
    launch_fa2_sm89<GateMode::NONE, false, true>(
        q_bf16, gate_logits, out_bf16, ws, batch, q_tokens, kv_tokens,
        num_heads, num_kv_heads, stream, q_norm, rope_cos, rope_sin, norm_eps);
  }
}

} // namespace mdit::gpu
