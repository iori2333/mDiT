#include "cuda/arch/sm120/mma.cuh"
#include "cuda/attention.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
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

__device__ __forceinline__ float
decode_e4m3_nonneg_scale_attn(std::uint8_t bits) {
  const std::uint16_t h_bits = static_cast<std::uint16_t>(bits) << 7;
  return __half2float(__ushort_as_half(h_bits)) * 256.0F;
}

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
//     Grid: (min(num_kv_tiles, 64), num_kv_heads, batch), Block: 128 threads.
// ============================================================================
__global__ void reduce_v_head_scale_sm120_kernel(
    const __nv_bfloat16 *__restrict__ V, float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads) {
  constexpr int D = 128;
  const int d = static_cast<int>(threadIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int batch_idx = static_cast<int>(blockIdx.z);
  const std::size_t hidden_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t batch_off =
      static_cast<std::size_t>(batch_idx) * kv_tokens * hidden_stride;
  const std::size_t batch_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + head;

  float amax = 0.0F;
  const int stride = static_cast<int>(gridDim.x);
  for (int tok = static_cast<int>(blockIdx.x); tok < kv_tokens; tok += stride) {
    const float v = __bfloat162float(
        V[batch_off + static_cast<std::size_t>(tok) * hidden_stride + head_off +
          d]);
    amax = fmaxf(amax, fabsf(v));
  }
  const float vsc = fmaxf(amax, 1.0e-8F) * (1.0F / V_FP8_RANGE);
  atomic_max_nonneg_f32(&V_sc[batch_head * D + d], vsc);
}

// ============================================================================
// 1b. Pre-quantize K (optional, per-KV-tile scalar scale) and V (per-head
//     per-channel scale V_sc already computed by reduce_v_head_scale).
//     Grid: (num_kv_tiles, num_kv_heads, batch), Block: 128 threads.
// ============================================================================
template <bool DO_K>
__global__ void prequant_kv_fp8_sm120_kernel(
    const __nv_bfloat16 *__restrict__ K, const __nv_bfloat16 *__restrict__ V,
    std::uint8_t *__restrict__ K_fp8, float *__restrict__ K_sc,
    std::uint8_t *__restrict__ V_fp8_t, const float *__restrict__ V_sc,
    int kv_tokens, int num_kv_heads) {
  constexpr int BC = 64;
  constexpr int D = 128;
  __shared__ float s_k_max[BC];
  __shared__ float s_v_inv[D];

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

  // Quantize & transpose-permute V using per-head per-channel V_sc[batch_head, d].
  {
    const float vsc = fmaxf(V_sc[batch_head_idx * D + tid], 1.0e-8F);
    s_v_inv[tid] = 1.0F / vsc;
    __syncthreads();

    const int d_base = lane * 4;
    const int kv_warp_base = warp * 16;
    uint2 v_raw[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int g_kv = kv_base + kv_warp_base + r;
      if (g_kv < kv_tokens) {
        v_raw[r] = *reinterpret_cast<const uint2 *>(
            V + batch_bf16_off +
            static_cast<std::size_t>(g_kv) * hidden_stride + head_off + d_base);
      } else {
        v_raw[r] = make_uint2(0U, 0U);
      }
    }

    const float inv_v0 = s_v_inv[d_base + 0];
    const float inv_v1 = s_v_inv[d_base + 1];
    const float inv_v2 = s_v_inv[d_base + 2];
    const float inv_v3 = s_v_inv[d_base + 3];
    uint4 out_c[4];
    auto pack_word = [&](int r0, int r1, int r2, int r3, int widx) {
      const float2 a0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r0].x));
      const float2 b0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r0].y));
      const float2 a1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r1].x));
      const float2 b1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r1].y));
      const float2 a2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r2].x));
      const float2 b2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r2].y));
      const float2 a3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r3].x));
      const float2 b3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&v_raw[r3].y));
      const std::uint32_t w0 = static_cast<std::uint32_t>(
                                   f2_to_e4m3x2(a0.x * inv_v0, a1.x * inv_v0)) |
                               (static_cast<std::uint32_t>(
                                    f2_to_e4m3x2(a2.x * inv_v0, a3.x * inv_v0))
                                << 16);
      const std::uint32_t w1 = static_cast<std::uint32_t>(
                                   f2_to_e4m3x2(a0.y * inv_v1, a1.y * inv_v1)) |
                               (static_cast<std::uint32_t>(
                                    f2_to_e4m3x2(a2.y * inv_v1, a3.y * inv_v1))
                                << 16);
      const std::uint32_t w2 = static_cast<std::uint32_t>(
                                   f2_to_e4m3x2(b0.x * inv_v2, b1.x * inv_v2)) |
                               (static_cast<std::uint32_t>(
                                    f2_to_e4m3x2(b2.x * inv_v2, b3.x * inv_v2))
                                << 16);
      const std::uint32_t w3 = static_cast<std::uint32_t>(
                                   f2_to_e4m3x2(b0.y * inv_v3, b1.y * inv_v3)) |
                               (static_cast<std::uint32_t>(
                                    f2_to_e4m3x2(b2.y * inv_v3, b3.y * inv_v3))
                                << 16);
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
    const std::size_t tile_idx = batch_head_idx * num_kv_tiles + kv_tile;
    uint4 *v_dst = reinterpret_cast<uint4 *>(V_fp8_t + tile_idx * (D * BC));
    v_dst[(d_base + 0) * 4 + warp] = out_c[0];
    v_dst[(d_base + 1) * 4 + warp] = out_c[1];
    v_dst[(d_base + 2) * 4 + warp] = out_c[2];
    v_dst[(d_base + 3) * 4 + warp] = out_c[3];
  }
}

// ============================================================================
// 2. SM120 FP8->FP16 TC GQA + Gated + Causal FlashAttention-2 (3 CTAs/SM!)
//    - Direct FP16 MMA accumulation into o_h[16][2] (32 regs instead of 64!)
//      with overflow-free self-normalizing l<=2048 guard (|o_h| <= 49152 < 65504).
//    - Zero FP32 o_acc FMAs and zero V_sc SMEM loads inside the 511-tile loop!
//    - Per-KV-tile scalar K scale + FP16 __hmax2 max reduction.
//    - Single __syncthreads() per KV tile; 32.0 KiB SMEM -> 3 CTAs/SM = 6 warps/subcore!
// ============================================================================
template <GateMode GATE, bool CAUSAL, bool FUSED_NVFP4_OUT, bool KV_ALIGNED>
__global__ __launch_bounds__(256, 2) void flash_attention_fp8_d128_sm120_kernel(
    const __nv_bfloat16 *__restrict__ Q, const std::uint8_t *__restrict__ K_fp8,
    const float *__restrict__ K_sc, const std::uint8_t *__restrict__ V_fp8_t,
    const float *__restrict__ V_sc,
    const __nv_bfloat16 *__restrict__ gate_logits,
    __nv_bfloat16 *__restrict__ O, std::uint8_t *__restrict__ out_packed,
    std::uint8_t *__restrict__ out_scales, float *__restrict__ out_row_scales,
    int batch, int q_tokens, int kv_tokens, int num_heads, int num_kv_heads,
    int gqa_ratio) {
  constexpr int BR = 128;
  constexpr int BC = 64;
  constexpr int D = 128;
  constexpr float INV_SQRT_D_LOG2E = 0.08838834764831845F * LOG2_E;

  // Exactly 32.01 KiB SMEM -> 3 CTAs/SM = 99.1 KiB <= 102.4 KiB SM120 carveout!
  __shared__ alignas(16) uint4 sK[2][BC][8]; // reused as [128][8] for Q prolog
  __shared__ alignas(16) uint4 sV[2][D][4];  // reused as s_q_scale[128] in prolog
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

  const std::size_t hidden_stride = static_cast<std::size_t>(num_heads) * D;
  const std::size_t head_off = static_cast<std::size_t>(head) * D;
  const std::size_t q_batch_off =
      static_cast<std::size_t>(batch_idx) * q_tokens * hidden_stride;

  // Prolog: quantize 128 Q rows into sK and hoist Q scales into registers.
  float q_sc0_eff = 0.0F;
  float q_sc1_eff = 0.0F;
  {
    auto *sQ_flat = reinterpret_cast<uint4(*)[8]>(sK);
    auto *sQ_sc = reinterpret_cast<float *>(sV);
    const int warp_q_row = warp * 16;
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

  const int total_kv_tiles = (kv_tokens + BC - 1) / BC;
  int active_kv_tiles = total_kv_tiles;
  if constexpr (CAUSAL) {
    const int max_q = min(q_block_row + BR - 1, kv_tokens - 1);
    active_kv_tiles = min(total_kv_tiles, max_q / BC + 1);
  }
  const std::size_t batch_kv_head =
      static_cast<std::size_t>(batch_idx) * num_kv_heads + kv_head;
  const std::size_t head_tile_base =
      batch_kv_head * static_cast<std::size_t>(total_kv_tiles);

  const int k_r0 = tid >> 3;
  const int k_c = tid & 7;
  const int v_r0 = tid >> 2;
  const int v_c = tid & 3;

  auto issue_kv = [&](int st, int kv_tile) {
    const std::size_t tidx = head_tile_base + static_cast<std::size_t>(kv_tile);
    const std::uint8_t *kp = K_fp8 + tidx * (BC * D);
    cp_async_cg_16(&sK[st][k_r0][swiz128(k_r0, k_c)], kp + k_r0 * D + k_c * 16);
    cp_async_cg_16(&sK[st][k_r0 + 32][swiz128(k_r0 + 32, k_c)],
                   kp + (k_r0 + 32) * D + k_c * 16);
    const std::uint8_t *vp = V_fp8_t + tidx * (D * BC);
    cp_async_cg_16(&sV[st][v_r0][swiz64(v_r0, v_c)], vp + v_r0 * BC + v_c * 16);
    cp_async_cg_16(&sV[st][v_r0 + 64][swiz64(v_r0 + 64, v_c)],
                   vp + (v_r0 + 64) * BC + v_c * 16);
    if (tid == 0) {
      s_k_tile_scale[st] = K_sc[tidx];
    }
    cp_async_commit();
  };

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

  const int g_row0 = q_block_row + warp * 16 + grp;
  const int g_row1 = g_row0 + 8;

  issue_kv(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  auto process_kv_tile = [&](int kv_tile, bool check_kv_tail) {
    const int cur = kv_tile & 1;
    const int nxt = cur ^ 1;
    const bool has_next = (kv_tile + 1) < active_kv_tiles;

    if (has_next) {
      issue_kv(nxt, kv_tile + 1);
    }

    // 1. Q @ K^T (32 FP8->FP16 MMAs) — clean loop lets ptxas pipeline with 0 spills!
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
                              q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
        mma_m16n8k32_e4m3_f16(s_h[n2 + 1][0], s_h[n2 + 1][1], q_reg[ks][0],
                              q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3);
      }
    }

    // 2. Online Softmax (FP16 __hmax2 max + FP16 o_h rescale)
    const int kv_base = kv_tile * BC;
    const bool need_causal_mask = CAUSAL && (kv_base + BC > q_block_row);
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
        bool m00 = check_kv_tail && (col0 >= kv_tokens);
        bool m01 = check_kv_tail && (col0 + 1 >= kv_tokens);
        bool m10 = m00;
        bool m11 = m01;
        if constexpr (CAUSAL) {
          if (need_causal_mask) {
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

    // Sequential ks=0 then ks=1 with direct FP16 o_h MMA accumulation (zero spills!).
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
        ldmatrix_x4(b0, b1, b2, b3,
                    &sV[cur][vr][swiz64(vr, ks * 2 + lb_c)]);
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
  };

  if constexpr (KV_ALIGNED) {
#pragma unroll 1
    for (int kv_tile = 0; kv_tile < active_kv_tiles; ++kv_tile) {
      process_kv_tile(kv_tile, false);
    }
  } else {
    const int full_tiles = min(active_kv_tiles, kv_tokens / BC);
#pragma unroll 1
    for (int kv_tile = 0; kv_tile < full_tiles; ++kv_tile) {
      process_kv_tile(kv_tile, false);
    }
#pragma unroll 1
    for (int kv_tile = full_tiles; kv_tile < active_kv_tiles; ++kv_tile) {
      process_kv_tile(kv_tile, true);
    }
  }

  // Epilogue: multiply ONCE by per-head per-channel V_sc[batch_kv_head, d]!
  const float *v_head_sc = V_sc + batch_kv_head * D;
  float factor0 = (l0 > 0.0F) ? (1.0F / l0) : 0.0F;
  float factor1 = (l1 > 0.0F) ? (1.0F / l1) : 0.0F;
  if constexpr (GATE == GateMode::PER_HEAD) {
    const std::size_t gate_batch_off =
        static_cast<std::size_t>(batch_idx) * q_tokens * num_heads;
    if (g_row0 < q_tokens) {
      const float logit0 = __bfloat162float(
          gate_logits[gate_batch_off +
                      static_cast<std::size_t>(g_row0) * num_heads + head]);
      factor0 *= 2.0F * fast_sigmoid(logit0);
    }
    if (g_row1 < q_tokens) {
      const float logit1 = __bfloat162float(
          gate_logits[gate_batch_off +
                      static_cast<std::size_t>(g_row1) * num_heads + head]);
      factor1 *= 2.0F * fast_sigmoid(logit1);
    }
  }

  if constexpr (FUSED_NVFP4_OUT) {
    // Stage o_h[16][2] into dead sK/sV SMEM so all 32 accumulator registers
    // die before NVFP4 quantization (0 local memory spills).
    __syncthreads();
    auto *sO0 = reinterpret_cast<__half2(*)[64]>(sK);
    auto *sO1 = reinterpret_cast<__half2(*)[64]>(sV);
    const int warp_s_row = warp * 8 + grp;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      sO0[warp_s_row][n * 4 + t] =
          *reinterpret_cast<const __half2 *>(&o_h[n][0]);
      sO1[warp_s_row][n * 4 + t] =
          *reinterpret_cast<const __half2 *>(&o_h[n][1]);
    }
    __syncwarp();

    constexpr float FIXED_S2 = 0.125F; // covers block amax up to 336.0
    constexpr float INV_6_S2 = 1.0F / (6.0F * FIXED_S2);
    const int lane_grp_base = lane & ~3;
    const std::size_t total_rows =
        static_cast<std::size_t>(batch) * static_cast<std::size_t>(q_tokens);
    const std::size_t rows_even =
        (total_rows + 1U) & ~static_cast<std::size_t>(1U);
    const std::size_t packed_stride =
        static_cast<std::size_t>(num_heads) * (D / 2);
    const std::size_t head_packed_off =
        static_cast<std::size_t>(head) * (D / 2);
    const int d_thread_base = t * 32;

#pragma unroll 1
    for (int r_pass = 0; r_pass < 2; ++r_pass) {
      const __half2 *row_h2 =
          (r_pass == 0) ? sO0[warp_s_row] : sO1[warp_s_row];
      const int local_row = (r_pass == 0) ? g_row0 : g_row1;
      const float factor = (r_pass == 0) ? factor0 : factor1;
      const std::size_t flat_row =
          static_cast<std::size_t>(batch_idx) * q_tokens +
          static_cast<std::size_t>(local_row);
      const __nv_bfloat16 *gate_row = nullptr;
      if constexpr (GATE == GateMode::PER_ELEMENT) {
        if (local_row < q_tokens) {
          gate_row = gate_logits + q_batch_off +
                     static_cast<std::size_t>(local_row) * hidden_stride +
                     head_off;
        }
      }

      std::uint32_t sc_pair_u32 = 0U;
#pragma unroll 1
      for (int k = 0; k < 2; ++k) {
        const int d0 = d_thread_base + k * 16;
        auto load_scaled4 = [&](int dq, float &x0, float &x1, float &x2,
                                float &x3) {
          const uint2 hu = *reinterpret_cast<const uint2 *>(row_h2 + dq / 2);
          const float4 vs = *reinterpret_cast<const float4 *>(v_head_sc + dq);
          const float2 p0 =
              __half22float2(*reinterpret_cast<const __half2 *>(&hu.x));
          const float2 p1 =
              __half22float2(*reinterpret_cast<const __half2 *>(&hu.y));
          x0 = p0.x * (factor * vs.x);
          x1 = p0.y * (factor * vs.y);
          x2 = p1.x * (factor * vs.z);
          x3 = p1.y * (factor * vs.w);
          if constexpr (GATE == GateMode::PER_ELEMENT) {
            if (local_row < q_tokens) {
              const uint2 g = *reinterpret_cast<const uint2 *>(gate_row + dq);
              const float2 gf0 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162 *>(&g.x));
              const float2 gf1 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162 *>(&g.y));
              x0 *= fast_sigmoid(gf0.x);
              x1 *= fast_sigmoid(gf0.y);
              x2 *= fast_sigmoid(gf1.x);
              x3 *= fast_sigmoid(gf1.y);
            }
          }
        };

        float bmax = 0.0F;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          float x0, x1, x2, x3;
          load_scaled4(d0 + q * 4, x0, x1, x2, x3);
          bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x0), fabsf(x1)),
                                   fmaxf(fabsf(x2), fabsf(x3))));
        }

        std::uint8_t e4m3_bits = 0U;
        float inv_eff = 0.0F;
        if (bmax > 0.0F) {
          e4m3_bits = static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(
              bmax * INV_6_S2, __NV_SATFINITE, __NV_E4M3));
          const float eff =
              decode_e4m3_nonneg_scale_attn(e4m3_bits) * FIXED_S2;
          if (eff > 0.0F) {
            inv_eff = 1.0F / eff;
          }
        }
        std::uint32_t w0 = 0U;
        std::uint32_t w1 = 0U;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          float x0, x1, x2, x3;
          load_scaled4(d0 + q * 4, x0, x1, x2, x3);
          const std::uint32_t b_lo = static_cast<std::uint8_t>(
              __nv_cvt_float2_to_fp4x2(make_float2(x0 * inv_eff, x1 * inv_eff),
                                       __NV_E2M1, cudaRoundNearest));
          const std::uint32_t b_hi = static_cast<std::uint8_t>(
              __nv_cvt_float2_to_fp4x2(make_float2(x2 * inv_eff, x3 * inv_eff),
                                       __NV_E2M1, cudaRoundNearest));
          const std::uint32_t pair16 = b_lo | (b_hi << 8);
          if (q < 2) {
            w0 |= pair16 << (q * 16);
          } else {
            w1 |= pair16 << ((q - 2) * 16);
          }
        }
        if (local_row < q_tokens) {
          *reinterpret_cast<uint2 *>(out_packed + flat_row * packed_stride +
                                     head_packed_off + (d0 >> 1)) =
              make_uint2(w0, w1);
        }
        sc_pair_u32 |= static_cast<std::uint32_t>(e4m3_bits) << (k * 8);
      }

      const std::uint32_t s0 =
          __shfl_sync(0xFFFFFFFFU, sc_pair_u32, lane_grp_base + 0);
      const std::uint32_t s1 =
          __shfl_sync(0xFFFFFFFFU, sc_pair_u32, lane_grp_base + 1);
      const std::uint32_t s2 =
          __shfl_sync(0xFFFFFFFFU, sc_pair_u32, lane_grp_base + 2);
      const std::uint32_t s3 =
          __shfl_sync(0xFFFFFFFFU, sc_pair_u32, lane_grp_base + 3);
      if (t == 0 && local_row < q_tokens) {
        const std::uint32_t s_lo = s0 | (s1 << 16);
        const std::uint32_t s_hi = s2 | (s3 << 16);
        auto *sc_u2 = reinterpret_cast<uint2 *>(out_scales);
        sc_u2[static_cast<std::size_t>(head) * rows_even + flat_row] =
            make_uint2(s_lo, s_hi);
        if ((total_rows & 1U) != 0U && flat_row + 1U == total_rows) {
          sc_u2[static_cast<std::size_t>(head) * rows_even + total_rows] =
              make_uint2(0U, 0U);
        }
        if (head == 0) {
          out_row_scales[flat_row] = FIXED_S2;
        }
      }
    }
  } else {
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
                   static_cast<std::size_t>(local_row) * hidden_stride +
                   head_off;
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
}

template <GateMode GATE, bool CAUSAL, bool FUSED_NVFP4_OUT>
void launch_fa2_sm120(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, std::uint8_t *out_packed,
    std::uint8_t *out_block_scales, float *out_row_scales,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, cudaStream_t stream) {
  const int gqa_ratio = num_heads / num_kv_heads;
  const dim3 grid(static_cast<unsigned>((q_tokens + 127) / 128),
                  static_cast<unsigned>(num_heads),
                  static_cast<unsigned>(batch));
  constexpr auto fn_aligned =
      flash_attention_fp8_d128_sm120_kernel<GATE, CAUSAL, FUSED_NVFP4_OUT,
                                            true>;
  constexpr auto fn_unaligned =
      flash_attention_fp8_d128_sm120_kernel<GATE, CAUSAL, FUSED_NVFP4_OUT,
                                            false>;
  ensure_max_shared_carveout<fn_aligned>();
  ensure_max_shared_carveout<fn_unaligned>();
  if ((kv_tokens & 63) == 0) {
    fn_aligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        out_packed, out_block_scales, out_row_scales, batch, q_tokens,
        kv_tokens, num_heads, num_kv_heads, gqa_ratio);
  } else {
    fn_unaligned<<<grid, 256, 0, stream>>>(
        q_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, gate_logits, out_bf16,
        out_packed, out_block_scales, out_row_scales, batch, q_tokens,
        kv_tokens, num_heads, num_kv_heads, gqa_ratio);
  }
  check_cuda(cudaPeekAtLastError(), "Launch SM120 FP8 FlashAttention-2");
}

void compute_v_head_scales_sm120(const __nv_bfloat16 *v_bf16, float *v_sc,
                                 int batch, int kv_tokens, int num_kv_heads,
                                 cudaStream_t stream) {
  const std::size_t sc_bytes =
      AttentionWorkspace::v_sc_bytes(batch, kv_tokens, num_kv_heads);
  check_cuda(cudaMemsetAsync(v_sc, 0, sc_bytes, stream),
             "Zero V_head_sc before reduction");
  const int red_blocks = (kv_tokens < 64) ? kv_tokens : 64;
  const dim3 grid(static_cast<unsigned>(red_blocks),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  reduce_v_head_scale_sm120_kernel<<<grid, 128, 0, stream>>>(
      v_bf16, v_sc, kv_tokens, num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch reduce_v_head_scale_sm120_kernel");
}

} // namespace

template <>
void prequant_kv_fp8_arch<GpuArch::SM120>(
    const __nv_bfloat16 *k_bf16, const __nv_bfloat16 *v_bf16,
    const AttentionWorkspace &ws, int batch, int kv_tokens, int num_kv_heads,
    cudaStream_t stream) {
  compute_v_head_scales_sm120(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                              stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_sm120_kernel<true><<<grid, 128, 0, stream>>>(
      k_bf16, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM120 prequant_kv_fp8");
}

template <>
void prequant_v_fp8_arch<GpuArch::SM120>(const __nv_bfloat16 *v_bf16,
                                         const AttentionWorkspace &ws,
                                         int batch, int kv_tokens,
                                         int num_kv_heads,
                                         cudaStream_t stream) {
  compute_v_head_scales_sm120(v_bf16, ws.v_sc, batch, kv_tokens, num_kv_heads,
                              stream);
  const int num_kv_tiles = (kv_tokens + 63) / 64;
  const dim3 grid(static_cast<unsigned>(num_kv_tiles),
                  static_cast<unsigned>(num_kv_heads),
                  static_cast<unsigned>(batch));
  prequant_kv_fp8_sm120_kernel<false><<<grid, 128, 0, stream>>>(
      nullptr, v_bf16, ws.k_fp8, ws.k_sc, ws.v_fp8_t, ws.v_sc, kv_tokens,
      num_kv_heads);
  check_cuda(cudaPeekAtLastError(), "Launch SM120 prequant_v_fp8");
}

template <>
void flash_attention_d128_arch<GpuArch::SM120>(
    const __nv_bfloat16 *q_bf16, const __nv_bfloat16 *k_bf16,
    const __nv_bfloat16 *v_bf16, const __nv_bfloat16 *gate_logits,
    __nv_bfloat16 *out_bf16, std::uint8_t *out_packed,
    std::uint8_t *out_block_scales, float *out_row_scales,
    const AttentionWorkspace &ws, int batch, int q_tokens, int kv_tokens,
    int num_heads, int num_kv_heads, GateMode gate_mode, bool causal,
    bool prequantized_kv, bool fused_nvfp4_out, cudaStream_t stream) {
  if (causal && gate_mode != GateMode::NONE) {
    throw std::invalid_argument(
        "SM 120 FlashAttention-2 does not support causal + gated attention.");
  }
  if (!prequantized_kv) {
    prequant_kv_fp8_arch<GpuArch::SM120>(k_bf16, v_bf16, ws, batch, kv_tokens,
                                         num_kv_heads, stream);
  }
  if (fused_nvfp4_out) {
    if (causal) {
      launch_fa2_sm120<GateMode::NONE, true, true>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else if (gate_mode == GateMode::PER_ELEMENT) {
      launch_fa2_sm120<GateMode::PER_ELEMENT, false, true>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else if (gate_mode == GateMode::PER_HEAD) {
      launch_fa2_sm120<GateMode::PER_HEAD, false, true>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else {
      launch_fa2_sm120<GateMode::NONE, false, true>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    }
  } else {
    if (causal) {
      launch_fa2_sm120<GateMode::NONE, true, false>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else if (gate_mode == GateMode::PER_ELEMENT) {
      launch_fa2_sm120<GateMode::PER_ELEMENT, false, false>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else if (gate_mode == GateMode::PER_HEAD) {
      launch_fa2_sm120<GateMode::PER_HEAD, false, false>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    } else {
      launch_fa2_sm120<GateMode::NONE, false, false>(
          q_bf16, gate_logits, out_bf16, out_packed, out_block_scales,
          out_row_scales, ws, batch, q_tokens, kv_tokens, num_heads,
          num_kv_heads, stream);
    }
  }
}

} // namespace mdit::gpu
