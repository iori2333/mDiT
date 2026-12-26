#include "cuda/arch/sm89/mma.cuh"
#include "cuda/nvfp4.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace mdit::gpu {
namespace {

__device__ __forceinline__ int swizzle_64b_chunk_sm89(int row, int chunk) {
  // 4 x 16B chunks per row (64 B = 16 banks): XOR by (row >> 1) & 3 makes
  // 8 consecutive rows cover all 32 banks with zero STS.128 / LDSM conflicts.
  return chunk ^ ((row >> 1) & 3);
}

template <auto KernelFn> void ensure_sm89_max_smem_carveout() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM89 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM89 max shared memory carveout");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// 1. W4A8 FP8 Tensor Core GEMM (ActFormat::FP8 x tiled lane-interleaved NVFP4)
//    4 warps (1 M x 4 N), BM=128, BN=64, BK=64. Load-time tiling into
//    [N/64, K/64, 128] uint4 (lane-interleaved + even/odd nibble repacked for
//    pure-ALU SM89 E2M1->FP16->FP8 unpack hidden behind FP8->FP16 MMAs) +
//    [N/64, K/64, 16] uint4 scales (zero extra VRAM, coalesced cp.async.cg.16).
// ============================================================================

constexpr int W4A8_BM = 128;
constexpr int W4A8_BN = 64;
constexpr int W4A8_BK = 64;
constexpr int W4A8_STAGES = 3;
constexpr int W4A8_THREADS = 128; // 4 warps: 1 M x 4 N
constexpr int W4A8_WARPS_N = 4;
constexpr int W4A8_WARP_M_TILES = W4A8_BM / 16;                 // 8 (128 rows)
constexpr int W4A8_WARP_N_TILES = (W4A8_BN / W4A8_WARPS_N) / 8; // 2 (16 cols)
constexpr int W4A8_CTA_GROUP_M = 4;

__device__ __forceinline__ uint4 permute_w4a8_lanes_u4_sm89(uint4 raw) {
  return make_uint4(
      repack_e2m1x8_for_sm89((raw.x & 0xFFFFU) | ((raw.z & 0xFFFFU) << 16)),
      repack_e2m1x8_for_sm89((raw.x >> 16) | (raw.z & 0xFFFF0000U)),
      repack_e2m1x8_for_sm89((raw.y & 0xFFFFU) | ((raw.w & 0xFFFFU) << 16)),
      repack_e2m1x8_for_sm89((raw.y >> 16) | (raw.w & 0xFFFF0000U)));
}

// One-time load-phase tiling + SM89 nibble repack for W4A8 when N % 64 == 0
// and K % 64 == 0 (identical byte footprint, zero extra VRAM).
__global__ void repack_nvfp4_w4a8_sm89_kernel(
    const std::uint8_t *__restrict__ src_packed,
    const std::uint8_t *__restrict__ src_scales, uint4 *__restrict__ dst_packed,
    std::uint32_t *__restrict__ dst_scales, int in_features, int out_features) {
  const int num_k64 = in_features / W4A8_BK;
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int tn = tile_idx / num_k64;
  const int kt = tile_idx % num_k64;
  const int tid = static_cast<int>(threadIdx.x);
  const int b_row = tid >> 1;
  const int b_chunk = tid & 1;

  const std::size_t k_packed_stride = static_cast<std::size_t>(in_features) / 2;
  const std::size_t k_scale_stride =
      static_cast<std::size_t>(in_features) / NVFP4_BLOCK_SIZE;

  const int g_n = tn * W4A8_BN + b_row;
  const uint4 raw = *reinterpret_cast<const uint4 *>(
      src_packed + static_cast<std::size_t>(g_n) * k_packed_stride +
      static_cast<std::size_t>(kt) * 32U +
      static_cast<std::size_t>(b_chunk) * 16U);
  dst_packed[static_cast<std::size_t>(tile_idx) * 128U + tid] =
      permute_w4a8_lanes_u4_sm89(raw);

  if (tid < W4A8_BN) {
    const int g_s = tn * W4A8_BN + tid;
    dst_scales[static_cast<std::size_t>(tile_idx) * W4A8_BN + tid] =
        *reinterpret_cast<const std::uint32_t *>(
            src_scales + static_cast<std::size_t>(g_s) * k_scale_stride +
            static_cast<std::size_t>(kt) * 4U);
  }
}

// General W4A8 fallback kernel (unaligned K/N tails or K > 16384) with
// periodic FP16->FP32 promotion every K=1024.
template <bool HAS_BIAS, bool FULL_K64_N64, bool ACCUMULATE = false>
__global__ __launch_bounds__(W4A8_THREADS, 3) void nvfp4_w4a8_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8, const float *__restrict__ x_scales,
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2_x256,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  __shared__ alignas(16) uint4 s_a[W4A8_STAGES][W4A8_BM][4];
  __shared__ alignas(16) uint4 s_b[W4A8_STAGES][W4A8_BN][2];
  __shared__ alignas(16) std::uint32_t s_sb[W4A8_STAGES][W4A8_BN];

  constexpr std::uint32_t A_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0]));
  constexpr std::uint32_t B_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_b[0]));
  constexpr std::uint32_t SB_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_sb[0]));
  constexpr std::uint32_t A_MT_BYTES = 16U * 4U * sizeof(uint4); // 1024 B

  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = (out_features + W4A8_BN - 1) / W4A8_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * W4A8_BM;
  const int block_n = tile_n * W4A8_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_n_base = warp_id * (W4A8_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;

  const std::uint32_t s_a_ldm_0 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, ld_a_c)]);
  const std::uint32_t s_a_ldm_1 = smem_addr_u32(
      &s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, 2 + ld_a_c)]);

  const int num_k_tiles = (in_features + W4A8_BK - 1) / W4A8_BK;
  const std::size_t k_packed_stride = static_cast<std::size_t>(in_features) / 2;
  const std::size_t k_scale_stride =
      static_cast<std::size_t>(in_features) / NVFP4_BLOCK_SIZE;

  const int a_col_chunk = tid & 3;
  const int a_row_base = tid >> 2;
  const std::uint8_t *a_row_ptr[4];
  bool a_row_valid[4];
  std::uint32_t s_a_load_addr[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = a_row_base + p * 32;
    const int g_row = block_m + r;
    a_row_valid[p] = g_row < rows;
    a_row_ptr[p] =
        a_row_valid[p]
            ? (x_fp8 + static_cast<std::size_t>(g_row) * in_features +
               a_col_chunk * 16)
            : x_fp8;
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_64b_chunk_sm89(r, a_col_chunk)]);
  }

  const int b_row = tid >> 1;
  const int b_chunk = tid & 1;
  const int b_swizzled = b_chunk ^ ((b_row >> 2) & 1);
  const int g_b_row = block_n + b_row;
  const bool b_row_valid = FULL_K64_N64 || (g_b_row < out_features);
  const std::uint32_t s_b_load_addr = smem_addr_u32(&s_b[0][b_row][b_swizzled]);
  const std::uint8_t *b_src_base =
      FULL_K64_N64 ? (w_packed +
                      static_cast<std::size_t>(tile_n) *
                          static_cast<std::size_t>(num_k_tiles) * 2048U +
                      static_cast<std::size_t>(tid) * 16U)
                   : nullptr;

  constexpr int SB_VEC_LOADS = W4A8_BN / 4;
  const std::uint32_t s_sb_load_addr =
      (tid < SB_VEC_LOADS) ? smem_addr_u32(&s_sb[0][tid * 4]) : 0U;
  const std::uint8_t *sb_src_base =
      (FULL_K64_N64 && tid < SB_VEC_LOADS)
          ? (w_scales +
             static_cast<std::size_t>(tile_n) *
                 static_cast<std::size_t>(num_k_tiles) * 256U +
             static_cast<std::size_t>(tid) * 16U)
          : nullptr;

  auto issue_stage_load = [&](int stage, int kt) {
    const int k_tile = kt * W4A8_BK;
    const std::uint32_t a_stage_off =
        static_cast<std::uint32_t>(stage) * A_STAGE_BYTES;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const bool valid =
          FULL_K64_N64 ? a_row_valid[p]
                       : (a_row_valid[p] &&
                          (k_tile + a_col_chunk * 16 + 16 <= in_features));
      cp_async_cg_16_addr(s_a_load_addr[p] + a_stage_off, a_row_ptr[p] + k_tile,
                          valid);
    }

    if constexpr (FULL_K64_N64) {
      cp_async_cg_16_addr(
          s_b_load_addr + static_cast<std::uint32_t>(stage) * B_STAGE_BYTES,
          b_src_base + static_cast<std::size_t>(kt) * 2048U, true);
      if (tid < SB_VEC_LOADS) {
        cp_async_cg_16_addr(
            s_sb_load_addr + static_cast<std::uint32_t>(stage) * SB_STAGE_BYTES,
            sb_src_base + static_cast<std::size_t>(kt) * 256U, true);
      }
    } else {
      const int b_k_col = k_tile + b_chunk * 32;
      uint4 val = make_uint4(0U, 0U, 0U, 0U);
      if (b_row_valid) {
        const std::uint8_t *row_ptr =
            w_packed + static_cast<std::size_t>(g_b_row) * k_packed_stride;
        if (b_k_col + 16 <= in_features) {
          const uint2 lo =
              *reinterpret_cast<const uint2 *>(row_ptr + (b_k_col >> 1));
          val.x = lo.x;
          val.y = lo.y;
        }
        if (b_k_col + 32 <= in_features) {
          const uint2 hi =
              *reinterpret_cast<const uint2 *>(row_ptr + (b_k_col >> 1) + 8);
          val.z = hi.x;
          val.w = hi.y;
        }
      }
      s_b[stage][b_row][b_swizzled] = permute_w4a8_lanes_u4_sm89(val);

      if (tid < W4A8_BN) {
        const int g_s_row = block_n + tid;
        const int s_k_idx = k_tile / NVFP4_BLOCK_SIZE;
        std::uint32_t packed_s = 0U;
        if (g_s_row < out_features) {
          const std::uint8_t *s_ptr =
              w_scales + static_cast<std::size_t>(g_s_row) * k_scale_stride;
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            if (s_k_idx + ks < static_cast<int>(k_scale_stride)) {
              packed_s |= static_cast<std::uint32_t>(s_ptr[s_k_idx + ks])
                          << (ks * 8);
            }
          }
        }
        s_sb[stage][tid] = packed_s;
      }
    }
    cp_async_commit();
  };

  float acc[W4A8_WARP_M_TILES][W4A8_WARP_N_TILES][4];
  std::uint32_t acc_h[W4A8_WARP_M_TILES][W4A8_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < W4A8_WARP_N_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
      acc_h[m][n][0] = 0U;
      acc_h[m][n][1] = 0U;
    }
  }

  issue_stage_load(0, 0);
  if (num_k_tiles > 1) {
    issue_stage_load(1, 1);
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
  __syncthreads();

  const int b_r0 = warp_n_base + group_in_warp;
  const int b_r1 = warp_n_base + 8 + group_in_warp;
  const int b_swiz0_k0 = 0 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k0 = 0 ^ ((b_r1 >> 2) & 1);
  const int b_swiz0_k1 = 1 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k1 = 1 ^ ((b_r1 >> 2) & 1);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt % W4A8_STAGES;
    const int prefetch_kt = kt + (W4A8_STAGES - 1);
    if (prefetch_kt < num_k_tiles) {
      issue_stage_load(prefetch_kt % W4A8_STAGES, prefetch_kt);
    }

    const std::uint32_t sc_word0 = s_sb[cur][b_r0];
    const std::uint32_t sc_word1 = s_sb[cur][b_r1];
    const std::uint32_t w0_k0 = reinterpret_cast<const std::uint32_t *>(
        &s_b[cur][b_r0][b_swiz0_k0])[thread_in_group];
    const std::uint32_t w1_k0 = reinterpret_cast<const std::uint32_t *>(
        &s_b[cur][b_r1][b_swiz1_k0])[thread_in_group];

    std::uint32_t b0_0, b1_0, b0_1, b1_1;
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w0_k0, sc_word0, b0_0,
                                                      b1_0);
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w1_k0, sc_word1, b0_1,
                                                      b1_1);

    std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;

    const std::uint32_t cur_a_off =
        static_cast<std::uint32_t>(cur) * A_STAGE_BYTES;
    const std::uint32_t ldm_base0 = s_a_ldm_0 + cur_a_off;
    const std::uint32_t ldm_base1 = s_a_ldm_1 + cur_a_off;

    std::uint32_t a_buf[2][4];
    ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                     ldm_base0);

#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base0 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base1);
      }
      if (mt == 2) {
        const std::uint32_t w0_k1 = reinterpret_cast<const std::uint32_t *>(
            &s_b[cur][b_r0][b_swiz0_k1])[thread_in_group];
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w0_k1, sc_word0,
                                                          nb0_0, nb1_0);
      } else if (mt == 4) {
        const std::uint32_t w1_k1 = reinterpret_cast<const std::uint32_t *>(
            &s_b[cur][b_r1][b_swiz1_k1])[thread_in_group];
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w1_k1, sc_word1,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base1 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

    if ((kt & 15) == 15 || (kt + 1 == num_k_tiles)) {
#pragma unroll
      for (int m = 0; m < W4A8_WARP_M_TILES; ++m) {
#pragma unroll
        for (int n = 0; n < W4A8_WARP_N_TILES; ++n) {
          const float2 f0 = __half22float2(
              *reinterpret_cast<const __half2 *>(&acc_h[m][n][0]));
          const float2 f1 = __half22float2(
              *reinterpret_cast<const __half2 *>(&acc_h[m][n][1]));
          acc[m][n][0] += f0.x;
          acc[m][n][1] += f0.y;
          acc[m][n][2] += f1.x;
          acc[m][n][3] += f1.y;
          acc_h[m][n][0] = 0U;
          acc_h[m][n][1] = 0U;
        }
      }
    }

    if (kt + 1 < num_k_tiles) {
      if (prefetch_kt < num_k_tiles) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
    }
  }

  float row_scale0[W4A8_WARP_M_TILES];
  float row_scale1[W4A8_WARP_M_TILES];
#pragma unroll
  for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    row_scale0[mt] = (row0 < rows) ? (x_scales[row0] * scale_2_x256) : 0.0F;
    row_scale1[mt] = (row1 < rows) ? (x_scales[row1] * scale_2_x256) : 0.0F;
  }

#pragma unroll
  for (int nt = 0; nt < W4A8_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
    if (!FULL_K64_N64 && col >= out_features) {
      continue;
    }
    float bias0 = 0.0F;
    float bias1 = 0.0F;
    if constexpr (HAS_BIAS) {
      const __nv_bfloat162 b_vec =
          *reinterpret_cast<const __nv_bfloat162 *>(bias + col);
      bias0 = __bfloat162float(__low2bfloat16(b_vec));
      bias1 = __bfloat162float(__high2bfloat16(b_vec));
    }
#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int row0 = block_m + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      if (row0 < rows) {
        const float rs0 = row_scale0[mt];
        float y0 = HAS_BIAS ? __fmaf_rn(acc[mt][nt][0], rs0, bias0)
                            : (acc[mt][nt][0] * rs0);
        float y1 = HAS_BIAS ? __fmaf_rn(acc[mt][nt][1], rs0, bias1)
                            : (acc[mt][nt][1] * rs0);
        auto *dst0 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst0);
          y0 += prev.x;
          y1 += prev.y;
        }
        *dst0 = __floats2bfloat162_rn(y0, y1);
      }
      if (row1 < rows) {
        const float rs1 = row_scale1[mt];
        float y2 = HAS_BIAS ? __fmaf_rn(acc[mt][nt][2], rs1, bias0)
                            : (acc[mt][nt][2] * rs1);
        float y3 = HAS_BIAS ? __fmaf_rn(acc[mt][nt][3], rs1, bias1)
                            : (acc[mt][nt][3] * rs1);
        auto *dst1 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst1);
          y2 += prev.x;
          y3 += prev.y;
        }
        *dst1 = __floats2bfloat162_rn(y2, y3);
      }
    }
  }
}

// Fast-path W4A8 kernel for full K%64==0, N%64==0, K<=16384 with per-row
// activation scale (|x_fp8|<=16, |w_fp8|<=10.5): accumulates directly in FP16
// `acc_h` throughout the K-loop and promotes to FP32 once in the epilogue.
template <bool HAS_BIAS, bool ACCUMULATE = false>
__global__
__launch_bounds__(W4A8_THREADS, 4) void nvfp4_w4a8_fp16acc_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2_x256,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  constexpr int FP16_STAGES = 2;
  __shared__ alignas(16) uint4 s_a[FP16_STAGES][W4A8_BM][4];
  __shared__ alignas(16) uint4 s_b[FP16_STAGES][W4A8_BN][2];
  __shared__ alignas(16) std::uint32_t s_sb[FP16_STAGES][W4A8_BN];

  constexpr std::uint32_t A_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0]));
  constexpr std::uint32_t B_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_b[0]));
  constexpr std::uint32_t SB_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_sb[0]));
  constexpr std::uint32_t A_MT_BYTES = 16U * 4U * sizeof(uint4);

  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = out_features / W4A8_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * W4A8_BM;
  const int block_n = tile_n * W4A8_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_n_base = warp_id * (W4A8_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;

  const std::uint32_t s_a_ldm_0 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, ld_a_c)]);
  const std::uint32_t s_a_ldm_1 = smem_addr_u32(
      &s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, 2 + ld_a_c)]);

  const int num_k_tiles = in_features / W4A8_BK;

  const int a_col_chunk = tid & 3;
  const int a_row_base = tid >> 2;
  const std::uint8_t *a_row_ptr[4];
  bool a_row_valid[4];
  std::uint32_t s_a_load_addr[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = a_row_base + p * 32;
    const int g_row = block_m + r;
    a_row_valid[p] = g_row < rows;
    a_row_ptr[p] =
        a_row_valid[p]
            ? (x_fp8 + static_cast<std::size_t>(g_row) * in_features +
               a_col_chunk * 16)
            : x_fp8;
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_64b_chunk_sm89(r, a_col_chunk)]);
  }

  const int b_row = tid >> 1;
  const int b_chunk = tid & 1;
  const int b_swizzled = b_chunk ^ ((b_row >> 2) & 1);
  const std::uint32_t s_b_load_addr = smem_addr_u32(&s_b[0][b_row][b_swizzled]);
  const std::uint8_t *b_src_base = w_packed +
                                   static_cast<std::size_t>(tile_n) *
                                       static_cast<std::size_t>(num_k_tiles) *
                                       2048U +
                                   static_cast<std::size_t>(tid) * 16U;

  constexpr int SB_VEC_LOADS = W4A8_BN / 4;
  const std::uint32_t s_sb_load_addr =
      (tid < SB_VEC_LOADS) ? smem_addr_u32(&s_sb[0][tid * 4]) : 0U;
  const std::uint8_t *sb_src_base =
      (tid < SB_VEC_LOADS) ? (w_scales +
                              static_cast<std::size_t>(tile_n) *
                                  static_cast<std::size_t>(num_k_tiles) * 256U +
                              static_cast<std::size_t>(tid) * 16U)
                           : nullptr;

  auto issue_stage_load = [&](int stage, int kt) {
    const int k_tile = kt * W4A8_BK;
    const std::uint32_t a_stage_off =
        static_cast<std::uint32_t>(stage) * A_STAGE_BYTES;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      cp_async_cg_16_addr(s_a_load_addr[p] + a_stage_off, a_row_ptr[p] + k_tile,
                          a_row_valid[p]);
    }
    cp_async_cg_16_addr(
        s_b_load_addr + static_cast<std::uint32_t>(stage) * B_STAGE_BYTES,
        b_src_base + static_cast<std::size_t>(kt) * 2048U, true);
    if (tid < SB_VEC_LOADS) {
      cp_async_cg_16_addr(
          s_sb_load_addr + static_cast<std::uint32_t>(stage) * SB_STAGE_BYTES,
          sb_src_base + static_cast<std::size_t>(kt) * 256U, true);
    }
    cp_async_commit();
  };

  std::uint32_t acc_h[W4A8_WARP_M_TILES][W4A8_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < W4A8_WARP_N_TILES; ++n) {
      acc_h[m][n][0] = 0U;
      acc_h[m][n][1] = 0U;
    }
  }

  issue_stage_load(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  const int b_r0 = warp_n_base + group_in_warp;
  const int b_r1 = warp_n_base + 8 + group_in_warp;
  const int b_swiz0_k0 = 0 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k0 = 0 ^ ((b_r1 >> 2) & 1);
  const int b_swiz0_k1 = 1 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k1 = 1 ^ ((b_r1 >> 2) & 1);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int prefetch_kt = kt + 1;
    if (prefetch_kt < num_k_tiles) {
      issue_stage_load(prefetch_kt & 1, prefetch_kt);
    }

    const std::uint32_t sc_word0 = s_sb[cur][b_r0];
    const std::uint32_t sc_word1 = s_sb[cur][b_r1];
    const std::uint32_t w0_k0 = reinterpret_cast<const std::uint32_t *>(
        &s_b[cur][b_r0][b_swiz0_k0])[thread_in_group];
    const std::uint32_t w1_k0 = reinterpret_cast<const std::uint32_t *>(
        &s_b[cur][b_r1][b_swiz1_k0])[thread_in_group];

    std::uint32_t b0_0, b1_0, b0_1, b1_1;
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w0_k0, sc_word0, b0_0,
                                                      b1_0);
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w1_k0, sc_word1, b0_1,
                                                      b1_1);
    std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;

    const std::uint32_t cur_a_off =
        static_cast<std::uint32_t>(cur) * A_STAGE_BYTES;
    const std::uint32_t ldm_base0 = s_a_ldm_0 + cur_a_off;
    const std::uint32_t ldm_base1 = s_a_ldm_1 + cur_a_off;

    std::uint32_t a_buf[2][4];
    ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                     ldm_base0);

#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base0 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base1);
      }
      if (mt == 2) {
        const std::uint32_t w0_k1 = reinterpret_cast<const std::uint32_t *>(
            &s_b[cur][b_r0][b_swiz0_k1])[thread_in_group];
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w0_k1, sc_word0,
                                                          nb0_0, nb1_0);
      } else if (mt == 4) {
        const std::uint32_t w1_k1 = reinterpret_cast<const std::uint32_t *>(
            &s_b[cur][b_r1][b_swiz1_k1])[thread_in_group];
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w1_k1, sc_word1,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_base1 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

    if (kt + 1 < num_k_tiles) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  float row_scale0[W4A8_WARP_M_TILES];
  float row_scale1[W4A8_WARP_M_TILES];
#pragma unroll
  for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    row_scale0[mt] = (row0 < rows) ? (x_row_scales[row0] * scale_2_x256) : 0.0F;
    row_scale1[mt] = (row1 < rows) ? (x_row_scales[row1] * scale_2_x256) : 0.0F;
  }

#pragma unroll
  for (int nt = 0; nt < W4A8_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
    float bias0 = 0.0F;
    float bias1 = 0.0F;
    if constexpr (HAS_BIAS) {
      const __nv_bfloat162 b_vec =
          *reinterpret_cast<const __nv_bfloat162 *>(bias + col);
      bias0 = __bfloat162float(__low2bfloat16(b_vec));
      bias1 = __bfloat162float(__high2bfloat16(b_vec));
    }
#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int row0 = block_m + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      const float2 f0 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]));
      const float2 f1 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]));
      if (row0 < rows) {
        const float rs0 = row_scale0[mt];
        float y0 = HAS_BIAS ? __fmaf_rn(f0.x, rs0, bias0) : (f0.x * rs0);
        float y1 = HAS_BIAS ? __fmaf_rn(f0.y, rs0, bias1) : (f0.y * rs0);
        auto *dst0 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst0);
          y0 += prev.x;
          y1 += prev.y;
        }
        *dst0 = __floats2bfloat162_rn(y0, y1);
      }
      if (row1 < rows) {
        const float rs1 = row_scale1[mt];
        float y2 = HAS_BIAS ? __fmaf_rn(f1.x, rs1, bias0) : (f1.x * rs1);
        float y3 = HAS_BIAS ? __fmaf_rn(f1.y, rs1, bias1) : (f1.y * rs1);
        auto *dst1 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst1);
          y2 += prev.x;
          y3 += prev.y;
        }
        *dst1 = __floats2bfloat162_rn(y2, y3);
      }
    }
  }
}

// ============================================================================
// 2a. High-throughput BK=128 Zero-SMEM-B W4A8 FP8 Tensor Core GEMM (SM 89)
//     BM=128, BN=128, BK=128, 8 warps (1M x 8N), 3-stage s_a[3][128][8]
//     (48 KiB SMEM/CTA -> 2 CTAs/SM = 96 KiB <= 100 KiB SMEM carveout).
//     - Weights are repacked at load time into warp-private coalesced tiles:
//         packed: [N/8, num_k128, 32] uint4 (lane 0..31 -> 128B transaction)
//         scales: [N/8, num_k128,  8] uint2 (group 0..7 -> 64B transaction)
//       (0 extra VRAM when K%128==0; zero-padded when K%128==64, e.g. LoRA-B).
//     - ZERO s_b / s_sb SMEM staging: warps load weights directly from L2 via
//       pointer-incremented __ldg while overlapping all 4 k32 weight decodes
//       (including g+1's k0) behind 16 FP8->FP16 MMAs per sub-step.
// ============================================================================
constexpr int W4A8_128_BM = 128;
constexpr int W4A8_128_BN = 128;
constexpr int W4A8_128_BK = 128;
constexpr int W4A8_128_STAGES = 3;
constexpr int W4A8_128_THREADS = 256; // 8 warps: 1 M x 8 N
constexpr int W4A8_128_WARPS_N = 8;
constexpr int W4A8_128_WARP_M_TILES = W4A8_128_BM / 16; // 8 (128 rows)
constexpr int W4A8_128_WARP_N_TILES =
    (W4A8_128_BN / W4A8_128_WARPS_N) / 8; // 2 (16 cols)
constexpr int W4A8_128_CTA_GROUP_M = 8;

__global__ void repack_nvfp4_w4a8_bk128_sm89_kernel(
    const std::uint8_t *__restrict__ src_packed,
    const std::uint8_t *__restrict__ src_scales,
    uint4 *__restrict__ dst_packed_w, uint2 *__restrict__ dst_scales_u2,
    int in_features, int out_features) {
  const int n_tiles = out_features / 8;
  const int num_k128 = (in_features + W4A8_128_BK - 1) / W4A8_128_BK;
  const int total_warps = n_tiles * num_k128;
  const int warp_global =
      (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
       static_cast<int>(threadIdx.x)) >>
      5;
  if (warp_global >= total_warps) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nt = warp_global / num_k128;
  const int g = warp_global % num_k128;
  const int row_in_8 = lane >> 2;
  const int t = lane & 3;
  const int n = nt * 8 + row_in_8;
  const std::size_t k_packed_stride = static_cast<std::size_t>(in_features) / 2;
  const std::size_t k_scale_stride =
      static_cast<std::size_t>(in_features) / NVFP4_BLOCK_SIZE;
  const std::size_t tile_idx = static_cast<std::size_t>(nt) * num_k128 + g;

  const std::uint8_t *w_row =
      src_packed + static_cast<std::size_t>(n) * k_packed_stride;
  std::uint32_t words[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k_base = g * W4A8_128_BK + ks * 32;
    const int k_lo = k_base + t * 4;
    const int k_hi = k_base + 16 + t * 4;
    const std::uint16_t lo_u16 =
        (k_lo + 4 <= in_features)
            ? *reinterpret_cast<const std::uint16_t *>(w_row + (k_lo >> 1))
            : 0U;
    const std::uint16_t hi_u16 =
        (k_hi + 4 <= in_features)
            ? *reinterpret_cast<const std::uint16_t *>(w_row + (k_hi >> 1))
            : 0U;
    words[ks] = repack_e2m1x8_for_sm89(
        static_cast<std::uint32_t>(lo_u16) |
        (static_cast<std::uint32_t>(hi_u16) << 16));
  }
  dst_packed_w[tile_idx * 32U + lane] =
      make_uint4(words[0], words[1], words[2], words[3]);

  if (t == 0) {
    const std::uint8_t *s_row =
        src_scales + static_cast<std::size_t>(n) * k_scale_stride;
    const int s_off = g * 8;
    const std::uint32_t s0 =
        (s_off + 4 <= static_cast<int>(k_scale_stride))
            ? *reinterpret_cast<const std::uint32_t *>(s_row + s_off)
            : 0U;
    const std::uint32_t s1 =
        (s_off + 8 <= static_cast<int>(k_scale_stride))
            ? *reinterpret_cast<const std::uint32_t *>(s_row + s_off + 4)
            : 0U;
    dst_scales_u2[tile_idx * 8U + row_in_8] = make_uint2(s0, s1);
  }
}

template <bool HAS_BIAS, bool ACCUMULATE, bool FULL_M, bool FULL_K128>
__global__
__launch_bounds__(W4A8_128_THREADS, 2) void nvfp4_w4a8_bk128_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ w_repacked,
    const uint2 *__restrict__ sc_repacked, float scale_2_x256,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  constexpr std::uint32_t A_STAGE_BYTES =
      W4A8_128_BM * 8U * sizeof(uint4); // 16384 B
  constexpr std::uint32_t A_MT_BYTES = 16U * 8U * sizeof(uint4); // 2048 B
  constexpr std::uint32_t A_LOAD_STRIDE = 32U * 8U * sizeof(uint4);

  __shared__ alignas(128) uint4 s_a[W4A8_128_STAGES][W4A8_128_BM][8];

  const int tiles_m = (rows + W4A8_128_BM - 1) >> 7;
  const int tiles_n = out_features >> 7;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_128_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_128_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_128_CTA_GROUP_M);
  const int in_group = linear_cta - group_id * group_size;
  const int block_m = (first_tile_m + (in_group % group_m)) << 7;
  const int block_n = (in_group / group_m) << 7;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int warp_nt_base = (block_n >> 3) + warp_id * 2;
  const int num_k128 =
      FULL_K128 ? (in_features >> 7) : ((in_features + W4A8_128_BK - 1) >> 7);

  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;
  const std::uint32_t s_a_ldm_base =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_chunk_16b(ld_a_r, ld_a_c)]);

  const int a_col_chunk = tid & 7;
  const int a_row_base = tid >> 3;
  const std::uint32_t s_a_load_base = smem_addr_u32(
      &s_a[0][a_row_base][swizzle_chunk_16b(a_row_base, a_col_chunk)]);
  const std::size_t row_stride = static_cast<std::size_t>(in_features);
  const std::uint8_t *a_base_p =
      x_fp8 + static_cast<std::size_t>(block_m + a_row_base) * row_stride +
      a_col_chunk * 16;

  const std::uint8_t *a_p0 = a_base_p;
  const std::uint8_t *a_p1 = a_base_p + 32U * row_stride;
  const std::uint8_t *a_p2 = a_base_p + 64U * row_stride;
  const std::uint8_t *a_p3 = a_base_p + 96U * row_stride;
  const bool a_v0 = FULL_M || ((block_m + a_row_base + 0) < rows);
  const bool a_v1 = FULL_M || ((block_m + a_row_base + 32) < rows);
  const bool a_v2 = FULL_M || ((block_m + a_row_base + 64) < rows);
  const bool a_v3 = FULL_M || ((block_m + a_row_base + 96) < rows);
  int k_issue = 0;

  auto issue_a = [&](std::uint32_t stage_off) {
    const std::uint32_t dst0 = s_a_load_base + stage_off;
    if constexpr (FULL_M && FULL_K128) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0), "l"(a_p0));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + A_LOAD_STRIDE), "l"(a_p1));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + 2U * A_LOAD_STRIDE), "l"(a_p2));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + 3U * A_LOAD_STRIDE), "l"(a_p3));
    } else if constexpr (FULL_K128) {
      cp_async_cg_16_addr(dst0, a_v0 ? a_p0 : x_fp8, a_v0);
      cp_async_cg_16_addr(dst0 + A_LOAD_STRIDE, a_v1 ? a_p1 : x_fp8, a_v1);
      cp_async_cg_16_addr(dst0 + 2U * A_LOAD_STRIDE, a_v2 ? a_p2 : x_fp8, a_v2);
      cp_async_cg_16_addr(dst0 + 3U * A_LOAD_STRIDE, a_v3 ? a_p3 : x_fp8, a_v3);
    } else {
      const bool kv = (k_issue + a_col_chunk * 16) < in_features;
      const bool v0 = a_v0 && kv;
      const bool v1 = a_v1 && kv;
      const bool v2 = a_v2 && kv;
      const bool v3 = a_v3 && kv;
      cp_async_cg_16_addr(dst0, v0 ? a_p0 : x_fp8, v0);
      cp_async_cg_16_addr(dst0 + A_LOAD_STRIDE, v1 ? a_p1 : x_fp8, v1);
      cp_async_cg_16_addr(dst0 + 2U * A_LOAD_STRIDE, v2 ? a_p2 : x_fp8, v2);
      cp_async_cg_16_addr(dst0 + 3U * A_LOAD_STRIDE, v3 ? a_p3 : x_fp8, v3);
      k_issue += W4A8_128_BK;
    }
    cp_async_commit();
    a_p0 += W4A8_128_BK;
    a_p1 += W4A8_128_BK;
    a_p2 += W4A8_128_BK;
    a_p3 += W4A8_128_BK;
  };

  const std::size_t wt_base0 =
      static_cast<std::size_t>(warp_nt_base) * num_k128;
  const std::size_t wt_base1 = wt_base0 + num_k128;
  const uint4 *w_ptr0 = w_repacked + wt_base0 * 32U + lane_id;
  const uint4 *w_ptr1 = w_repacked + wt_base1 * 32U + lane_id;
  const uint2 *sc_ptr0 = sc_repacked + wt_base0 * 8U + group_in_warp;
  const uint2 *sc_ptr1 = sc_repacked + wt_base1 * 8U + group_in_warp;

  std::uint32_t acc_h[W4A8_128_WARP_M_TILES][W4A8_128_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_128_WARP_M_TILES; ++m) {
    acc_h[m][0][0] = 0U;
    acc_h[m][0][1] = 0U;
    acc_h[m][1][0] = 0U;
    acc_h[m][1][1] = 0U;
  }

  issue_a(0U);
  if (num_k128 > 1) {
    issue_a(A_STAGE_BYTES);
  }
  uint4 w_cur0 = __ldg(w_ptr0);
  uint4 w_cur1 = __ldg(w_ptr1);
  uint2 sc_cur0 = __ldg(sc_ptr0);
  uint2 sc_cur1 = __ldg(sc_ptr1);
  w_ptr0 += 32;
  w_ptr1 += 32;
  sc_ptr0 += 8;
  sc_ptr1 += 8;

  std::uint32_t b0_0, b1_0, b0_1, b1_1;
  decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.x, sc_cur0.x, b0_0,
                                                    b1_0);
  decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.x, sc_cur1.x, b0_1,
                                                    b1_1);

  if (num_k128 > 1) {
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
  __syncthreads();

  std::uint32_t st_cur = 0U;
#pragma unroll 1
  for (int g = 0; g < num_k128; ++g) {
    const bool has_next = (g + 1) < num_k128;
    const std::uint32_t st_nxt1 =
        (st_cur == 2U * A_STAGE_BYTES) ? 0U : (st_cur + A_STAGE_BYTES);
    const std::uint32_t st_nxt2 =
        (st_nxt1 == 2U * A_STAGE_BYTES) ? 0U : (st_nxt1 + A_STAGE_BYTES);

    const std::uint32_t ldm_k0 = s_a_ldm_base + st_cur;
    const std::uint32_t ldm_k1 = (s_a_ldm_base ^ (1U << 5)) + st_cur;
    const std::uint32_t ldm_k2 = (s_a_ldm_base ^ (2U << 5)) + st_cur;
    const std::uint32_t ldm_k3 = (s_a_ldm_base ^ (3U << 5)) + st_cur;

    std::uint32_t a_buf[2][4];
    std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;
    ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                     ldm_k0);
    if (g + 2 < num_k128) {
      issue_a(st_nxt2);
    }

    uint4 w_nxt0, w_nxt1;
    uint2 sc_nxt0, sc_nxt1;

    // ks = 0: MMA with k0, decode k1 in parallel
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k0 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k1);
      }
      if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.y, sc_cur0.x,
                                                          nb0_0, nb1_0);
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.y, sc_cur1.x,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

    // ks = 1: MMA with k1, prefetch next tile B (__ldg) + decode k2 in parallel
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k1 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k2);
      }
      if (mt == 0 && has_next) {
        w_nxt0 = __ldg(w_ptr0);
        sc_nxt0 = __ldg(sc_ptr0);
        w_ptr0 += 32;
        sc_ptr0 += 8;
      } else if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.z, sc_cur0.y,
                                                          b0_0, b1_0);
      } else if (mt == 3 && has_next) {
        w_nxt1 = __ldg(w_ptr1);
        sc_nxt1 = __ldg(sc_ptr1);
        w_ptr1 += 32;
        sc_ptr1 += 8;
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.z, sc_cur1.y,
                                                          b0_1, b1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

    // ks = 2: MMA with k2, decode k3 in parallel
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k2 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k3);
      }
      if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.w, sc_cur0.y,
                                                          nb0_0, nb1_0);
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.w, sc_cur1.y,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

    // ks = 3: MMA with k3, decode next g+1's k0 in parallel (100% hidden)
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k3 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      }
      if (has_next) {
        if (mt == 2) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_nxt0.x, sc_nxt0.x,
                                                            b0_0, b1_0);
        } else if (mt == 5) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_nxt1.x, sc_nxt1.x,
                                                            b0_1, b1_1);
        }
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

    if (has_next) {
      w_cur0 = w_nxt0;
      w_cur1 = w_nxt1;
      sc_cur0 = sc_nxt0;
      sc_cur1 = sc_nxt1;
      if (g + 2 < num_k128) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      st_cur = st_nxt1;
    }
  }

  float row_scale0[W4A8_128_WARP_M_TILES];
  float row_scale1[W4A8_128_WARP_M_TILES];
#pragma unroll
  for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    row_scale0[mt] =
        (FULL_M || row0 < rows) ? (x_row_scales[row0] * scale_2_x256) : 0.0F;
    row_scale1[mt] =
        (FULL_M || row1 < rows) ? (x_row_scales[row1] * scale_2_x256) : 0.0F;
  }

#pragma unroll
  for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_id * 16 + nt * 8 + thread_in_group * 2;
    float bias0 = 0.0F;
    float bias1 = 0.0F;
    if constexpr (HAS_BIAS) {
      const __nv_bfloat162 b_vec =
          *reinterpret_cast<const __nv_bfloat162 *>(bias + col);
      bias0 = __bfloat162float(__low2bfloat16(b_vec));
      bias1 = __bfloat162float(__high2bfloat16(b_vec));
    }
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int row0 = block_m + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      const float2 f0 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]));
      const float2 f1 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]));
      if (FULL_M || row0 < rows) {
        const float rs0 = row_scale0[mt];
        float y0 = HAS_BIAS ? __fmaf_rn(f0.x, rs0, bias0) : (f0.x * rs0);
        float y1 = HAS_BIAS ? __fmaf_rn(f0.y, rs0, bias1) : (f0.y * rs0);
        auto *dst0 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst0);
          y0 += prev.x;
          y1 += prev.y;
        }
        *dst0 = __floats2bfloat162_rn(y0, y1);
      }
      if (FULL_M || row1 < rows) {
        const float rs1 = row_scale1[mt];
        float y2 = HAS_BIAS ? __fmaf_rn(f1.x, rs1, bias0) : (f1.x * rs1);
        float y3 = HAS_BIAS ? __fmaf_rn(f1.y, rs1, bias1) : (f1.y * rs1);
        auto *dst1 = reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst1);
          y2 += prev.x;
          y3 += prev.y;
        }
        *dst1 = __floats2bfloat162_rn(y2, y3);
      }
    }
  }
}

// ============================================================================
// 2a-swiglu. Fused BK=128 Zero-SMEM-B W4A8 Gate+Up GEMM + SwiGLU Epilogue
//    - Warps 0..3 compute 64 cols of Gate, Warps 4..7 compute matching 64 cols
//      of Up sharing the same 3-stage s_a[3][128][8] (48 KiB -> 2 CTAs/SM),
//      then exchange halves via conflict-free s_xchg[2][64][36] aliasing dead
//      s_a so all 8 warps compute silu(gate)*up + BF16 write + per-row FP8
//      scale atomicMax in parallel.
// ============================================================================
__device__ __forceinline__ float silu_f32_sm89(float x) {
  return x * __frcp_rn(1.0F + __expf(-x));
}

template <bool FULL_M>
__global__
__launch_bounds__(W4A8_128_THREADS, 2) void nvfp4_w4a8_bk128_swiglu_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ w_gate_repacked,
    const uint2 *__restrict__ sc_gate_repacked, float gate_scale_2_x256,
    const uint4 *__restrict__ w_up_repacked,
    const uint2 *__restrict__ sc_up_repacked, float up_scale_2_x256,
    __nv_bfloat16 *__restrict__ y_swiglu, float *__restrict__ out_row_scales,
    int rows, int in_features, int mlp_dim) {
  constexpr std::uint32_t A_STAGE_BYTES = W4A8_128_BM * 8U * sizeof(uint4);
  constexpr std::uint32_t A_MT_BYTES = 16U * 8U * sizeof(uint4);
  constexpr std::uint32_t A_LOAD_STRIDE = 32U * 8U * sizeof(uint4);

  __shared__ alignas(128) uint4 s_a[W4A8_128_STAGES][W4A8_128_BM][8];

  const int tiles_m = (rows + W4A8_128_BM - 1) >> 7;
  const int tiles_n = mlp_dim >> 6;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_128_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_128_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_128_CTA_GROUP_M);
  const int in_group = linear_cta - group_id * group_size;
  const int block_m = (first_tile_m + (in_group % group_m)) << 7;
  const int block_n = (in_group / group_m) << 6;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int half_m = warp_id >> 2; // 0: warps 0..3 (Gate), 1: warps 4..7 (Up)
  const int wn = warp_id & 3;
  const int warp_nt_base = (block_n >> 3) + wn * 2;
  const int num_k128 = in_features >> 7;

  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;
  const std::uint32_t s_a_ldm_base =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_chunk_16b(ld_a_r, ld_a_c)]);

  const int a_col_chunk = tid & 7;
  const int a_row_base = tid >> 3;
  const std::uint32_t s_a_load_base = smem_addr_u32(
      &s_a[0][a_row_base][swizzle_chunk_16b(a_row_base, a_col_chunk)]);
  const std::size_t row_stride = static_cast<std::size_t>(in_features);
  const std::uint8_t *a_base_p =
      x_fp8 + static_cast<std::size_t>(block_m + a_row_base) * row_stride +
      a_col_chunk * 16;

  const std::uint8_t *a_p0 = a_base_p;
  const std::uint8_t *a_p1 = a_base_p + 32U * row_stride;
  const std::uint8_t *a_p2 = a_base_p + 64U * row_stride;
  const std::uint8_t *a_p3 = a_base_p + 96U * row_stride;
  const bool a_v0 = FULL_M || ((block_m + a_row_base + 0) < rows);
  const bool a_v1 = FULL_M || ((block_m + a_row_base + 32) < rows);
  const bool a_v2 = FULL_M || ((block_m + a_row_base + 64) < rows);
  const bool a_v3 = FULL_M || ((block_m + a_row_base + 96) < rows);

  auto issue_a = [&](std::uint32_t stage_off) {
    const std::uint32_t dst0 = s_a_load_base + stage_off;
    if constexpr (FULL_M) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0), "l"(a_p0));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + A_LOAD_STRIDE), "l"(a_p1));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + 2U * A_LOAD_STRIDE), "l"(a_p2));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   :
                   : "r"(dst0 + 3U * A_LOAD_STRIDE), "l"(a_p3));
    } else {
      cp_async_cg_16_addr(dst0, a_v0 ? a_p0 : x_fp8, a_v0);
      cp_async_cg_16_addr(dst0 + A_LOAD_STRIDE, a_v1 ? a_p1 : x_fp8, a_v1);
      cp_async_cg_16_addr(dst0 + 2U * A_LOAD_STRIDE, a_v2 ? a_p2 : x_fp8, a_v2);
      cp_async_cg_16_addr(dst0 + 3U * A_LOAD_STRIDE, a_v3 ? a_p3 : x_fp8, a_v3);
    }
    cp_async_commit();
    a_p0 += W4A8_128_BK;
    a_p1 += W4A8_128_BK;
    a_p2 += W4A8_128_BK;
    a_p3 += W4A8_128_BK;
  };

  const uint4 *w_src = (half_m == 0) ? w_gate_repacked : w_up_repacked;
  const uint2 *sc_src = (half_m == 0) ? sc_gate_repacked : sc_up_repacked;
  const std::size_t wt_base0 =
      static_cast<std::size_t>(warp_nt_base) * num_k128;
  const std::size_t wt_base1 = wt_base0 + num_k128;
  const uint4 *w_ptr0 = w_src + wt_base0 * 32U + lane_id;
  const uint4 *w_ptr1 = w_src + wt_base1 * 32U + lane_id;
  const uint2 *sc_ptr0 = sc_src + wt_base0 * 8U + group_in_warp;
  const uint2 *sc_ptr1 = sc_src + wt_base1 * 8U + group_in_warp;

  std::uint32_t acc_h[W4A8_128_WARP_M_TILES][W4A8_128_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_128_WARP_M_TILES; ++m) {
    acc_h[m][0][0] = 0U;
    acc_h[m][0][1] = 0U;
    acc_h[m][1][0] = 0U;
    acc_h[m][1][1] = 0U;
  }

  issue_a(0U);
  if (num_k128 > 1) {
    issue_a(A_STAGE_BYTES);
  }
  uint4 w_cur0 = __ldg(w_ptr0);
  uint4 w_cur1 = __ldg(w_ptr1);
  uint2 sc_cur0 = __ldg(sc_ptr0);
  uint2 sc_cur1 = __ldg(sc_ptr1);
  w_ptr0 += 32;
  w_ptr1 += 32;
  sc_ptr0 += 8;
  sc_ptr1 += 8;

  std::uint32_t b0_0, b1_0, b0_1, b1_1;
  decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.x, sc_cur0.x, b0_0,
                                                    b1_0);
  decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.x, sc_cur1.x, b0_1,
                                                    b1_1);

  if (num_k128 > 1) {
    cp_async_wait<1>();
  } else {
    cp_async_wait<0>();
  }
  __syncthreads();

  std::uint32_t st_cur = 0U;
#pragma unroll 1
  for (int g = 0; g < num_k128; ++g) {
    const bool has_next = (g + 1) < num_k128;
    const std::uint32_t st_nxt1 =
        (st_cur == 2U * A_STAGE_BYTES) ? 0U : (st_cur + A_STAGE_BYTES);
    const std::uint32_t st_nxt2 =
        (st_nxt1 == 2U * A_STAGE_BYTES) ? 0U : (st_nxt1 + A_STAGE_BYTES);

    const std::uint32_t ldm_k0 = s_a_ldm_base + st_cur;
    const std::uint32_t ldm_k1 = (s_a_ldm_base ^ (1U << 5)) + st_cur;
    const std::uint32_t ldm_k2 = (s_a_ldm_base ^ (2U << 5)) + st_cur;
    const std::uint32_t ldm_k3 = (s_a_ldm_base ^ (3U << 5)) + st_cur;

    std::uint32_t a_buf[2][4];
    std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;
    ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                     ldm_k0);
    if (g + 2 < num_k128) {
      issue_a(st_nxt2);
    }

    uint4 w_nxt0, w_nxt1;
    uint2 sc_nxt0, sc_nxt1;

#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k0 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k1);
      }
      if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.y, sc_cur0.x,
                                                          nb0_0, nb1_0);
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.y, sc_cur1.x,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k1 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k2);
      }
      if (mt == 0 && has_next) {
        w_nxt0 = __ldg(w_ptr0);
        sc_nxt0 = __ldg(sc_ptr0);
        w_ptr0 += 32;
        sc_ptr0 += 8;
      } else if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.z, sc_cur0.y,
                                                          b0_0, b1_0);
      } else if (mt == 3 && has_next) {
        w_nxt1 = __ldg(w_ptr1);
        sc_nxt1 = __ldg(sc_ptr1);
        w_ptr1 += 32;
        sc_ptr1 += 8;
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.z, sc_cur1.y,
                                                          b0_1, b1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k2 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      } else {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k3);
      }
      if (mt == 2) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.w, sc_cur0.y,
                                                          nb0_0, nb1_0);
      } else if (mt == 5) {
        decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.w, sc_cur1.y,
                                                          nb0_1, nb1_1);
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_0,
                                 b1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], b0_1,
                                 b1_1);
    }

#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int c = mt & 1;
      const int n = c ^ 1;
      if (mt + 1 < W4A8_128_WARP_M_TILES) {
        ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                         ldm_k3 +
                             static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
      }
      if (has_next) {
        if (mt == 2) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_nxt0.x, sc_nxt0.x,
                                                            b0_0, b1_0);
        } else if (mt == 5) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_nxt1.x, sc_nxt1.x,
                                                            b0_1, b1_1);
        }
      }
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_0,
                                 nb1_0);
      mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1], a_buf[c][0],
                                 a_buf[c][1], a_buf[c][2], a_buf[c][3], nb0_1,
                                 nb1_1);
    }

    if (has_next) {
      w_cur0 = w_nxt0;
      w_cur1 = w_nxt1;
      sc_cur0 = sc_nxt0;
      sc_cur1 = sc_nxt1;
      if (g + 2 < num_k128) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      st_cur = st_nxt1;
    }
  }

  // Epilogue: reuse dead s_a (48 KiB) for conflict-free 2-half Gate/Up handoff
  // (s_xchg: 18 KiB at offset 0; s_row_max: 2 KiB at offset 20 KiB) so all 8
  // warps compute SwiGLU + BF16 writes in parallel with STACK:0.
  __syncthreads();
  auto *s_xchg = reinterpret_cast<std::uint32_t(*)[64][36]>(s_a);
  auto *s_row_max = reinterpret_cast<float(*)[4]>(
      reinterpret_cast<std::uint8_t *>(s_a) + 20480U);

  if (half_m == 0) {
#pragma unroll
    for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
      const int col_pair = wn * 8 + nt * 4 + thread_in_group;
#pragma unroll
      for (int m_loc = 0; m_loc < 4; ++m_loc) {
        const int r0 = m_loc * 16 + group_in_warp;
        s_xchg[0][r0][col_pair] = acc_h[4 + m_loc][nt][0];
        s_xchg[0][r0 + 8][col_pair] = acc_h[4 + m_loc][nt][1];
      }
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
      const int col_pair = wn * 8 + nt * 4 + thread_in_group;
#pragma unroll
      for (int m_loc = 0; m_loc < 4; ++m_loc) {
        const int r0 = m_loc * 16 + group_in_warp;
        s_xchg[1][r0][col_pair] = acc_h[m_loc][nt][0];
        s_xchg[1][r0 + 8][col_pair] = acc_h[m_loc][nt][1];
      }
    }
  }
  __syncthreads();

  auto emit_swiglu_half = [&]<int HALF_M>() {
    constexpr int OWN_MT_BASE = HALF_M * 4;
    constexpr int ROW_HALF_OFF = HALF_M * 64;
#pragma unroll
    for (int m_loc = 0; m_loc < 4; ++m_loc) {
      const int r_loc0 = m_loc * 16 + group_in_warp;
      const int r_loc1 = r_loc0 + 8;
      const int r0 = ROW_HALF_OFF + r_loc0;
      const int r1 = ROW_HALF_OFF + r_loc1;
      const int g_row0 = block_m + r0;
      const int g_row1 = block_m + r1;
      const float x_rs0 = (FULL_M || g_row0 < rows) ? x_row_scales[g_row0] : 0.0F;
      const float x_rs1 = (FULL_M || g_row1 < rows) ? x_row_scales[g_row1] : 0.0F;
      const float rs0_g = x_rs0 * gate_scale_2_x256;
      const float rs0_u = x_rs0 * up_scale_2_x256;
      const float rs1_g = x_rs1 * gate_scale_2_x256;
      const float rs1_u = x_rs1 * up_scale_2_x256;
      float max0 = 0.0F;
      float max1 = 0.0F;
#pragma unroll
      for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
        const int col_pair = wn * 8 + nt * 4 + thread_in_group;
        const int col = block_n + col_pair * 2;
        const std::uint32_t g_bits0 = (HALF_M == 0)
                                          ? acc_h[OWN_MT_BASE + m_loc][nt][0]
                                          : s_xchg[0][r_loc0][col_pair];
        const std::uint32_t u_bits0 = (HALF_M == 0)
                                          ? s_xchg[1][r_loc0][col_pair]
                                          : acc_h[OWN_MT_BASE + m_loc][nt][0];
        const std::uint32_t g_bits1 = (HALF_M == 0)
                                          ? acc_h[OWN_MT_BASE + m_loc][nt][1]
                                          : s_xchg[0][r_loc1][col_pair];
        const std::uint32_t u_bits1 = (HALF_M == 0)
                                          ? s_xchg[1][r_loc1][col_pair]
                                          : acc_h[OWN_MT_BASE + m_loc][nt][1];
        const float2 g0 =
            __half22float2(*reinterpret_cast<const __half2 *>(&g_bits0));
        const float2 u0 =
            __half22float2(*reinterpret_cast<const __half2 *>(&u_bits0));
        const float2 g1 =
            __half22float2(*reinterpret_cast<const __half2 *>(&g_bits1));
        const float2 u1 =
            __half22float2(*reinterpret_cast<const __half2 *>(&u_bits1));
        if (FULL_M || g_row0 < rows) {
          const float v0 = silu_f32_sm89(g0.x * rs0_g) * (u0.x * rs0_u);
          const float v1 = silu_f32_sm89(g0.y * rs0_g) * (u0.y * rs0_u);
          max0 = fmaxf(max0, fmaxf(fabsf(v0), fabsf(v1)));
          *reinterpret_cast<__nv_bfloat162 *>(
              y_swiglu + static_cast<std::size_t>(g_row0) * mlp_dim + col) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (FULL_M || g_row1 < rows) {
          const float v2 = silu_f32_sm89(g1.x * rs1_g) * (u1.x * rs1_u);
          const float v3 = silu_f32_sm89(g1.y * rs1_g) * (u1.y * rs1_u);
          max1 = fmaxf(max1, fmaxf(fabsf(v2), fabsf(v3)));
          *reinterpret_cast<__nv_bfloat162 *>(
              y_swiglu + static_cast<std::size_t>(g_row1) * mlp_dim + col) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
      max0 = fmaxf(max0, __shfl_xor_sync(0xFFFFFFFFU, max0, 1));
      max0 = fmaxf(max0, __shfl_xor_sync(0xFFFFFFFFU, max0, 2));
      max1 = fmaxf(max1, __shfl_xor_sync(0xFFFFFFFFU, max1, 1));
      max1 = fmaxf(max1, __shfl_xor_sync(0xFFFFFFFFU, max1, 2));
      if (thread_in_group == 0) {
        s_row_max[r0][wn] = max0;
        s_row_max[r1][wn] = max1;
      }
    }
  };
  if (half_m == 0) {
    emit_swiglu_half.template operator()<0>();
  } else {
    emit_swiglu_half.template operator()<1>();
  }
  __syncthreads();

  if (tid < W4A8_128_BM) {
    const int g_row = block_m + tid;
    if (FULL_M || g_row < rows) {
      const float rmax = fmaxf(fmaxf(s_row_max[tid][0], s_row_max[tid][1]),
                               fmaxf(s_row_max[tid][2], s_row_max[tid][3]));
      const float rscale = fmaxf(rmax, 1.0e-8F) * (1.0F / 16.0F);
      atomicMax(reinterpret_cast<unsigned int *>(&out_row_scales[g_row]),
                __float_as_uint(rscale));
    }
  }
}

// ============================================================================
// 2b. Fused W4A8 Base + W4A8 LoRA-B GEMM (SM 89)
//     Computes Y = X_fp8 @ W_base^T + H_fp8 @ B_lora^T in ONE kernel launch
//     (zero HBM read-modify-write of Y!).
// ============================================================================
__global__
__launch_bounds__(W4A8_THREADS, 4) void nvfp4_w4a8_fp16acc_lora_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2_x256,
    const std::uint8_t *__restrict__ h_fp8,
    const float *__restrict__ h_row_scales,
    const std::uint8_t *__restrict__ b_packed,
    const std::uint8_t *__restrict__ b_scales, float b_scale_2_x256,
    __nv_bfloat16 *__restrict__ y, int rows, int in_features, int lora_rank,
    int out_features) {
  constexpr int FP16_STAGES = 2;
  __shared__ alignas(16) uint4 s_a[FP16_STAGES][W4A8_BM][4];
  __shared__ alignas(16) uint4 s_b[FP16_STAGES][W4A8_BN][2];
  __shared__ alignas(16) std::uint32_t s_sb[FP16_STAGES][W4A8_BN];

  constexpr std::uint32_t A_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0]));
  constexpr std::uint32_t B_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_b[0]));
  constexpr std::uint32_t SB_STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_sb[0]));
  constexpr std::uint32_t A_MT_BYTES = 16U * 4U * sizeof(uint4);

  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = out_features / W4A8_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * W4A8_BM;
  const int block_n = tile_n * W4A8_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_n_base = warp_id * (W4A8_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;

  const std::uint32_t s_a_ldm_0 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, ld_a_c)]);
  const std::uint32_t s_a_ldm_1 = smem_addr_u32(
      &s_a[0][ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, 2 + ld_a_c)]);

  const int a_col_chunk = tid & 3;
  const int a_row_base = tid >> 2;
  bool a_row_valid[4];
  std::uint32_t s_a_load_addr[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = a_row_base + p * 32;
    a_row_valid[p] = (block_m + r) < rows;
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_64b_chunk_sm89(r, a_col_chunk)]);
  }

  const int b_row = tid >> 1;
  const int b_chunk = tid & 1;
  const int b_swizzled = b_chunk ^ ((b_row >> 2) & 1);
  const std::uint32_t s_b_load_addr = smem_addr_u32(&s_b[0][b_row][b_swizzled]);
  constexpr int SB_VEC_LOADS = W4A8_BN / 4;
  const std::uint32_t s_sb_load_addr =
      (tid < SB_VEC_LOADS) ? smem_addr_u32(&s_sb[0][tid * 4]) : 0U;

  const int b_r0 = warp_n_base + group_in_warp;
  const int b_r1 = warp_n_base + 8 + group_in_warp;
  const int b_swiz0_k0 = 0 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k0 = 0 ^ ((b_r1 >> 2) & 1);
  const int b_swiz0_k1 = 1 ^ ((b_r0 >> 2) & 1);
  const int b_swiz1_k1 = 1 ^ ((b_r1 >> 2) & 1);

  std::uint32_t acc_h[W4A8_WARP_M_TILES][W4A8_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < W4A8_WARP_N_TILES; ++n) {
      acc_h[m][n][0] = 0U;
      acc_h[m][n][1] = 0U;
    }
  }

  auto run_k_loop = [&](const std::uint8_t *act_ptr,
                        const std::uint8_t *wt_packed,
                        const std::uint8_t *wt_scales, int k_dim) {
    const int num_k = k_dim / W4A8_BK;
    const std::uint8_t *row_ptr[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int g_row = block_m + a_row_base + p * 32;
      row_ptr[p] = a_row_valid[p]
                       ? (act_ptr + static_cast<std::size_t>(g_row) * k_dim +
                          a_col_chunk * 16)
                       : act_ptr;
    }
    const std::uint8_t *b_src =
        wt_packed +
        static_cast<std::size_t>(tile_n) * static_cast<std::size_t>(num_k) *
            2048U +
        static_cast<std::size_t>(tid) * 16U;
    const std::uint8_t *sb_src =
        (tid < SB_VEC_LOADS)
            ? (wt_scales +
               static_cast<std::size_t>(tile_n) *
                   static_cast<std::size_t>(num_k) * 256U +
               static_cast<std::size_t>(tid) * 16U)
            : nullptr;

    auto issue = [&](int stage, int kt) {
      const int k_tile = kt * W4A8_BK;
      const std::uint32_t a_off =
          static_cast<std::uint32_t>(stage) * A_STAGE_BYTES;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        cp_async_cg_16_addr(s_a_load_addr[p] + a_off, row_ptr[p] + k_tile,
                            a_row_valid[p]);
      }
      cp_async_cg_16_addr(
          s_b_load_addr + static_cast<std::uint32_t>(stage) * B_STAGE_BYTES,
          b_src + static_cast<std::size_t>(kt) * 2048U, true);
      if (tid < SB_VEC_LOADS) {
        cp_async_cg_16_addr(
            s_sb_load_addr +
                static_cast<std::uint32_t>(stage) * SB_STAGE_BYTES,
            sb_src + static_cast<std::size_t>(kt) * 256U, true);
      }
      cp_async_commit();
    };

    issue(0, 0);
    cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < num_k; ++kt) {
      const int cur = kt & 1;
      if (kt + 1 < num_k) {
        issue((kt + 1) & 1, kt + 1);
      }

      const std::uint32_t sc_word0 = s_sb[cur][b_r0];
      const std::uint32_t sc_word1 = s_sb[cur][b_r1];
      const std::uint32_t w0_k0 = reinterpret_cast<const std::uint32_t *>(
          &s_b[cur][b_r0][b_swiz0_k0])[thread_in_group];
      const std::uint32_t w1_k0 = reinterpret_cast<const std::uint32_t *>(
          &s_b[cur][b_r1][b_swiz1_k0])[thread_in_group];

      std::uint32_t b0_0, b1_0, b0_1, b1_1;
      decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w0_k0, sc_word0, b0_0,
                                                        b1_0);
      decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w1_k0, sc_word1, b0_1,
                                                        b1_1);
      std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;

      const std::uint32_t cur_a_off =
          static_cast<std::uint32_t>(cur) * A_STAGE_BYTES;
      const std::uint32_t ldm_base0 = s_a_ldm_0 + cur_a_off;
      const std::uint32_t ldm_base1 = s_a_ldm_1 + cur_a_off;

      std::uint32_t a_buf[2][4];
      ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                       ldm_base0);

#pragma unroll
      for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_base0 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        } else {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_base1);
        }
        if (mt == 2) {
          const std::uint32_t w0_k1 = reinterpret_cast<const std::uint32_t *>(
              &s_b[cur][b_r0][b_swiz0_k1])[thread_in_group];
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w0_k1, sc_word0,
                                                            nb0_0, nb1_0);
        } else if (mt == 4) {
          const std::uint32_t w1_k1 = reinterpret_cast<const std::uint32_t *>(
              &s_b[cur][b_r1][b_swiz1_k1])[thread_in_group];
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w1_k1, sc_word1,
                                                            nb0_1, nb1_1);
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_0, b1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_1, b1_1);
      }

#pragma unroll
      for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_base1 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_0, nb1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_1, nb1_1);
      }

      if (kt + 1 < num_k) {
        cp_async_wait<0>();
        __syncthreads();
      }
    }
  };

  // Phase 1: short LoRA-B K-loop -> rescale into base scale frame.
  run_k_loop(h_fp8, b_packed, b_scales, lora_rank);
  __syncthreads();

#pragma unroll
  for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    const float xs0 =
        (row0 < rows) ? (x_row_scales[row0] * scale_2_x256) : 1.0F;
    const float xs1 =
        (row1 < rows) ? (x_row_scales[row1] * scale_2_x256) : 1.0F;
    const float hs0 =
        (row0 < rows) ? (h_row_scales[row0] * b_scale_2_x256) : 0.0F;
    const float hs1 =
        (row1 < rows) ? (h_row_scales[row1] * b_scale_2_x256) : 0.0F;
    const __half2 r0 =
        __float2half2_rn((xs0 > 1.0e-30F) ? (hs0 / xs0) : 0.0F);
    const __half2 r1 =
        __float2half2_rn((xs1 > 1.0e-30F) ? (hs1 / xs1) : 0.0F);
#pragma unroll
    for (int nt = 0; nt < W4A8_WARP_N_TILES; ++nt) {
      __half2 v0 =
          __hmul2(*reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]), r0);
      __half2 v1 =
          __hmul2(*reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]), r1);
      acc_h[mt][nt][0] = *reinterpret_cast<const std::uint32_t *>(&v0);
      acc_h[mt][nt][1] = *reinterpret_cast<const std::uint32_t *>(&v1);
    }
  }

  // Phase 2: Base W4A8 K-loop accumulates directly on top of rescaled LoRA.
  run_k_loop(x_fp8, w_packed, w_scales, in_features);

  // Epilogue: single BF16 write to HBM.
#pragma unroll
  for (int nt = 0; nt < W4A8_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
#pragma unroll
    for (int mt = 0; mt < W4A8_WARP_M_TILES; ++mt) {
      const int row0 = block_m + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      const float2 f0 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]));
      const float2 f1 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]));
      if (row0 < rows) {
        const float rs0 = x_row_scales[row0] * scale_2_x256;
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col) =
            __floats2bfloat162_rn(f0.x * rs0, f0.y * rs0);
      }
      if (row1 < rows) {
        const float rs1 = x_row_scales[row1] * scale_2_x256;
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col) =
            __floats2bfloat162_rn(f1.x * rs1, f1.y * rs1);
      }
    }
  }
}

// ============================================================================
// 2b-bk128. Fused BK=128 Zero-SMEM-B W4A8 Base + LoRA-B GEMM (SM 89)
// ============================================================================
template <bool FULL_M>
__global__
__launch_bounds__(W4A8_128_THREADS, 2) void nvfp4_w4a8_bk128_lora_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ w_repacked,
    const uint2 *__restrict__ sc_repacked, float scale_2_x256,
    const std::uint8_t *__restrict__ h_fp8,
    const float *__restrict__ h_row_scales,
    const uint4 *__restrict__ b_repacked,
    const uint2 *__restrict__ b_sc_repacked, float b_scale_2_x256,
    __nv_bfloat16 *__restrict__ y, int rows, int in_features, int lora_rank,
    int out_features) {
  constexpr std::uint32_t A_STAGE_BYTES = W4A8_128_BM * 8U * sizeof(uint4);
  constexpr std::uint32_t A_MT_BYTES = 16U * 8U * sizeof(uint4);
  constexpr std::uint32_t A_LOAD_STRIDE = 32U * 8U * sizeof(uint4);

  __shared__ alignas(128) uint4 s_a[W4A8_128_STAGES][W4A8_128_BM][8];

  const int tiles_m = (rows + W4A8_128_BM - 1) >> 7;
  const int tiles_n = out_features >> 7;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A8_128_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A8_128_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A8_128_CTA_GROUP_M);
  const int in_group = linear_cta - group_id * group_size;
  const int block_m = (first_tile_m + (in_group % group_m)) << 7;
  const int block_n = (in_group / group_m) << 7;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int warp_nt_base = (block_n >> 3) + warp_id * 2;

  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;
  const std::uint32_t s_a_ldm_base =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_chunk_16b(ld_a_r, ld_a_c)]);

  const int a_col_chunk = tid & 7;
  const int a_row_base = tid >> 3;
  const std::uint32_t s_a_load_base = smem_addr_u32(
      &s_a[0][a_row_base][swizzle_chunk_16b(a_row_base, a_col_chunk)]);
  const bool a_v0 = FULL_M || ((block_m + a_row_base + 0) < rows);
  const bool a_v1 = FULL_M || ((block_m + a_row_base + 32) < rows);
  const bool a_v2 = FULL_M || ((block_m + a_row_base + 64) < rows);
  const bool a_v3 = FULL_M || ((block_m + a_row_base + 96) < rows);

  std::uint32_t acc_h[W4A8_128_WARP_M_TILES][W4A8_128_WARP_N_TILES][2];
#pragma unroll
  for (int m = 0; m < W4A8_128_WARP_M_TILES; ++m) {
    acc_h[m][0][0] = 0U;
    acc_h[m][0][1] = 0U;
    acc_h[m][1][0] = 0U;
    acc_h[m][1][1] = 0U;
  }

  auto run_k_loop = [&]<bool FULL_K128>(const std::uint8_t *act_ptr,
                                        const uint4 *wt_repacked,
                                        const uint2 *wt_sc_repacked,
                                        int k_dim) {
    const int num_k128 =
        FULL_K128 ? (k_dim >> 7) : ((k_dim + W4A8_128_BK - 1) >> 7);
    const std::size_t row_stride = static_cast<std::size_t>(k_dim);
    const std::uint8_t *a_base_p =
        act_ptr + static_cast<std::size_t>(block_m + a_row_base) * row_stride +
        a_col_chunk * 16;
    const std::uint8_t *a_p0 = a_base_p;
    const std::uint8_t *a_p1 = a_base_p + 32U * row_stride;
    const std::uint8_t *a_p2 = a_base_p + 64U * row_stride;
    const std::uint8_t *a_p3 = a_base_p + 96U * row_stride;
    int k_issue = 0;

    auto issue_a = [&](std::uint32_t stage_off) {
      const std::uint32_t dst0 = s_a_load_base + stage_off;
      if constexpr (FULL_M && FULL_K128) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(dst0), "l"(a_p0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(dst0 + A_LOAD_STRIDE), "l"(a_p1));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(dst0 + 2U * A_LOAD_STRIDE), "l"(a_p2));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :
                     : "r"(dst0 + 3U * A_LOAD_STRIDE), "l"(a_p3));
      } else if constexpr (FULL_K128) {
        cp_async_cg_16_addr(dst0, a_v0 ? a_p0 : act_ptr, a_v0);
        cp_async_cg_16_addr(dst0 + A_LOAD_STRIDE, a_v1 ? a_p1 : act_ptr, a_v1);
        cp_async_cg_16_addr(dst0 + 2U * A_LOAD_STRIDE, a_v2 ? a_p2 : act_ptr,
                            a_v2);
        cp_async_cg_16_addr(dst0 + 3U * A_LOAD_STRIDE, a_v3 ? a_p3 : act_ptr,
                            a_v3);
      } else {
        const bool kv = (k_issue + a_col_chunk * 16) < k_dim;
        const bool v0 = a_v0 && kv;
        const bool v1 = a_v1 && kv;
        const bool v2 = a_v2 && kv;
        const bool v3 = a_v3 && kv;
        cp_async_cg_16_addr(dst0, v0 ? a_p0 : act_ptr, v0);
        cp_async_cg_16_addr(dst0 + A_LOAD_STRIDE, v1 ? a_p1 : act_ptr, v1);
        cp_async_cg_16_addr(dst0 + 2U * A_LOAD_STRIDE, v2 ? a_p2 : act_ptr, v2);
        cp_async_cg_16_addr(dst0 + 3U * A_LOAD_STRIDE, v3 ? a_p3 : act_ptr, v3);
        k_issue += W4A8_128_BK;
      }
      cp_async_commit();
      a_p0 += W4A8_128_BK;
      a_p1 += W4A8_128_BK;
      a_p2 += W4A8_128_BK;
      a_p3 += W4A8_128_BK;
    };

    const std::size_t wt_base0 =
        static_cast<std::size_t>(warp_nt_base) * num_k128;
    const std::size_t wt_base1 = wt_base0 + num_k128;
    const uint4 *w_ptr0 = wt_repacked + wt_base0 * 32U + lane_id;
    const uint4 *w_ptr1 = wt_repacked + wt_base1 * 32U + lane_id;
    const uint2 *sc_ptr0 = wt_sc_repacked + wt_base0 * 8U + group_in_warp;
    const uint2 *sc_ptr1 = wt_sc_repacked + wt_base1 * 8U + group_in_warp;

    issue_a(0U);
    if (num_k128 > 1) {
      issue_a(A_STAGE_BYTES);
    }
    uint4 w_cur0 = __ldg(w_ptr0);
    uint4 w_cur1 = __ldg(w_ptr1);
    uint2 sc_cur0 = __ldg(sc_ptr0);
    uint2 sc_cur1 = __ldg(sc_ptr1);
    w_ptr0 += 32;
    w_ptr1 += 32;
    sc_ptr0 += 8;
    sc_ptr1 += 8;

    std::uint32_t b0_0, b1_0, b0_1, b1_1;
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.x, sc_cur0.x, b0_0,
                                                      b1_0);
    decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.x, sc_cur1.x, b0_1,
                                                      b1_1);

    if (num_k128 > 1) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    std::uint32_t st_cur = 0U;
#pragma unroll 1
    for (int g = 0; g < num_k128; ++g) {
      const bool has_next = (g + 1) < num_k128;
      const std::uint32_t st_nxt1 =
          (st_cur == 2U * A_STAGE_BYTES) ? 0U : (st_cur + A_STAGE_BYTES);
      const std::uint32_t st_nxt2 =
          (st_nxt1 == 2U * A_STAGE_BYTES) ? 0U : (st_nxt1 + A_STAGE_BYTES);

      const std::uint32_t ldm_k0 = s_a_ldm_base + st_cur;
      const std::uint32_t ldm_k1 = (s_a_ldm_base ^ (1U << 5)) + st_cur;
      const std::uint32_t ldm_k2 = (s_a_ldm_base ^ (2U << 5)) + st_cur;
      const std::uint32_t ldm_k3 = (s_a_ldm_base ^ (3U << 5)) + st_cur;

      std::uint32_t a_buf[2][4];
      std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;
      ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                       ldm_k0);
      if (g + 2 < num_k128) {
        issue_a(st_nxt2);
      }

      uint4 w_nxt0, w_nxt1;
      uint2 sc_nxt0, sc_nxt1;

#pragma unroll
      for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_128_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k0 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        } else {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k1);
        }
        if (mt == 2) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.y, sc_cur0.x,
                                                            nb0_0, nb1_0);
        } else if (mt == 5) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.y, sc_cur1.x,
                                                            nb0_1, nb1_1);
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_0, b1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_1, b1_1);
      }

#pragma unroll
      for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_128_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k1 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        } else {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k2);
        }
        if (mt == 0 && has_next) {
          w_nxt0 = __ldg(w_ptr0);
          sc_nxt0 = __ldg(sc_ptr0);
          w_ptr0 += 32;
          sc_ptr0 += 8;
        } else if (mt == 2) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur0.z, sc_cur0.y,
                                                            b0_0, b1_0);
        } else if (mt == 3 && has_next) {
          w_nxt1 = __ldg(w_ptr1);
          sc_nxt1 = __ldg(sc_ptr1);
          w_ptr1 += 32;
          sc_ptr1 += 8;
        } else if (mt == 5) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(w_cur1.z, sc_cur1.y,
                                                            b0_1, b1_1);
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_0, nb1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_1, nb1_1);
      }

#pragma unroll
      for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_128_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k2 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        } else {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k3);
        }
        if (mt == 2) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur0.w, sc_cur0.y,
                                                            nb0_0, nb1_0);
        } else if (mt == 5) {
          decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<1>(w_cur1.w, sc_cur1.y,
                                                            nb0_1, nb1_1);
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_0, b1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], b0_1, b1_1);
      }

#pragma unroll
      for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
        const int c = mt & 1;
        const int n = c ^ 1;
        if (mt + 1 < W4A8_128_WARP_M_TILES) {
          ldmatrix_x4_addr(a_buf[n][0], a_buf[n][1], a_buf[n][2], a_buf[n][3],
                           ldm_k3 +
                               static_cast<std::uint32_t>(mt + 1) * A_MT_BYTES);
        }
        if (has_next) {
          if (mt == 2) {
            decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(
                w_nxt0.x, sc_nxt0.x, b0_0, b1_0);
          } else if (mt == 5) {
            decode_e2m1x8_lane_interleaved_to_fp8x4x2_sm89<0>(
                w_nxt1.x, sc_nxt1.x, b0_1, b1_1);
          }
        }
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][0][0], acc_h[mt][0][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_0, nb1_0);
        mma_m16n8k32_e4m3_f16_sm89(acc_h[mt][1][0], acc_h[mt][1][1],
                                   a_buf[c][0], a_buf[c][1], a_buf[c][2],
                                   a_buf[c][3], nb0_1, nb1_1);
      }

      if (has_next) {
        w_cur0 = w_nxt0;
        w_cur1 = w_nxt1;
        sc_cur0 = sc_nxt0;
        sc_cur1 = sc_nxt1;
        if (g + 2 < num_k128) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        st_cur = st_nxt1;
      }
    }
  };

  // Phase 1: short LoRA-B K-loop (supports R%64==0, e.g. 64/128/192) -> rescale
  // into base scale frame.
  run_k_loop.template operator()<false>(h_fp8, b_repacked, b_sc_repacked,
                                        lora_rank);
  __syncthreads();

#pragma unroll
  for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    const float xs0 =
        (FULL_M || row0 < rows) ? (x_row_scales[row0] * scale_2_x256) : 1.0F;
    const float xs1 =
        (FULL_M || row1 < rows) ? (x_row_scales[row1] * scale_2_x256) : 1.0F;
    const float hs0 =
        (FULL_M || row0 < rows) ? (h_row_scales[row0] * b_scale_2_x256) : 0.0F;
    const float hs1 =
        (FULL_M || row1 < rows) ? (h_row_scales[row1] * b_scale_2_x256) : 0.0F;
    const __half2 r0 =
        __float2half2_rn((xs0 > 1.0e-30F) ? (hs0 / xs0) : 0.0F);
    const __half2 r1 =
        __float2half2_rn((xs1 > 1.0e-30F) ? (hs1 / xs1) : 0.0F);
#pragma unroll
    for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
      __half2 v0 =
          __hmul2(*reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]), r0);
      __half2 v1 =
          __hmul2(*reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]), r1);
      acc_h[mt][nt][0] = *reinterpret_cast<const std::uint32_t *>(&v0);
      acc_h[mt][nt][1] = *reinterpret_cast<const std::uint32_t *>(&v1);
    }
  }

  // Phase 2: Base W4A8 K-loop accumulates directly on top of rescaled LoRA.
  run_k_loop.template operator()<true>(x_fp8, w_repacked, sc_repacked,
                                       in_features);

  // Epilogue: single BF16 write to HBM.
  float row_scale0[W4A8_128_WARP_M_TILES];
  float row_scale1[W4A8_128_WARP_M_TILES];
#pragma unroll
  for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    row_scale0[mt] =
        (FULL_M || row0 < rows) ? (x_row_scales[row0] * scale_2_x256) : 0.0F;
    row_scale1[mt] =
        (FULL_M || row1 < rows) ? (x_row_scales[row1] * scale_2_x256) : 0.0F;
  }

#pragma unroll
  for (int nt = 0; nt < W4A8_128_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_id * 16 + nt * 8 + thread_in_group * 2;
#pragma unroll
    for (int mt = 0; mt < W4A8_128_WARP_M_TILES; ++mt) {
      const int row0 = block_m + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      const float2 f0 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]));
      const float2 f1 = __half22float2(
          *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]));
      if (FULL_M || row0 < rows) {
        const float rs0 = row_scale0[mt];
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col) =
            __floats2bfloat162_rn(f0.x * rs0, f0.y * rs0);
      }
      if (FULL_M || row1 < rows) {
        const float rs1 = row_scale1[mt];
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col) =
            __floats2bfloat162_rn(f1.x * rs1, f1.y * rs1);
      }
    }
  }
}

// ============================================================================
// 3. Direct W8A8 FP8 E4M3 x FP8 E4M3 -> FP32 acc -> BF16 GEMM (SM 89)
//    Consumes standard row-major FP8 weights [N, K] + scalar w_scale directly
//    (zero repack!) for Qwen3-VL-4B text encoding.
// ============================================================================
constexpr int W8A8_BM = 64;
constexpr int W8A8_BN = 64;
constexpr int W8A8_BK = 64;
constexpr int W8A8_THREADS = 128; // 4 warps: 2 M x 2 N

__global__ __launch_bounds__(W8A8_THREADS, 4) void fp8_w8a8_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const std::uint8_t *__restrict__ w_fp8, float w_scale,
    __nv_bfloat16 *__restrict__ y, int rows, int in_features,
    int out_features) {
  __shared__ alignas(16) uint4 s_a[2][W8A8_BM][4];
  __shared__ alignas(16) uint4 s_b[2][W8A8_BN][4];

  constexpr std::uint32_t STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0]));
  constexpr std::uint32_t TILE16_BYTES = 16U * 4U * sizeof(uint4);

  const int tiles_n = out_features / W8A8_BN;
  const int tile_n = static_cast<int>(blockIdx.x) % tiles_n;
  const int tile_m = static_cast<int>(blockIdx.x) / tiles_n;
  const int block_m = tile_m * W8A8_BM;
  const int block_n = tile_n * W8A8_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int warp_m_base = warp_m * 32;
  const int warp_n_base = warp_n * 32;

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;
  const int ld_b_r = (lane_id & 7) + ((lane_id >> 4) * 8);
  const int ld_b_c = (lane_id >> 3) & 1;

  const std::uint32_t s_a_ldm_k0 = smem_addr_u32(
      &s_a[0][warp_m_base + ld_a_r][swizzle_64b_chunk_sm89(ld_a_r, ld_a_c)]);
  const std::uint32_t s_a_ldm_k1 = smem_addr_u32(
      &s_a[0][warp_m_base + ld_a_r]
          [swizzle_64b_chunk_sm89(ld_a_r, 2 + ld_a_c)]);
  const std::uint32_t s_b_ldm_k0 = smem_addr_u32(
      &s_b[0][warp_n_base + ld_b_r][swizzle_64b_chunk_sm89(ld_b_r, ld_b_c)]);
  const std::uint32_t s_b_ldm_k1 = smem_addr_u32(
      &s_b[0][warp_n_base + ld_b_r]
          [swizzle_64b_chunk_sm89(ld_b_r, 2 + ld_b_c)]);

  const int col_chunk = tid & 3;
  const int row_base = tid >> 2;
  const std::uint8_t *a_row_ptr[2];
  const std::uint8_t *b_row_ptr[2];
  bool a_row_valid[2];
  std::uint32_t s_a_load_addr[2];
  std::uint32_t s_b_load_addr[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r = row_base + p * 32;
    const int g_a = block_m + r;
    const int g_b = block_n + r;
    a_row_valid[p] = g_a < rows;
    a_row_ptr[p] = a_row_valid[p]
                       ? (x_fp8 + static_cast<std::size_t>(g_a) * in_features +
                          col_chunk * 16)
                       : x_fp8;
    b_row_ptr[p] = w_fp8 + static_cast<std::size_t>(g_b) * in_features +
                   col_chunk * 16;
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_64b_chunk_sm89(r, col_chunk)]);
    s_b_load_addr[p] =
        smem_addr_u32(&s_b[0][r][swizzle_64b_chunk_sm89(r, col_chunk)]);
  }

  const int num_k = in_features / W8A8_BK;
  auto issue = [&](int stage, int kt) {
    const std::uint32_t stage_off =
        static_cast<std::uint32_t>(stage) * STAGE_BYTES;
    const int k_off = kt * W8A8_BK;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      cp_async_cg_16_addr(s_a_load_addr[p] + stage_off, a_row_ptr[p] + k_off,
                          a_row_valid[p]);
      cp_async_cg_16_addr(s_b_load_addr[p] + stage_off, b_row_ptr[p] + k_off,
                          true);
    }
    cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int m = 0; m < 2; ++m) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  issue(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  for (int kt = 0; kt < num_k; ++kt) {
    const int cur = kt & 1;
    if (kt + 1 < num_k) {
      issue(cur ^ 1, kt + 1);
    }
    const std::uint32_t cur_off =
        static_cast<std::uint32_t>(cur) * STAGE_BYTES;

    auto step_k32 = [&](std::uint32_t a_base, std::uint32_t b_base) {
      std::uint32_t b0_0, b1_0, b0_1, b1_1;
      std::uint32_t b0_2, b1_2, b0_3, b1_3;
      ldmatrix_x4_addr(b0_0, b1_0, b0_1, b1_1, b_base);
      ldmatrix_x4_addr(b0_2, b1_2, b0_3, b1_3, b_base + TILE16_BYTES);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        std::uint32_t a0, a1, a2, a3;
        ldmatrix_x4_addr(a0, a1, a2, a3,
                         a_base + static_cast<std::uint32_t>(mt) * TILE16_BYTES);
        mma_m16n8k32_e4m3_f32_sm89(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2],
                                   acc[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
        mma_m16n8k32_e4m3_f32_sm89(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2],
                                   acc[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
        mma_m16n8k32_e4m3_f32_sm89(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2],
                                   acc[mt][2][3], a0, a1, a2, a3, b0_2, b1_2);
        mma_m16n8k32_e4m3_f32_sm89(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2],
                                   acc[mt][3][3], a0, a1, a2, a3, b0_3, b1_3);
      }
    };

    step_k32(s_a_ldm_k0 + cur_off, s_b_ldm_k0 + cur_off);
    step_k32(s_a_ldm_k1 + cur_off, s_b_ldm_k1 + cur_off);
    if (kt + 1 < num_k) {
      cp_async_wait<0>();
      __syncthreads();
    }
  }

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int row0 = block_m + warp_m_base + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    const float rs0 = (row0 < rows) ? (x_row_scales[row0] * w_scale) : 0.0F;
    const float rs1 = (row1 < rows) ? (x_row_scales[row1] * w_scale) : 0.0F;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
      if (row0 < rows) {
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col) =
            __floats2bfloat162_rn(acc[mt][nt][0] * rs0, acc[mt][nt][1] * rs0);
      }
      if (row1 < rows) {
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col) =
            __floats2bfloat162_rn(acc[mt][nt][2] * rs1, acc[mt][nt][3] * rs1);
      }
    }
  }
}

struct Sm89Nvfp4Weight {
  DeviceBuffer<std::uint8_t> packed;
  DeviceBuffer<std::uint8_t> scales_e4m3;
  float scale_2 = 1.0F;
  bool tiled_w4a8 = false;
  bool tiled_bk128 = false;

  std::size_t bytes() const noexcept {
    return packed.bytes() + scales_e4m3.bytes();
  }
};

} // namespace

template <>
ActFormat Nvfp4ArchOps<GpuArch::SM89>::act_format(Nvfp4ActMode mode) {
  if (mode == Nvfp4ActMode::W4A8) {
    return ActFormat::FP8;
  }
  throw std::invalid_argument(
      "SM 89 (Ada) does not support native W4A4 FP4 Tensor Cores; use W4A8.");
}

template <>
Nvfp4PreparedWeight Nvfp4ArchOps<GpuArch::SM89>::prepare_weight(
    DeviceId device, cudaStream_t stream, Nvfp4ActMode mode,
    DeviceBuffer<std::uint8_t> &packed, DeviceBuffer<std::uint8_t> &scales_e4m3,
    float scale_2, int in_features, int out_features) {
  (void)act_format(mode);
  auto weight = std::make_unique<Sm89Nvfp4Weight>();
  weight->scale_2 = scale_2;

  if ((out_features % W4A8_128_BN) == 0 && (in_features % W4A8_BK) == 0 &&
      in_features <= 16384) {
    const std::size_t n_tiles = static_cast<std::size_t>(out_features / 8);
    const std::size_t num_k128 =
        static_cast<std::size_t>((in_features + W4A8_128_BK - 1) / W4A8_128_BK);
    const std::size_t total_warps = n_tiles * num_k128;
    const std::size_t packed_bytes = total_warps * 32U * sizeof(uint4);
    const std::size_t scales_bytes = total_warps * 8U * sizeof(uint2);

    weight->packed = DeviceBuffer<std::uint8_t>(device, packed_bytes);
    weight->scales_e4m3 = DeviceBuffer<std::uint8_t>(device, scales_bytes);
    weight->tiled_bk128 = true;

    const unsigned int rep_blocks =
        static_cast<unsigned int>((total_warps * 32U + 255U) / 256U);
    repack_nvfp4_w4a8_bk128_sm89_kernel<<<rep_blocks, 256, 0, stream>>>(
        packed.data(), scales_e4m3.data(),
        reinterpret_cast<uint4 *>(weight->packed.data()),
        reinterpret_cast<uint2 *>(weight->scales_e4m3.data()), in_features,
        out_features);
    check_cuda(cudaPeekAtLastError(),
               "Launch repack_nvfp4_w4a8_bk128_sm89_kernel");
    check_cuda(cudaStreamSynchronize(stream),
               "Sync repack_nvfp4_w4a8_bk128_sm89_kernel");

    packed.reset();
    scales_e4m3.reset();
  } else if ((in_features % W4A8_BK) == 0 && (out_features % W4A8_BN) == 0) {
    const std::size_t tiles_n =
        static_cast<std::size_t>(out_features / W4A8_BN);
    const std::size_t num_k64 = static_cast<std::size_t>(in_features / W4A8_BK);
    const std::size_t total_tiles = tiles_n * num_k64;

    weight->packed = DeviceBuffer<std::uint8_t>(device, packed.size());
    weight->scales_e4m3 =
        DeviceBuffer<std::uint8_t>(device, scales_e4m3.size());
    weight->tiled_w4a8 = true;

    repack_nvfp4_w4a8_sm89_kernel<<<static_cast<unsigned int>(total_tiles),
                                    W4A8_THREADS, 0, stream>>>(
        packed.data(), scales_e4m3.data(),
        reinterpret_cast<uint4 *>(weight->packed.data()),
        reinterpret_cast<std::uint32_t *>(weight->scales_e4m3.data()),
        in_features, out_features);
    check_cuda(cudaPeekAtLastError(), "Launch repack_nvfp4_w4a8_sm89_kernel");
    check_cuda(cudaStreamSynchronize(stream),
               "Sync repack_nvfp4_w4a8_sm89_kernel");

    packed.reset();
    scales_e4m3.reset();
  } else {
    weight->packed = std::move(packed);
    weight->scales_e4m3 = std::move(scales_e4m3);
  }

  const std::size_t total_bytes = weight->bytes();
  return Nvfp4PreparedWeight::make(std::move(weight), total_bytes);
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, const __nv_bfloat16 *bias,
    __nv_bfloat16 *output, int rows, int in_features, int out_features) {
  (void)act_format(mode);
  const auto &w = *static_cast<const Sm89Nvfp4Weight *>(weights.payload());
  const bool has_bias = bias != nullptr;
  const auto *x_fp8 = static_cast<const std::uint8_t *>(x_act.data);
  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = (out_features + W4A8_BN - 1) / W4A8_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_THREADS);
  const float scale_2_x256 = w.scale_2 * 256.0F;

  if (w.tiled_bk128) {
    const dim3 grid128(
        static_cast<unsigned int>(tiles_m * (out_features / W4A8_128_BN)));
    const dim3 block128(W4A8_128_THREADS);
    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.packed.data());
    const auto *sc_u2 = reinterpret_cast<const uint2 *>(w.scales_e4m3.data());
    const bool full_k128 = (in_features & (W4A8_128_BK - 1)) == 0;
    const bool full_m = (rows & (W4A8_128_BM - 1)) == 0;
    if (full_k128) {
      if (has_bias) {
        ensure_sm89_max_smem_carveout<
            nvfp4_w4a8_bk128_sm89_kernel<true, false, false, true>>();
        nvfp4_w4a8_bk128_sm89_kernel<true, false, false, true>
            <<<grid128, block128, 0, stream>>>(
                x_fp8, x_act.row_scales, w_u4, sc_u2, scale_2_x256, bias,
                output, rows, in_features, out_features);
      } else if (full_m) {
        ensure_sm89_max_smem_carveout<
            nvfp4_w4a8_bk128_sm89_kernel<false, false, true, true>>();
        nvfp4_w4a8_bk128_sm89_kernel<false, false, true, true>
            <<<grid128, block128, 0, stream>>>(
                x_fp8, x_act.row_scales, w_u4, sc_u2, scale_2_x256, nullptr,
                output, rows, in_features, out_features);
      } else {
        ensure_sm89_max_smem_carveout<
            nvfp4_w4a8_bk128_sm89_kernel<false, false, false, true>>();
        nvfp4_w4a8_bk128_sm89_kernel<false, false, false, true>
            <<<grid128, block128, 0, stream>>>(
                x_fp8, x_act.row_scales, w_u4, sc_u2, scale_2_x256, nullptr,
                output, rows, in_features, out_features);
      }
    } else if (has_bias) {
      ensure_sm89_max_smem_carveout<
          nvfp4_w4a8_bk128_sm89_kernel<true, false, false, false>>();
      nvfp4_w4a8_bk128_sm89_kernel<true, false, false, false>
          <<<grid128, block128, 0, stream>>>(x_fp8, x_act.row_scales, w_u4,
                                             sc_u2, scale_2_x256, bias, output,
                                             rows, in_features, out_features);
    } else {
      ensure_sm89_max_smem_carveout<
          nvfp4_w4a8_bk128_sm89_kernel<false, false, false, false>>();
      nvfp4_w4a8_bk128_sm89_kernel<false, false, false, false>
          <<<grid128, block128, 0, stream>>>(x_fp8, x_act.row_scales, w_u4,
                                             sc_u2, scale_2_x256, nullptr,
                                             output, rows, in_features,
                                             out_features);
    }
    check_cuda(cudaPeekAtLastError(), "Launch nvfp4_w4a8_bk128_sm89_kernel");
    return;
  }

  const bool full_k64_n64 = w.tiled_w4a8 && ((in_features % W4A8_BK) == 0) &&
                            ((out_features % W4A8_BN) == 0);
  if (has_bias && full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<
        nvfp4_w4a8_fp16acc_sm89_kernel<true, false>>();
    nvfp4_w4a8_fp16acc_sm89_kernel<true, false><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, rows, in_features, out_features);
  } else if (!has_bias && full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<
        nvfp4_w4a8_fp16acc_sm89_kernel<false, false>>();
    nvfp4_w4a8_fp16acc_sm89_kernel<false, false><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else if (has_bias && full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<true, true>>();
    nvfp4_w4a8_sm89_kernel<true, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, rows, in_features, out_features);
  } else if (!has_bias && full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, true>>();
    nvfp4_w4a8_sm89_kernel<false, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else if (has_bias) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<true, false>>();
    nvfp4_w4a8_sm89_kernel<true, false><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, rows, in_features, out_features);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, false>>();
    nvfp4_w4a8_sm89_kernel<false, false><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  }
  check_cuda(cudaPeekAtLastError(), "Launch nvfp4_w4a8_sm89_kernel");
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_add(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, __nv_bfloat16 *output, int rows,
    int in_features, int out_features) {
  (void)act_format(mode);
  const auto &w = *static_cast<const Sm89Nvfp4Weight *>(weights.payload());
  const auto *x_fp8 = static_cast<const std::uint8_t *>(x_act.data);
  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = (out_features + W4A8_BN - 1) / W4A8_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_THREADS);
  const float scale_2_x256 = w.scale_2 * 256.0F;

  if (w.tiled_bk128) {
    const dim3 grid128(
        static_cast<unsigned int>(tiles_m * (out_features / W4A8_128_BN)));
    const dim3 block128(W4A8_128_THREADS);
    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.packed.data());
    const auto *sc_u2 = reinterpret_cast<const uint2 *>(w.scales_e4m3.data());
    if ((in_features & (W4A8_128_BK - 1)) == 0) {
      ensure_sm89_max_smem_carveout<
          nvfp4_w4a8_bk128_sm89_kernel<false, true, false, true>>();
      nvfp4_w4a8_bk128_sm89_kernel<false, true, false, true>
          <<<grid128, block128, 0, stream>>>(x_fp8, x_act.row_scales, w_u4,
                                             sc_u2, scale_2_x256, nullptr,
                                             output, rows, in_features,
                                             out_features);
    } else {
      ensure_sm89_max_smem_carveout<
          nvfp4_w4a8_bk128_sm89_kernel<false, true, false, false>>();
      nvfp4_w4a8_bk128_sm89_kernel<false, true, false, false>
          <<<grid128, block128, 0, stream>>>(x_fp8, x_act.row_scales, w_u4,
                                             sc_u2, scale_2_x256, nullptr,
                                             output, rows, in_features,
                                             out_features);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch nvfp4_w4a8_bk128_sm89_kernel (add)");
    return;
  }

  const bool full_k64_n64 = w.tiled_w4a8 && ((in_features % W4A8_BK) == 0) &&
                            ((out_features % W4A8_BN) == 0);
  if (full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<
        nvfp4_w4a8_fp16acc_sm89_kernel<false, true>>();
    nvfp4_w4a8_fp16acc_sm89_kernel<false, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else if (full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, true, true>>();
    nvfp4_w4a8_sm89_kernel<false, true, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, false, true>>();
    nvfp4_w4a8_sm89_kernel<false, false, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  }
  check_cuda(cudaPeekAtLastError(), "Launch nvfp4_w4a8_sm89_kernel (add)");
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_with_lora(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, QuantizedActView h_act,
    const Nvfp4PreparedWeight &lora_b, int lora_rank, __nv_bfloat16 *output,
    int rows, int in_features, int out_features) {
  (void)act_format(mode);
  const auto &w = *static_cast<const Sm89Nvfp4Weight *>(weights.payload());
  const auto &b = *static_cast<const Sm89Nvfp4Weight *>(lora_b.payload());

  if (w.tiled_bk128 && b.tiled_bk128 && (in_features % W4A8_128_BK) == 0 &&
      (lora_rank % W4A8_BK) == 0 && (out_features % W4A8_128_BN) == 0 &&
      in_features <= 16384 && lora_rank <= 16384) {
    const int tiles_m = (rows + W4A8_128_BM - 1) / W4A8_128_BM;
    const int tiles_n = out_features / W4A8_128_BN;
    const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
    const dim3 block(W4A8_128_THREADS);
    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.packed.data());
    const auto *w_sc = reinterpret_cast<const uint2 *>(w.scales_e4m3.data());
    const auto *b_u4 = reinterpret_cast<const uint4 *>(b.packed.data());
    const auto *b_sc = reinterpret_cast<const uint2 *>(b.scales_e4m3.data());
    if ((rows & (W4A8_128_BM - 1)) == 0) {
      ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_lora_sm89_kernel<true>>();
      nvfp4_w4a8_bk128_lora_sm89_kernel<true><<<grid, block, 0, stream>>>(
          static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, w_u4,
          w_sc, w.scale_2 * 256.0F,
          static_cast<const std::uint8_t *>(h_act.data), h_act.row_scales, b_u4,
          b_sc, b.scale_2 * 256.0F, output, rows, in_features, lora_rank,
          out_features);
    } else {
      ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_lora_sm89_kernel<false>>();
      nvfp4_w4a8_bk128_lora_sm89_kernel<false><<<grid, block, 0, stream>>>(
          static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, w_u4,
          w_sc, w.scale_2 * 256.0F,
          static_cast<const std::uint8_t *>(h_act.data), h_act.row_scales, b_u4,
          b_sc, b.scale_2 * 256.0F, output, rows, in_features, lora_rank,
          out_features);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch nvfp4_w4a8_bk128_lora_sm89_kernel");
    return;
  }

  if (!w.tiled_w4a8 || !b.tiled_w4a8 || (in_features % W4A8_BK) != 0 ||
      (lora_rank % W4A8_BK) != 0 || (out_features % W4A8_BN) != 0 ||
      in_features > 16384) {
    linear_prequantized(stream, mode, x_act, weights, nullptr, output, rows,
                        in_features, out_features);
    linear_prequantized_add(stream, mode, h_act, lora_b, output, rows,
                            lora_rank, out_features);
    return;
  }
  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = out_features / W4A8_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_THREADS);
  ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_lora_sm89_kernel>();
  nvfp4_w4a8_fp16acc_lora_sm89_kernel<<<grid, block, 0, stream>>>(
      static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales,
      w.packed.data(), w.scales_e4m3.data(), w.scale_2 * 256.0F,
      static_cast<const std::uint8_t *>(h_act.data), h_act.row_scales,
      b.packed.data(), b.scales_e4m3.data(), b.scale_2 * 256.0F, output, rows,
      in_features, lora_rank, out_features);
  check_cuda(cudaPeekAtLastError(),
             "Launch nvfp4_w4a8_fp16acc_lora_sm89_kernel");
}

template <>
bool Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_swiglu(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, __nv_bfloat16 *mlp_act_bf16,
    float *out_row_scales, int rows, int in_features, int mlp_dim) {
  (void)act_format(mode);
  const auto &w = *static_cast<const Sm89Nvfp4Weight *>(weights.payload());
  if (!w.tiled_bk128 || (in_features % W4A8_128_BK) != 0 ||
      (mlp_dim % 64) != 0 || in_features > 16384 || rows <= 0) {
    return false;
  }
  check_cuda(cudaMemsetAsync(out_row_scales, 0,
                             static_cast<std::size_t>(rows) * sizeof(float),
                             stream),
             "Zero SwiGLU row scales");
  const int tiles_m = (rows + W4A8_128_BM - 1) / W4A8_128_BM;
  const int tiles_n = mlp_dim / 64;
  const int num_k128 = in_features / W4A8_128_BK;
  const std::size_t half_packed_u4 =
      static_cast<std::size_t>(mlp_dim / 8) * num_k128 * 32U;
  const std::size_t half_scales_u2 =
      static_cast<std::size_t>(mlp_dim / 8) * num_k128 * 8U;
  const auto *w_u4 = reinterpret_cast<const uint4 *>(w.packed.data());
  const auto *sc_u2 = reinterpret_cast<const uint2 *>(w.scales_e4m3.data());
  const float scale_2_x256 = w.scale_2 * 256.0F;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_128_THREADS);
  if ((rows & (W4A8_128_BM - 1)) == 0) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_swiglu_sm89_kernel<true>>();
    nvfp4_w4a8_bk128_swiglu_sm89_kernel<true><<<grid, block, 0, stream>>>(
        static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, w_u4,
        sc_u2, scale_2_x256, w_u4 + half_packed_u4, sc_u2 + half_scales_u2,
        scale_2_x256, mlp_act_bf16, out_row_scales, rows, in_features, mlp_dim);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_swiglu_sm89_kernel<false>>();
    nvfp4_w4a8_bk128_swiglu_sm89_kernel<false><<<grid, block, 0, stream>>>(
        static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, w_u4,
        sc_u2, scale_2_x256, w_u4 + half_packed_u4, sc_u2 + half_scales_u2,
        scale_2_x256, mlp_act_bf16, out_row_scales, rows, in_features, mlp_dim);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch nvfp4_w4a8_bk128_swiglu_sm89_kernel");
  return true;
}

template <>
bool Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_swiglu_split(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &w_gate, const Nvfp4PreparedWeight &w_up,
    __nv_bfloat16 *mlp_act_bf16, float *out_row_scales, int rows,
    int in_features, int mlp_dim) {
  (void)act_format(mode);
  const auto &wg = *static_cast<const Sm89Nvfp4Weight *>(w_gate.payload());
  const auto &wu = *static_cast<const Sm89Nvfp4Weight *>(w_up.payload());
  if (!wg.tiled_bk128 || !wu.tiled_bk128 || (in_features % W4A8_128_BK) != 0 ||
      (mlp_dim % 64) != 0 || in_features > 16384 || rows <= 0) {
    return false;
  }
  check_cuda(cudaMemsetAsync(out_row_scales, 0,
                             static_cast<std::size_t>(rows) * sizeof(float),
                             stream),
             "Zero SwiGLU split row scales");
  const int tiles_m = (rows + W4A8_128_BM - 1) / W4A8_128_BM;
  const int tiles_n = mlp_dim / 64;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_128_THREADS);
  const auto *wg_u4 = reinterpret_cast<const uint4 *>(wg.packed.data());
  const auto *wg_sc = reinterpret_cast<const uint2 *>(wg.scales_e4m3.data());
  const auto *wu_u4 = reinterpret_cast<const uint4 *>(wu.packed.data());
  const auto *wu_sc = reinterpret_cast<const uint2 *>(wu.scales_e4m3.data());
  if ((rows & (W4A8_128_BM - 1)) == 0) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_swiglu_sm89_kernel<true>>();
    nvfp4_w4a8_bk128_swiglu_sm89_kernel<true><<<grid, block, 0, stream>>>(
        static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, wg_u4,
        wg_sc, wg.scale_2 * 256.0F, wu_u4, wu_sc, wu.scale_2 * 256.0F,
        mlp_act_bf16, out_row_scales, rows, in_features, mlp_dim);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_bk128_swiglu_sm89_kernel<false>>();
    nvfp4_w4a8_bk128_swiglu_sm89_kernel<false><<<grid, block, 0, stream>>>(
        static_cast<const std::uint8_t *>(x_act.data), x_act.row_scales, wg_u4,
        wg_sc, wg.scale_2 * 256.0F, wu_u4, wu_sc, wu.scale_2 * 256.0F,
        mlp_act_bf16, out_row_scales, rows, in_features, mlp_dim);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch nvfp4_w4a8_bk128_swiglu_sm89_kernel (split)");
  return true;
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_fp8_w8a8(
    cudaStream_t stream, const std::uint8_t *x_fp8, const float *x_row_scales,
    const std::uint8_t *w_fp8, float w_scale, __nv_bfloat16 *output, int rows,
    int in_features, int out_features) {
  if ((in_features % W8A8_BK) != 0 || (out_features % W8A8_BN) != 0) {
    throw std::invalid_argument(
        "SM 89 fp8_w8a8_linear requires K % 64 == 0 and N % 64 == 0.");
  }
  const int tiles_m = (rows + W8A8_BM - 1) / W8A8_BM;
  const int tiles_n = out_features / W8A8_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W8A8_THREADS);
  fp8_w8a8_sm89_kernel<<<grid, block, 0, stream>>>(
      x_fp8, x_row_scales, w_fp8, w_scale, output, rows, in_features,
      out_features);
  check_cuda(cudaPeekAtLastError(), "Launch fp8_w8a8_sm89_kernel");
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_fp8_w8a16(
    cudaStream_t /*stream*/, const __nv_bfloat16 * /*x_bf16*/,
    const std::uint8_t * /*w_fp8*/, float /*w_scale*/,
    __nv_bfloat16 * /*output*/, int /*rows*/, int /*in_features*/,
    int /*out_features*/) {
  throw std::invalid_argument(
      "SM 89 has native FP8 Tensor Cores; use linear_fp8_w8a8.");
}

} // namespace mdit::gpu
