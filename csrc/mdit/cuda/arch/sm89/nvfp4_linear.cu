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

template <auto KernelFn>
void ensure_sm89_max_smem_carveout(cudaStream_t stream) {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM89 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM89 max shared memory carveout");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// 1. W4A16 BF16 Tensor Core GEMM (used for one-shot prompt K/V precomputation)
// ============================================================================

constexpr int W4A16_BM = 128;
constexpr int W4A16_BN = 128;
constexpr int W4A16_BK = 64;
constexpr int W4A16_THREADS = 256;
constexpr int W4A16_WARPS_M = 2;
constexpr int W4A16_WARPS_N = 4;
constexpr int W4A16_WARP_M_TILES = (W4A16_BM / W4A16_WARPS_M) / 16; // 4
constexpr int W4A16_WARP_N_TILES = (W4A16_BN / W4A16_WARPS_N) / 8;  // 4
constexpr int W4A16_K_TILES = W4A16_BK / 16;                        // 4
constexpr int W4A16_CTA_GROUP_M = 8;

__device__ __forceinline__ float
decode_e4m3_to_eff_scale_sm89(std::uint32_t e4m3_byte, float scale_2_x_2p8) {
  const std::uint16_t raw = static_cast<std::uint16_t>(e4m3_byte << 7);
  return __half2float(__ushort_as_half(raw)) * scale_2_x_2p8;
}

__device__ __forceinline__ std::uint32_t
decode_e2m1_pair_to_bf16x2_sm89(std::uint8_t pair, float eff_scale) {
  const __half2 h2 = cvt_e2m1x2_to_f16x2_sm89(pair);
  const float2 f2 = __half22float2(h2);
  const __nv_bfloat162 bf2 =
      __floats2bfloat162_rn(f2.x * eff_scale, f2.y * eff_scale);
  return *reinterpret_cast<const std::uint32_t *>(&bf2);
}

template <bool HAS_BIAS, bool FULL_K64>
__global__ __launch_bounds__(W4A16_THREADS, 2) void nvfp4_w4a16_sm89_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2_x_2p8,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  __shared__ alignas(16) uint4 s_a[2][W4A16_BM][8];
  __shared__ alignas(16) uint4 s_b[2][W4A16_BN][2];
  __shared__ std::uint32_t s_scales[2][W4A16_BN];

  const int tiles_m = (rows + W4A16_BM - 1) / W4A16_BM;
  const int tiles_n = (out_features + W4A16_BN - 1) / W4A16_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = W4A16_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * W4A16_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, W4A16_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * W4A16_BM;
  const int block_n = tile_n * W4A16_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id / W4A16_WARPS_N;
  const int warp_n = warp_id % W4A16_WARPS_N;
  const int warp_m_base = warp_m * (W4A16_WARP_M_TILES * 16);
  const int warp_n_base = warp_n * (W4A16_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const std::uint32_t byte_shift = static_cast<std::uint32_t>(thread_in_group)
                                   << 3;
  const int ld_r_in_tile = lane_id & 15;
  const int ld_c_in_tile = lane_id >> 4;

  const std::size_t k_packed_stride = static_cast<std::size_t>(in_features) / 2;
  const std::size_t k_scale_stride =
      static_cast<std::size_t>(in_features) / NVFP4_BLOCK_SIZE;

  const int a_col_chunk = tid & 7;
  const int a_row_base = tid >> 3;
  const int b_row = tid >> 1;
  const int b_chunk = tid & 1;
  const int b_swizzled = b_chunk ^ ((b_row >> 2) & 1);
  const int g_b_row = block_n + b_row;

  auto issue_stage_load = [&](int stage, int k_tile) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int r = a_row_base + p * 32;
      const int g_row = block_m + r;
      const int g_col = k_tile + a_col_chunk * 8;
      uint4 *dst = &s_a[stage][r][swizzle_chunk_16b(r, a_col_chunk)];
      if constexpr (FULL_K64) {
        if (g_row < rows) {
          cp_async_cg_16(
              dst, x + static_cast<std::size_t>(g_row) * in_features + g_col);
        } else {
          *dst = make_uint4(0U, 0U, 0U, 0U);
        }
      } else {
        if (g_row < rows && g_col + 8 <= in_features) {
          cp_async_cg_16(
              dst, x + static_cast<std::size_t>(g_row) * in_features + g_col);
        } else {
          *dst = make_uint4(0U, 0U, 0U, 0U);
        }
      }
    }

    uint4 *b_dst = &s_b[stage][b_row][b_swizzled];
    const int b_k_col = k_tile + b_chunk * 32;
    if constexpr (FULL_K64) {
      if (g_b_row < out_features) {
        cp_async_cg_16(b_dst,
                       w_packed +
                           static_cast<std::size_t>(g_b_row) * k_packed_stride +
                           (b_k_col >> 1));
      } else {
        *b_dst = make_uint4(0U, 0U, 0U, 0U);
      }
    } else {
      uint4 val = make_uint4(0U, 0U, 0U, 0U);
      if (g_b_row < out_features) {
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
      *b_dst = val;
    }

    if (tid < W4A16_BN) {
      const int g_s_row = block_n + tid;
      const int s_k_idx = k_tile / NVFP4_BLOCK_SIZE;
      if constexpr (FULL_K64) {
        if (g_s_row < out_features) {
          s_scales[stage][tid] = *reinterpret_cast<const std::uint32_t *>(
              w_scales + static_cast<std::size_t>(g_s_row) * k_scale_stride +
              s_k_idx);
        } else {
          s_scales[stage][tid] = 0U;
        }
      } else {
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
        s_scales[stage][tid] = packed_s;
      }
    }
    cp_async_commit();
  };

  const int num_k_tiles = (in_features + W4A16_BK - 1) / W4A16_BK;
  float acc[W4A16_WARP_M_TILES][W4A16_WARP_N_TILES][4];
#pragma unroll
  for (int m = 0; m < W4A16_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < W4A16_WARP_N_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  issue_stage_load(0, 0);

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    if (kt + 1 < num_k_tiles) {
      issue_stage_load(nxt, (kt + 1) * W4A16_BK);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < W4A16_K_TILES; ++ks) {
      std::uint32_t a_frag[W4A16_WARP_M_TILES][4];
#pragma unroll
      for (int mt = 0; mt < W4A16_WARP_M_TILES; ++mt) {
        const int r = warp_m_base + mt * 16 + ld_r_in_tile;
        const int c = swizzle_chunk_16b(r, ks * 2 + ld_c_in_tile);
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    &s_a[cur][r][c]);
      }

      const int b_chunk_idx = ks >> 1;
      const int b_half = ks & 1;

#pragma unroll
      for (int nt = 0; nt < W4A16_WARP_N_TILES; ++nt) {
        const int b_r = warp_n_base + nt * 8 + group_in_warp;
        const int swizzled_c = b_chunk_idx ^ ((b_r >> 2) & 1);
        const uint4 raw_b = s_b[cur][b_r][swizzled_c];
        const std::uint32_t w0 = (b_half == 0) ? raw_b.x : raw_b.z;
        const std::uint32_t w1 = (b_half == 0) ? raw_b.y : raw_b.w;

        const std::uint32_t e4m3 = (s_scales[cur][b_r] >> (ks * 8)) & 0xFFU;
        const float eff = decode_e4m3_to_eff_scale_sm89(e4m3, scale_2_x_2p8);

        const std::uint32_t b0 = decode_e2m1_pair_to_bf16x2_sm89(
            static_cast<std::uint8_t>((w0 >> byte_shift) & 0xFFU), eff);
        const std::uint32_t b1 = decode_e2m1_pair_to_bf16x2_sm89(
            static_cast<std::uint8_t>((w1 >> byte_shift) & 0xFFU), eff);

#pragma unroll
        for (int mt = 0; mt < W4A16_WARP_M_TILES; ++mt) {
          mma_m16n8k16_bf16_f32(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                                acc[mt][nt][3], a_frag[mt][0], a_frag[mt][1],
                                a_frag[mt][2], a_frag[mt][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int nt = 0; nt < W4A16_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
    if (col >= out_features) {
      continue;
    }
    __nv_bfloat162 b_vec{};
    if constexpr (HAS_BIAS) {
      b_vec = *reinterpret_cast<const __nv_bfloat162 *>(bias + col);
    }
#pragma unroll
    for (int mt = 0; mt < W4A16_WARP_M_TILES; ++mt) {
      const int row0 = block_m + warp_m_base + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      if (row0 < rows) {
        __nv_bfloat162 out0 =
            __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
        if constexpr (HAS_BIAS) {
          out0 = __hadd2(out0, b_vec);
        }
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col) = out0;
      }
      if (row1 < rows) {
        __nv_bfloat162 out1 =
            __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
        if constexpr (HAS_BIAS) {
          out1 = __hadd2(out1, b_vec);
        }
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col) = out1;
      }
    }
  }
}

// ============================================================================
// 2. W4A8 FP8 Tensor Core GEMM (ActFormat::FP8 x tiled lane-interleaved NVFP4)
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
// EPILOGUE_MODE: 0 = BF16 output, 1 = BF16 accumulate, 2 = fused V FP8_T.
template <bool HAS_BIAS, int EPILOGUE_MODE = 0>
__global__
__launch_bounds__(W4A8_THREADS, 4) void nvfp4_w4a8_fp16acc_sm89_kernel(
    const std::uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_row_scales,
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2_x256,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    std::uint8_t *__restrict__ y_aux_u8, float *__restrict__ y_aux_f32,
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

  if constexpr (EPILOGUE_MODE == 2) {
    constexpr float V_FP8_RANGE = 32.0F;
    const int num_kv_tiles = (rows + 63) / 64;
    auto *v_dst_u32 = reinterpret_cast<std::uint32_t *>(y_aux_u8);

#pragma unroll
    for (int nt = 0; nt < W4A8_WARP_N_TILES; ++nt) {
      const int col0 = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
      const int head = col0 >> 7;
      const int d0 = col0 & 127;
      const int d1 = d0 + 1;
      float bias0 = 0.0F;
      float bias1 = 0.0F;
      if constexpr (HAS_BIAS) {
        const __nv_bfloat162 b_vec =
            *reinterpret_cast<const __nv_bfloat162 *>(bias + col0);
        bias0 = __bfloat162float(__low2bfloat16(b_vec));
        bias1 = __bfloat162float(__high2bfloat16(b_vec));
      }

#pragma unroll
      for (int half_m = 0; half_m < 2; ++half_m) {
        const int kv_tile = tile_m * 2 + half_m;
        if (kv_tile >= num_kv_tiles) {
          continue;
        }
        const int m_base = half_m * 4;
        float v0_lo[4], v0_hi[4], v1_lo[4], v1_hi[4];
        float vmax0 = 0.0F;
        float vmax1 = 0.0F;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int mt = m_base + w;
          const int row0 = block_m + mt * 16 + group_in_warp;
          const int row1 = row0 + 8;
          const float2 f0 = __half22float2(
              *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][0]));
          const float2 f1 = __half22float2(
              *reinterpret_cast<const __half2 *>(&acc_h[mt][nt][1]));
          if (row0 < rows) {
            const float rs0 = row_scale0[mt];
            v0_lo[w] = HAS_BIAS ? __fmaf_rn(f0.x, rs0, bias0) : (f0.x * rs0);
            v1_lo[w] = HAS_BIAS ? __fmaf_rn(f0.y, rs0, bias1) : (f0.y * rs0);
          } else {
            v0_lo[w] = 0.0F;
            v1_lo[w] = 0.0F;
          }
          if (row1 < rows) {
            const float rs1 = row_scale1[mt];
            v0_hi[w] = HAS_BIAS ? __fmaf_rn(f1.x, rs1, bias0) : (f1.x * rs1);
            v1_hi[w] = HAS_BIAS ? __fmaf_rn(f1.y, rs1, bias1) : (f1.y * rs1);
          } else {
            v0_hi[w] = 0.0F;
            v1_hi[w] = 0.0F;
          }
          vmax0 = fmaxf(vmax0, fmaxf(fabsf(v0_lo[w]), fabsf(v0_hi[w])));
          vmax1 = fmaxf(vmax1, fmaxf(fabsf(v1_lo[w]), fabsf(v1_hi[w])));
        }

        vmax0 = fmaxf(vmax0, __shfl_xor_sync(0xFFFFFFFFU, vmax0, 4));
        vmax0 = fmaxf(vmax0, __shfl_xor_sync(0xFFFFFFFFU, vmax0, 8));
        vmax0 = fmaxf(vmax0, __shfl_xor_sync(0xFFFFFFFFU, vmax0, 16));
        vmax1 = fmaxf(vmax1, __shfl_xor_sync(0xFFFFFFFFU, vmax1, 4));
        vmax1 = fmaxf(vmax1, __shfl_xor_sync(0xFFFFFFFFU, vmax1, 8));
        vmax1 = fmaxf(vmax1, __shfl_xor_sync(0xFFFFFFFFU, vmax1, 16));

        const float vsc0 = fmaxf(vmax0, 1.0e-8F) * (1.0F / V_FP8_RANGE);
        const float vsc1 = fmaxf(vmax1, 1.0e-8F) * (1.0F / V_FP8_RANGE);
        const float inv0 = 1.0F / vsc0;
        const float inv1 = 1.0F / vsc1;

        const std::size_t tile_idx =
            static_cast<std::size_t>(head) *
                static_cast<std::size_t>(num_kv_tiles) +
            static_cast<std::size_t>(kv_tile);
        if (group_in_warp == 0) {
          y_aux_f32[tile_idx * 128U + d0] = vsc0;
          y_aux_f32[tile_idx * 128U + d1] = vsc1;
        }

        const int word_idx = group_in_warp >> 1;
        const bool is_even_g = (group_in_warp & 1) == 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const unsigned p0_me = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
              make_float2(v0_lo[w] * inv0, v0_hi[w] * inv0), __NV_SATFINITE,
              __NV_E4M3));
          const unsigned p0_nb = __shfl_xor_sync(0xFFFFFFFFU, p0_me, 4);
          const unsigned p1_me = static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
              make_float2(v1_lo[w] * inv1, v1_hi[w] * inv1), __NV_SATFINITE,
              __NV_E4M3));
          const unsigned p1_nb = __shfl_xor_sync(0xFFFFFFFFU, p1_me, 4);
          if (is_even_g) {
            const std::uint32_t word0 =
                (p0_me & 0xFFU) | ((p0_nb & 0xFFU) << 8) |
                ((p0_me >> 8) << 16) | ((p0_nb >> 8) << 24);
            const std::uint32_t word1 =
                (p1_me & 0xFFU) | ((p1_nb & 0xFFU) << 8) |
                ((p1_me >> 8) << 16) | ((p1_nb >> 8) << 24);
            v_dst_u32[(tile_idx * 128U + d0) * 16U + w * 4 + word_idx] = word0;
            v_dst_u32[(tile_idx * 128U + d1) * 16U + w * 4 + word_idx] = word1;
          }
        }
      }
    }
  } else {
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
          if constexpr (EPILOGUE_MODE == 1) {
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
          if constexpr (EPILOGUE_MODE == 1) {
            const float2 prev = __bfloat1622float2(*dst1);
            y2 += prev.x;
            y3 += prev.y;
          }
          *dst1 = __floats2bfloat162_rn(y2, y3);
        }
      }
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

  if ((in_features % W4A8_BK) == 0 && (out_features % W4A8_BN) == 0) {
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
void Nvfp4ArchOps<GpuArch::SM89>::linear_w4a16(cudaStream_t stream,
                                               const __nv_bfloat16 *input,
                                               Nvfp4LinearWeightsView weights,
                                               __nv_bfloat16 *output, int rows,
                                               int in_features,
                                               int out_features) {
  const int tiles_m = (rows + W4A16_BM - 1) / W4A16_BM;
  const int tiles_n = (out_features + W4A16_BN - 1) / W4A16_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A16_THREADS);
  const float scale_2_x_2p8 = weights.scale_2 * 256.0F;
  const bool has_bias = weights.bias != nullptr;
  const bool full_k64 = (in_features % W4A16_BK) == 0;

  if (has_bias && full_k64) {
    nvfp4_w4a16_sm89_kernel<true, true><<<grid, block, 0, stream>>>(
        input, weights.packed, weights.scales_e4m3, scale_2_x_2p8, weights.bias,
        output, rows, in_features, out_features);
  } else if (!has_bias && full_k64) {
    nvfp4_w4a16_sm89_kernel<false, true><<<grid, block, 0, stream>>>(
        input, weights.packed, weights.scales_e4m3, scale_2_x_2p8, nullptr,
        output, rows, in_features, out_features);
  } else if (has_bias) {
    nvfp4_w4a16_sm89_kernel<true, false><<<grid, block, 0, stream>>>(
        input, weights.packed, weights.scales_e4m3, scale_2_x_2p8, weights.bias,
        output, rows, in_features, out_features);
  } else {
    nvfp4_w4a16_sm89_kernel<false, false><<<grid, block, 0, stream>>>(
        input, weights.packed, weights.scales_e4m3, scale_2_x_2p8, nullptr,
        output, rows, in_features, out_features);
  }
  check_cuda(cudaPeekAtLastError(), "Launch nvfp4_w4a16_sm89_kernel");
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
  const bool full_k64_n64 = w.tiled_w4a8 && ((in_features % W4A8_BK) == 0) &&
                            ((out_features % W4A8_BN) == 0);

  if (has_bias && full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_sm89_kernel<true, 0>>(
        stream);
    nvfp4_w4a8_fp16acc_sm89_kernel<true, 0><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, nullptr, nullptr, rows, in_features,
        out_features);
  } else if (!has_bias && full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_sm89_kernel<false, 0>>(
        stream);
    nvfp4_w4a8_fp16acc_sm89_kernel<false, 0><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, nullptr, nullptr, rows, in_features,
        out_features);
  } else if (has_bias && full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<true, true>>(stream);
    nvfp4_w4a8_sm89_kernel<true, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, rows, in_features, out_features);
  } else if (!has_bias && full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, true>>(stream);
    nvfp4_w4a8_sm89_kernel<false, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else if (has_bias) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<true, false>>(stream);
    nvfp4_w4a8_sm89_kernel<true, false><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, output, rows, in_features, out_features);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, false>>(stream);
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
  const bool full_k64_n64 = w.tiled_w4a8 && ((in_features % W4A8_BK) == 0) &&
                            ((out_features % W4A8_BN) == 0);

  if (full_k64_n64 && in_features <= 16384) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_sm89_kernel<false, 1>>(
        stream);
    nvfp4_w4a8_fp16acc_sm89_kernel<false, 1><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, nullptr, nullptr, rows, in_features,
        out_features);
  } else if (full_k64_n64) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, true, true>>(
        stream);
    nvfp4_w4a8_sm89_kernel<false, true, true><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, output, rows, in_features, out_features);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_sm89_kernel<false, false, true>>(
        stream);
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
  ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_lora_sm89_kernel>(stream);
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
bool Nvfp4ArchOps<GpuArch::SM89>::supports_fused_ffn_gelu(
    Nvfp4ActMode /*mode*/) noexcept {
  return false;
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_gelu_quant(
    cudaStream_t /*stream*/, Nvfp4ActMode /*mode*/, QuantizedActView /*x_act*/,
    const Nvfp4PreparedWeight & /*weights*/, const __nv_bfloat16 * /*bias*/,
    QuantizedActView /*y_act*/, int /*rows*/, int /*in_features*/,
    int /*out_features*/) {
  throw std::invalid_argument(
      "SM 89 does not support fused FFN GELU+NVFP4 epilogue.");
}

template <>
bool Nvfp4ArchOps<GpuArch::SM89>::supports_fused_v_fp8(
    Nvfp4ActMode mode) noexcept {
  return mode == Nvfp4ActMode::W4A8;
}

template <>
void Nvfp4ArchOps<GpuArch::SM89>::linear_prequantized_v_fp8_t(
    cudaStream_t stream, Nvfp4ActMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, const __nv_bfloat16 *bias,
    std::uint8_t *v_fp8_t, float *v_sc, int rows, int in_features,
    int out_features) {
  if (mode != Nvfp4ActMode::W4A8 || (in_features % W4A8_BK) != 0 ||
      (out_features % 128) != 0) {
    throw std::invalid_argument(
        "SM 89 fused V FP8_T requires W4A8 with K % 64 == 0, N % 128 == 0.");
  }
  const auto &w = *static_cast<const Sm89Nvfp4Weight *>(weights.payload());
  if (!w.tiled_w4a8) {
    throw std::logic_error("SM 89 fused V FP8_T requires tiled W4A8 weights.");
  }
  const auto *x_fp8 = static_cast<const std::uint8_t *>(x_act.data);
  const int tiles_m = (rows + W4A8_BM - 1) / W4A8_BM;
  const int tiles_n = out_features / W4A8_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W4A8_THREADS);
  const float scale_2_x256 = w.scale_2 * 256.0F;
  if (bias != nullptr) {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_sm89_kernel<true, 2>>(
        stream);
    nvfp4_w4a8_fp16acc_sm89_kernel<true, 2><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, bias, nullptr, v_fp8_t, v_sc, rows, in_features,
        out_features);
  } else {
    ensure_sm89_max_smem_carveout<nvfp4_w4a8_fp16acc_sm89_kernel<false, 2>>(
        stream);
    nvfp4_w4a8_fp16acc_sm89_kernel<false, 2><<<grid, block, 0, stream>>>(
        x_fp8, x_act.row_scales, w.packed.data(), w.scales_e4m3.data(),
        scale_2_x256, nullptr, nullptr, v_fp8_t, v_sc, rows, in_features,
        out_features);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch nvfp4_w4a8_sm89_kernel (fused V FP8_T)");
}

} // namespace mdit::gpu
