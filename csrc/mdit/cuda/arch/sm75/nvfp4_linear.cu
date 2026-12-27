#include "cuda/arch/sm75/mma.cuh"
#include "cuda/quant/nvfp4.hpp"
#include "cuda/quant/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace mdit::gpu {
namespace sm75 {

// ============================================================================
// 1. SM75 Zero-SMEM-B NVFP4 W4A8-INT8 Tensor Core GEMM & Fused LoRA-B
//    Turing full-rate INT8 Tensor Core (mma.m8n8k16.s32.s8.s8.s32):
//    - Primary:  128x128x128, 8 warps (1M x 8N), 2-stage sync s_a = 32 KiB
//                -> 2 CTAs/SM in SM75 64 KiB carveout, k=128 FP32 promotion,
//                2-half 64-row coalesced STG.E.128 epilogue (17.9 KiB <= 32 KiB)
//    - Fallback: 128x64x64, 4 warps (1M x 4N), 2-stage sync s_a = 16 KiB
//    - W8A16:    64x128x64, 8 warps (2M x 4N), 2-stage sync s_a(FP16)+s_b(FP8)
//                = 32 KiB -> 2 CTAs/SM, bit-exact FP8->FP16 unpack x m16n8k8
// ============================================================================

__device__ __forceinline__ float decode_e4m3_x2m8(std::uint32_t e4m3_byte) {
  const std::uint16_t raw = static_cast<std::uint16_t>(e4m3_byte << 7);
  return __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ int swizzle_i8_chunk(int row, int chunk) {
  return chunk ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swizzle_i8_chunk_bk128(int row, int chunk) {
  return chunk ^ (row & 7);
}

template <auto KernelFn> void ensure_max_smem_carveout() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for SM75 SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure SM75 max shared memory carveout");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

__device__ __forceinline__ std::uint32_t make_c_mag_lo_reg() {
  std::uint32_t c_mag_lo;
  const std::uint32_t tid_u = static_cast<std::uint32_t>(threadIdx.x);
  asm volatile("lop3.b32 %0, %1, 0, 0x03020100, 0xEA;"
               : "=r"(c_mag_lo)
               : "r"(tid_u));
  return c_mag_lo;
}

template <int BYTE_IDX>
__device__ __forceinline__ std::uint32_t extract_m_u8(std::uint32_t x) {
  if constexpr (BYTE_IDX == 0) {
    return x & 0xFFU;
  } else if constexpr (BYTE_IDX == 1) {
    return __byte_perm(x, 0U, 0x4441U);
  } else if constexpr (BYTE_IDX == 2) {
    return __byte_perm(x, 0U, 0x4442U);
  } else {
    return x >> 24;
  }
}

__device__ __forceinline__ std::uint32_t
unpack_4_e2m1_scaled_reg(std::uint32_t nib4, std::uint32_t m_u8,
                         std::uint32_t c_mag_lo) {
  const std::uint32_t mag4 = __byte_perm(c_mag_lo, 0x0C080604U, nib4 & 0x7777U);
  const std::uint32_t prod = mag4 * m_u8 + 0x01010101U;
  const std::uint32_t sign_mask =
      __byte_perm(0U, 0x000000FFU, (nib4 >> 1) & 0x4444U);
  const std::uint32_t q_xor = ((prod >> 1) & 0x7F7F7F7FU) ^ sign_mask;
  return q_xor + (sign_mask & 0x01010101U);
}

__device__ __forceinline__ std::uint16_t strip_neg_zero_u16(std::uint16_t v) {
  std::uint16_t out = 0U;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    std::uint16_t nib = static_cast<std::uint16_t>((v >> (i * 4)) & 0xFU);
    if (nib == 0x8U) {
      nib = 0U;
    }
    out = static_cast<std::uint16_t>(out | (nib << (i * 4)));
  }
  return out;
}

__global__ void repack_nvfp4_w4a8_kernel(
    const std::uint8_t *__restrict__ w_packed,
    const std::uint8_t *__restrict__ w_scales, float scale_2,
    uint4 *__restrict__ out_packed_w, uint2 *__restrict__ out_mult_u8,
    float *__restrict__ out_smax_f32, int in_features, int out_features) {
  const int n_tiles = out_features / 8;
  const int k128_groups = (in_features + 127) / 128;
  const int k256_groups = (in_features + 255) / 256;
  const int total_warps = n_tiles * k128_groups;
  const int warp_global =
      (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
       static_cast<int>(threadIdx.x)) >>
      5;
  if (warp_global >= total_warps) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nt = warp_global / k128_groups;
  const int g = warp_global % k128_groups;
  const int g2 = g >> 1;
  const int row_in_8 = lane >> 2;
  const int t = lane & 3;
  const int n = nt * 8 + row_in_8;

  const std::size_t k_packed_stride = static_cast<std::size_t>(in_features) / 2;
  const std::size_t k_scale_stride =
      static_cast<std::size_t>(in_features) / NVFP4_BLOCK_SIZE;
  const std::size_t tile_idx =
      static_cast<std::size_t>(nt) * k128_groups + static_cast<std::size_t>(g);
  const std::size_t tile256_idx =
      static_cast<std::size_t>(nt) * k256_groups + static_cast<std::size_t>(g2);

  std::uint32_t m_lo = 0U;
  std::uint32_t m_hi = 0U;
  if (t == 0) {
    const std::uint8_t *s_row =
        w_scales + static_cast<std::size_t>(n) * k_scale_stride;
    float s_vals_half[8];
    float s_max = 0.0F;
    const int g_half_offset = (g & 1) * 8;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int sb_idx = g2 * 16 + j;
      const float sv = (sb_idx < static_cast<int>(k_scale_stride))
                           ? (decode_e4m3_x2m8(s_row[sb_idx]) * 256.0F)
                           : 0.0F;
      s_max = fmaxf(s_max, sv);
      if (j >= g_half_offset && j < g_half_offset + 8) {
        s_vals_half[j - g_half_offset] = sv;
      }
    }
    if (s_max > 0.0F) {
      const float inv_smax_20 = 20.0F / s_max;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const std::uint32_t m0 = static_cast<std::uint32_t>(
            max(0, min(20, __float2int_rn(s_vals_half[j] * inv_smax_20))));
        const std::uint32_t m1 = static_cast<std::uint32_t>(
            max(0, min(20, __float2int_rn(s_vals_half[j + 4] * inv_smax_20))));
        m_lo |= m0 << (j * 8);
        m_hi |= m1 << (j * 8);
      }
    }
    out_mult_u8[tile_idx * 8 + row_in_8] = make_uint2(m_lo, m_hi);
    if ((g & 1) == 0) {
      out_smax_f32[tile256_idx * 8 + row_in_8] = s_max * (scale_2 * 0.05F);
    }
  }
  m_lo = __shfl_sync(0xFFFFFFFFU, m_lo, row_in_8 * 4);
  m_hi = __shfl_sync(0xFFFFFFFFU, m_hi, row_in_8 * 4);

  const std::uint8_t *w_row =
      w_packed + static_cast<std::size_t>(n) * k_packed_stride;
  std::uint32_t words[4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int k_base = g * 128 + ks * 32;
    const int k_lo = k_base + t * 4;
    const int k_hi = k_base + 16 + t * 4;
    const std::uint32_t m_word = (ks < 2) ? m_lo : m_hi;
    const int m_shift = (ks & 1) * 16;
    const std::uint32_t m_blk0 = (m_word >> m_shift) & 0xFFU;
    const std::uint32_t m_blk1 = (m_word >> (m_shift + 8)) & 0xFFU;

    std::uint16_t lo_u16 = 0U;
    std::uint16_t hi_u16 = 0U;
    if (m_blk0 != 0U && k_lo + 4 <= in_features) {
      lo_u16 = strip_neg_zero_u16(
          *reinterpret_cast<const std::uint16_t *>(w_row + (k_lo >> 1)));
    }
    if (m_blk1 != 0U && k_hi + 4 <= in_features) {
      hi_u16 = strip_neg_zero_u16(
          *reinterpret_cast<const std::uint16_t *>(w_row + (k_hi >> 1)));
    }
    words[ks] = static_cast<std::uint32_t>(lo_u16) |
                (static_cast<std::uint32_t>(hi_u16) << 16);
  }
  out_packed_w[tile_idx * 32 + lane] =
      make_uint4(words[0], words[1], words[2], words[3]);
}

constexpr int REP_BM = 128;
constexpr int REP_BN = 64;
constexpr int REP_BK = 64;
constexpr int REP_THREADS = 128; // 4 warps: 1 (M) x 4 (N)
constexpr int REP_WARP_M_TILES = REP_BM / 16; // 8 (128 rows)
constexpr int REP_WARP_N_TILES = 2;           // 2 (16 cols/warp)
constexpr int REP_CTA_GROUP_M = 8;

template <int CTA_GROUP_M>
__device__ __forceinline__ void
compute_cta_tile_bn128(int linear_cta, int rows, int out_features, int &block_m,
                       int &block_n) {
  const int tiles_m = (rows + 127) >> 7;
  const int tiles_n = out_features >> 7;
  const int group_size = CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  block_m = (first_tile_m + (in_group % group_m)) << 7;
  block_n = (in_group / group_m) << 7;
}

// ============================================================================
// 2a. Primary SM75 W4A8-INT8 GEMM:
//     BM=128, BN=128, BK=128 (1M x 8N = 256 threads, 2 CTAs/SM = 16 warps/SM,
//     32 KiB static 2-stage SMEM, 128 regs/thread, 0 local spills).
// ============================================================================
template <bool HAS_BIAS, bool ACCUMULATE, bool FULL_M>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a8_bk128_kernel(
    const std::int8_t *__restrict__ x_i8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ repacked_w, const uint2 *__restrict__ repacked_m,
    const float *__restrict__ repacked_smax,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  constexpr int BM = 128;
  constexpr int BK = 128;
  constexpr std::uint32_t STAGE_BYTES = BM * 8U * sizeof(uint4); // 16384 B
  constexpr std::uint32_t MT_BYTES = 16U * 8U * sizeof(uint4);   // 2048 B
  constexpr std::uint32_t LOAD_ROW_STRIDE_BYTES = 32U * 8U * sizeof(uint4);

  // 2 * 16 KiB = 32 KiB -> exact 2 CTAs/SM in SM75 64 KiB carveout.
  __shared__ alignas(16) uint4 s_a[2][BM][8];

  int block_m = 0;
  int block_n = 0;
  compute_cta_tile_bn128<REP_CTA_GROUP_M>(static_cast<int>(blockIdx.x), rows,
                                          out_features, block_m, block_n);

  const int num_k128 = in_features >> 7;
  const int warp_nt_base =
      (block_n >> 3) + (static_cast<int>(threadIdx.x) >> 5) * 2;
  const int ld_a_r = static_cast<int>(threadIdx.x) & 15;
  const int ld_a_c = (static_cast<int>(threadIdx.x) & 31) >> 4;
  const std::uint32_t s_a_ldm_base =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_i8_chunk_bk128(ld_a_r, ld_a_c)]);

  auto load_a_stage = [&](std::uint32_t stage_bytes, int k_off) {
    const int t = static_cast<int>(threadIdx.x);
    const int a_col_chunk = t & 7;
    const int a_row_base = t >> 3;
    const std::uint32_t load_base =
        smem_addr_u32(
            &s_a[0][a_row_base][swizzle_i8_chunk_bk128(a_row_base,
                                                       a_col_chunk)]) +
        stage_bytes;
    const std::size_t row_stride = static_cast<std::size_t>(in_features);
    const int base_row = block_m + a_row_base;
    const std::int8_t *p0 =
        x_i8 + static_cast<std::size_t>(base_row) * row_stride +
        (k_off + a_col_chunk * 16);
    if constexpr (FULL_M) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint4 v = __ldg(reinterpret_cast<const uint4 *>(
            p0 + static_cast<std::size_t>(p) * 32U * row_stride));
        sts_128_addr(load_base +
                         static_cast<std::uint32_t>(p) * LOAD_ROW_STRIDE_BYTES,
                     v);
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const bool valid = (base_row + p * 32) < rows;
        const uint4 v = ldg_128_pred(
            p0 + static_cast<std::size_t>(p) * 32U * row_stride, valid);
        sts_128_addr(load_base +
                         static_cast<std::uint32_t>(p) * LOAD_ROW_STRIDE_BYTES,
                     v);
      }
    }
  };

  float acc[8][2][4];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  uint4 w_cur0, w_cur1;
  uint2 m_cur0, m_cur1;
  auto load_b = [&](int g) {
    const int ln = static_cast<int>(threadIdx.x) & 31;
    const std::uint32_t t0 =
        static_cast<std::uint32_t>(warp_nt_base) *
            static_cast<std::uint32_t>(num_k128) +
        static_cast<std::uint32_t>(g);
    const std::uint32_t t1 = t0 + static_cast<std::uint32_t>(num_k128);
    w_cur0 = __ldg(repacked_w + static_cast<std::size_t>(t0) * 32U + ln);
    w_cur1 = __ldg(repacked_w + static_cast<std::size_t>(t1) * 32U + ln);
    m_cur0 = __ldg(repacked_m + static_cast<std::size_t>(t0) * 8U + (ln >> 2));
    m_cur1 = __ldg(repacked_m + static_cast<std::size_t>(t1) * 8U + (ln >> 2));
  };

  load_a_stage(0U, 0);
  load_b(0);
  __syncthreads();

  std::uint32_t st_cur = 0U;
#pragma unroll 1
  for (int g = 0; g < num_k128; ++g) {
    const bool has_next = (g + 1) < num_k128;

    std::uint32_t b[4][2][2];
    {
      const std::uint32_t c_mag_lo =
          (!ACCUMULATE) ? make_c_mag_lo_reg() : 0x03020100U;
      b[0][0][0] = unpack_4_e2m1_scaled_reg(
          w_cur0.x, extract_m_u8<0>(m_cur0.x), c_mag_lo);
      b[0][0][1] = unpack_4_e2m1_scaled_reg(
          w_cur0.x >> 16, extract_m_u8<1>(m_cur0.x), c_mag_lo);
      b[0][1][0] = unpack_4_e2m1_scaled_reg(
          w_cur1.x, extract_m_u8<0>(m_cur1.x), c_mag_lo);
      b[0][1][1] = unpack_4_e2m1_scaled_reg(
          w_cur1.x >> 16, extract_m_u8<1>(m_cur1.x), c_mag_lo);

      b[1][0][0] = unpack_4_e2m1_scaled_reg(
          w_cur0.y, extract_m_u8<2>(m_cur0.x), c_mag_lo);
      b[1][0][1] = unpack_4_e2m1_scaled_reg(
          w_cur0.y >> 16, extract_m_u8<3>(m_cur0.x), c_mag_lo);
      b[1][1][0] = unpack_4_e2m1_scaled_reg(
          w_cur1.y, extract_m_u8<2>(m_cur1.x), c_mag_lo);
      b[1][1][1] = unpack_4_e2m1_scaled_reg(
          w_cur1.y >> 16, extract_m_u8<3>(m_cur1.x), c_mag_lo);

      b[2][0][0] = unpack_4_e2m1_scaled_reg(
          w_cur0.z, extract_m_u8<0>(m_cur0.y), c_mag_lo);
      b[2][0][1] = unpack_4_e2m1_scaled_reg(
          w_cur0.z >> 16, extract_m_u8<1>(m_cur0.y), c_mag_lo);
      b[2][1][0] = unpack_4_e2m1_scaled_reg(
          w_cur1.z, extract_m_u8<0>(m_cur1.y), c_mag_lo);
      b[2][1][1] = unpack_4_e2m1_scaled_reg(
          w_cur1.z >> 16, extract_m_u8<1>(m_cur1.y), c_mag_lo);

      b[3][0][0] = unpack_4_e2m1_scaled_reg(
          w_cur0.w, extract_m_u8<2>(m_cur0.y), c_mag_lo);
      b[3][0][1] = unpack_4_e2m1_scaled_reg(
          w_cur0.w >> 16, extract_m_u8<3>(m_cur0.y), c_mag_lo);
      b[3][1][0] = unpack_4_e2m1_scaled_reg(
          w_cur1.w, extract_m_u8<2>(m_cur1.y), c_mag_lo);
      b[3][1][1] = unpack_4_e2m1_scaled_reg(
          w_cur1.w >> 16, extract_m_u8<3>(m_cur1.y), c_mag_lo);
    }

    const std::uint32_t num_k256 =
        static_cast<std::uint32_t>((num_k128 + 1) >> 1);
    const std::uint32_t sm_idx0 =
        (static_cast<std::uint32_t>(warp_nt_base) * num_k256 +
         static_cast<std::uint32_t>(g >> 1)) *
            8U +
        static_cast<std::uint32_t>((static_cast<int>(threadIdx.x) & 3) * 2);
    const float2 sm0 = __ldg(reinterpret_cast<const float2 *>(
        repacked_smax + static_cast<std::size_t>(sm_idx0)));
    const float2 sm1 = __ldg(reinterpret_cast<const float2 *>(
        repacked_smax +
        static_cast<std::size_t>(sm_idx0 + num_k256 * 8U)));

#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      std::int32_t c0[4] = {0, 0, 0, 0};
      std::int32_t c1[4] = {0, 0, 0, 0};
      const std::uint32_t mt_off = static_cast<std::uint32_t>(mt) * MT_BYTES;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        std::uint32_t a0, a1, a2, a3;
        const std::uint32_t addr =
            ((s_a_ldm_base ^ (static_cast<std::uint32_t>(ks) << 5)) + st_cur) +
            mt_off;
        ldmatrix_x4_addr(a0, a1, a2, a3, addr);
        mma_m16n8k32_s8_s32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3,
                            b[ks][0][0], b[ks][0][1]);
        mma_m16n8k32_s8_s32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3,
                            b[ks][1][0], b[ks][1][1]);
      }
      acc[mt][0][0] =
          __fmaf_rn(static_cast<float>(c0[0]), sm0.x, acc[mt][0][0]);
      acc[mt][0][1] =
          __fmaf_rn(static_cast<float>(c0[1]), sm0.y, acc[mt][0][1]);
      acc[mt][0][2] =
          __fmaf_rn(static_cast<float>(c0[2]), sm0.x, acc[mt][0][2]);
      acc[mt][0][3] =
          __fmaf_rn(static_cast<float>(c0[3]), sm0.y, acc[mt][0][3]);
      acc[mt][1][0] =
          __fmaf_rn(static_cast<float>(c1[0]), sm1.x, acc[mt][1][0]);
      acc[mt][1][1] =
          __fmaf_rn(static_cast<float>(c1[1]), sm1.y, acc[mt][1][1]);
      acc[mt][1][2] =
          __fmaf_rn(static_cast<float>(c1[2]), sm1.x, acc[mt][1][2]);
      acc[mt][1][3] =
          __fmaf_rn(static_cast<float>(c1[3]), sm1.y, acc[mt][1][3]);
      if (mt < 7) {
        asm volatile(""
                     : "+r"(b[0][0][0])
                     : "f"(acc[mt][0][0]), "f"(acc[mt][0][1]),
                       "f"(acc[mt][0][2]), "f"(acc[mt][0][3]),
                       "f"(acc[mt][1][0]), "f"(acc[mt][1][1]),
                       "f"(acc[mt][1][2]), "f"(acc[mt][1][3]));
      }
    }

    asm volatile("" : "+f"(acc[7][1][3]) :: "memory");

    if (has_next) {
      st_cur ^= STAGE_BYTES;
      load_a_stage(st_cur, (g + 1) * BK);
      load_b(g + 1);
      __syncthreads();
    }
  }

  int cta_id = static_cast<int>(blockIdx.x);
  asm volatile("" : "+r"(cta_id) :: "memory");
  int ep_bm = 0;
  int ep_bn = 0;
  compute_cta_tile_bn128<REP_CTA_GROUP_M>(cta_id, rows, out_features, ep_bm,
                                          ep_bn);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_n = tid >> 5;
  const int lane_id = tid & 31;
  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int lc0 = warp_n * 16 + thread_in_group * 2;
  const int lc1 = lc0 + 8;

  float bias0_0 = 0.0F, bias0_1 = 0.0F, bias1_0 = 0.0F, bias1_1 = 0.0F;
  if constexpr (HAS_BIAS) {
    const __nv_bfloat162 bv0 =
        *reinterpret_cast<const __nv_bfloat162 *>(bias + ep_bn + lc0);
    const __nv_bfloat162 bv1 =
        *reinterpret_cast<const __nv_bfloat162 *>(bias + ep_bn + lc1);
    bias0_0 = __bfloat162float(__low2bfloat16(bv0));
    bias0_1 = __bfloat162float(__high2bfloat16(bv0));
    bias1_0 = __bfloat162float(__low2bfloat16(bv1));
    bias1_1 = __bfloat162float(__high2bfloat16(bv1));
  }

  __syncthreads();
  if constexpr (!ACCUMULATE) {
    // Two 64-row coalesced STG.E.128 halves fit inside 32 KiB s_a:
    // s_out[64][136] BF16 (17,408 B) + s_rs[128] float (512 B) = 17,920 B.
    constexpr int EP_STRIDE = 136;
    auto *s_out = reinterpret_cast<__nv_bfloat16(*)[EP_STRIDE]>(s_a);
    float *s_rs = reinterpret_cast<float *>(
        reinterpret_cast<char *>(s_a) + 64 * EP_STRIDE * sizeof(__nv_bfloat16));
    if (tid < 128) {
      const int gr = ep_bm + tid;
      s_rs[tid] = (gr < rows) ? x_row_scales[gr] : 0.0F;
    }
    __syncthreads();

    const int r_base = tid >> 4;
    const int c_v8 = tid & 15;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int m_sub = 0; m_sub < 4; ++m_sub) {
        const int mt = half * 4 + m_sub;
        const int lr0 = m_sub * 16 + group_in_warp;
        const int lr1 = lr0 + 8;
        const float rs0 = s_rs[half * 64 + lr0];
        const float rs1 = s_rs[half * 64 + lr1];
        const float y00 = HAS_BIAS ? __fmaf_rn(acc[mt][0][0], rs0, bias0_0)
                                   : (acc[mt][0][0] * rs0);
        const float y01 = HAS_BIAS ? __fmaf_rn(acc[mt][0][1], rs0, bias0_1)
                                   : (acc[mt][0][1] * rs0);
        const float y10 = HAS_BIAS ? __fmaf_rn(acc[mt][1][0], rs0, bias1_0)
                                   : (acc[mt][1][0] * rs0);
        const float y11 = HAS_BIAS ? __fmaf_rn(acc[mt][1][1], rs0, bias1_1)
                                   : (acc[mt][1][1] * rs0);
        const float y02 = HAS_BIAS ? __fmaf_rn(acc[mt][0][2], rs1, bias0_0)
                                   : (acc[mt][0][2] * rs1);
        const float y03 = HAS_BIAS ? __fmaf_rn(acc[mt][0][3], rs1, bias0_1)
                                   : (acc[mt][0][3] * rs1);
        const float y12 = HAS_BIAS ? __fmaf_rn(acc[mt][1][2], rs1, bias1_0)
                                   : (acc[mt][1][2] * rs1);
        const float y13 = HAS_BIAS ? __fmaf_rn(acc[mt][1][3], rs1, bias1_1)
                                   : (acc[mt][1][3] * rs1);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr0][lc0]) =
            __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr0][lc1]) =
            __floats2bfloat162_rn(y10, y11);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr1][lc0]) =
            __floats2bfloat162_rn(y02, y03);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr1][lc1]) =
            __floats2bfloat162_rn(y12, y13);
      }
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int lr = r_base + p * 16;
        const int gr = ep_bm + half * 64 + lr;
        // Always guard output writes by `rows` even when FULL_M is true due to
        // `x_act.row_padded_128` (output `y` is allocated for exact `rows`).
        if (gr < rows) {
          *reinterpret_cast<uint4 *>(
              y + static_cast<std::size_t>(gr) * out_features + ep_bn +
              c_v8 * 8) = *reinterpret_cast<const uint4 *>(&s_out[lr][c_v8 * 8]);
        }
      }
      if (half == 0) {
        __syncthreads();
      }
    }
  } else {
    const int col0 = ep_bn + lc0;
    const int col1 = ep_bn + lc1;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      const int r0 = ep_bm + mt * 16 + group_in_warp;
      const int r1 = r0 + 8;
      if (r0 < rows) {
        const float rs0 = x_row_scales[r0];
        __nv_bfloat16 *row_y0 = y + static_cast<std::size_t>(r0) * out_features;
        float y00 = HAS_BIAS ? __fmaf_rn(acc[mt][0][0], rs0, bias0_0)
                             : (acc[mt][0][0] * rs0);
        float y01 = HAS_BIAS ? __fmaf_rn(acc[mt][0][1], rs0, bias0_1)
                             : (acc[mt][0][1] * rs0);
        float y10 = HAS_BIAS ? __fmaf_rn(acc[mt][1][0], rs0, bias1_0)
                             : (acc[mt][1][0] * rs0);
        float y11 = HAS_BIAS ? __fmaf_rn(acc[mt][1][1], rs0, bias1_1)
                             : (acc[mt][1][1] * rs0);
        auto *dst00 = reinterpret_cast<__nv_bfloat162 *>(row_y0 + col0);
        const float2 p0 = __bfloat1622float2(*dst00);
        *dst00 = __floats2bfloat162_rn(y00 + p0.x, y01 + p0.y);
        auto *dst01 = reinterpret_cast<__nv_bfloat162 *>(row_y0 + col1);
        const float2 p1 = __bfloat1622float2(*dst01);
        *dst01 = __floats2bfloat162_rn(y10 + p1.x, y11 + p1.y);
      }
      if (r1 < rows) {
        const float rs1 = x_row_scales[r1];
        __nv_bfloat16 *row_y1 = y + static_cast<std::size_t>(r1) * out_features;
        float y02 = HAS_BIAS ? __fmaf_rn(acc[mt][0][2], rs1, bias0_0)
                             : (acc[mt][0][2] * rs1);
        float y03 = HAS_BIAS ? __fmaf_rn(acc[mt][0][3], rs1, bias0_1)
                             : (acc[mt][0][3] * rs1);
        float y12 = HAS_BIAS ? __fmaf_rn(acc[mt][1][2], rs1, bias1_0)
                             : (acc[mt][1][2] * rs1);
        float y13 = HAS_BIAS ? __fmaf_rn(acc[mt][1][3], rs1, bias1_1)
                             : (acc[mt][1][3] * rs1);
        auto *dst10 = reinterpret_cast<__nv_bfloat162 *>(row_y1 + col0);
        const float2 p0 = __bfloat1622float2(*dst10);
        *dst10 = __floats2bfloat162_rn(y02 + p0.x, y03 + p0.y);
        auto *dst11 = reinterpret_cast<__nv_bfloat162 *>(row_y1 + col1);
        const float2 p1 = __bfloat1622float2(*dst11);
        *dst11 = __floats2bfloat162_rn(y12 + p1.x, y13 + p1.y);
      }
    }
  }
}

// ============================================================================
// 2b. Primary SM75 Fused W4A8-INT8 Base + LoRA-B GEMM (32 KiB SMEM, 2 CTAs/SM)
// ============================================================================
template <bool FULL_M>
__global__ __launch_bounds__(256, 2) void nvfp4_w4a8_bk128_lora_kernel(
    const std::int8_t *__restrict__ x_i8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ w_packed, const uint2 *__restrict__ w_mult,
    const float *__restrict__ w_smax, const std::int8_t *__restrict__ h_i8,
    const float *__restrict__ h_row_scales,
    const uint4 *__restrict__ b_packed, const uint2 *__restrict__ b_mult,
    const float *__restrict__ b_smax, __nv_bfloat16 *__restrict__ y, int rows,
    int in_features, int lora_rank, int out_features) {
  constexpr int BM = 128;
  constexpr int BK = 128;
  constexpr std::uint32_t STAGE_BYTES = BM * 8U * sizeof(uint4); // 16384 B
  constexpr std::uint32_t MT_BYTES = 16U * 8U * sizeof(uint4);   // 2048 B
  constexpr std::uint32_t LOAD_ROW_STRIDE_BYTES = 32U * 8U * sizeof(uint4);

  __shared__ alignas(16) uint4 s_a[2][BM][8];

  float acc[8][2][4];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  int block_m = 0;
  int block_n = 0;
  compute_cta_tile_bn128<REP_CTA_GROUP_M>(static_cast<int>(blockIdx.x), rows,
                                          out_features, block_m, block_n);
  const int warp_nt_base =
      (block_n >> 3) + (static_cast<int>(threadIdx.x) >> 5) * 2;
  const int ld_a_r = static_cast<int>(threadIdx.x) & 15;
  const int ld_a_c = (static_cast<int>(threadIdx.x) & 31) >> 4;
  const std::uint32_t s_a_ldm_base =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_i8_chunk_bk128(ld_a_r, ld_a_c)]);

#pragma unroll 1
  for (int phase = 0; phase < 2; ++phase) {
    const int k_dim = (phase == 0) ? lora_rank : in_features;
    const int num_k128 = k_dim >> 7;

    auto load_a_stage = [&](std::uint32_t stage_bytes, int k_off) {
      int ph = phase;
      asm volatile("" : "+r"(ph));
      const std::int8_t *act_ptr = (ph == 0) ? h_i8 : x_i8;
      const int kd = (ph == 0) ? lora_rank : in_features;
      const int t = static_cast<int>(threadIdx.x);
      const int a_col_chunk = t & 7;
      const int a_row_base = t >> 3;
      const std::uint32_t load_base =
          smem_addr_u32(
              &s_a[0][a_row_base][swizzle_i8_chunk_bk128(a_row_base,
                                                         a_col_chunk)]) +
          stage_bytes;
      const std::size_t row_stride = static_cast<std::size_t>(kd);
      const int base_row = block_m + a_row_base;
      const std::int8_t *p0 =
          act_ptr + static_cast<std::size_t>(base_row) * row_stride +
          (k_off + a_col_chunk * 16);
      if constexpr (FULL_M) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          const uint4 v = __ldg(reinterpret_cast<const uint4 *>(
              p0 + static_cast<std::size_t>(p) * 32U * row_stride));
          sts_128_addr(
              load_base + static_cast<std::uint32_t>(p) * LOAD_ROW_STRIDE_BYTES,
              v);
        }
      } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          const bool valid = (base_row + p * 32) < rows;
          const uint4 v = ldg_128_pred(
              p0 + static_cast<std::size_t>(p) * 32U * row_stride, valid);
          sts_128_addr(
              load_base + static_cast<std::uint32_t>(p) * LOAD_ROW_STRIDE_BYTES,
              v);
        }
      }
    };

    uint4 w_cur0, w_cur1;
    uint2 m_cur0, m_cur1;
    auto load_b = [&](int g) {
      int ph = phase;
      asm volatile("" : "+r"(ph));
      const uint4 *wt_packed = (ph == 0) ? b_packed : w_packed;
      const uint2 *wt_mult = (ph == 0) ? b_mult : w_mult;
      const int ln = static_cast<int>(threadIdx.x) & 31;
      const std::uint32_t t0 =
          static_cast<std::uint32_t>(warp_nt_base) *
              static_cast<std::uint32_t>(num_k128) +
          static_cast<std::uint32_t>(g);
      const std::uint32_t t1 = t0 + static_cast<std::uint32_t>(num_k128);
      w_cur0 = __ldg(wt_packed + static_cast<std::size_t>(t0) * 32U + ln);
      w_cur1 = __ldg(wt_packed + static_cast<std::size_t>(t1) * 32U + ln);
      m_cur0 = __ldg(wt_mult + static_cast<std::size_t>(t0) * 8U + (ln >> 2));
      m_cur1 = __ldg(wt_mult + static_cast<std::size_t>(t1) * 8U + (ln >> 2));
    };

    load_a_stage(0U, 0);
    load_b(0);
    __syncthreads();

    std::uint32_t st_cur = 0U;
#pragma unroll 1
    for (int g = 0; g < num_k128; ++g) {
      const bool has_next = (g + 1) < num_k128;

      std::uint32_t b[4][2][2];
      {
        const std::uint32_t c_mag_lo = 0x03020100U;
        b[0][0][0] = unpack_4_e2m1_scaled_reg(
            w_cur0.x, extract_m_u8<0>(m_cur0.x), c_mag_lo);
        b[0][0][1] = unpack_4_e2m1_scaled_reg(
            w_cur0.x >> 16, extract_m_u8<1>(m_cur0.x), c_mag_lo);
        b[0][1][0] = unpack_4_e2m1_scaled_reg(
            w_cur1.x, extract_m_u8<0>(m_cur1.x), c_mag_lo);
        b[0][1][1] = unpack_4_e2m1_scaled_reg(
            w_cur1.x >> 16, extract_m_u8<1>(m_cur1.x), c_mag_lo);

        b[1][0][0] = unpack_4_e2m1_scaled_reg(
            w_cur0.y, extract_m_u8<2>(m_cur0.x), c_mag_lo);
        b[1][0][1] = unpack_4_e2m1_scaled_reg(
            w_cur0.y >> 16, extract_m_u8<3>(m_cur0.x), c_mag_lo);
        b[1][1][0] = unpack_4_e2m1_scaled_reg(
            w_cur1.y, extract_m_u8<2>(m_cur1.x), c_mag_lo);
        b[1][1][1] = unpack_4_e2m1_scaled_reg(
            w_cur1.y >> 16, extract_m_u8<3>(m_cur1.x), c_mag_lo);

        b[2][0][0] = unpack_4_e2m1_scaled_reg(
            w_cur0.z, extract_m_u8<0>(m_cur0.y), c_mag_lo);
        b[2][0][1] = unpack_4_e2m1_scaled_reg(
            w_cur0.z >> 16, extract_m_u8<1>(m_cur0.y), c_mag_lo);
        b[2][1][0] = unpack_4_e2m1_scaled_reg(
            w_cur1.z, extract_m_u8<0>(m_cur1.y), c_mag_lo);
        b[2][1][1] = unpack_4_e2m1_scaled_reg(
            w_cur1.z >> 16, extract_m_u8<1>(m_cur1.y), c_mag_lo);

        b[3][0][0] = unpack_4_e2m1_scaled_reg(
            w_cur0.w, extract_m_u8<2>(m_cur0.y), c_mag_lo);
        b[3][0][1] = unpack_4_e2m1_scaled_reg(
            w_cur0.w >> 16, extract_m_u8<3>(m_cur0.y), c_mag_lo);
        b[3][1][0] = unpack_4_e2m1_scaled_reg(
            w_cur1.w, extract_m_u8<2>(m_cur1.y), c_mag_lo);
        b[3][1][1] = unpack_4_e2m1_scaled_reg(
            w_cur1.w >> 16, extract_m_u8<3>(m_cur1.y), c_mag_lo);
      }

      int ph_sm = phase;
      asm volatile("" : "+r"(ph_sm));
      const float *wt_smax = (ph_sm == 0) ? b_smax : w_smax;
      const std::uint32_t num_k256 =
          static_cast<std::uint32_t>((num_k128 + 1) >> 1);
      const std::uint32_t sm_idx0 =
          (static_cast<std::uint32_t>(warp_nt_base) * num_k256 +
           static_cast<std::uint32_t>(g >> 1)) *
              8U +
          static_cast<std::uint32_t>((static_cast<int>(threadIdx.x) & 3) * 2);

#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        std::int32_t c0[4] = {0, 0, 0, 0};
        std::int32_t c1[4] = {0, 0, 0, 0};
        const std::uint32_t mt_off = static_cast<std::uint32_t>(mt) * MT_BYTES;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          std::uint32_t a0, a1, a2, a3;
          const std::uint32_t addr =
              ((s_a_ldm_base ^ (static_cast<std::uint32_t>(ks) << 5)) +
               st_cur) +
              mt_off;
          ldmatrix_x4_addr(a0, a1, a2, a3, addr);
          mma_m16n8k32_s8_s32(c0[0], c0[1], c0[2], c0[3], a0, a1, a2, a3,
                              b[ks][0][0], b[ks][0][1]);
          mma_m16n8k32_s8_s32(c1[0], c1[1], c1[2], c1[3], a0, a1, a2, a3,
                              b[ks][1][0], b[ks][1][1]);
          asm volatile("" : "+r"(c1[3]) :: "memory");
        }
        // Load sm0/sm1 from L1 right before FMA so they don't occupy 4 regs
        // across the ks ldmatrix/mma loop.
        const float *wt_mt = wt_smax;
        asm volatile("" : "+l"(wt_mt));
        const float2 sm0 = __ldg(reinterpret_cast<const float2 *>(
            wt_mt + static_cast<std::size_t>(sm_idx0)));
        const float2 sm1 = __ldg(reinterpret_cast<const float2 *>(
            wt_mt + static_cast<std::size_t>(sm_idx0 + num_k256 * 8U)));
        acc[mt][0][0] =
            __fmaf_rn(static_cast<float>(c0[0]), sm0.x, acc[mt][0][0]);
        acc[mt][0][1] =
            __fmaf_rn(static_cast<float>(c0[1]), sm0.y, acc[mt][0][1]);
        acc[mt][0][2] =
            __fmaf_rn(static_cast<float>(c0[2]), sm0.x, acc[mt][0][2]);
        acc[mt][0][3] =
            __fmaf_rn(static_cast<float>(c0[3]), sm0.y, acc[mt][0][3]);
        acc[mt][1][0] =
            __fmaf_rn(static_cast<float>(c1[0]), sm1.x, acc[mt][1][0]);
        acc[mt][1][1] =
            __fmaf_rn(static_cast<float>(c1[1]), sm1.y, acc[mt][1][1]);
        acc[mt][1][2] =
            __fmaf_rn(static_cast<float>(c1[2]), sm1.x, acc[mt][1][2]);
        acc[mt][1][3] =
            __fmaf_rn(static_cast<float>(c1[3]), sm1.y, acc[mt][1][3]);
        if (mt < 7) {
          asm volatile(""
                       : "+r"(b[0][0][0])
                       : "f"(acc[mt][0][0]), "f"(acc[mt][0][1]),
                         "f"(acc[mt][0][2]), "f"(acc[mt][0][3]),
                         "f"(acc[mt][1][0]), "f"(acc[mt][1][1]),
                         "f"(acc[mt][1][2]), "f"(acc[mt][1][3]));
        }
      }

      asm volatile("" : "+f"(acc[7][1][3]) :: "memory");

      if (has_next) {
        st_cur ^= STAGE_BYTES;
        load_a_stage(st_cur, (g + 1) * BK);
        asm volatile("" : "+r"(st_cur) :: "memory");
        load_b(g + 1);
        __syncthreads();
      }
    }

    if (phase == 0) {
      __syncthreads();
      int ph_cta = static_cast<int>(blockIdx.x);
      asm volatile("" : "+r"(ph_cta) :: "memory");
      int ph_bm = 0;
      int ph_bn = 0;
      compute_cta_tile_bn128<REP_CTA_GROUP_M>(ph_cta, rows, out_features, ph_bm,
                                              ph_bn);
      const int group_in_warp = (static_cast<int>(threadIdx.x) & 31) >> 2;
#pragma unroll
      for (int mt = 0; mt < 8; ++mt) {
        const int r0 = ph_bm + mt * 16 + group_in_warp;
        const int r1 = r0 + 8;
        const float xs0 = (r0 < rows) ? x_row_scales[r0] : 1.0F;
        const float xs1 = (r1 < rows) ? x_row_scales[r1] : 1.0F;
        const float hs0 = (r0 < rows) ? h_row_scales[r0] : 0.0F;
        const float hs1 = (r1 < rows) ? h_row_scales[r1] : 0.0F;
        const float s0 = (xs0 > 1.0e-30F) ? (hs0 / xs0) : 0.0F;
        const float s1 = (xs1 > 1.0e-30F) ? (hs1 / xs1) : 0.0F;
        acc[mt][0][0] *= s0;
        acc[mt][0][1] *= s0;
        acc[mt][0][2] *= s1;
        acc[mt][0][3] *= s1;
        acc[mt][1][0] *= s0;
        acc[mt][1][1] *= s0;
        acc[mt][1][2] *= s1;
        acc[mt][1][3] *= s1;
      }
    }
  }

  int cta_id = static_cast<int>(blockIdx.x);
  asm volatile("" : "+r"(cta_id) :: "memory");
  int ep_bm = 0;
  int ep_bn = 0;
  compute_cta_tile_bn128<REP_CTA_GROUP_M>(cta_id, rows, out_features, ep_bm,
                                          ep_bn);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_n = tid >> 5;
  const int lane_id = tid & 31;
  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int lc0 = warp_n * 16 + thread_in_group * 2;
  const int lc1 = lc0 + 8;

  if constexpr (FULL_M) {
    __syncthreads();
    constexpr int EP_STRIDE = 136;
    auto *s_out = reinterpret_cast<__nv_bfloat16(*)[EP_STRIDE]>(s_a);
    float *s_rs = reinterpret_cast<float *>(
        reinterpret_cast<char *>(s_a) + 64 * EP_STRIDE * sizeof(__nv_bfloat16));
    if (tid < 128) {
      const int gr = ep_bm + tid;
      s_rs[tid] = (gr < rows) ? x_row_scales[gr] : 0.0F;
    }
    __syncthreads();

    const int r_base = tid >> 4;
    const int c_v8 = tid & 15;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int m_sub = 0; m_sub < 4; ++m_sub) {
        const int mt = half * 4 + m_sub;
        const int lr0 = m_sub * 16 + group_in_warp;
        const int lr1 = lr0 + 8;
        const float rs0 = s_rs[half * 64 + lr0];
        const float rs1 = s_rs[half * 64 + lr1];
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr0][lc0]) =
            __floats2bfloat162_rn(acc[mt][0][0] * rs0, acc[mt][0][1] * rs0);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr0][lc1]) =
            __floats2bfloat162_rn(acc[mt][1][0] * rs0, acc[mt][1][1] * rs0);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr1][lc0]) =
            __floats2bfloat162_rn(acc[mt][0][2] * rs1, acc[mt][0][3] * rs1);
        *reinterpret_cast<__nv_bfloat162 *>(&s_out[lr1][lc1]) =
            __floats2bfloat162_rn(acc[mt][1][2] * rs1, acc[mt][1][3] * rs1);
      }
      __syncthreads();
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int lr = r_base + p * 16;
        const int gr = ep_bm + half * 64 + lr;
        if (gr < rows) {
          *reinterpret_cast<uint4 *>(
              y + static_cast<std::size_t>(gr) * out_features + ep_bn +
              c_v8 * 8) = *reinterpret_cast<const uint4 *>(&s_out[lr][c_v8 * 8]);
        }
      }
      if (half == 0) {
        __syncthreads();
      }
    }
  } else {
    const int col0 = ep_bn + lc0;
    const int col1 = ep_bn + lc1;
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      const int r0 = ep_bm + mt * 16 + group_in_warp;
      const int r1 = r0 + 8;
      if (r0 < rows) {
        const float rs0 = x_row_scales[r0];
        __nv_bfloat16 *row_y0 = y + static_cast<std::size_t>(r0) * out_features;
        *reinterpret_cast<__nv_bfloat162 *>(row_y0 + col0) =
            __floats2bfloat162_rn(acc[mt][0][0] * rs0, acc[mt][0][1] * rs0);
        *reinterpret_cast<__nv_bfloat162 *>(row_y0 + col1) =
            __floats2bfloat162_rn(acc[mt][1][0] * rs0, acc[mt][1][1] * rs0);
      }
      if (r1 < rows) {
        const float rs1 = x_row_scales[r1];
        __nv_bfloat16 *row_y1 = y + static_cast<std::size_t>(r1) * out_features;
        *reinterpret_cast<__nv_bfloat162 *>(row_y1 + col0) =
            __floats2bfloat162_rn(acc[mt][0][2] * rs1, acc[mt][0][3] * rs1);
        *reinterpret_cast<__nv_bfloat162 *>(row_y1 + col1) =
            __floats2bfloat162_rn(acc[mt][1][2] * rs1, acc[mt][1][3] * rs1);
      }
    }
  }
}

// ============================================================================
// 2c. Fallback SM75 W4A8-INT8 GEMM & Fused LoRA-B (BM=128, BN=64, BK=64,
//     4 warps, 2-stage sync s_a = 16 KiB -> up to 4 CTAs/SM)
// ============================================================================
template <bool HAS_BIAS, bool FULL_K256_N, bool ACCUMULATE = false>
__global__ __launch_bounds__(REP_THREADS, 2) void
nvfp4_w4a8_repacked_gemm_kernel(
    const std::int8_t *__restrict__ x_i8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ repacked_w, const uint2 *__restrict__ repacked_m,
    const float *__restrict__ repacked_smax,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ y,
    int rows, int in_features, int out_features) {
  constexpr int A_LOADS = (REP_BM * 4) / REP_THREADS; // 4
  constexpr int A_ROW_STRIDE = REP_THREADS >> 2;      // 32

  __shared__ alignas(16) uint4 s_a[2][REP_BM][4]; // 16 KiB
  constexpr std::uint32_t STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0])); // 8192 B
  constexpr std::uint32_t MT_BYTES = 16U * 4U * sizeof(uint4); // 1024 B

  const int tiles_m = (rows + REP_BM - 1) / REP_BM;
  const int tiles_n = (out_features + REP_BN - 1) / REP_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = REP_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * REP_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, REP_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * REP_BM;
  const int block_n = tile_n * REP_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_n = warp_id;
  const int warp_n_base = warp_n * (REP_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;

  const std::uint32_t s_a_ldm_addr_0 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_i8_chunk(ld_a_r, ld_a_c)]);

  const int a_col_chunk = tid & 3;
  const int a_row_base = tid >> 2;
  const std::int8_t *a_row_ptr[A_LOADS];
  std::uint32_t a_row_valid_mask = 0U;
  std::uint32_t s_a_load_addr[A_LOADS];
#pragma unroll
  for (int p = 0; p < A_LOADS; ++p) {
    const int r = a_row_base + p * A_ROW_STRIDE;
    const int g_row = block_m + r;
    const bool valid = g_row < rows;
    if (valid) {
      a_row_valid_mask |= (1U << p);
    }
    a_row_ptr[p] =
        valid ? (x_i8 + static_cast<std::size_t>(g_row) * in_features +
                 a_col_chunk * 16)
              : x_i8;
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_i8_chunk(r, a_col_chunk)]);
  }

  const int n_tiles_total = out_features / 8;
  const int num_k_tiles = (in_features + REP_BK - 1) / REP_BK;
  const int num_k128 = (in_features + 127) / 128;
  const int num_k256 = (in_features + 255) / 256;

  const int warp_nt_base = (block_n + warp_n_base) / 8;
  const bool nt_valid[REP_WARP_N_TILES] = {
      FULL_K256_N || (warp_nt_base < n_tiles_total),
      FULL_K256_N || (warp_nt_base + 1 < n_tiles_total),
  };
  const uint4 *w_ptr[REP_WARP_N_TILES];
  const uint2 *m_ptr[REP_WARP_N_TILES];
#pragma unroll
  for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
    const std::size_t valid_nt =
        static_cast<std::size_t>(nt_valid[nt] ? (warp_nt_base + nt) : 0);
    const std::size_t base_tile128 =
        valid_nt * static_cast<std::size_t>(num_k128);
    w_ptr[nt] = repacked_w + base_tile128 * 32 + lane_id;
    m_ptr[nt] = repacked_m + base_tile128 * 8 + group_in_warp;
  }

  std::uint32_t c_mag_lo = 0x03020100U;
  asm("" : "+r"(c_mag_lo));

  auto load_a_stage = [&](std::uint32_t stage_bytes, int k_tile) {
#pragma unroll
    for (int p = 0; p < A_LOADS; ++p) {
      const bool row_ok = ((a_row_valid_mask >> p) & 1U) != 0U;
      const bool valid =
          FULL_K256_N ? row_ok
                      : (row_ok &&
                         (k_tile + a_col_chunk * 16 + 16 <= in_features));
      sts_128_addr(s_a_load_addr[p] + stage_bytes,
                   ldg_128_pred(a_row_ptr[p] + k_tile, valid));
    }
  };

  auto load_b_group = [&](int g, uint4 w_out[REP_WARP_N_TILES],
                          uint2 m_out[REP_WARP_N_TILES]) {
    const std::size_t g_off = static_cast<std::size_t>(g);
#pragma unroll
    for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
      if (FULL_K256_N || nt_valid[nt]) {
        w_out[nt] = __ldg(w_ptr[nt] + g_off * 32);
        m_out[nt] = __ldg(m_ptr[nt] + g_off * 8);
      } else {
        w_out[nt] = make_uint4(0U, 0U, 0U, 0U);
        m_out[nt] = make_uint2(0U, 0U);
      }
    }
  };

  auto compute_k64_pipelined =
      [&](std::uint32_t stage_bytes, std::uint32_t w0_0, std::uint32_t w0_1,
          std::uint32_t w1_0, std::uint32_t w1_1, std::uint32_t m_word0,
          std::uint32_t m_word1,
          std::int32_t c_acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4]) {
        const std::uint32_t b0_0 =
            unpack_4_e2m1_scaled_reg(w0_0, m_word0 & 0xFFU, c_mag_lo);
        const std::uint32_t b1_0 = unpack_4_e2m1_scaled_reg(
            w0_0 >> 16, (m_word0 >> 8) & 0xFFU, c_mag_lo);
        const std::uint32_t b0_1 =
            unpack_4_e2m1_scaled_reg(w0_1, m_word1 & 0xFFU, c_mag_lo);
        const std::uint32_t b1_1 = unpack_4_e2m1_scaled_reg(
            w0_1 >> 16, (m_word1 >> 8) & 0xFFU, c_mag_lo);

        std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;
        const std::uint32_t ldm_base0 = s_a_ldm_addr_0 + stage_bytes;
        const std::uint32_t ldm_base1 = (s_a_ldm_addr_0 ^ 32U) + stage_bytes;

        std::uint32_t a_buf[2][4];
        ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                         ldm_base0);
#pragma unroll
        for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
          const int cur = mt & 1;
          const int nxt = cur ^ 1;
          if (mt + 1 < REP_WARP_M_TILES) {
            ldmatrix_x4_addr(
                a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                ldm_base0 + static_cast<std::uint32_t>(mt + 1) * MT_BYTES);
          } else {
            ldmatrix_x4_addr(a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2],
                             a_buf[nxt][3], ldm_base1);
          }
          if (mt == 2) {
            nb0_0 = unpack_4_e2m1_scaled_reg(w1_0, (m_word0 >> 16) & 0xFFU,
                                             c_mag_lo);
          } else if (mt == 3) {
            nb1_0 = unpack_4_e2m1_scaled_reg(w1_0 >> 16, m_word0 >> 24,
                                             c_mag_lo);
          } else if (mt == 4) {
            nb0_1 = unpack_4_e2m1_scaled_reg(w1_1, (m_word1 >> 16) & 0xFFU,
                                             c_mag_lo);
          } else if (mt == 5) {
            nb1_1 = unpack_4_e2m1_scaled_reg(w1_1 >> 16, m_word1 >> 24,
                                             c_mag_lo);
          }
          mma_m16n8k32_s8_s32(c_acc[mt][0][0], c_acc[mt][0][1], c_acc[mt][0][2],
                              c_acc[mt][0][3], a_buf[cur][0], a_buf[cur][1],
                              a_buf[cur][2], a_buf[cur][3], b0_0, b1_0);
          mma_m16n8k32_s8_s32(c_acc[mt][1][0], c_acc[mt][1][1], c_acc[mt][1][2],
                              c_acc[mt][1][3], a_buf[cur][0], a_buf[cur][1],
                              a_buf[cur][2], a_buf[cur][3], b0_1, b1_1);
        }

#pragma unroll
        for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
          const int cur = mt & 1;
          const int nxt = cur ^ 1;
          if (mt + 1 < REP_WARP_M_TILES) {
            ldmatrix_x4_addr(
                a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                ldm_base1 + static_cast<std::uint32_t>(mt + 1) * MT_BYTES);
          }
          mma_m16n8k32_s8_s32(c_acc[mt][0][0], c_acc[mt][0][1], c_acc[mt][0][2],
                              c_acc[mt][0][3], a_buf[cur][0], a_buf[cur][1],
                              a_buf[cur][2], a_buf[cur][3], nb0_0, nb1_0);
          mma_m16n8k32_s8_s32(c_acc[mt][1][0], c_acc[mt][1][1], c_acc[mt][1][2],
                              c_acc[mt][1][3], a_buf[cur][0], a_buf[cur][1],
                              a_buf[cur][2], a_buf[cur][3], nb0_1, nb1_1);
        }
      };

  auto promote_k256 =
      [&](int g2,
          const std::int32_t c_acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4],
          float acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4]) {
        const std::size_t g2_off = static_cast<std::size_t>(g2);
#pragma unroll
        for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
          float2 sm = make_float2(0.0F, 0.0F);
          if (FULL_K256_N || nt_valid[nt]) {
            const std::size_t smax_idx =
                (static_cast<std::size_t>(warp_nt_base + nt) *
                     static_cast<std::size_t>(num_k256) +
                 g2_off) *
                    8U +
                static_cast<std::size_t>(thread_in_group * 2);
            sm = __ldg(reinterpret_cast<const float2 *>(repacked_smax +
                                                        smax_idx));
          }
#pragma unroll
          for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
            acc[mt][nt][0] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][0]),
                                       sm.x, acc[mt][nt][0]);
            acc[mt][nt][1] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][1]),
                                       sm.y, acc[mt][nt][1]);
            acc[mt][nt][2] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][2]),
                                       sm.x, acc[mt][nt][2]);
            acc[mt][nt][3] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][3]),
                                       sm.y, acc[mt][nt][3]);
          }
        }
      };

  float acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4];
  std::int32_t c_acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4];
#pragma unroll
  for (int m = 0; m < REP_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < REP_WARP_N_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
      c_acc[m][n][0] = 0;
      c_acc[m][n][1] = 0;
      c_acc[m][n][2] = 0;
      c_acc[m][n][3] = 0;
    }
  }

  uint4 w_cur[REP_WARP_N_TILES];
  uint2 m_cur[REP_WARP_N_TILES];

  load_a_stage(0U, 0);
  load_b_group(0, w_cur, m_cur);
  __syncthreads();

  std::uint32_t st_cur = 0U;
  for (int g = 0; g < num_k128; ++g) {
    const int kt0 = g * 2;
    const int kt1 = kt0 + 1;
    const bool has_kt1 = FULL_K256_N || (kt1 < num_k_tiles);
    const bool has_next_g = (g + 1) < num_k128;

    compute_k64_pipelined(st_cur, w_cur[0].x, w_cur[1].x, w_cur[0].y,
                          w_cur[1].y, m_cur[0].x, m_cur[1].x, c_acc);

    if (FULL_K256_N || has_kt1) {
      st_cur ^= STAGE_BYTES;
      load_a_stage(st_cur, kt1 * REP_BK);
      __syncthreads();

      compute_k64_pipelined(st_cur, w_cur[0].z, w_cur[1].z, w_cur[0].w,
                            w_cur[1].w, m_cur[0].y, m_cur[1].y, c_acc);

      if ((g & 1) == 1 || !has_next_g) {
        promote_k256(g >> 1, c_acc, acc);
        if (has_next_g) {
#pragma unroll
          for (int m = 0; m < REP_WARP_M_TILES; ++m) {
#pragma unroll
            for (int n = 0; n < REP_WARP_N_TILES; ++n) {
              c_acc[m][n][0] = 0;
              c_acc[m][n][1] = 0;
              c_acc[m][n][2] = 0;
              c_acc[m][n][3] = 0;
            }
          }
        }
      }

      if (has_next_g) {
        st_cur ^= STAGE_BYTES;
        load_a_stage(st_cur, (kt1 + 1) * REP_BK);
        load_b_group(g + 1, w_cur, m_cur);
        __syncthreads();
      }
    } else if constexpr (!FULL_K256_N) {
      promote_k256(g >> 1, c_acc, acc);
    }
  }

  float row_scale0[REP_WARP_M_TILES];
  float row_scale1[REP_WARP_M_TILES];
#pragma unroll
  for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    row_scale0[mt] = (row0 < rows) ? x_row_scales[row0] : 0.0F;
    row_scale1[mt] = (row1 < rows) ? x_row_scales[row1] : 0.0F;
  }

#pragma unroll
  for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
    if (!FULL_K256_N && col >= out_features) {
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
    for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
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

__global__ __launch_bounds__(REP_THREADS, 2) void
nvfp4_w4a8_repacked_lora_kernel(
    const std::int8_t *__restrict__ x_i8,
    const float *__restrict__ x_row_scales,
    const uint4 *__restrict__ w_packed, const uint2 *__restrict__ w_mult,
    const float *__restrict__ w_smax, const std::int8_t *__restrict__ h_i8,
    const float *__restrict__ h_row_scales,
    const uint4 *__restrict__ b_packed, const uint2 *__restrict__ b_mult,
    const float *__restrict__ b_smax, __nv_bfloat16 *__restrict__ y, int rows,
    int in_features, int lora_rank, int out_features) {
  constexpr int A_LOADS = (REP_BM * 4) / REP_THREADS;
  constexpr int A_ROW_STRIDE = REP_THREADS >> 2;

  __shared__ alignas(16) uint4 s_a[2][REP_BM][4];
  constexpr std::uint32_t STAGE_BYTES =
      static_cast<std::uint32_t>(sizeof(s_a[0]));
  constexpr std::uint32_t MT_BYTES = 16U * 4U * sizeof(uint4);

  const int tiles_m = (rows + REP_BM - 1) / REP_BM;
  const int tiles_n = out_features / REP_BN;
  const int linear_cta = static_cast<int>(blockIdx.x);
  const int group_size = REP_CTA_GROUP_M * tiles_n;
  const int group_id = linear_cta / group_size;
  const int first_tile_m = group_id * REP_CTA_GROUP_M;
  const int group_m = min(tiles_m - first_tile_m, REP_CTA_GROUP_M);
  const int in_group = linear_cta % group_size;
  const int tile_m = first_tile_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * REP_BM;
  const int block_n = tile_n * REP_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_n = warp_id;
  const int warp_n_base = warp_n * (REP_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_a_r = lane_id & 15;
  const int ld_a_c = lane_id >> 4;

  const std::uint32_t s_a_ldm_addr_0 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_i8_chunk(ld_a_r, ld_a_c)]);
  const std::uint32_t s_a_ldm_addr_1 =
      smem_addr_u32(&s_a[0][ld_a_r][swizzle_i8_chunk(ld_a_r, 2 + ld_a_c)]);

  const int a_col_chunk = tid & 3;
  const int a_row_base = tid >> 2;
  std::uint32_t a_row_valid_mask = 0U;
  std::uint32_t s_a_load_addr[A_LOADS];
#pragma unroll
  for (int p = 0; p < A_LOADS; ++p) {
    const int r = a_row_base + p * A_ROW_STRIDE;
    if ((block_m + r) < rows) {
      a_row_valid_mask |= (1U << p);
    }
    s_a_load_addr[p] =
        smem_addr_u32(&s_a[0][r][swizzle_i8_chunk(r, a_col_chunk)]);
  }

  const int warp_nt_base = (block_n + warp_n_base) / 8;

  std::uint32_t c_mag_lo = 0x03020100U;
  asm("" : "+r"(c_mag_lo));

  float acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4];
#pragma unroll
  for (int m = 0; m < REP_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < REP_WARP_N_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

#pragma unroll 1
  for (int phase = 0; phase < 2; ++phase) {
    const std::int8_t *act_ptr = (phase == 0) ? h_i8 : x_i8;
    const uint4 *wt_packed = (phase == 0) ? b_packed : w_packed;
    const uint2 *wt_mult = (phase == 0) ? b_mult : w_mult;
    const float *wt_smax = (phase == 0) ? b_smax : w_smax;
    const int k_dim = (phase == 0) ? lora_rank : in_features;

    const int num_k128 = k_dim / 128;
    const int num_k256 = (k_dim + 255) / 256;

    const std::int8_t *row_ptr[A_LOADS];
#pragma unroll
    for (int p = 0; p < A_LOADS; ++p) {
      const int g_row = block_m + a_row_base + p * A_ROW_STRIDE;
      const bool valid = ((a_row_valid_mask >> p) & 1U) != 0U;
      row_ptr[p] = valid ? (act_ptr + static_cast<std::size_t>(g_row) * k_dim +
                            a_col_chunk * 16)
                         : act_ptr;
    }

    const uint4 *w_ptr[REP_WARP_N_TILES];
    const uint2 *m_ptr[REP_WARP_N_TILES];
    const float *smax_ptr[REP_WARP_N_TILES];
#pragma unroll
    for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
      const std::size_t valid_nt = static_cast<std::size_t>(warp_nt_base + nt);
      const std::size_t base_tile128 =
          valid_nt * static_cast<std::size_t>(num_k128);
      const std::size_t base_tile256 =
          valid_nt * static_cast<std::size_t>(num_k256);
      w_ptr[nt] = wt_packed + base_tile128 * 32 + lane_id;
      m_ptr[nt] = wt_mult + base_tile128 * 8 + group_in_warp;
      smax_ptr[nt] = wt_smax + base_tile256 * 8 + thread_in_group * 2;
    }

    auto load_a_stage = [&](std::uint32_t stage_bytes, int k_tile) {
#pragma unroll
      for (int p = 0; p < A_LOADS; ++p) {
        const bool valid = ((a_row_valid_mask >> p) & 1U) != 0U;
        sts_128_addr(s_a_load_addr[p] + stage_bytes,
                     ldg_128_pred(row_ptr[p] + k_tile, valid));
      }
    };

    auto load_b = [&](int g, uint4 w_out[REP_WARP_N_TILES],
                      uint2 m_out[REP_WARP_N_TILES]) {
      const std::size_t g_off = static_cast<std::size_t>(g);
#pragma unroll
      for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
        w_out[nt] = __ldg(w_ptr[nt] + g_off * 32);
        m_out[nt] = __ldg(m_ptr[nt] + g_off * 8);
      }
    };

    auto compute_k64 =
        [&](std::uint32_t stage_bytes, std::uint32_t w0_0, std::uint32_t w0_1,
            std::uint32_t w1_0, std::uint32_t w1_1, std::uint32_t m_word0,
            std::uint32_t m_word1,
            std::int32_t c_acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4]) {
          const std::uint32_t b0_0 =
              unpack_4_e2m1_scaled_reg(w0_0, m_word0 & 0xFFU, c_mag_lo);
          const std::uint32_t b1_0 = unpack_4_e2m1_scaled_reg(
              w0_0 >> 16, (m_word0 >> 8) & 0xFFU, c_mag_lo);
          const std::uint32_t b0_1 =
              unpack_4_e2m1_scaled_reg(w0_1, m_word1 & 0xFFU, c_mag_lo);
          const std::uint32_t b1_1 = unpack_4_e2m1_scaled_reg(
              w0_1 >> 16, (m_word1 >> 8) & 0xFFU, c_mag_lo);

          std::uint32_t nb0_0 = 0U, nb1_0 = 0U, nb0_1 = 0U, nb1_1 = 0U;
          const std::uint32_t ldm_base0 = s_a_ldm_addr_0 + stage_bytes;
          const std::uint32_t ldm_base1 = s_a_ldm_addr_1 + stage_bytes;

          std::uint32_t a_buf[2][4];
          ldmatrix_x4_addr(a_buf[0][0], a_buf[0][1], a_buf[0][2], a_buf[0][3],
                           ldm_base0);
#pragma unroll
          for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
            const int cur = mt & 1;
            const int nxt = cur ^ 1;
            if (mt + 1 < REP_WARP_M_TILES) {
              ldmatrix_x4_addr(
                  a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                  ldm_base0 + static_cast<std::uint32_t>(mt + 1) * MT_BYTES);
            } else {
              ldmatrix_x4_addr(a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2],
                               a_buf[nxt][3], ldm_base1);
            }
            if (mt == 2) {
              nb0_0 = unpack_4_e2m1_scaled_reg(w1_0, (m_word0 >> 16) & 0xFFU,
                                               c_mag_lo);
            } else if (mt == 3) {
              nb1_0 = unpack_4_e2m1_scaled_reg(w1_0 >> 16, m_word0 >> 24,
                                               c_mag_lo);
            } else if (mt == 4) {
              nb0_1 = unpack_4_e2m1_scaled_reg(w1_1, (m_word1 >> 16) & 0xFFU,
                                               c_mag_lo);
            } else if (mt == 5) {
              nb1_1 = unpack_4_e2m1_scaled_reg(w1_1 >> 16, m_word1 >> 24,
                                               c_mag_lo);
            }
            mma_m16n8k32_s8_s32(c_acc[mt][0][0], c_acc[mt][0][1],
                                c_acc[mt][0][2], c_acc[mt][0][3], a_buf[cur][0],
                                a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                b0_0, b1_0);
            mma_m16n8k32_s8_s32(c_acc[mt][1][0], c_acc[mt][1][1],
                                c_acc[mt][1][2], c_acc[mt][1][3], a_buf[cur][0],
                                a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                b0_1, b1_1);
          }

#pragma unroll
          for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
            const int cur = mt & 1;
            const int nxt = cur ^ 1;
            if (mt + 1 < REP_WARP_M_TILES) {
              ldmatrix_x4_addr(
                  a_buf[nxt][0], a_buf[nxt][1], a_buf[nxt][2], a_buf[nxt][3],
                  ldm_base1 + static_cast<std::uint32_t>(mt + 1) * MT_BYTES);
            }
            mma_m16n8k32_s8_s32(c_acc[mt][0][0], c_acc[mt][0][1],
                                c_acc[mt][0][2], c_acc[mt][0][3], a_buf[cur][0],
                                a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                nb0_0, nb1_0);
            mma_m16n8k32_s8_s32(c_acc[mt][1][0], c_acc[mt][1][1],
                                c_acc[mt][1][2], c_acc[mt][1][3], a_buf[cur][0],
                                a_buf[cur][1], a_buf[cur][2], a_buf[cur][3],
                                nb0_1, nb1_1);
          }
        };

    std::int32_t c_acc[REP_WARP_M_TILES][REP_WARP_N_TILES][4];
#pragma unroll
    for (int m = 0; m < REP_WARP_M_TILES; ++m) {
#pragma unroll
      for (int n = 0; n < REP_WARP_N_TILES; ++n) {
        c_acc[m][n][0] = 0;
        c_acc[m][n][1] = 0;
        c_acc[m][n][2] = 0;
        c_acc[m][n][3] = 0;
      }
    }

    uint4 w_cur[REP_WARP_N_TILES];
    uint2 m_cur[REP_WARP_N_TILES];

    load_a_stage(0U, 0);
    load_b(0, w_cur, m_cur);
    __syncthreads();

    std::uint32_t st_cur = 0U;
    for (int g = 0; g < num_k128; ++g) {
      const int kt0 = g * 2;
      const int kt1 = kt0 + 1;
      const bool has_next_g = (g + 1) < num_k128;

      compute_k64(st_cur, w_cur[0].x, w_cur[1].x, w_cur[0].y, w_cur[1].y,
                  m_cur[0].x, m_cur[1].x, c_acc);

      st_cur ^= STAGE_BYTES;
      load_a_stage(st_cur, kt1 * REP_BK);
      __syncthreads();

      compute_k64(st_cur, w_cur[0].z, w_cur[1].z, w_cur[0].w, w_cur[1].w,
                  m_cur[0].y, m_cur[1].y, c_acc);

      if ((g & 1) == 1 || !has_next_g) {
        const std::size_t g2_off = static_cast<std::size_t>(g >> 1);
#pragma unroll
        for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
          const float2 sm = __ldg(
              reinterpret_cast<const float2 *>(smax_ptr[nt] + g2_off * 8));
#pragma unroll
          for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
            acc[mt][nt][0] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][0]),
                                       sm.x, acc[mt][nt][0]);
            acc[mt][nt][1] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][1]),
                                       sm.y, acc[mt][nt][1]);
            acc[mt][nt][2] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][2]),
                                       sm.x, acc[mt][nt][2]);
            acc[mt][nt][3] = __fmaf_rn(static_cast<float>(c_acc[mt][nt][3]),
                                       sm.y, acc[mt][nt][3]);
          }
        }
        if (has_next_g) {
#pragma unroll
          for (int m = 0; m < REP_WARP_M_TILES; ++m) {
#pragma unroll
            for (int n = 0; n < REP_WARP_N_TILES; ++n) {
              c_acc[m][n][0] = 0;
              c_acc[m][n][1] = 0;
              c_acc[m][n][2] = 0;
              c_acc[m][n][3] = 0;
            }
          }
        }
      }

      if (has_next_g) {
        st_cur ^= STAGE_BYTES;
        load_a_stage(st_cur, (kt1 + 1) * REP_BK);
        load_b(g + 1, w_cur, m_cur);
        __syncthreads();
      }
    }

    if (phase == 0) {
      __syncthreads();
#pragma unroll
      for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
        const int row0 = block_m + mt * 16 + group_in_warp;
        const int row1 = row0 + 8;
        const float xs0 = (row0 < rows) ? x_row_scales[row0] : 1.0F;
        const float xs1 = (row1 < rows) ? x_row_scales[row1] : 1.0F;
        const float hs0 = (row0 < rows) ? h_row_scales[row0] : 0.0F;
        const float hs1 = (row1 < rows) ? h_row_scales[row1] : 0.0F;
        const float r0 = (xs0 > 1.0e-30F) ? (hs0 / xs0) : 0.0F;
        const float r1 = (xs1 > 1.0e-30F) ? (hs1 / xs1) : 0.0F;
#pragma unroll
        for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
          acc[mt][nt][0] *= r0;
          acc[mt][nt][1] *= r0;
          acc[mt][nt][2] *= r1;
          acc[mt][nt][3] *= r1;
        }
      }
    }
  }

#pragma unroll
  for (int mt = 0; mt < REP_WARP_M_TILES; ++mt) {
    const int row0 = block_m + mt * 16 + group_in_warp;
    const int row1 = row0 + 8;
    const float rs0 = (row0 < rows) ? x_row_scales[row0] : 0.0F;
    const float rs1 = (row1 < rows) ? x_row_scales[row1] : 0.0F;
#pragma unroll
    for (int nt = 0; nt < REP_WARP_N_TILES; ++nt) {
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

// ============================================================================
// 3. Direct SM75 W8A16 FP8 E4M3 (bit-exact register unpack to FP16 * 2^-8)
//    x BF16 (converted to FP16 on SMEM staging) -> FP32 acc -> BF16
//    BM=64, BN=128, BK=64, 8 warps, 32 KiB SMEM -> 2 CTAs/SM.
// ============================================================================
constexpr int W8A16_BM = 64;
constexpr int W8A16_BN = 128;
constexpr int W8A16_BK = 64;
constexpr int W8A16_THREADS = 256; // 8 warps: 2 (M) x 4 (N)
constexpr int W8A16_WARP_M_TILES = (W8A16_BM / 2) / 16; // 2 (32 rows)
constexpr int W8A16_WARP_N_TILES = (W8A16_BN / 4) / 8;  // 4 (32 cols)
constexpr int W8A16_K_TILES = W8A16_BK / 16;            // 4

__global__ __launch_bounds__(W8A16_THREADS, 2) void fp8_w8a16_kernel(
    const __nv_bfloat16 *__restrict__ x_bf16,
    const std::uint8_t *__restrict__ w_fp8, float w_scale_x256,
    __nv_bfloat16 *__restrict__ y, int rows, int in_features,
    int out_features) {
  // 32 KiB static SMEM: s_a FP16 (16 KiB) + s_b FP8 (16 KiB) -> 2 CTAs/SM.
  __shared__ alignas(16) uint4 s_a[2][W8A16_BM][8];
  __shared__ alignas(16) uint4 s_b[2][W8A16_BN][4];

  const int tiles_n = (out_features + W8A16_BN - 1) / W8A16_BN;
  const int tile_n = static_cast<int>(blockIdx.x) % tiles_n;
  const int tile_m = static_cast<int>(blockIdx.x) / tiles_n;
  const int block_m = tile_m * W8A16_BM;
  const int block_n = tile_n * W8A16_BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int warp_m = warp_id >> 2; // 0..1
  const int warp_n = warp_id & 3;  // 0..3
  const int warp_m_base = warp_m * (W8A16_WARP_M_TILES * 16);
  const int warp_n_base = warp_n * (W8A16_WARP_N_TILES * 8);

  const int group_in_warp = lane_id >> 2;
  const int thread_in_group = lane_id & 3;
  const int ld_r_in_tile = lane_id & 15;
  const int ld_c_in_tile = lane_id >> 4;

  const int a_col_chunk = tid & 7;
  const int a_row_base = tid >> 3; // 0..31
  const int b_col_chunk = tid & 3;
  const int b_row_base = tid >> 2; // 0..63

  auto load_stage = [&](int stage, int k_tile) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = a_row_base + p * 32;
      const int g_row = block_m + r;
      const bool valid = g_row < rows;
      const uint4 raw = ldg_128_pred(
          x_bf16 + static_cast<std::size_t>(valid ? g_row : 0) * in_features +
              k_tile + a_col_chunk * 8,
          valid);
      s_a[stage][r][swizzle_chunk_16b(r, a_col_chunk)] =
          bf16x8_to_f16x8_sat(raw);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int r = b_row_base + p * 64;
      const int g_n = block_n + r;
      const bool valid = g_n < out_features;
      s_b[stage][r][swizzle_i8_chunk(r, b_col_chunk)] = ldg_128_pred(
          w_fp8 + static_cast<std::size_t>(valid ? g_n : 0) * in_features +
              k_tile + b_col_chunk * 16,
          valid);
    }
  };

  float acc[W8A16_WARP_M_TILES][W8A16_WARP_N_TILES][4];
#pragma unroll
  for (int m = 0; m < W8A16_WARP_M_TILES; ++m) {
#pragma unroll
    for (int n = 0; n < W8A16_WARP_N_TILES; ++n) {
      acc[m][n][0] = 0.0F;
      acc[m][n][1] = 0.0F;
      acc[m][n][2] = 0.0F;
      acc[m][n][3] = 0.0F;
    }
  }

  const int num_k_tiles = in_features / W8A16_BK;
  load_stage(0, 0);
  __syncthreads();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;

#pragma unroll
    for (int ks = 0; ks < W8A16_K_TILES; ++ks) {
      std::uint32_t a_frag[W8A16_WARP_M_TILES][4];
#pragma unroll
      for (int mt = 0; mt < W8A16_WARP_M_TILES; ++mt) {
        const int r = warp_m_base + mt * 16 + ld_r_in_tile;
        const int c = swizzle_chunk_16b(r, ks * 2 + ld_c_in_tile);
        ldmatrix_x4(a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    &s_a[cur][r][c]);
      }

#pragma unroll
      for (int nt = 0; nt < W8A16_WARP_N_TILES; ++nt) {
        const int b_r = warp_n_base + nt * 8 + group_in_warp;
        const int b_swiz = swizzle_i8_chunk(b_r, ks);
        const auto *b_u16 =
            reinterpret_cast<const std::uint16_t *>(&s_b[cur][b_r][b_swiz]);
        const std::uint32_t b0 =
            decode_e4m3_pair_to_f16x2_x2m8(b_u16[thread_in_group]);
        const std::uint32_t b1 =
            decode_e4m3_pair_to_f16x2_x2m8(b_u16[4 + thread_in_group]);

#pragma unroll
        for (int mt = 0; mt < W8A16_WARP_M_TILES; ++mt) {
          mma_m16n8k16_f16_f32(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2],
                               acc[mt][nt][3], a_frag[mt][0], a_frag[mt][1],
                               a_frag[mt][2], a_frag[mt][3], b0, b1);
        }
      }
    }
    if (kt + 1 < num_k_tiles) {
      load_stage(cur ^ 1, (kt + 1) * W8A16_BK);
      __syncthreads();
    }
  }

#pragma unroll
  for (int nt = 0; nt < W8A16_WARP_N_TILES; ++nt) {
    const int col = block_n + warp_n_base + nt * 8 + thread_in_group * 2;
    if (col >= out_features) {
      continue;
    }
#pragma unroll
    for (int mt = 0; mt < W8A16_WARP_M_TILES; ++mt) {
      const int row0 = block_m + warp_m_base + mt * 16 + group_in_warp;
      const int row1 = row0 + 8;
      if (row0 < rows) {
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row0) * out_features + col) =
            __floats2bfloat162_rn(acc[mt][nt][0] * w_scale_x256,
                                  acc[mt][nt][1] * w_scale_x256);
      }
      if (row1 < rows) {
        *reinterpret_cast<__nv_bfloat162 *>(
            y + static_cast<std::size_t>(row1) * out_features + col) =
            __floats2bfloat162_rn(acc[mt][nt][2] * w_scale_x256,
                                  acc[mt][nt][3] * w_scale_x256);
      }
    }
  }
}

struct Sm75RepackedW4A8 {
  DeviceBuffer<uint4> packed_w; // [N/8, ceil(K/128), 32]
  DeviceBuffer<uint2> mult_u8;  // [N/8, ceil(K/128), 8]
  DeviceBuffer<float> smax_f32; // [N/8, ceil(K/256), 8]

  std::size_t bytes() const noexcept {
    return packed_w.bytes() + mult_u8.bytes() + smax_f32.bytes();
  }
};

} // namespace sm75

using namespace sm75;

template <>
ActFormat Nvfp4ArchOps<GpuArch::SM75>::act_format(Nvfp4LinearMode mode) {
  if (mode == Nvfp4LinearMode::W4A8) {
    return ActFormat::INT8;
  }
  throw std::invalid_argument(
      "SM 75 (Turing) does not support native W4A4 FP4 Tensor Cores; use W4A8.");
}

template <>
Nvfp4PreparedWeight Nvfp4ArchOps<GpuArch::SM75>::prepare_weight(
    DeviceId device, cudaStream_t stream, Nvfp4LinearMode mode,
    DeviceBuffer<std::uint8_t> &packed, DeviceBuffer<std::uint8_t> &scales_e4m3,
    float scale_2, int in_features, int out_features) {
  (void)act_format(mode);
  const std::size_t n_tiles = static_cast<std::size_t>(out_features / 8);
  const std::size_t k128_groups =
      static_cast<std::size_t>((in_features + 127) / 128);
  const std::size_t k256_groups =
      static_cast<std::size_t>((in_features + 255) / 256);

  auto rep = std::make_unique<Sm75RepackedW4A8>();
  rep->packed_w = DeviceBuffer<uint4>(device, n_tiles * k128_groups * 32);
  rep->mult_u8 = DeviceBuffer<uint2>(device, n_tiles * k128_groups * 8);
  rep->smax_f32 = DeviceBuffer<float>(device, n_tiles * k256_groups * 8);

  const int total_warps =
      static_cast<int>(n_tiles) * static_cast<int>(k128_groups);
  constexpr int WARPS_PER_CTA = 8;
  const int grid = (total_warps + WARPS_PER_CTA - 1) / WARPS_PER_CTA;
  repack_nvfp4_w4a8_kernel<<<grid, WARPS_PER_CTA * 32, 0, stream>>>(
      packed.data(), scales_e4m3.data(), scale_2, rep->packed_w.data(),
      rep->mult_u8.data(), rep->smax_f32.data(), in_features, out_features);
  check_cuda(cudaPeekAtLastError(), "Launch SM75 repack_nvfp4_w4a8_kernel");
  check_cuda(cudaStreamSynchronize(stream),
             "Sync SM75 repack_nvfp4_w4a8_kernel");

  packed.reset();
  scales_e4m3.reset();

  const std::size_t total_bytes = rep->bytes();
  return Nvfp4PreparedWeight::make(std::move(rep), total_bytes);
}

template <>
void Nvfp4ArchOps<GpuArch::SM75>::linear_prequantized(
    cudaStream_t stream, Nvfp4LinearMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, const __nv_bfloat16 *bias,
    __nv_bfloat16 *output, int rows, int in_features, int out_features) {
  (void)act_format(mode);
  const auto &rep = *static_cast<const Sm75RepackedW4A8 *>(weights.payload());
  const auto *x_i8 = static_cast<const std::int8_t *>(x_act.data);
  const int tiles_m = (rows + 127) / 128;
  const bool has_bias = bias != nullptr;
  const bool use_bk128 = ((in_features % 128) == 0) &&
                         ((out_features % 128) == 0) &&
                         (tiles_m * (out_features / 128) >= 80);

  if (use_bk128) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_m * (out_features / 128)));
    const dim3 block(256);
    const bool full_m = ((rows & 127) == 0) || x_act.row_padded_128;
    if (has_bias && full_m) {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<true, false, true>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), bias, output, rows, in_features, out_features);
    } else if (!has_bias && full_m) {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<false, false, true>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), nullptr, output, rows, in_features,
          out_features);
    } else if (has_bias) {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<true, false, false>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), bias, output, rows, in_features, out_features);
    } else {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<false, false, false>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), nullptr, output, rows, in_features,
          out_features);
    }
    check_cuda(cudaPeekAtLastError(), "Launch SM75 nvfp4_w4a8_bk128_kernel");
    return;
  }

  const int tiles_n = (out_features + REP_BN - 1) / REP_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(REP_THREADS);
  const bool full_k256_n64 =
      ((in_features % 256) == 0) && ((out_features % REP_BN) == 0);

  if (has_bias && full_k256_n64) {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<true, true, false>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), bias, output, rows, in_features, out_features);
  } else if (!has_bias && full_k256_n64) {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<false, true, false>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), nullptr, output, rows, in_features, out_features);
  } else if (has_bias) {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<true, false, false>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), bias, output, rows, in_features, out_features);
  } else {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<false, false, false>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), nullptr, output, rows, in_features, out_features);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch SM75 nvfp4_w4a8_repacked_gemm_kernel");
}

template <>
void Nvfp4ArchOps<GpuArch::SM75>::linear_prequantized_add(
    cudaStream_t stream, Nvfp4LinearMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, __nv_bfloat16 *output, int rows,
    int in_features, int out_features) {
  (void)act_format(mode);
  const auto &rep = *static_cast<const Sm75RepackedW4A8 *>(weights.payload());
  const auto *x_i8 = static_cast<const std::int8_t *>(x_act.data);
  const int tiles_m = (rows + 127) / 128;
  const bool use_bk128 = ((in_features % 128) == 0) &&
                         ((out_features % 128) == 0) &&
                         (tiles_m * (out_features / 128) >= 80);

  if (use_bk128) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_m * (out_features / 128)));
    const dim3 block(256);
    const bool full_m = ((rows & 127) == 0) || x_act.row_padded_128;
    if (full_m) {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<false, true, true>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), nullptr, output, rows, in_features,
          out_features);
    } else {
      constexpr auto fn = nvfp4_w4a8_bk128_kernel<false, true, false>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
          rep.smax_f32.data(), nullptr, output, rows, in_features,
          out_features);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch SM75 nvfp4_w4a8_bk128_kernel (add)");
    return;
  }

  const int tiles_n = (out_features + REP_BN - 1) / REP_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(REP_THREADS);
  const bool full_k256_n64 =
      ((in_features % 256) == 0) && ((out_features % REP_BN) == 0);

  if (full_k256_n64) {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<false, true, true>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), nullptr, output, rows, in_features, out_features);
  } else {
    constexpr auto fn = nvfp4_w4a8_repacked_gemm_kernel<false, false, true>;
    ensure_max_smem_carveout<fn>();
    fn<<<grid, block, 0, stream>>>(
        x_i8, x_act.row_scales, rep.packed_w.data(), rep.mult_u8.data(),
        rep.smax_f32.data(), nullptr, output, rows, in_features, out_features);
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch SM75 nvfp4_w4a8_repacked_gemm_kernel (add)");
}

template <>
void Nvfp4ArchOps<GpuArch::SM75>::linear_prequantized_with_lora(
    cudaStream_t stream, Nvfp4LinearMode mode, QuantizedActView x_act,
    const Nvfp4PreparedWeight &weights, QuantizedActView h_act,
    const Nvfp4PreparedWeight &lora_b, int lora_rank, __nv_bfloat16 *output,
    int rows, int in_features, int out_features) {
  (void)act_format(mode);
  const auto &w = *static_cast<const Sm75RepackedW4A8 *>(weights.payload());
  const auto &b = *static_cast<const Sm75RepackedW4A8 *>(lora_b.payload());

  if ((in_features % 128) != 0 || (lora_rank % 128) != 0 ||
      (out_features % REP_BN) != 0) {
    linear_prequantized(stream, mode, x_act, weights, nullptr, output, rows,
                        in_features, out_features);
    linear_prequantized_add(stream, mode, h_act, lora_b, output, rows,
                            lora_rank, out_features);
    return;
  }

  const int tiles_m = (rows + 127) / 128;
  const bool use_bk128 = ((out_features % 128) == 0) &&
                         (tiles_m * (out_features / 128) >= 80);
  if (use_bk128) {
    const dim3 grid(
        static_cast<unsigned int>(tiles_m * (out_features / 128)));
    const dim3 block(256);
    const bool full_m =
        ((rows & 127) == 0) || (x_act.row_padded_128 && h_act.row_padded_128);
    if (full_m) {
      constexpr auto fn = nvfp4_w4a8_bk128_lora_kernel<true>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          static_cast<const std::int8_t *>(x_act.data), x_act.row_scales,
          w.packed_w.data(), w.mult_u8.data(), w.smax_f32.data(),
          static_cast<const std::int8_t *>(h_act.data), h_act.row_scales,
          b.packed_w.data(), b.mult_u8.data(), b.smax_f32.data(), output, rows,
          in_features, lora_rank, out_features);
    } else {
      constexpr auto fn = nvfp4_w4a8_bk128_lora_kernel<false>;
      ensure_max_smem_carveout<fn>();
      fn<<<grid, block, 0, stream>>>(
          static_cast<const std::int8_t *>(x_act.data), x_act.row_scales,
          w.packed_w.data(), w.mult_u8.data(), w.smax_f32.data(),
          static_cast<const std::int8_t *>(h_act.data), h_act.row_scales,
          b.packed_w.data(), b.mult_u8.data(), b.smax_f32.data(), output, rows,
          in_features, lora_rank, out_features);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch SM75 nvfp4_w4a8_bk128_lora_kernel");
    return;
  }

  const int tiles_n = out_features / REP_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(REP_THREADS);
  ensure_max_smem_carveout<nvfp4_w4a8_repacked_lora_kernel>();
  nvfp4_w4a8_repacked_lora_kernel<<<grid, block, 0, stream>>>(
      static_cast<const std::int8_t *>(x_act.data), x_act.row_scales,
      w.packed_w.data(), w.mult_u8.data(), w.smax_f32.data(),
      static_cast<const std::int8_t *>(h_act.data), h_act.row_scales,
      b.packed_w.data(), b.mult_u8.data(), b.smax_f32.data(), output, rows,
      in_features, lora_rank, out_features);
  check_cuda(cudaPeekAtLastError(),
             "Launch SM75 nvfp4_w4a8_repacked_lora_kernel");
}

template <>
void Nvfp4ArchOps<GpuArch::SM75>::linear_fp8_w8a8(
    cudaStream_t /*stream*/, const std::uint8_t * /*x_fp8*/,
    const float * /*x_row_scales*/, const std::uint8_t * /*w_fp8*/,
    float /*w_scale*/, __nv_bfloat16 * /*output*/, int /*rows*/,
    int /*in_features*/, int /*out_features*/) {
  throw std::invalid_argument(
      "SM 75 (Turing) has no FP8 Tensor Cores; use linear_fp8_w8a16.");
}

template <>
void Nvfp4ArchOps<GpuArch::SM75>::linear_fp8_w8a16(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const std::uint8_t *w_fp8, float w_scale, __nv_bfloat16 *output, int rows,
    int in_features, int out_features) {
  if ((in_features % W8A16_BK) != 0 || (out_features % 16) != 0) {
    throw std::invalid_argument(
        "SM 75 linear_fp8_w8a16 requires K % 64 == 0 and N % 16 == 0.");
  }
  const int tiles_m = (rows + W8A16_BM - 1) / W8A16_BM;
  const int tiles_n = (out_features + W8A16_BN - 1) / W8A16_BN;
  const dim3 grid(static_cast<unsigned int>(tiles_m * tiles_n));
  const dim3 block(W8A16_THREADS);
  ensure_max_smem_carveout<fp8_w8a16_kernel>();
  fp8_w8a16_kernel<<<grid, block, 0, stream>>>(
      x_bf16, w_fp8, w_scale * 256.0F, output, rows, in_features, out_features);
  check_cuda(cudaPeekAtLastError(), "Launch SM75 fp8_w8a16_kernel");
}

} // namespace mdit::gpu
