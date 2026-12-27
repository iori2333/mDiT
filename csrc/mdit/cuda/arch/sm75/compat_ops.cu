#include "cuda/arch/sm75/mma.cuh"
#include "cuda/dit/common.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/runtime.hpp"
#include "cuda/vae/common.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace sm75 {
namespace {

__constant__ std::int8_t TAP2D_DH[9] = {-1, -1, -1, 0, 0, 0, 1, 1, 1};
__constant__ std::int8_t TAP2D_DW[9] = {-1, 0, 1, -1, 0, 1, -1, 0, 1};

__device__ __forceinline__ int swizzle_k32(int row, int chunk4) {
  return chunk4 ^ ((row >> 1) & 3);
}

__device__ __forceinline__ int swiz64_i8(int row, int chunk16) {
  return chunk16 ^ ((row >> 1) & 3);
}

template <auto KernelFn> void ensure_sm75_max_shared() {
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

template <typename HalfT>
__device__ __forceinline__ uint4 load_half8_to_f16x8(const HalfT *ptr,
                                                     bool in_bounds) {
  const uint4 raw = ldg_128_pred(ptr, in_bounds);
  if constexpr (std::is_same_v<HalfT, __half>) {
    return raw;
  } else {
    return bf16x8_to_f16x8_sat(raw);
  }
}

// ============================================================================
// 1. SM75 2-Stage Synchronous FP16 Implicit-GEMM 3x3 Conv2D (2 CTAs/SM, 32/28 KiB)
//    Matches SM80+ conv2d_3x3_implicit_gemm_kernel math and supports both
//    HalfT=__half (native SM75 VAE path) and HalfT=__nv_bfloat16 (override).
// ============================================================================
template <typename HalfT, bool HAS_RESIDUAL, int STRIDE, int BN>
__global__ void __launch_bounds__(256, 2) conv2d_3x3_implicit_gemm_sm75_kernel(
    const HalfT *__restrict__ input, const HalfT *__restrict__ weight_ohwi,
    const HalfT *__restrict__ bias, const HalfT *__restrict__ residual,
    HalfT *__restrict__ output, int in_height, int in_width, int in_channels,
    int out_channels) {
  using HT = HalfTraits<HalfT>;
  using Vec2 = typename HT::Vec2;

  constexpr int BM = 128;
  constexpr int BK = 32;
  constexpr int STAGES = 2;
  constexpr int WM_TILES = 2;
  constexpr int WN_TILES = (BN / 2) / 8; // 8 for BN=128, 6 for BN=96
  constexpr int LD_ROWS_PER_PASS = 64;
  constexpr int SWIZZLE_GROUP_M = 8;
  constexpr std::uint32_t STAGE_A_BYTES = BM * BK * sizeof(__half);
  constexpr std::uint32_t STAGE_B_BYTES = BN * BK * sizeof(__half);
  constexpr std::uint32_t HALF_STAGE_BYTES =
      LD_ROWS_PER_PASS * BK * sizeof(__half);

  // 32 KiB (BN=128) or 28 KiB (BN=96) -> 2 CTAs/SM in SM75 64 KiB carveout.
  alignas(16) __shared__ __half sA[STAGES][BM][BK];
  alignas(16) __shared__ __half sB[STAGES][BN][BK];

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

  auto fetch_and_advance = [&](uint4 &ra0, uint4 &ra1, uint4 &rb0, uint4 &rb1) {
    ra0 = load_half8_to_f16x8(a_ptr[0], a_valid[0]);
    ra1 = load_half8_to_f16x8(a_ptr[1], a_valid[1]);
    rb0 = load_half8_to_f16x8(b_ptr[0], b_n_valid[0]);
    if constexpr (BN == 128) {
      rb1 = load_half8_to_f16x8(b_ptr[1], b_n_valid[1]);
    } else {
      if (ld_r0 < (BN - LD_ROWS_PER_PASS)) {
        rb1 = load_half8_to_f16x8(b_ptr[1], b_n_valid[1]);
      }
    }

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

  auto store_stage = [&](std::uint32_t st_a, std::uint32_t st_b, uint4 ra0,
                         uint4 ra1, uint4 rb0, uint4 rb1) {
    const std::uint32_t dst_a = sA_ld_base + st_a;
    const std::uint32_t dst_b = sB_ld_base + st_b;
    sts_128_addr(dst_a, ra0);
    sts_128_addr(dst_a + HALF_STAGE_BYTES, ra1);
    sts_128_addr(dst_b, rb0);
    if constexpr (BN == 128) {
      sts_128_addr(dst_b + HALF_STAGE_BYTES, rb1);
    } else {
      if (ld_r0 < (BN - LD_ROWS_PER_PASS)) {
        sts_128_addr(dst_b + HALF_STAGE_BYTES, rb1);
      }
    }
  };

  // Preload stage 0.
  {
    uint4 ra0, ra1, rb0, rb1;
    fetch_and_advance(ra0, ra1, rb0, rb1);
    store_stage(0U, 0U, ra0, ra1, rb0, rb1);
  }
  __syncthreads();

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

  std::uint32_t st_cur_a = 0U;
  std::uint32_t st_cur_b = 0U;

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
          mma_m16n8k16_f16_f32(acc[m][n2][0], acc[m][n2][1], acc[m][n2][2],
                               acc[m][n2][3], a_frag[m][0], a_frag[m][1],
                               a_frag[m][2], a_frag[m][3], b_buf[cur_b][0],
                               b_buf[cur_b][1]);
          mma_m16n8k16_f16_f32(acc[m][n2 + 1][0], acc[m][n2 + 1][1],
                               acc[m][n2 + 1][2], acc[m][n2 + 1][3],
                               a_frag[m][0], a_frag[m][1], a_frag[m][2],
                               a_frag[m][3], b_buf[cur_b][2], b_buf[cur_b][3]);
        }
      }
    };

    run_kk(sA_ldm0 + st_cur_a, sB_ldm0 + st_cur_b);
    uint4 ra0, ra1, rb0, rb1;
    const bool has_next = (k_step + 1 < total_k_steps);
    if (has_next) {
      fetch_and_advance(ra0, ra1, rb0, rb1);
    }
    run_kk(sA_ldm1 + st_cur_a, sB_ldm1 + st_cur_b);

    if (has_next) {
      st_cur_a ^= STAGE_A_BYTES;
      st_cur_b ^= STAGE_B_BYTES;
      store_stage(st_cur_a, st_cur_b, ra0, ra1, rb0, rb1);
      __syncthreads();
    }
  }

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

// ============================================================================
// 2. SM75 2-Stage Synchronous W8A8-INT8 Tensor Core GEMM (m8n8k16.s8.s8.s32)
//    - Large-M: BM=128, BN=128, BK=64, 256 threads (2M x 4N), 32 KiB SMEM -> 2 CTAs/SM
//    - Small-M: BM=32,  BN=128, BK=64, 128 threads (1M x 4N), 20 KiB SMEM -> 3 CTAs/SM
// ============================================================================
template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
__global__ __launch_bounds__(256, 2) void int8_gemm_128x128x64_sm75_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const std::int8_t *__restrict__ W, const float *__restrict__ W_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    __nv_bfloat16 *__restrict__ Out, int M, int N, int K) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 2;
  constexpr int SWIZZLE_M = 8;

  __shared__ alignas(16) uint4 sA[STAGES][BM][4]; // 2 * 8 KiB = 16 KiB
  __shared__ alignas(16) uint4 sB[STAGES][BN][4]; // 2 * 8 KiB = 16 KiB

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = N / BN;
  const int lin = static_cast<int>(blockIdx.x);
  const int tiles_per_group = SWIZZLE_M * num_n_tiles;
  const int group_id = lin / tiles_per_group;
  const int first_m = group_id * SWIZZLE_M;
  const int group_m = min(SWIZZLE_M, num_m_tiles - first_m);
  const int in_group = lin - group_id * tiles_per_group;
  const int tile_m = first_m + (in_group % group_m);
  const int tile_n = in_group / group_m;

  const int block_m = tile_m * BM;
  const int block_n = tile_n * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2; // 0..1
  const int warp_n = warp & 3;  // 0..3

  const int cp_r0 = tid >> 2; // 0..63
  const int cp_c = tid & 3;   // 0..3
  const int cp_sc0 = swiz64_i8(cp_r0, cp_c);
  const int cp_sc1 = swiz64_i8(cp_r0 + 64, cp_c);

  const int gm0 = block_m + cp_r0;
  const int gm1 = block_m + cp_r0 + 64;
  const bool valid_m0 = (gm0 < M);
  const bool valid_m1 = (gm1 < M);
  const std::int8_t *gA0 =
      A + static_cast<std::size_t>(valid_m0 ? gm0 : 0) * K + cp_c * 16;
  const std::int8_t *gA1 =
      A + static_cast<std::size_t>(valid_m1 ? gm1 : 0) * K + cp_c * 16;

  const int gn0 = block_n + cp_r0;
  const int gn1 = block_n + cp_r0 + 64;
  const bool valid_n0 = (gn0 < N);
  const bool valid_n1 = (gn1 < N);
  const std::int8_t *gB0 =
      W + static_cast<std::size_t>(valid_n0 ? gn0 : 0) * K + cp_c * 16;
  const std::int8_t *gB1 =
      W + static_cast<std::size_t>(valid_n1 ? gn1 : 0) * K + cp_c * 16;

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    sA[0][cp_r0][cp_sc0] = ldg_128_pred(gA0, valid_m0);
    sA[0][cp_r0 + 64][cp_sc1] = ldg_128_pred(gA1, valid_m1);
    sB[0][cp_r0][cp_sc0] = ldg_128_pred(gB0, valid_n0);
    sB[0][cp_r0 + 64][cp_sc1] = ldg_128_pred(gB1, valid_n1);
  }
  __syncthreads();

  std::int32_t acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

  const int la_r = warp_m * 64 + (lane & 15);
  const int la_c = lane >> 4;
  const int lb_r = warp_n * 32 + (lane & 7) + ((lane >> 4) * 8);
  const int lb_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const bool has_next = (kt + 1 < num_k_tiles);

    auto run_ks = [&](int ks) {
      std::uint32_t a_frag[4][4];
      std::uint32_t b_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int r = la_r + mi * 16;
        ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    &sA[cur][r][swiz64_i8(r, ks * 2 + la_c)]);
      }
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int nr = lb_r + nb * 16;
        ldmatrix_x4(b_frag[nb][0], b_frag[nb][1], b_frag[nb][2], b_frag[nb][3],
                    &sB[cur][nr][swiz64_i8(nr, ks * 2 + lb_c)]);
      }
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int n2 = nb * 2;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          mma_m16n8k32_s8_s32(acc[mi][n2 + 0][0], acc[mi][n2 + 0][1],
                              acc[mi][n2 + 0][2], acc[mi][n2 + 0][3],
                              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2],
                              a_frag[mi][3], b_frag[nb][0], b_frag[nb][1]);
          mma_m16n8k32_s8_s32(acc[mi][n2 + 1][0], acc[mi][n2 + 1][1],
                              acc[mi][n2 + 1][2], acc[mi][n2 + 1][3],
                              a_frag[mi][0], a_frag[mi][1], a_frag[mi][2],
                              a_frag[mi][3], b_frag[nb][2], b_frag[nb][3]);
        }
      }
    };

    run_ks(0);
    // Stage `nxt = cur ^ 1` is guaranteed free after the prior __syncthreads();
    // storing directly into SMEM here avoids holding 16 prefetch regs across
    // run_ks(1) and keeps the kernel strictly <= 128 regs (0 spills).
    if (has_next) {
      const int nxt = cur ^ 1;
      const std::size_t k_off = static_cast<std::size_t>(kt + 1) * BK;
      sA[nxt][cp_r0][cp_sc0] = ldg_128_pred(gA0 + k_off, valid_m0);
      sA[nxt][cp_r0 + 64][cp_sc1] = ldg_128_pred(gA1 + k_off, valid_m1);
      sB[nxt][cp_r0][cp_sc0] = ldg_128_pred(gB0 + k_off, valid_n0);
      sB[nxt][cp_r0 + 64][cp_sc1] = ldg_128_pred(gB1 + k_off, valid_n1);
      asm volatile("" ::: "memory");
    }
    run_ks(1);

    if (has_next) {
      __syncthreads();
    }
  }
  __syncthreads();

  auto *s_ws = reinterpret_cast<float *>(sA);
  auto *s_as = s_ws + BN;
  auto *s_bias = s_as + BM;
  auto *s_gate = s_bias + BN;
  if (tid < BN) {
    const int gn = block_n + tid;
    const bool vn = (gn < N);
    s_ws[tid] = vn ? W_scales[gn] : 0.0F;
    if constexpr (HAS_BIAS) {
      s_bias[tid] = vn ? __bfloat162float(bias[gn]) : 0.0F;
    }
    if constexpr (HAS_RES_GATE) {
      s_gate[tid] = vn ? __bfloat162float(res_gate[gn]) : 0.0F;
    }
  } else if (tid < BN + BM) {
    const int lm = tid - BN;
    const int gm = block_m + lm;
    s_as[lm] = (gm < M) ? A_scales[gm] : 0.0F;
  }
  __syncthreads();

  const int grp = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int lm0 = warp_m * 64 + mi * 16 + grp;
    const int lm1 = lm0 + 8;
    const int gm_0 = block_m + lm0;
    const int gm_1 = block_m + lm1;
    const float as0 = s_as[lm0];
    const float as1 = s_as[lm1];
    __nv_bfloat162 r0[4], r1[4];
    if constexpr (HAS_RESIDUAL) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int gn = block_n + warp_n * 32 + ni * 8 + t * 2;
        if (gn + 1 < N) {
          if (gm_0 < M) {
            r0[ni] = __ldg(reinterpret_cast<const __nv_bfloat162 *>(
                residual + static_cast<std::size_t>(gm_0) * N + gn));
          }
          if (gm_1 < M) {
            r1[ni] = __ldg(reinterpret_cast<const __nv_bfloat162 *>(
                residual + static_cast<std::size_t>(gm_1) * N + gn));
          }
        }
      }
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ln = warp_n * 32 + ni * 8 + t * 2;
      const int gn = block_n + ln;
      if (gn + 1 < N) {
        const float ws0 = s_ws[ln + 0];
        const float ws1 = s_ws[ln + 1];
        if (gm_0 < M) {
          float v0 = __int2float_rn(acc[mi][ni][0]) * (as0 * ws0);
          float v1 = __int2float_rn(acc[mi][ni][1]) * (as0 * ws1);
          if constexpr (HAS_BIAS) {
            v0 += s_bias[ln + 0];
            v1 += s_bias[ln + 1];
          }
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(r0[ni]);
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              Out + static_cast<std::size_t>(gm_0) * N + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (gm_1 < M) {
          float v0 = __int2float_rn(acc[mi][ni][2]) * (as1 * ws0);
          float v1 = __int2float_rn(acc[mi][ni][3]) * (as1 * ws1);
          if constexpr (HAS_BIAS) {
            v0 += s_bias[ln + 0];
            v1 += s_bias[ln + 1];
          }
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(r1[ni]);
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              Out + static_cast<std::size_t>(gm_1) * N + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
__global__ __launch_bounds__(128, 3) void int8_gemm_32x128x64_sm75_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const std::int8_t *__restrict__ W, const float *__restrict__ W_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    __nv_bfloat16 *__restrict__ Out, int M, int N, int K) {
  constexpr int BM = 32;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 2;

  __shared__ alignas(16) uint4 sA[STAGES][BM][4]; // 2 * 2 KiB = 4 KiB
  __shared__ alignas(16) uint4 sB[STAGES][BN][4]; // 2 * 8 KiB = 16 KiB

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int cp_r0 = tid >> 2; // 0..31
  const int cp_c = tid & 3;   // 0..3
  const int gm = block_m + cp_r0;
  const bool valid_m = (gm < M);
  const std::int8_t *gA =
      A + static_cast<std::size_t>(valid_m ? gm : 0) * K + cp_c * 16;

  const std::int8_t *gB[4];
  bool valid_n[4];
  int cp_scB[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = cp_r0 + p * 32;
    const int gn = block_n + r;
    valid_n[p] = (gn < N);
    gB[p] = W + static_cast<std::size_t>(valid_n[p] ? gn : 0) * K + cp_c * 16;
    cp_scB[p] = swiz64_i8(r, cp_c);
  }
  const int cp_scA = swiz64_i8(cp_r0, cp_c);

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    sA[0][cp_r0][cp_scA] = ldg_128_pred(gA, valid_m);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      sB[0][cp_r0 + p * 32][cp_scB[p]] = ldg_128_pred(gB[p], valid_n[p]);
    }
  }
  __syncthreads();

  std::int32_t acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

  const int la_r = lane & 15;
  const int la_c = lane >> 4;
  const int lb_r = warp * 32 + (lane & 7) + ((lane >> 4) * 8);
  const int lb_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const bool has_next = (kt + 1 < num_k_tiles);
    uint4 pa, pb[4];

    auto run_ks = [&](int ks) {
      std::uint32_t a0[4], a1[4];
      std::uint32_t b_frag[2][4];
      ldmatrix_x4(a0[0], a0[1], a0[2], a0[3],
                  &sA[cur][la_r][swiz64_i8(la_r, ks * 2 + la_c)]);
      ldmatrix_x4(a1[0], a1[1], a1[2], a1[3],
                  &sA[cur][la_r + 16][swiz64_i8(la_r + 16, ks * 2 + la_c)]);
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int nr = lb_r + nb * 16;
        ldmatrix_x4(b_frag[nb][0], b_frag[nb][1], b_frag[nb][2], b_frag[nb][3],
                    &sB[cur][nr][swiz64_i8(nr, ks * 2 + lb_c)]);
      }
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const int n2 = nb * 2;
        mma_m16n8k32_s8_s32(acc[0][n2 + 0][0], acc[0][n2 + 0][1],
                            acc[0][n2 + 0][2], acc[0][n2 + 0][3], a0[0], a0[1],
                            a0[2], a0[3], b_frag[nb][0], b_frag[nb][1]);
        mma_m16n8k32_s8_s32(acc[0][n2 + 1][0], acc[0][n2 + 1][1],
                            acc[0][n2 + 1][2], acc[0][n2 + 1][3], a0[0], a0[1],
                            a0[2], a0[3], b_frag[nb][2], b_frag[nb][3]);
        mma_m16n8k32_s8_s32(acc[1][n2 + 0][0], acc[1][n2 + 0][1],
                            acc[1][n2 + 0][2], acc[1][n2 + 0][3], a1[0], a1[1],
                            a1[2], a1[3], b_frag[nb][0], b_frag[nb][1]);
        mma_m16n8k32_s8_s32(acc[1][n2 + 1][0], acc[1][n2 + 1][1],
                            acc[1][n2 + 1][2], acc[1][n2 + 1][3], a1[0], a1[1],
                            a1[2], a1[3], b_frag[nb][2], b_frag[nb][3]);
      }
    };

    run_ks(0);
    if (has_next) {
      const std::size_t k_off = static_cast<std::size_t>(kt + 1) * BK;
      pa = ldg_128_pred(gA + k_off, valid_m);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        pb[p] = ldg_128_pred(gB[p] + k_off, valid_n[p]);
      }
    }
    run_ks(1);

    if (has_next) {
      const int nxt = cur ^ 1;
      sA[nxt][cp_r0][cp_scA] = pa;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        sB[nxt][cp_r0 + p * 32][cp_scB[p]] = pb[p];
      }
      __syncthreads();
    }
  }
  __syncthreads();

  auto *s_ws = reinterpret_cast<float *>(sB);
  auto *s_as = s_ws + BN;
  auto *s_bias = s_as + BM;
  auto *s_gate = s_bias + BN;
  {
    const int gn = block_n + tid;
    const bool vn = (gn < N);
    s_ws[tid] = vn ? W_scales[gn] : 0.0F;
    if constexpr (HAS_BIAS) {
      s_bias[tid] = vn ? __bfloat162float(bias[gn]) : 0.0F;
    }
    if constexpr (HAS_RES_GATE) {
      s_gate[tid] = vn ? __bfloat162float(res_gate[gn]) : 0.0F;
    }
    if (tid < BM) {
      const int gm_s = block_m + tid;
      s_as[tid] = (gm_s < M) ? A_scales[gm_s] : 0.0F;
    }
  }
  __syncthreads();

  const int grp = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int lm0 = mi * 16 + grp;
    const int lm1 = lm0 + 8;
    const int gm_0 = block_m + lm0;
    const int gm_1 = block_m + lm1;
    const float as0 = s_as[lm0];
    const float as1 = s_as[lm1];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ln = warp * 32 + ni * 8 + t * 2;
      const int gn = block_n + ln;
      if (gn + 1 < N) {
        const float ws0 = s_ws[ln + 0];
        const float ws1 = s_ws[ln + 1];
        if (gm_0 < M) {
          float v0 = __int2float_rn(acc[mi][ni][0]) * (as0 * ws0);
          float v1 = __int2float_rn(acc[mi][ni][1]) * (as0 * ws1);
          if constexpr (HAS_BIAS) {
            v0 += s_bias[ln + 0];
            v1 += s_bias[ln + 1];
          }
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162 *>(
                    residual + static_cast<std::size_t>(gm_0) * N + gn));
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              Out + static_cast<std::size_t>(gm_0) * N + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (gm_1 < M) {
          float v0 = __int2float_rn(acc[mi][ni][2]) * (as1 * ws0);
          float v1 = __int2float_rn(acc[mi][ni][3]) * (as1 * ws1);
          if constexpr (HAS_BIAS) {
            v0 += s_bias[ln + 0];
            v1 += s_bias[ln + 1];
          }
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162 *>(
                    residual + static_cast<std::size_t>(gm_1) * N + gn));
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(
              Out + static_cast<std::size_t>(gm_1) * N + gn) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
void dispatch_int8_gemm_sm75(cudaStream_t stream, const std::int8_t *a_i8,
                             const float *a_scales, const std::int8_t *w_i8,
                             const float *w_scales, const __nv_bfloat16 *bias,
                             const __nv_bfloat16 *residual,
                             const __nv_bfloat16 *res_gate,
                             __nv_bfloat16 *out_bf16, int m, int n, int k) {
  if (m >= 96 && (n & 127) == 0) {
    constexpr auto fn =
        int8_gemm_128x128x64_sm75_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE>;
    ensure_sm75_max_shared<fn>();
    const int num_m = (m + 127) / 128;
    const int num_n = n / 128;
    fn<<<num_m * num_n, 256, 0, stream>>>(a_i8, a_scales, w_i8, w_scales, bias,
                                          residual, res_gate, out_bf16, m, n,
                                          k);
    check_cuda(cudaPeekAtLastError(),
               "Launch int8_gemm_128x128x64_sm75_kernel");
  } else {
    constexpr auto fn =
        int8_gemm_32x128x64_sm75_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE>;
    ensure_sm75_max_shared<fn>();
    const dim3 grid(static_cast<unsigned>((n + 127) / 128),
                    static_cast<unsigned>((m + 31) / 32));
    fn<<<grid, 128, 0, stream>>>(a_i8, a_scales, w_i8, w_scales, bias, residual,
                                 res_gate, out_bf16, m, n, k);
    check_cuda(cudaPeekAtLastError(), "Launch int8_gemm_32x128x64_sm75_kernel");
  }
}

// ============================================================================
// 3. SM75 BF16-Storage Linear GEMM via FP16 Tensor Cores (m16n8k8, FP32 acc)
//    On-the-fly BF16 -> FP16 during LDG->SMEM staging: zero extra HBM memory,
//    zero extra HBM round-trips, 100% CUDA Graph compatible.
//    - Large-M (M >= 64, K%32==0, N%16==0): BM=128, BN=128, BK=32 (32 KiB, 2 CTAs/SM)
//    - Small-M (2 <= M < 64, K%32==0, N%16==0): BM=16, BN=64, BK=32 (10 KiB)
//    - M == 1 (GEMV) or unaligned: warp-parallel exact FP32 dot product
// ============================================================================
template <bool HAS_BIAS, bool ACCUMULATE>
__global__ __launch_bounds__(256, 2) void bf16_linear_128x128x32_sm75_kernel(
    const __nv_bfloat16 *__restrict__ X, const __nv_bfloat16 *__restrict__ W,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ Y,
    int M, int K, int N) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 32;
  constexpr int STAGES = 2;
  constexpr int WM_TILES = 2; // 4 M-warps x 2 N-warps -> 32x64 per warp
  constexpr int WN_TILES = 8;
  constexpr int SWIZZLE_M = 8;
  constexpr std::uint32_t STAGE_BYTES = BM * BK * sizeof(__half); // 8192 B
  constexpr std::uint32_t HALF_STAGE_BYTES = 64 * BK * sizeof(__half);

  alignas(16) __shared__ __half sA[STAGES][BM][BK]; // 16 KiB
  alignas(16) __shared__ __half sB[STAGES][BN][BK]; // 16 KiB

  const int tiles_m = (M + BM - 1) >> 7;
  const int tiles_n = (N + BN - 1) >> 7;
  const int linear = static_cast<int>(blockIdx.x);
  const int group_size = SWIZZLE_M * tiles_n;
  const int group_id = linear / group_size;
  const int first_m = group_id * SWIZZLE_M;
  const int group_m = min(tiles_m - first_m, SWIZZLE_M);
  const int in_group = linear - group_id * group_size;
  const int m_block = (first_m + (in_group % group_m)) << 7;
  const int n_block = (in_group / group_m) << 7;

  const int tid = static_cast<int>(threadIdx.x);
  const int ld_r0 = tid >> 2;
  const int ld_c4 = tid & 3;
  const int ld_swiz_col = swizzle_k32(ld_r0, ld_c4) * 8;
  const int ld_c_off = ld_c4 * 8;

  const int gm0 = m_block + ld_r0;
  const int gm1 = gm0 + 64;
  const bool vm0 = (gm0 < M);
  const bool vm1 = (gm1 < M);
  const __nv_bfloat16 *gA0 =
      X + static_cast<std::size_t>(vm0 ? gm0 : 0) * K + ld_c_off;
  const __nv_bfloat16 *gA1 =
      X + static_cast<std::size_t>(vm1 ? gm1 : 0) * K + ld_c_off;

  const int gn0 = n_block + ld_r0;
  const int gn1 = gn0 + 64;
  const bool vn0 = (gn0 < N);
  const bool vn1 = (gn1 < N);
  const __nv_bfloat16 *gB0 =
      W + static_cast<std::size_t>(vn0 ? gn0 : 0) * K + ld_c_off;
  const __nv_bfloat16 *gB1 =
      W + static_cast<std::size_t>(vn1 ? gn1 : 0) * K + ld_c_off;

  const std::uint32_t sA_ld_base = smem_addr_u32(&sA[0][ld_r0][ld_swiz_col]);
  const std::uint32_t sB_ld_base = smem_addr_u32(&sB[0][ld_r0][ld_swiz_col]);

  const int num_k_tiles = K >> 5;
  {
    const uint4 ra0 = bf16x8_to_f16x8_sat(ldg_128_pred(gA0, vm0));
    const uint4 ra1 = bf16x8_to_f16x8_sat(ldg_128_pred(gA1, vm1));
    const uint4 rb0 = bf16x8_to_f16x8_sat(ldg_128_pred(gB0, vn0));
    const uint4 rb1 = bf16x8_to_f16x8_sat(ldg_128_pred(gB1, vn1));
    sts_128_addr(sA_ld_base, ra0);
    sts_128_addr(sA_ld_base + HALF_STAGE_BYTES, ra1);
    sts_128_addr(sB_ld_base, rb0);
    sts_128_addr(sB_ld_base + HALF_STAGE_BYTES, rb1);
  }
  __syncthreads();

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
  const int a_row_base = warp_m * 32 + (ldm_mat & 1) * 8 + ldm_row;
  const int b_row_base = warp_n * 64 + (ldm_mat >> 1) * 8 + ldm_row;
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

  std::uint32_t st_cur = 0U;

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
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
          mma_m16n8k16_f16_f32(acc[m][n2][0], acc[m][n2][1], acc[m][n2][2],
                               acc[m][n2][3], a_frag[m][0], a_frag[m][1],
                               a_frag[m][2], a_frag[m][3], b_buf[cur_b][0],
                               b_buf[cur_b][1]);
          mma_m16n8k16_f16_f32(acc[m][n2 + 1][0], acc[m][n2 + 1][1],
                               acc[m][n2 + 1][2], acc[m][n2 + 1][3],
                               a_frag[m][0], a_frag[m][1], a_frag[m][2],
                               a_frag[m][3], b_buf[cur_b][2], b_buf[cur_b][3]);
        }
      }
    };

    run_kk(sA_ldm0 + st_cur, sB_ldm0 + st_cur);
    const bool has_next = (kt + 1 < num_k_tiles);
    if (has_next) {
      const std::size_t k_off = static_cast<std::size_t>(kt + 1) * BK;
      const std::uint32_t st_nxt = st_cur ^ STAGE_BYTES;
      sts_128_addr(sA_ld_base + st_nxt,
                   bf16x8_to_f16x8_sat(ldg_128_pred(gA0 + k_off, vm0)));
      sts_128_addr(sA_ld_base + HALF_STAGE_BYTES + st_nxt,
                   bf16x8_to_f16x8_sat(ldg_128_pred(gA1 + k_off, vm1)));
      sts_128_addr(sB_ld_base + st_nxt,
                   bf16x8_to_f16x8_sat(ldg_128_pred(gB0 + k_off, vn0)));
      sts_128_addr(sB_ld_base + HALF_STAGE_BYTES + st_nxt,
                   bf16x8_to_f16x8_sat(ldg_128_pred(gB1 + k_off, vn1)));
      asm volatile("" ::: "memory");
    }
    run_kk(sA_ldm1 + st_cur, sB_ldm1 + st_cur);

    if (has_next) {
      st_cur ^= STAGE_BYTES;
      __syncthreads();
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const int wm_base = m_block + warp_m * 32;
  const int wn_base = n_block + warp_n * 64;
#pragma unroll
  for (int m = 0; m < WM_TILES; ++m) {
    const int row0 = wm_base + m * 16 + group;
    const int row1 = row0 + 8;
#pragma unroll
    for (int n = 0; n < WN_TILES; ++n) {
      const int col0 = wn_base + n * 8 + lane_in_group * 2;
      if (col0 >= N) {
        continue;
      }
      const float b0 = HAS_BIAS ? __bfloat162float(bias[col0]) : 0.0F;
      const float b1 = HAS_BIAS ? __bfloat162float(bias[col0 + 1]) : 0.0F;
      if (row0 < M) {
        float v0 = acc[m][n][0] + b0;
        float v1 = acc[m][n][1] + b1;
        auto *dst = reinterpret_cast<__nv_bfloat162 *>(
            Y + static_cast<std::size_t>(row0) * N + col0);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst);
          v0 += prev.x;
          v1 += prev.y;
        }
        *dst = __floats2bfloat162_rn(v0, v1);
      }
      if (row1 < M) {
        float v2 = acc[m][n][2] + b0;
        float v3 = acc[m][n][3] + b1;
        auto *dst = reinterpret_cast<__nv_bfloat162 *>(
            Y + static_cast<std::size_t>(row1) * N + col0);
        if constexpr (ACCUMULATE) {
          const float2 prev = __bfloat1622float2(*dst);
          v2 += prev.x;
          v3 += prev.y;
        }
        *dst = __floats2bfloat162_rn(v2, v3);
      }
    }
  }
}

template <bool HAS_BIAS, bool ACCUMULATE>
__global__ __launch_bounds__(128, 4) void bf16_linear_16x64x32_sm75_kernel(
    const __nv_bfloat16 *__restrict__ X, const __nv_bfloat16 *__restrict__ W,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ Y,
    int M, int K, int N) {
  constexpr int BM = 16;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int STAGES = 2;

  alignas(16) __shared__ __half sA[STAGES][BM][BK]; // 2 KiB
  alignas(16) __shared__ __half sB[STAGES][BN][BK]; // 8 KiB (total 10 KiB)

  const int m_block = static_cast<int>(blockIdx.y) * BM;
  const int n_block = static_cast<int>(blockIdx.x) * BN;

  const int tid = static_cast<int>(threadIdx.x); // 0..127 (4 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // sA: 16 rows x 4 uint4 = 64 loads -> tid < 64 loads 1 each.
  const int a_r = tid >> 2;
  const int a_c = tid & 3;
  const int a_swiz = swizzle_k32(a_r, a_c) * 8;
  const bool va = (tid < 64) && ((m_block + a_r) < M);
  const __nv_bfloat16 *gA =
      X + static_cast<std::size_t>(va ? (m_block + a_r) : 0) * K + a_c * 8;

  // sB: 64 rows x 4 uint4 = 256 loads -> 2 loads/thread (row b_r, b_r + 32).
  const int b_r0 = tid >> 2; // 0..31
  const int b_c = tid & 3;
  const int b_swiz0 = swizzle_k32(b_r0, b_c) * 8;
  const int b_swiz1 = swizzle_k32(b_r0 + 32, b_c) * 8;
  const bool vb0 = (n_block + b_r0) < N;
  const bool vb1 = (n_block + b_r0 + 32) < N;
  const __nv_bfloat16 *gB0 =
      W + static_cast<std::size_t>(vb0 ? (n_block + b_r0) : 0) * K + b_c * 8;
  const __nv_bfloat16 *gB1 =
      W + static_cast<std::size_t>(vb1 ? (n_block + b_r0 + 32) : 0) * K +
      b_c * 8;

  const int num_k_tiles = K >> 5;
  if (tid < 64) {
    *reinterpret_cast<uint4 *>(&sA[0][a_r][a_swiz]) =
        bf16x8_to_f16x8_sat(ldg_128_pred(gA, va));
  }
  *reinterpret_cast<uint4 *>(&sB[0][b_r0][b_swiz0]) =
      bf16x8_to_f16x8_sat(ldg_128_pred(gB0, vb0));
  *reinterpret_cast<uint4 *>(&sB[0][b_r0 + 32][b_swiz1]) =
      bf16x8_to_f16x8_sat(ldg_128_pred(gB1, vb1));
  __syncthreads();

  float acc[2][4] = {{0.0F, 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};

  const int ldm_mat = lane >> 3;
  const int ldm_row = lane & 7;
  const int a_row_base = (ldm_mat & 1) * 8 + ldm_row;
  const int b_row_base = warp * 16 + (ldm_mat >> 1) * 8 + ldm_row;
  const int a_swiz_base = (ldm_mat >> 1) ^ ((ldm_row >> 1) & 3);
  const int b_swiz_base = (ldm_mat & 1) ^ ((ldm_row >> 1) & 3);

#pragma unroll 1
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int cur = kt & 1;
    const bool has_next = (kt + 1 < num_k_tiles);

    auto run_kk = [&](int kk_xor) {
      std::uint32_t af[4], bf[4];
      ldmatrix_x4(af[0], af[1], af[2], af[3],
                  &sA[cur][a_row_base][(a_swiz_base ^ kk_xor) * 8]);
      ldmatrix_x4(bf[0], bf[1], bf[2], bf[3],
                  &sB[cur][b_row_base][(b_swiz_base ^ kk_xor) * 8]);
      mma_m16n8k16_f16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], af[0],
                           af[1], af[2], af[3], bf[0], bf[1]);
      mma_m16n8k16_f16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], af[0],
                           af[1], af[2], af[3], bf[2], bf[3]);
    };

    run_kk(0);
    uint4 ra = make_uint4(0U, 0U, 0U, 0U), rb0, rb1;
    if (has_next) {
      const std::size_t k_off = static_cast<std::size_t>(kt + 1) * BK;
      if (tid < 64) {
        ra = ldg_128_pred(gA + k_off, va);
      }
      rb0 = ldg_128_pred(gB0 + k_off, vb0);
      rb1 = ldg_128_pred(gB1 + k_off, vb1);
    }
    run_kk(2);

    if (has_next) {
      const int nxt = cur ^ 1;
      if (tid < 64) {
        *reinterpret_cast<uint4 *>(&sA[nxt][a_r][a_swiz]) =
            bf16x8_to_f16x8_sat(ra);
      }
      *reinterpret_cast<uint4 *>(&sB[nxt][b_r0][b_swiz0]) =
          bf16x8_to_f16x8_sat(rb0);
      *reinterpret_cast<uint4 *>(&sB[nxt][b_r0 + 32][b_swiz1]) =
          bf16x8_to_f16x8_sat(rb1);
      __syncthreads();
    }
  }

  const int group = lane >> 2;
  const int lane_in_group = lane & 3;
  const int row0 = m_block + group;
  const int row1 = row0 + 8;
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const int col0 = n_block + warp * 16 + n * 8 + lane_in_group * 2;
    if (col0 >= N) {
      continue;
    }
    const float b0 = HAS_BIAS ? __bfloat162float(bias[col0]) : 0.0F;
    const float b1 = HAS_BIAS ? __bfloat162float(bias[col0 + 1]) : 0.0F;
    if (row0 < M) {
      float v0 = acc[n][0] + b0;
      float v1 = acc[n][1] + b1;
      auto *dst = reinterpret_cast<__nv_bfloat162 *>(
          Y + static_cast<std::size_t>(row0) * N + col0);
      if constexpr (ACCUMULATE) {
        const float2 prev = __bfloat1622float2(*dst);
        v0 += prev.x;
        v1 += prev.y;
      }
      *dst = __floats2bfloat162_rn(v0, v1);
    }
    if (row1 < M) {
      float v2 = acc[n][2] + b0;
      float v3 = acc[n][3] + b1;
      auto *dst = reinterpret_cast<__nv_bfloat162 *>(
          Y + static_cast<std::size_t>(row1) * N + col0);
      if constexpr (ACCUMULATE) {
        const float2 prev = __bfloat1622float2(*dst);
        v2 += prev.x;
        v3 += prev.y;
      }
      *dst = __floats2bfloat162_rn(v2, v3);
    }
  }
}

// Warp-parallel FP32 dot product for M == 1 (GEMV: timestep/AdaLN MLPs) or
// unaligned K/N shapes. 8 warps per block, 1 warp per output element (row, col).
template <bool HAS_BIAS, bool ACCUMULATE>
__global__ void bf16_linear_gemv_sm75_kernel(
    const __nv_bfloat16 *__restrict__ X, const __nv_bfloat16 *__restrict__ W,
    const __nv_bfloat16 *__restrict__ bias, __nv_bfloat16 *__restrict__ Y,
    int M, int K, int N) {
  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int col = static_cast<int>(blockIdx.x) * 8 + warp_in_block;
  const int row = static_cast<int>(blockIdx.y);
  if (row >= M || col >= N) {
    return;
  }

  const __nv_bfloat16 *x_row = X + static_cast<std::size_t>(row) * K;
  const __nv_bfloat16 *w_row = W + static_cast<std::size_t>(col) * K;

  float sum = 0.0F;
  if ((K & 7) == 0) {
    const int k8 = K >> 3;
    const auto *xv = reinterpret_cast<const uint4 *>(x_row);
    const auto *wv = reinterpret_cast<const uint4 *>(w_row);
    for (int i = lane; i < k8; i += 32) {
      const uint4 a = __ldg(xv + i);
      const uint4 b = __ldg(wv + i);
      const float2 a0 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.x));
      const float2 b0 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.x));
      const float2 a1 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.y));
      const float2 b1 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.y));
      const float2 a2 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.z));
      const float2 b2 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.z));
      const float2 a3 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&a.w));
      const float2 b3 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&b.w));
      sum = __fmaf_rn(a0.x, b0.x, sum);
      sum = __fmaf_rn(a0.y, b0.y, sum);
      sum = __fmaf_rn(a1.x, b1.x, sum);
      sum = __fmaf_rn(a1.y, b1.y, sum);
      sum = __fmaf_rn(a2.x, b2.x, sum);
      sum = __fmaf_rn(a2.y, b2.y, sum);
      sum = __fmaf_rn(a3.x, b3.x, sum);
      sum = __fmaf_rn(a3.y, b3.y, sum);
    }
  } else {
    for (int i = lane; i < K; i += 32) {
      sum = __fmaf_rn(__bfloat162float(x_row[i]), __bfloat162float(w_row[i]),
                      sum);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFFU, sum, off);
  }
  if (lane == 0) {
    if constexpr (HAS_BIAS) {
      sum += __bfloat162float(bias[col]);
    }
    const std::size_t out_idx = static_cast<std::size_t>(row) * N + col;
    if constexpr (ACCUMULATE) {
      sum += __bfloat162float(Y[out_idx]);
    }
    Y[out_idx] = __float2bfloat16(sum);
  }
}

template <bool HAS_BIAS, bool ACCUMULATE>
void launch_bf16_linear_sm75(cudaStream_t stream, const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weights,
                             const __nv_bfloat16 *bias, __nv_bfloat16 *output,
                             int rows, int in_features, int out_features) {
  if (rows >= 64 && (in_features & 31) == 0 && (out_features & 15) == 0) {
    constexpr auto fn =
        bf16_linear_128x128x32_sm75_kernel<HAS_BIAS, ACCUMULATE>;
    ensure_sm75_max_shared<fn>();
    const int grid = ((rows + 127) / 128) * ((out_features + 127) / 128);
    fn<<<grid, 256, 0, stream>>>(input, weights, bias, output, rows,
                                 in_features, out_features);
    check_cuda(cudaPeekAtLastError(),
               "Launch bf16_linear_128x128x32_sm75_kernel");
  } else if (rows >= 2 && (in_features & 31) == 0 && (out_features & 15) == 0) {
    constexpr auto fn = bf16_linear_16x64x32_sm75_kernel<HAS_BIAS, ACCUMULATE>;
    const dim3 grid(static_cast<unsigned>((out_features + 63) / 64),
                    static_cast<unsigned>((rows + 15) / 16));
    fn<<<grid, 128, 0, stream>>>(input, weights, bias, output, rows,
                                 in_features, out_features);
    check_cuda(cudaPeekAtLastError(),
               "Launch bf16_linear_16x64x32_sm75_kernel");
  } else {
    constexpr auto fn = bf16_linear_gemv_sm75_kernel<HAS_BIAS, ACCUMULATE>;
    const dim3 grid(static_cast<unsigned>((out_features + 7) / 8),
                    static_cast<unsigned>(rows));
    fn<<<grid, 256, 0, stream>>>(input, weights, bias, output, rows,
                                 in_features, out_features);
    check_cuda(cudaPeekAtLastError(), "Launch bf16_linear_gemv_sm75_kernel");
  }
}

} // namespace
} // namespace sm75

// ============================================================================
// Arch Dispatch Template Specializations for GpuArch::SM75
// ============================================================================

template <typename HalfT>
void launch_conv2d_3x3_sm75(cudaStream_t stream, const HalfT *input,
                            const HalfT *weight_ohwi, const HalfT *bias,
                            const HalfT *residual, HalfT *output, int in_height,
                            int in_width, int in_channels, int out_channels,
                            int stride) {
  const int out_h = (stride == 2) ? (in_height >> 1) : in_height;
  const int out_w = (stride == 2) ? (in_width >> 1) : in_width;
  const int m_total = out_h * out_w;
  const int tiles_m = (m_total + 127) / 128;
  const bool use_bn96 = ((out_channels % 128) != 0) &&
                        (((out_channels % 96) == 0) || (out_channels <= 96));

  if (stride == 2) {
    if (use_bn96) {
      const int grid = tiles_m * ((out_channels + 95) / 96);
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, false, 2, 96>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    } else {
      const int grid = tiles_m * ((out_channels + 127) / 128);
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, false, 2, 128>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    }
    check_cuda(cudaPeekAtLastError(),
               "Launch conv2d_3x3_implicit_gemm_sm75_kernel(stride2)");
    return;
  }

  if (use_bn96) {
    const int grid = tiles_m * ((out_channels + 95) / 96);
    if (residual != nullptr) {
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, true, 1, 96>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, residual, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    } else {
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, false, 1, 96>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    }
  } else {
    const int grid = tiles_m * ((out_channels + 127) / 128);
    if (residual != nullptr) {
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, true, 1, 128>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, residual, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    } else {
      constexpr auto fn =
          sm75::conv2d_3x3_implicit_gemm_sm75_kernel<HalfT, false, 1, 128>;
      sm75::ensure_sm75_max_shared<fn>();
      fn<<<grid, 256, 0, stream>>>(input, weight_ohwi, bias, nullptr, output,
                                   in_height, in_width, in_channels,
                                   out_channels);
    }
  }
  check_cuda(cudaPeekAtLastError(),
             "Launch conv2d_3x3_implicit_gemm_sm75_kernel");
}

template <>
void conv2d_3x3_implicit_gemm_fallback_arch<GpuArch::SM75, __half>(
    cudaStream_t stream, const __half *input, const __half *weight_ohwi,
    const __half *bias, const __half *residual, __half *output, int in_height,
    int in_width, int in_channels, int out_channels, int stride) {
  launch_conv2d_3x3_sm75(stream, input, weight_ohwi, bias, residual, output,
                         in_height, in_width, in_channels, out_channels,
                         stride);
}

template <>
void conv2d_3x3_implicit_gemm_fallback_arch<GpuArch::SM75, __nv_bfloat16>(
    cudaStream_t stream, const __nv_bfloat16 *input,
    const __nv_bfloat16 *weight_ohwi, const __nv_bfloat16 *bias,
    const __nv_bfloat16 *residual, __nv_bfloat16 *output, int in_height,
    int in_width, int in_channels, int out_channels, int stride) {
  launch_conv2d_3x3_sm75(stream, input, weight_ohwi, bias, residual, output,
                         in_height, in_width, in_channels, out_channels,
                         stride);
}

template <>
void int8_gemm_fallback_arch<GpuArch::SM75>(
    cudaStream_t stream, const std::int8_t *a_i8, const float *a_scales,
    const std::int8_t *w_i8, const float *w_scales, const __nv_bfloat16 *bias,
    const __nv_bfloat16 *residual, const __nv_bfloat16 *res_gate,
    __nv_bfloat16 *out_bf16, int m, int n, int k) {
  const bool has_bias = (bias != nullptr);
  const bool has_res = (residual != nullptr);
  const bool has_gate = has_res && (res_gate != nullptr);
  if (!has_bias && !has_res) {
    sm75::dispatch_int8_gemm_sm75<false, false, false>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  } else if (has_bias && !has_res) {
    sm75::dispatch_int8_gemm_sm75<true, false, false>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  } else if (!has_bias && has_res && !has_gate) {
    sm75::dispatch_int8_gemm_sm75<false, true, false>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  } else if (!has_bias && has_res && has_gate) {
    sm75::dispatch_int8_gemm_sm75<false, true, true>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  } else if (has_bias && has_res && !has_gate) {
    sm75::dispatch_int8_gemm_sm75<true, true, false>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  } else {
    sm75::dispatch_int8_gemm_sm75<true, true, true>(
        stream, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
        out_bf16, m, n, k);
  }
}

template <>
void bf16_linear_fallback_arch<GpuArch::SM75>(
    cudaStream_t stream, const __nv_bfloat16 *input,
    const __nv_bfloat16 *weights, const __nv_bfloat16 *bias,
    __nv_bfloat16 *output, int rows, int in_features, int out_features,
    bool accumulate) {
  const bool has_bias = (bias != nullptr);
  if (!has_bias && !accumulate) {
    sm75::launch_bf16_linear_sm75<false, false>(stream, input, weights, bias,
                                                output, rows, in_features,
                                                out_features);
  } else if (has_bias && !accumulate) {
    sm75::launch_bf16_linear_sm75<true, false>(stream, input, weights, bias,
                                               output, rows, in_features,
                                               out_features);
  } else if (!has_bias && accumulate) {
    sm75::launch_bf16_linear_sm75<false, true>(stream, input, weights, bias,
                                               output, rows, in_features,
                                               out_features);
  } else {
    sm75::launch_bf16_linear_sm75<true, true>(stream, input, weights, bias,
                                              output, rows, in_features,
                                              out_features);
  }
}

} // namespace mdit::gpu
