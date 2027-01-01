#include "cuda/quant/int8_convrot.hpp"
#include "cuda/arch/sm80/mma.cuh"
#include "cuda/autotune.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mdit::gpu {
namespace {

__device__ __forceinline__ int swiz64_i8(int row, int chunk16) {
  return chunk16 ^ ((row >> 1) & 3);
}

template <auto KernelFn> void ensure_max_shared_int8() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for INT8 GEMM SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure max shared memory carveout for INT8 GEMM");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

template <auto KernelFn, int SMEM_BYTES> void ensure_dynamic_shared_int8() {
  static std::atomic<int> configured_mask{0};
  int device = 0;
  check_cuda(cudaGetDevice(&device), "Query CUDA device for INT8 GEMM SMEM");
  const int bit = 1 << device;
  if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0) {
    return;
  }
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                 SMEM_BYTES),
             "Configure dynamic shared memory for INT8 GEMM");
  check_cuda(cudaFuncSetAttribute(
                 KernelFn, cudaFuncAttributePreferredSharedMemoryCarveout,
                 cudaSharedmemCarveoutMaxShared),
             "Configure max shared memory carveout for INT8 GEMM");
  configured_mask.fetch_or(bit, std::memory_order_relaxed);
}

// ============================================================================
// Regular Hadamard H_256 = (H_4 \otimes H_4 \otimes H_4 \otimes H_4) / 16
// where H_4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] (symmetric, H^2=I).
// Pure-register warp-shuffle transform on contiguous layout:
//   Thread `lane` (0..31) holds `v[0..7] = grp[lane*8 + 0..7]`.
//   - Stage 0 (stride 1):  in-register H_4 on (v0..3) and (v4..7) [0 shuffles]
//   - Stage 1 (stride 4):  in-register H_2 + 1 shfl_xor(1)        [1 shuffle/elem]
//   - Stage 2 (stride 16): h4_warp_step(s=2)                      [2 shuffles/elem]
//   - Stage 3 (stride 64): h4_warp_step(s=8) * 0.0625F            [2 shuffles/elem]
// Zero shared memory traffic, zero bank conflicts, 100% coalesced uint4/uint2 I/O.
// ============================================================================
__device__ __forceinline__ void h4_butterfly(float &a0, float &a1, float &a2,
                                             float &a3) {
  const float s = (a0 + a1) + (a2 + a3);
  const float y0 = __fmaf_rn(-2.0F, a3, s);
  const float y1 = __fmaf_rn(-2.0F, a2, s);
  const float y2 = __fmaf_rn(-2.0F, a1, s);
  const float y3 = __fmaf_rn(-2.0F, a0, s);
  a0 = y0;
  a1 = y1;
  a2 = y2;
  a3 = y3;
}

__device__ __forceinline__ float h4_warp_step(float x, int s) {
  const float xs = __shfl_xor_sync(0xFFFFFFFFU, x, s);
  const float p = x + xs;
  const float m = x - xs;
  const float m2 = __shfl_xor_sync(0xFFFFFFFFU, m, s << 1);
  return p + m2;
}

__device__ __forceinline__ float convrot256_regs_inplace(float v[8]) {
  // Stage 0: stride 1 (bits 0, 1 local in registers)
  h4_butterfly(v[0], v[1], v[2], v[3]);
  h4_butterfly(v[4], v[5], v[6], v[7]);

  // Stage 1: stride 4 (bit 2 local v[j] vs v[j+4]; bit 3 across lane ^ 1)
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = v[j];
    const float b = v[j + 4];
    const float p = a + b;
    const float m_a = a - b;
    const float m_b = -m_a;
    const float m_a_other = __shfl_xor_sync(0xFFFFFFFFU, m_a, 1);
    const float m_b_other = __shfl_xor_sync(0xFFFFFFFFU, m_b, 1);
    v[j] = p + m_a_other;
    v[j + 4] = p + m_b_other;
  }

  // Stage 2: stride 16 (s = 2, 2s = 4); Stage 3: stride 64 (s = 8, 2s = 16) + 1/16
  float amax = 0.0F;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float x = h4_warp_step(v[j], 2);
    x = h4_warp_step(x, 8) * 0.0625F;
    v[j] = x;
    amax = fmaxf(amax, fabsf(x));
  }
  return amax;
}

__device__ __forceinline__ float convrot256_warp_inplace(float *grp, int lane) {
  float v[8];
  const float4 lo = reinterpret_cast<const float4 *>(grp)[lane * 2 + 0];
  const float4 hi = reinterpret_cast<const float4 *>(grp)[lane * 2 + 1];
  v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
  v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
  const float amax = convrot256_regs_inplace(v);
  reinterpret_cast<float4 *>(grp)[lane * 2 + 0] =
      make_float4(v[0], v[1], v[2], v[3]);
  reinterpret_cast<float4 *>(grp)[lane * 2 + 1] =
      make_float4(v[4], v[5], v[6], v[7]);
  __syncwarp();
  return amax;
}

__device__ __forceinline__ std::uint32_t pack_s8x4_clamp(float a, float b,
                                                         float c, float d) {
  const int ia = max(-128, min(127, __float2int_rn(a)));
  const int ib = max(-128, min(127, __float2int_rn(b)));
  const int ic = max(-128, min(127, __float2int_rn(c)));
  const int id = max(-128, min(127, __float2int_rn(d)));
  return (static_cast<std::uint32_t>(ia) & 0xFFU) |
         ((static_cast<std::uint32_t>(ib) & 0xFFU) << 8) |
         ((static_cast<std::uint32_t>(ic) & 0xFFU) << 16) |
         ((static_cast<std::uint32_t>(id) & 0xFFU) << 24);
}

enum class ConvRotPreOp : int {
  NONE = 0,
  RMSNORM_ADALN = 1,
  SITU_CONCAT = 2,
  RMSNORM_ADD1 = 3,
  SWIGLU_SPLIT = 4,
  RMSNORM_WEIGHTED = 5,
  SWIGLU_CONCAT = 6,
  SWIGLU_BF16_CONCAT = 7,
};

// Generic 1-CTA-per-row fused PreOp + ConvRot256 + row-wise INT8 quantizer.
// Dynamic SMEM holds `s_row[cols]` (up to 48 KiB for cols=12288).
template <ConvRotPreOp PREOP>
__global__ void fused_convrot256_quant_i8_kernel(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ x2,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, std::int8_t *__restrict__ out,
    float *__restrict__ row_scales, int rows, int cols, float eps) {
  extern __shared__ float s_row[];
  __shared__ float s_warp_red[8];
  __shared__ float s_inv_rms;
  __shared__ float s_inv_scale;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x); // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  std::int8_t *out_row = out + static_cast<std::size_t>(row) * cols;
  if (row >= rows) {
    // Zero-fill padded tail rows cleanly in the same launch.
    const int cols_v16 = cols >> 4;
    auto *dst_v16 = reinterpret_cast<uint4 *>(out_row);
    for (int i = tid; i < cols_v16; i += 256) {
      dst_v16[i] = make_uint4(0U, 0U, 0U, 0U);
    }
    if (tid == 0) {
      row_scales[row] = 0.0F;
    }
    return;
  }

  // Step 1: Load row into s_row[0..cols-1] with fused PreOp.
  if constexpr (PREOP == ConvRotPreOp::NONE) {
    const auto *src =
        reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(row) * cols);
    const int cols_v8 = cols >> 3;
    for (int i = tid; i < cols_v8; i += 256) {
      const uint4 raw = src[i];
      const float2 f0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
      const float2 f1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
      const float2 f2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
      const float2 f3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
      const int c0 = i << 3;
      s_row[c0 + 0] = f0.x;
      s_row[c0 + 1] = f0.y;
      s_row[c0 + 2] = f1.x;
      s_row[c0 + 3] = f1.y;
      s_row[c0 + 4] = f2.x;
      s_row[c0 + 5] = f2.y;
      s_row[c0 + 6] = f3.x;
      s_row[c0 + 7] = f3.y;
    }
  } else if constexpr (PREOP == ConvRotPreOp::RMSNORM_ADALN ||
                       PREOP == ConvRotPreOp::RMSNORM_ADD1 ||
                       PREOP == ConvRotPreOp::RMSNORM_WEIGHTED) {
    const auto *src =
        reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(row) * cols);
    const int cols_v8 = cols >> 3;
    float sq = 0.0F;
    for (int i = tid; i < cols_v8; i += 256) {
      const uint4 raw = src[i];
      const float2 f0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
      const float2 f1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
      const float2 f2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
      const float2 f3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
      sq = __fmaf_rn(f0.x, f0.x,
                     __fmaf_rn(f0.y, f0.y,
                               __fmaf_rn(f1.x, f1.x,
                                         __fmaf_rn(f1.y, f1.y, sq))));
      sq = __fmaf_rn(f2.x, f2.x,
                     __fmaf_rn(f2.y, f2.y,
                               __fmaf_rn(f3.x, f3.x,
                                         __fmaf_rn(f3.y, f3.y, sq))));
      const int c0 = i << 3;
      s_row[c0 + 0] = f0.x;
      s_row[c0 + 1] = f0.y;
      s_row[c0 + 2] = f1.x;
      s_row[c0 + 3] = f1.y;
      s_row[c0 + 4] = f2.x;
      s_row[c0 + 5] = f2.y;
      s_row[c0 + 6] = f3.x;
      s_row[c0 + 7] = f3.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    if (lane == 0) {
      s_warp_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
      float total = 0.0F;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        total += s_warp_red[w];
      }
      s_inv_rms = rsqrtf(total / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;
    for (int c = tid; c < cols; c += 256) {
      float v = s_row[c] * inv_rms;
      if constexpr (PREOP == ConvRotPreOp::RMSNORM_ADD1) {
        v *= (1.0F + __bfloat162float(norm_w[c]));
      } else if constexpr (PREOP == ConvRotPreOp::RMSNORM_WEIGHTED) {
        v *= __bfloat162float(norm_w[c]);
      } else {
        const float nw = __bfloat162float(norm_w[c]);
        const float sc = __bfloat162float(mod_scale[c]);
        const float sh = __bfloat162float(mod_shift[c]);
        v = __fmaf_rn(v * nw, 1.0F + sc, sh);
      }
      s_row[c] = v;
    }
  } else if constexpr (PREOP == ConvRotPreOp::SITU_CONCAT) {
    // x has shape [rows, 2 * cols]: first half [0..cols-1] = hidden,
    // second half [cols..2*cols-1] = gate.
    const __nv_bfloat16 *row_ptr =
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) * 2U;
    const auto *h_src = reinterpret_cast<const uint4 *>(row_ptr);
    const auto *g_src = reinterpret_cast<const uint4 *>(row_ptr + cols);
    const int cols_v8 = cols >> 3;
    auto eval_situ = [](float h, float g) -> float {
      const float sig = 1.0F / (1.0F + __expf(-g));
      const float gated = 4.0F * tanhf(g * 0.25F) * sig;
      const float capped = 25.0F * tanhf(h * 0.04F);
      return capped * gated;
    };
    for (int i = tid; i < cols_v8; i += 256) {
      const uint4 rh = h_src[i];
      const uint4 rg = g_src[i];
      const float2 h0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.x));
      const float2 h1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.y));
      const float2 h2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.z));
      const float2 h3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.w));
      const float2 g0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.x));
      const float2 g1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.y));
      const float2 g2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.z));
      const float2 g3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.w));
      const int c0 = i << 3;
      s_row[c0 + 0] = eval_situ(h0.x, g0.x);
      s_row[c0 + 1] = eval_situ(h0.y, g0.y);
      s_row[c0 + 2] = eval_situ(h1.x, g1.x);
      s_row[c0 + 3] = eval_situ(h1.y, g1.y);
      s_row[c0 + 4] = eval_situ(h2.x, g2.x);
      s_row[c0 + 5] = eval_situ(h2.y, g2.y);
      s_row[c0 + 6] = eval_situ(h3.x, g3.x);
      s_row[c0 + 7] = eval_situ(h3.y, g3.y);
    }
  } else if constexpr (PREOP == ConvRotPreOp::SWIGLU_SPLIT ||
                       PREOP == ConvRotPreOp::SWIGLU_CONCAT) {
    // SWIGLU_SPLIT: x = gate [rows, cols], x2 = up [rows, cols]
    // SWIGLU_CONCAT: x = [gate | up] [rows, 2 * cols]
    const __nv_bfloat16 *g_row =
        (PREOP == ConvRotPreOp::SWIGLU_CONCAT)
            ? (x + static_cast<std::size_t>(row) *
                       static_cast<std::size_t>(cols) * 2U)
            : (x + static_cast<std::size_t>(row) * cols);
    const __nv_bfloat16 *u_row =
        (PREOP == ConvRotPreOp::SWIGLU_CONCAT)
            ? (g_row + cols)
            : (x2 + static_cast<std::size_t>(row) * cols);
    const auto *g_src = reinterpret_cast<const uint4 *>(g_row);
    const auto *u_src = reinterpret_cast<const uint4 *>(u_row);
    const int cols_v8 = cols >> 3;
    auto eval_swiglu = [](float g, float u) -> float {
      return (g / (1.0F + __expf(-g))) * u;
    };
    for (int i = tid; i < cols_v8; i += 256) {
      const uint4 rg = g_src[i];
      const uint4 ru = u_src[i];
      const float2 g0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.x));
      const float2 g1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.y));
      const float2 g2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.z));
      const float2 g3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.w));
      const float2 u0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.x));
      const float2 u1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.y));
      const float2 u2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.z));
      const float2 u3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.w));
      const int c0 = i << 3;
      s_row[c0 + 0] = eval_swiglu(g0.x, u0.x);
      s_row[c0 + 1] = eval_swiglu(g0.y, u0.y);
      s_row[c0 + 2] = eval_swiglu(g1.x, u1.x);
      s_row[c0 + 3] = eval_swiglu(g1.y, u1.y);
      s_row[c0 + 4] = eval_swiglu(g2.x, u2.x);
      s_row[c0 + 5] = eval_swiglu(g2.y, u2.y);
      s_row[c0 + 6] = eval_swiglu(g3.x, u3.x);
      s_row[c0 + 7] = eval_swiglu(g3.y, u3.y);
    }
  }
  __syncthreads();

  // Step 2: In-place ConvRot256 on each 256-element group (1 warp per group).
  const int num_groups = cols >> 8;
  float amax = 0.0F;
  for (int g = warp; g < num_groups; g += 8) {
    amax = fmaxf(amax, convrot256_warp_inplace(s_row + (g << 8), lane));
  }

  // Step 3: Row-wide absmax reduction -> row_scale.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
  }
  if (lane == 0) {
    s_warp_red[warp] = amax;
  }
  __syncthreads();
  if (tid == 0) {
    float row_max = 0.0F;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      row_max = fmaxf(row_max, s_warp_red[w]);
    }
    const float sc = fmaxf(row_max * (1.0F / 127.0F), 1.0e-30F);
    row_scales[row] = sc;
    s_inv_scale = 1.0F / sc;
  }
  __syncthreads();

  // Step 4: Vectorized 16B INT8 store.
  const float inv_sc = s_inv_scale;
  const int cols_v16 = cols >> 4;
  auto *dst_v16 = reinterpret_cast<uint4 *>(out_row);
  for (int i = tid; i < cols_v16; i += 256) {
    const int c0 = i << 4;
    uint4 pack;
    pack.x = pack_s8x4_clamp(s_row[c0 + 0] * inv_sc, s_row[c0 + 1] * inv_sc,
                             s_row[c0 + 2] * inv_sc, s_row[c0 + 3] * inv_sc);
    pack.y = pack_s8x4_clamp(s_row[c0 + 4] * inv_sc, s_row[c0 + 5] * inv_sc,
                             s_row[c0 + 6] * inv_sc, s_row[c0 + 7] * inv_sc);
    pack.z = pack_s8x4_clamp(s_row[c0 + 8] * inv_sc, s_row[c0 + 9] * inv_sc,
                             s_row[c0 + 10] * inv_sc, s_row[c0 + 11] * inv_sc);
    pack.w = pack_s8x4_clamp(s_row[c0 + 12] * inv_sc, s_row[c0 + 13] * inv_sc,
                             s_row[c0 + 14] * inv_sc, s_row[c0 + 15] * inv_sc);
    dst_v16[i] = pack;
  }
}

// Zero-dynamic-SMEM pure-register fused PreOp + ConvRot256 + row-wise INT8
// quantizer specialized for exact MOSS-Image / Qwen3.5 column widths
// (`COLS = WARPS * G_PER_WARP * 256`: 3072, 4096, 8192, 12288).
// Eliminates all SMEM row traffic and bank conflicts; 100% coalesced uint4/uint2 I/O.
template <ConvRotPreOp PREOP, int WARPS, int G_PER_WARP>
__global__ void fast_convrot256_quant_i8_kernel(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ x2,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ mod_scale,
    const __nv_bfloat16 *__restrict__ mod_shift, std::int8_t *__restrict__ out,
    float *__restrict__ row_scales, int rows, float eps) {
  constexpr int COLS = WARPS * G_PER_WARP * 256;
  __shared__ float s_warp_red[WARPS];
  __shared__ float s_scalar;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  std::int8_t *out_row = out + static_cast<std::size_t>(row) * COLS;
  if (row >= rows) {
    auto *dst_v8 = reinterpret_cast<uint2 *>(out_row);
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      dst_v8[(warp + g * WARPS) * 32 + lane] = make_uint2(0U, 0U);
    }
    if (tid == 0) {
      row_scales[row] = 0.0F;
    }
    return;
  }

  float vals[G_PER_WARP][8];

  if constexpr (PREOP == ConvRotPreOp::NONE) {
    const auto *src_v8 = reinterpret_cast<const uint4 *>(
        x + static_cast<std::size_t>(row) * COLS);
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const int idx = (warp + g * WARPS) * 32 + lane;
      const uint4 raw = src_v8[idx];
      const float2 f0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
      const float2 f1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
      const float2 f2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
      const float2 f3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
      vals[g][0] = f0.x; vals[g][1] = f0.y;
      vals[g][2] = f1.x; vals[g][3] = f1.y;
      vals[g][4] = f2.x; vals[g][5] = f2.y;
      vals[g][6] = f3.x; vals[g][7] = f3.y;
    }
  } else if constexpr (PREOP == ConvRotPreOp::RMSNORM_ADALN ||
                       PREOP == ConvRotPreOp::RMSNORM_ADD1 ||
                       PREOP == ConvRotPreOp::RMSNORM_WEIGHTED) {
    const auto *src_v8 = reinterpret_cast<const uint4 *>(
        x + static_cast<std::size_t>(row) * COLS);
    float sq = 0.0F;
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const int idx = (warp + g * WARPS) * 32 + lane;
      const uint4 raw = src_v8[idx];
      const float2 f0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
      const float2 f1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
      const float2 f2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
      const float2 f3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
      vals[g][0] = f0.x; vals[g][1] = f0.y;
      vals[g][2] = f1.x; vals[g][3] = f1.y;
      vals[g][4] = f2.x; vals[g][5] = f2.y;
      vals[g][6] = f3.x; vals[g][7] = f3.y;
      sq = __fmaf_rn(f0.x, f0.x,
                     __fmaf_rn(f0.y, f0.y,
                               __fmaf_rn(f1.x, f1.x,
                                         __fmaf_rn(f1.y, f1.y, sq))));
      sq = __fmaf_rn(f2.x, f2.x,
                     __fmaf_rn(f2.y, f2.y,
                               __fmaf_rn(f3.x, f3.x,
                                         __fmaf_rn(f3.y, f3.y, sq))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
    }
    if (lane == 0) {
      s_warp_red[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
      float total = 0.0F;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        total += s_warp_red[w];
      }
      s_scalar = rsqrtf(total / static_cast<float>(COLS) + eps);
    }
    __syncthreads();
    const float inv_rms = s_scalar;
    const auto *nw_v8 = reinterpret_cast<const uint4 *>(norm_w);
    if constexpr (PREOP == ConvRotPreOp::RMSNORM_ADD1 ||
                  PREOP == ConvRotPreOp::RMSNORM_WEIGHTED) {
      constexpr float ADD_BIAS =
          (PREOP == ConvRotPreOp::RMSNORM_ADD1) ? 1.0F : 0.0F;
      #pragma unroll
      for (int g = 0; g < G_PER_WARP; ++g) {
        const int idx = (warp + g * WARPS) * 32 + lane;
        const uint4 rn = __ldg(nw_v8 + idx);
        const float2 n0 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&rn.x));
        const float2 n1 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&rn.y));
        const float2 n2 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&rn.z));
        const float2 n3 = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162 *>(&rn.w));
        vals[g][0] *= inv_rms * (ADD_BIAS + n0.x);
        vals[g][1] *= inv_rms * (ADD_BIAS + n0.y);
        vals[g][2] *= inv_rms * (ADD_BIAS + n1.x);
        vals[g][3] *= inv_rms * (ADD_BIAS + n1.y);
        vals[g][4] *= inv_rms * (ADD_BIAS + n2.x);
        vals[g][5] *= inv_rms * (ADD_BIAS + n2.y);
        vals[g][6] *= inv_rms * (ADD_BIAS + n3.x);
        vals[g][7] *= inv_rms * (ADD_BIAS + n3.y);
      }
    } else {
      const auto *sc_v8 = reinterpret_cast<const uint4 *>(mod_scale);
      const auto *sh_v8 = reinterpret_cast<const uint4 *>(mod_shift);
      #pragma unroll
      for (int g = 0; g < G_PER_WARP; ++g) {
        const int idx = (warp + g * WARPS) * 32 + lane;
        const uint4 rn = __ldg(nw_v8 + idx);
        const uint4 rsc = __ldg(sc_v8 + idx);
        const uint4 rsh = __ldg(sh_v8 + idx);
        auto apply2 = [&](float &a, float &b, std::uint32_t wn,
                          std::uint32_t ws, std::uint32_t wsh) {
          const float2 nw = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162 *>(&wn));
          const float2 sc = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162 *>(&ws));
          const float2 sh = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162 *>(&wsh));
          a = __fmaf_rn(a * inv_rms * nw.x, 1.0F + sc.x, sh.x);
          b = __fmaf_rn(b * inv_rms * nw.y, 1.0F + sc.y, sh.y);
        };
        apply2(vals[g][0], vals[g][1], rn.x, rsc.x, rsh.x);
        apply2(vals[g][2], vals[g][3], rn.y, rsc.y, rsh.y);
        apply2(vals[g][4], vals[g][5], rn.z, rsc.z, rsh.z);
        apply2(vals[g][6], vals[g][7], rn.w, rsc.w, rsh.w);
      }
    }
  } else if constexpr (PREOP == ConvRotPreOp::SITU_CONCAT) {
    const __nv_bfloat16 *row_ptr =
        x + static_cast<std::size_t>(row) * static_cast<std::size_t>(COLS) * 2U;
    const auto *h_src = reinterpret_cast<const uint4 *>(row_ptr);
    const auto *g_src = reinterpret_cast<const uint4 *>(row_ptr + COLS);
    auto eval_situ = [](float h, float g) -> float {
      const float sig = 1.0F / (1.0F + __expf(-g));
      return (25.0F * tanhf(h * 0.04F)) * (4.0F * tanhf(g * 0.25F) * sig);
    };
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const int idx = (warp + g * WARPS) * 32 + lane;
      const uint4 rh = h_src[idx];
      const uint4 rg = g_src[idx];
      const float2 h0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.x));
      const float2 h1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.y));
      const float2 h2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.z));
      const float2 h3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rh.w));
      const float2 g0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.x));
      const float2 g1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.y));
      const float2 g2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.z));
      const float2 g3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.w));
      vals[g][0] = eval_situ(h0.x, g0.x); vals[g][1] = eval_situ(h0.y, g0.y);
      vals[g][2] = eval_situ(h1.x, g1.x); vals[g][3] = eval_situ(h1.y, g1.y);
      vals[g][4] = eval_situ(h2.x, g2.x); vals[g][5] = eval_situ(h2.y, g2.y);
      vals[g][6] = eval_situ(h3.x, g3.x); vals[g][7] = eval_situ(h3.y, g3.y);
    }
  } else if constexpr (PREOP == ConvRotPreOp::SWIGLU_SPLIT ||
                       PREOP == ConvRotPreOp::SWIGLU_CONCAT ||
                       PREOP == ConvRotPreOp::SWIGLU_BF16_CONCAT) {
    constexpr bool concat = PREOP != ConvRotPreOp::SWIGLU_SPLIT;
    const auto offset = static_cast<std::size_t>(row) * COLS;
    const auto *gate = x + offset * (concat ? 2 : 1);
    const auto *g_src = reinterpret_cast<const uint4 *>(gate);
    const auto *u_src =
        reinterpret_cast<const uint4 *>(concat ? gate + COLS : x2 + offset);
    auto eval_swiglu = [](float g, float u) -> float {
      if constexpr (PREOP == ConvRotPreOp::SWIGLU_BF16_CONCAT) {
        // Match the standalone BF16 activation before the Hadamard transform.
        return __bfloat162float(__float2bfloat16_rn(g / (1.F + expf(-g)) * u));
      }
      return (g / (1.0F + __expf(-g))) * u;
    };
    #pragma unroll
    for (int g = 0; g < G_PER_WARP; ++g) {
      const int idx = (warp + g * WARPS) * 32 + lane;
      const uint4 rg = g_src[idx];
      const uint4 ru = u_src[idx];
      const float2 g0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.x));
      const float2 g1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.y));
      const float2 g2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.z));
      const float2 g3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&rg.w));
      const float2 u0 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.x));
      const float2 u1 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.y));
      const float2 u2 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.z));
      const float2 u3 = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ru.w));
      vals[g][0] = eval_swiglu(g0.x, u0.x); vals[g][1] = eval_swiglu(g0.y, u0.y);
      vals[g][2] = eval_swiglu(g1.x, u1.x); vals[g][3] = eval_swiglu(g1.y, u1.y);
      vals[g][4] = eval_swiglu(g2.x, u2.x); vals[g][5] = eval_swiglu(g2.y, u2.y);
      vals[g][6] = eval_swiglu(g3.x, u3.x); vals[g][7] = eval_swiglu(g3.y, u3.y);
    }
  }

  float amax = 0.0F;
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    amax = fmaxf(amax, convrot256_regs_inplace(vals[g]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
  }
  if (lane == 0) {
    s_warp_red[warp] = amax;
  }
  __syncthreads();
  if (tid == 0) {
    float row_max = 0.0F;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      row_max = fmaxf(row_max, s_warp_red[w]);
    }
    const float sc = fmaxf(row_max * (1.0F / 127.0F), 1.0e-30F);
    row_scales[row] = sc;
    s_scalar = 1.0F / sc;
  }
  __syncthreads();

  const float inv_sc = s_scalar;
  auto *dst_v8 = reinterpret_cast<uint2 *>(out_row);
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    const int idx = (warp + g * WARPS) * 32 + lane;
    uint2 pack;
    pack.x = pack_s8x4_clamp(vals[g][0] * inv_sc, vals[g][1] * inv_sc,
                             vals[g][2] * inv_sc, vals[g][3] * inv_sc);
    pack.y = pack_s8x4_clamp(vals[g][4] * inv_sc, vals[g][5] * inv_sc,
                             vals[g][6] * inv_sc, vals[g][7] * inv_sc);
    dst_v8[idx] = pack;
  }
}

// Pure-register 3-segment weighted RMSNorm + AdaLN + ConvRot256 + INT8 quant
// for MiniMax H3 DiT (`COLS == 5376`: WARPS=7, G_PER_WARP=3, 224 threads/CTA).
template <int WARPS, int G_PER_WARP>
__global__ void fast_rmsnorm_adaln_3seg_convrot256_quant_i8_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ mod_5seg, std::int8_t *__restrict__ out,
    float *__restrict__ row_scales, int rows, float eps, int seg1, int seg2,
    int sub_offset, int row_offset,
    const std::uint8_t *__restrict__ row_mod_ids) {
  constexpr int COLS = WARPS * G_PER_WARP * 256;
  constexpr int THREADS = WARPS * 32;
  __shared__ float s_warp_red[WARPS];
  __shared__ float s_scalar;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  std::int8_t *out_row = out + static_cast<std::size_t>(row) * COLS;
  if (row >= rows) {
    auto *dst_v16 = reinterpret_cast<uint4 *>(out_row);
    constexpr int COLS_V16 = COLS >> 4;
    for (int i = tid; i < COLS_V16; i += THREADS) {
      dst_v16[i] = make_uint4(0U, 0U, 0U, 0U);
    }
    if (tid == 0) {
      row_scales[row] = 0.0F;
    }
    return;
  }

  float vals[G_PER_WARP][8];
  const auto *src_v8 =
      reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(row) * COLS);
  float sq = 0.0F;
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    const int idx = (warp + g * WARPS) * 32 + lane;
    const uint4 raw = src_v8[idx];
    const float2 f0 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    const float2 f1 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
    const float2 f2 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.z));
    const float2 f3 = __bfloat1622float2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw.w));
    vals[g][0] = f0.x; vals[g][1] = f0.y;
    vals[g][2] = f1.x; vals[g][3] = f1.y;
    vals[g][4] = f2.x; vals[g][5] = f2.y;
    vals[g][6] = f3.x; vals[g][7] = f3.y;
    sq = __fmaf_rn(f0.x, f0.x,
                   __fmaf_rn(f0.y, f0.y,
                             __fmaf_rn(f1.x, f1.x,
                                       __fmaf_rn(f1.y, f1.y, sq))));
    sq = __fmaf_rn(f2.x, f2.x,
                   __fmaf_rn(f2.y, f2.y,
                             __fmaf_rn(f3.x, f3.x,
                                       __fmaf_rn(f3.y, f3.y, sq))));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  if (lane == 0) {
    s_warp_red[warp] = sq;
  }
  __syncthreads();
  if (tid == 0) {
    float total = 0.0F;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      total += s_warp_red[w];
    }
    s_scalar = rsqrtf(total / static_cast<float>(COLS) + eps);
  }
  __syncthreads();

  const float inv_rms = s_scalar;
  const int g_row = row_offset + row;
  const int seg = (row_mod_ids != nullptr)
                      ? static_cast<int>(row_mod_ids[g_row])
                      : ((g_row < seg1) ? 0 : ((g_row < seg2) ? 1 : 2));
  const __nv_bfloat16 *mod_shift =
      mod_5seg + static_cast<std::size_t>(seg) * (6U * COLS) + sub_offset;
  const __nv_bfloat16 *mod_scale = mod_shift + COLS;

  const auto *nw_v8 = reinterpret_cast<const uint4 *>(norm_w);
  const auto *sc_v8 = reinterpret_cast<const uint4 *>(mod_scale);
  const auto *sh_v8 = reinterpret_cast<const uint4 *>(mod_shift);
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    const int idx = (warp + g * WARPS) * 32 + lane;
    const uint4 rn = __ldg(nw_v8 + idx);
    const uint4 rsc = __ldg(sc_v8 + idx);
    const uint4 rsh = __ldg(sh_v8 + idx);
    auto apply2 = [&](float &a, float &b, std::uint32_t wn, std::uint32_t ws,
                      std::uint32_t wsh) {
      const float2 nw = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&wn));
      const float2 sc = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&ws));
      const float2 sh = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162 *>(&wsh));
      a = __fmaf_rn(a * inv_rms * nw.x, 1.0F + sc.x, sh.x);
      b = __fmaf_rn(b * inv_rms * nw.y, 1.0F + sc.y, sh.y);
    };
    apply2(vals[g][0], vals[g][1], rn.x, rsc.x, rsh.x);
    apply2(vals[g][2], vals[g][3], rn.y, rsc.y, rsh.y);
    apply2(vals[g][4], vals[g][5], rn.z, rsc.z, rsh.z);
    apply2(vals[g][6], vals[g][7], rn.w, rsc.w, rsh.w);
  }

  float amax = 0.0F;
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    amax = fmaxf(amax, convrot256_regs_inplace(vals[g]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, off));
  }
  if (lane == 0) {
    s_warp_red[warp] = amax;
  }
  __syncthreads();
  if (tid == 0) {
    float row_max = 0.0F;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      row_max = fmaxf(row_max, s_warp_red[w]);
    }
    const float sc = fmaxf(row_max * (1.0F / 127.0F), 1.0e-30F);
    row_scales[row] = sc;
    s_scalar = 1.0F / sc;
  }
  __syncthreads();

  const float inv_sc = s_scalar;
  auto *dst_v8 = reinterpret_cast<uint2 *>(out_row);
  #pragma unroll
  for (int g = 0; g < G_PER_WARP; ++g) {
    const int idx = (warp + g * WARPS) * 32 + lane;
    uint2 pack;
    pack.x = pack_s8x4_clamp(vals[g][0] * inv_sc, vals[g][1] * inv_sc,
                             vals[g][2] * inv_sc, vals[g][3] * inv_sc);
    pack.y = pack_s8x4_clamp(vals[g][4] * inv_sc, vals[g][5] * inv_sc,
                             vals[g][6] * inv_sc, vals[g][7] * inv_sc);
    dst_v8[idx] = pack;
  }
}

template <ConvRotPreOp PREOP>
void launch_convrot_quant(cudaStream_t stream, const __nv_bfloat16 *x,
                          const __nv_bfloat16 *x2, const __nv_bfloat16 *norm_w,
                          const __nv_bfloat16 *mod_scale,
                          const __nv_bfloat16 *mod_shift, std::int8_t *out_i8,
                          float *out_row_scales, int rows, int cols, float eps,
                          int padded_rows) {
  if (cols <= 0 || (cols & 255) != 0 || cols > 16384) {
    throw std::invalid_argument(
        "ConvRot256 quant requires 0 < cols <= 16384 divisible by 256");
  }
  const int launch_rows = (padded_rows > rows) ? padded_rows : rows;
  if (launch_rows <= 0) {
    return;
  }
  // Zero-dynamic-SMEM pure-register fast paths for exact MOSS-Image / Qwen3.5 /
  // MiniMax H3 (DiT & Video VAE) column widths.
  if (cols == 2048) {
    fast_convrot256_quant_i8_kernel<PREOP, 8, 1>
        <<<launch_rows, 256, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (2048)");
    return;
  }
  if (cols == 3072) {
    fast_convrot256_quant_i8_kernel<PREOP, 6, 2>
        <<<launch_rows, 192, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (3072)");
    return;
  }
  if (cols == 4096) {
    fast_convrot256_quant_i8_kernel<PREOP, 8, 2>
        <<<launch_rows, 256, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (4096)");
    return;
  }
  if (cols == 5376) {
    fast_convrot256_quant_i8_kernel<PREOP, 7, 3>
        <<<launch_rows, 224, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (5376)");
    return;
  }
  if (cols == 7168) {
    fast_convrot256_quant_i8_kernel<PREOP, 14, 2>
        <<<launch_rows, 448, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (7168)");
    return;
  }
  if (cols == 8192) {
    fast_convrot256_quant_i8_kernel<PREOP, 16, 2>
        <<<launch_rows, 512, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (8192)");
    return;
  }
  if (cols == 12288) {
    fast_convrot256_quant_i8_kernel<PREOP, 16, 3>
        <<<launch_rows, 512, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (12288)");
    return;
  }
  if (cols == 14336) {
    fast_convrot256_quant_i8_kernel<PREOP, 28, 2>
        <<<launch_rows, 896, 0, stream>>>(x, x2, norm_w, mod_scale, mod_shift,
                                          out_i8, out_row_scales, rows, eps);
    check_cuda(cudaPeekAtLastError(), "Launch fast_convrot256_quant_i8 (14336)");
    return;
  }
  const std::size_t smem_bytes = static_cast<std::size_t>(cols) * sizeof(float);
  constexpr auto fn = fused_convrot256_quant_i8_kernel<PREOP>;
  if (smem_bytes > 40U * 1024U) {
    static std::atomic<int> smem_configured_mask{0};
    int device = 0;
    check_cuda(cudaGetDevice(&device), "Query CUDA device for ConvRot256 SMEM");
    const int bit = 1 << device;
    if ((smem_configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
      check_cuda(cudaFuncSetAttribute(
                     fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                     64 * 1024),
                 "Configure dynamic shared memory for ConvRot256");
      smem_configured_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  }
  fn<<<launch_rows, 256, smem_bytes, stream>>>(x, x2, norm_w, mod_scale,
                                               mod_shift, out_i8,
                                               out_row_scales, rows, cols, eps);
  check_cuda(cudaPeekAtLastError(), "Launch fused_convrot256_quant_i8_kernel");
}

// ============================================================================
// Exact FP8 E4M3 -> FP32 decode (for asym_w4a8_int8 s_rel)
// ============================================================================
__device__ __forceinline__ float fp8_e4m3_to_f32(std::uint8_t bits) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x80U) << 24;
  const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 3) & 0x0FU;
  const std::uint32_t mant = static_cast<std::uint32_t>(bits) & 0x07U;
  if (exp == 0U) {
    if (mant == 0U) {
      return __uint_as_float(sign);
    }
    // Subnormal: mant * 2^-9
    const float v = static_cast<float>(mant) * (1.0F / 512.0F);
    return (sign != 0U) ? -v : v;
  }
  if (exp == 15U && mant == 7U) {
    return 0.0F; // NaN guard (s_rel is finite positive)
  }
  const std::uint32_t f32_exp = (exp + 120U) << 23; // 127 - 7 = 120
  const std::uint32_t f32_mant = mant << 20;
  return __uint_as_float(sign | f32_exp | f32_mant);
}

// Each thread decodes 1 group of 16 weights (8 packed bytes + 1 FP8 scale ->
// 16 int8 bytes written via uint4).
__global__ void unpack_w4a8_asym_to_i8_kernel(
    const std::int8_t *__restrict__ qdata,
    const std::uint8_t *__restrict__ s_rel_fp8,
    const float *__restrict__ codebook16, std::int8_t *__restrict__ out_i8,
    int n, int groups) {
  __shared__ float s_cb[16];
  if (threadIdx.x < 16) {
    s_cb[threadIdx.x] = codebook16[threadIdx.x];
  }
  __syncthreads();

  const std::size_t total_groups =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(groups);
  const std::size_t gidx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gidx >= total_groups) {
    return;
  }
  const float sr = fp8_e4m3_to_f32(s_rel_fp8[gidx]);
  const uint2 raw = reinterpret_cast<const uint2 *>(qdata)[gidx];
  const std::uint32_t w0 = raw.x;
  const std::uint32_t w1 = raw.y;

  auto decode4 = [&](std::uint32_t two_bytes) -> std::uint32_t {
    const float f0 = s_cb[two_bytes & 0x0FU] * sr;
    const float f1 = s_cb[(two_bytes >> 4) & 0x0FU] * sr;
    const float f2 = s_cb[(two_bytes >> 8) & 0x0FU] * sr;
    const float f3 = s_cb[(two_bytes >> 12) & 0x0FU] * sr;
    const int i0 = max(-127, min(127, __float2int_rn(f0)));
    const int i1 = max(-127, min(127, __float2int_rn(f1)));
    const int i2 = max(-127, min(127, __float2int_rn(f2)));
    const int i3 = max(-127, min(127, __float2int_rn(f3)));
    return (static_cast<std::uint32_t>(i0) & 0xFFU) |
           ((static_cast<std::uint32_t>(i1) & 0xFFU) << 8) |
           ((static_cast<std::uint32_t>(i2) & 0xFFU) << 16) |
           ((static_cast<std::uint32_t>(i3) & 0xFFU) << 24);
  };

  uint4 out_v;
  out_v.x = decode4(w0 & 0xFFFFU);
  out_v.y = decode4(w0 >> 16);
  out_v.z = decode4(w1 & 0xFFFFU);
  out_v.w = decode4(w1 >> 16);
  reinterpret_cast<uint4 *>(out_i8)[gidx] = out_v;
}

// ============================================================================
// High-Throughput W8A8-INT8 Tensor Core GEMM (SM80+: SM86 / SM89 / SM120)
//   Tile 1 (Large-M): BM=128, BN=128, BK=64, 256 threads (2M x 4N warps),
//                     3-stage cp.async.cg (48 KiB SMEM -> 2 CTAs/SM, 0 spills)
//   Tile 2 (Small-M): BM=32,  BN=128, BK=64, 128 threads (1M x 4N warps),
//                     3-stage cp.async.cg (30 KiB SMEM -> 3 CTAs/SM, 0 spills)
// ============================================================================
// High-throughput INT8 ConvRot GEMM: BM=128, BN=128, BK=64, 8 warps (2x4).
// - SM86/89/120 (100 KiB/SM): STAGES=3 (48 KiB -> 2 CTAs/SM = 96 KiB)
// - SM80        (164 KiB/SM): STAGES=4 (64 KiB -> 2 CTAs/SM = 128 KiB)
template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE,
          bool HAS_3SEG_GATE = false, int SWIZZLE_M = 8, int STAGES = 3>
__global__ __launch_bounds__(256, 2) void int8_gemm_128x128x64_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const std::int8_t *__restrict__ W, const float *__restrict__ W_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    __nv_bfloat16 *__restrict__ Out, int M, int N, int K,
    int seg1 = 0, int seg2 = 0, int gate_offset = 0, int row_offset = 0,
    const std::uint8_t *__restrict__ row_mod_ids = nullptr) {
  static_assert(STAGES == 3 || STAGES == 4, "STAGES must be 3 or 4");
#if defined(__CUDA_ARCH__)
  constexpr bool kEnableStage =
      (STAGES == 4) ? (__CUDA_ARCH__ == 800) : (__CUDA_ARCH__ != 800);
#else
  constexpr bool kEnableStage = true;
#endif
  if constexpr (!kEnableStage) {
    return;
  } else {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;

  extern __shared__ uint4 smem[];
  auto sA = reinterpret_cast<uint4(*)[BM][4]>(smem);
  auto sB = reinterpret_cast<uint4(*)[BN][4]>(smem + STAGES * BM * 4);

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = N / BN;
  const int lin = static_cast<int>(blockIdx.x);
  int tile_m = 0;
  int tile_n = 0;
  if constexpr (SWIZZLE_M <= 1) {
    tile_m = lin / num_n_tiles;
    tile_n = lin - tile_m * num_n_tiles;
  } else {
    const int tiles_per_group = SWIZZLE_M * num_n_tiles;
    const int group_id = lin / tiles_per_group;
    const int first_m = group_id * SWIZZLE_M;
    const int group_m = min(SWIZZLE_M, num_m_tiles - first_m);
    const int in_group = lin - group_id * tiles_per_group;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
  }

  const int block_m = tile_m * BM;
  const int block_n = tile_n * BN;

  const int tid = static_cast<int>(threadIdx.x); // 0..255
  const int warp = tid >> 5;                     // 0..7
  const int lane = tid & 31;
  const int warp_m = warp >> 2; // 0..1 (each covers 64 rows = 4 x m16)
  const int warp_n = warp & 3;  // 0..3 (each covers 32 cols = 4 x n8)

  // Copy indices: 256 threads load 128 rows x 4 uint4 = 512 uint4 (2 per thread)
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

  auto issue_stage = [&](int st, int k_tile) {
    const std::size_t k_off = static_cast<std::size_t>(k_tile) * BK;
    cp_async_cg_16_pred(&sA[st][cp_r0][cp_sc0], gA0 + k_off, valid_m0);
    cp_async_cg_16_pred(&sA[st][cp_r0 + 64][cp_sc1], gA1 + k_off, valid_m1);
    cp_async_cg_16_pred(&sB[st][cp_r0][cp_sc0], gB0 + k_off, valid_n0);
    cp_async_cg_16_pred(&sB[st][cp_r0 + 64][cp_sc1], gB1 + k_off, valid_n1);
    cp_async_commit();
  };

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    issue_stage(0, 0);
  }
  if (num_k_tiles > 1) {
    issue_stage(1, 1);
  }
  if constexpr (STAGES == 4) {
    if (num_k_tiles > 2) {
      issue_stage(2, 2);
    }
    if (num_k_tiles > 2) {
      cp_async_wait<2>();
    } else if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
  } else {
    if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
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
    const int cur = (STAGES == 4) ? (kt & 3) : (kt % STAGES);
    if constexpr (STAGES == 4) {
      if (kt + 3 < num_k_tiles) {
        issue_stage((kt + 3) & 3, kt + 3);
      }
    } else {
      // Stage (kt + 2) % 3 was last consumed before the previous __syncthreads().
      if (kt + 2 < num_k_tiles) {
        issue_stage((kt + 2) % STAGES, kt + 2);
      }
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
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
    }

    if constexpr (STAGES == 4) {
      if (kt + 3 < num_k_tiles) {
        cp_async_wait<2>();
      } else if (kt + 2 < num_k_tiles) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    } else {
      if (kt + 2 < num_k_tiles) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    }
    __syncthreads();
  }

  // Epilogue: load W_scales / bias / res_gate into SMEM (reusing dead sA)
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
    if constexpr (HAS_3SEG_GATE) {
      const std::size_t stride_6h = static_cast<std::size_t>(6) * N;
      #pragma unroll
      for (int s = 0; s < 5; ++s) {
        s_gate[s * BN + tid] =
            vn ? __bfloat162float(res_gate[s * stride_6h + gate_offset + gn])
               : 0.0F;
      }
    } else if constexpr (HAS_RES_GATE) {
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
    int seg_0 = 0;
    int seg_1 = 0;
    if constexpr (HAS_3SEG_GATE) {
      if (gm_0 < M) {
        const int gr = row_offset + gm_0;
        seg_0 = (row_mod_ids != nullptr)
                    ? static_cast<int>(row_mod_ids[gr])
                    : ((gr < seg1) ? 0 : ((gr < seg2) ? 1 : 2));
      }
      if (gm_1 < M) {
        const int gr = row_offset + gm_1;
        seg_1 = (row_mod_ids != nullptr)
                    ? static_cast<int>(row_mod_ids[gr])
                    : ((gr < seg1) ? 0 : ((gr < seg2) ? 1 : 2));
      }
    }
    // Batch all 8 residual BF16x2 reads for this 16-row tile up front to overlap HBM latency.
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
            if constexpr (HAS_3SEG_GATE) {
              v0 = __fmaf_rn(v0, s_gate[seg_0 * BN + ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[seg_0 * BN + ln + 1], r.y);
            } else if constexpr (HAS_RES_GATE) {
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
            if constexpr (HAS_3SEG_GATE) {
              v0 = __fmaf_rn(v0, s_gate[seg_1 * BN + ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[seg_1 * BN + ln + 1], r.y);
            } else if constexpr (HAS_RES_GATE) {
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
}

// High-parallelism INT8 ConvRot GEMM: BM=128, BN=64, BK=64, 4 warps (2x2),
// 128 threads. Doubles N-tiles vs 128x128 to eliminate wave quantization on
// high-SM GPUs (e.g. RTX 4090/5090, A100):
// - SM86/89/120 (100 KiB/SM): STAGES=3 (36 KiB static SMEM -> 2 CTAs/SM = 72 KiB)
// - SM80        (164 KiB/SM): STAGES=4 (48 KiB static SMEM -> 3 CTAs/SM = 144 KiB)
template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE,
          int SWIZZLE_M = 8, int STAGES = 3>
__global__ __launch_bounds__(128, 2) void int8_gemm_128x64x64_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const std::int8_t *__restrict__ W, const float *__restrict__ W_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    __nv_bfloat16 *__restrict__ Out, int M, int N, int K) {
  static_assert(STAGES == 3 || STAGES == 4, "STAGES must be 3 or 4");
#if defined(__CUDA_ARCH__)
  constexpr bool kEnableStage =
      (STAGES == 4) ? (__CUDA_ARCH__ == 800) : (__CUDA_ARCH__ != 800);
#else
  constexpr bool kEnableStage = true;
#endif
  if constexpr (!kEnableStage) {
    return;
  } else {
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int BK = 64;

  __shared__ alignas(16) uint4 sA[STAGES][BM][4]; // 24 / 32 KiB
  __shared__ alignas(16) uint4 sB[STAGES][BN][4]; // 12 / 16 KiB

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = N / BN;
  const int lin = static_cast<int>(blockIdx.x);
  int tile_m = 0;
  int tile_n = 0;
  if constexpr (SWIZZLE_M <= 1) {
    tile_m = lin / num_n_tiles;
    tile_n = lin - tile_m * num_n_tiles;
  } else {
    const int tiles_per_group = SWIZZLE_M * num_n_tiles;
    const int group_id = lin / tiles_per_group;
    const int first_m = group_id * SWIZZLE_M;
    const int group_m = min(SWIZZLE_M, num_m_tiles - first_m);
    const int in_group = lin - group_id * tiles_per_group;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
  }

  const int block_m = tile_m * BM;
  const int block_n = tile_n * BN;

  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int warp = tid >> 5;                     // 0..3
  const int lane = tid & 31;
  const int warp_m = warp >> 1; // 0..1 (64 rows = 4 x m16)
  const int warp_n = warp & 1;  // 0..1 (32 cols = 4 x n8)

  const int cp_r0 = tid >> 2; // 0..31
  const int cp_c = tid & 3;   // 0..3
  const int sc_a0 = swiz64_i8(cp_r0, cp_c);
  const int sc_a1 = swiz64_i8(cp_r0 + 32, cp_c);
  const int sc_a2 = swiz64_i8(cp_r0 + 64, cp_c);
  const int sc_a3 = swiz64_i8(cp_r0 + 96, cp_c);

  const int gm0 = block_m + cp_r0;
  const int gm1 = block_m + cp_r0 + 32;
  const int gm2 = block_m + cp_r0 + 64;
  const int gm3 = block_m + cp_r0 + 96;
  const bool vm0 = (gm0 < M);
  const bool vm1 = (gm1 < M);
  const bool vm2 = (gm2 < M);
  const bool vm3 = (gm3 < M);

  const std::int8_t *gA0 =
      A + static_cast<std::size_t>(vm0 ? gm0 : 0) * K + cp_c * 16;
  const std::int8_t *gA1 =
      A + static_cast<std::size_t>(vm1 ? gm1 : 0) * K + cp_c * 16;
  const std::int8_t *gA2 =
      A + static_cast<std::size_t>(vm2 ? gm2 : 0) * K + cp_c * 16;
  const std::int8_t *gA3 =
      A + static_cast<std::size_t>(vm3 ? gm3 : 0) * K + cp_c * 16;

  const std::int8_t *gB0 =
      W + static_cast<std::size_t>(block_n + cp_r0) * K + cp_c * 16;
  const std::int8_t *gB1 =
      W + static_cast<std::size_t>(block_n + cp_r0 + 32) * K + cp_c * 16;

  auto issue_stage = [&](int st, int k_tile) {
    const std::size_t k_off = static_cast<std::size_t>(k_tile) * BK;
    cp_async_cg_16_pred(&sA[st][cp_r0][sc_a0], gA0 + k_off, vm0);
    cp_async_cg_16_pred(&sA[st][cp_r0 + 32][sc_a1], gA1 + k_off, vm1);
    cp_async_cg_16_pred(&sA[st][cp_r0 + 64][sc_a2], gA2 + k_off, vm2);
    cp_async_cg_16_pred(&sA[st][cp_r0 + 96][sc_a3], gA3 + k_off, vm3);
    cp_async_cg_16_pred(&sB[st][cp_r0][sc_a0], gB0 + k_off, true);
    cp_async_cg_16_pred(&sB[st][cp_r0 + 32][sc_a1], gB1 + k_off, true);
    cp_async_commit();
  };

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    issue_stage(0, 0);
  }
  if (num_k_tiles > 1) {
    issue_stage(1, 1);
  }
  if constexpr (STAGES == 4) {
    if (num_k_tiles > 2) {
      issue_stage(2, 2);
    }
    if (num_k_tiles > 2) {
      cp_async_wait<2>();
    } else if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
  } else {
    if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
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
    const int cur = (STAGES == 4) ? (kt & 3) : (kt % STAGES);
    if constexpr (STAGES == 4) {
      if (kt + 3 < num_k_tiles) {
        issue_stage((kt + 3) & 3, kt + 3);
      }
    } else {
      if (kt + 2 < num_k_tiles) {
        issue_stage((kt + 2) % STAGES, kt + 2);
      }
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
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
    }

    if constexpr (STAGES == 4) {
      if (kt + 3 < num_k_tiles) {
        cp_async_wait<2>();
      } else if (kt + 2 < num_k_tiles) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    } else {
      if (kt + 2 < num_k_tiles) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
    }
    __syncthreads();
  }

  auto *s_ws = reinterpret_cast<float *>(sA);
  auto *s_as = s_ws + BN;
  auto *s_bias = s_as + BM;
  auto *s_gate = s_bias + BN;
  if (tid < BN) {
    const int gn = block_n + tid;
    s_ws[tid] = W_scales[gn];
    if constexpr (HAS_BIAS) {
      s_bias[tid] = __bfloat162float(bias[gn]);
    }
    if constexpr (HAS_RES_GATE) {
      s_gate[tid] = __bfloat162float(res_gate[gn]);
    }
  }
  {
    const int gm = block_m + tid;
    s_as[tid] = (gm < M) ? A_scales[gm] : 0.0F;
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
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int ln = warp_n * 32 + ni * 8 + t * 2;
      const int gn = block_n + ln;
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

// Small-M variant (BM=32, BN=128, BK=64, 128 threads, 30 KiB SMEM -> 3 CTAs/SM)
// Handles M <= 64 (and N divisible by 16 via bounds guards) with high SM utilization.
template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
__global__ __launch_bounds__(128, 3) void int8_gemm_32x128x64_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const std::int8_t *__restrict__ W, const float *__restrict__ W_scales,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    __nv_bfloat16 *__restrict__ Out, int M, int N, int K) {
  constexpr int BM = 32;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 3;

  __shared__ alignas(16) uint4 sA[STAGES][BM][4]; // 3 * 2 KiB = 6 KiB
  __shared__ alignas(16) uint4 sB[STAGES][BN][4]; // 3 * 8 KiB = 24 KiB

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;

  const int tid = static_cast<int>(threadIdx.x); // 0..127
  const int warp = tid >> 5;                     // 0..3 (each covers 32 cols)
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

  auto issue_stage = [&](int st, int k_tile) {
    const std::size_t k_off = static_cast<std::size_t>(k_tile) * BK;
    cp_async_cg_16_pred(&sA[st][cp_r0][cp_scA], gA + k_off, valid_m);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      cp_async_cg_16_pred(&sB[st][cp_r0 + p * 32][cp_scB[p]], gB[p] + k_off,
                          valid_n[p]);
    }
    cp_async_commit();
  };

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    issue_stage(0, 0);
  }
  if (num_k_tiles > 1) {
    issue_stage(1, 1);
  }
  if (num_k_tiles > 1) {
    cp_async_wait<1>();
  } else if (num_k_tiles == 1) {
    cp_async_wait<0>();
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
    const int cur = kt % STAGES;
    if (kt + 2 < num_k_tiles) {
      issue_stage((kt + 2) % STAGES, kt + 2);
    }

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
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
    }

    if (kt + 2 < num_k_tiles) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
  }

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
      const int gm_l = block_m + tid;
      s_as[tid] = (gm_l < M) ? A_scales[gm_l] : 0.0F;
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
          const std::size_t off = static_cast<std::size_t>(gm_0) * N + gn;
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162 *>(residual + off));
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(Out + off) =
              __floats2bfloat162_rn(v0, v1);
        }
        if (gm_1 < M) {
          float v0 = __int2float_rn(acc[mi][ni][2]) * (as1 * ws0);
          float v1 = __int2float_rn(acc[mi][ni][3]) * (as1 * ws1);
          if constexpr (HAS_BIAS) {
            v0 += s_bias[ln + 0];
            v1 += s_bias[ln + 1];
          }
          const std::size_t off = static_cast<std::size_t>(gm_1) * N + gn;
          if constexpr (HAS_RESIDUAL) {
            const float2 r = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162 *>(residual + off));
            if constexpr (HAS_RES_GATE) {
              v0 = __fmaf_rn(v0, s_gate[ln + 0], r.x);
              v1 = __fmaf_rn(v1, s_gate[ln + 1], r.y);
            } else {
              v0 += r.x;
              v1 += r.y;
            }
          }
          *reinterpret_cast<__nv_bfloat162 *>(Out + off) =
              __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

// Large-M high-throughput tile (BM=256, BN=128, BK=64, STAGES=3, 72 KiB SMEM,
// 256 threads = 4M x 2N warps, 1 CTA/SM, 0 spills):
// - Compile-time 3-unrolled steady-state K-loop (zero runtime stage modulo)
// - Double-buffered fragments with ldmatrix + cp.async interleaved inside MMAs
// - 100% coalesced 128B (uint4) SMEM-staged bit-exact FP32 epilogue
// Beats raw cuBLAS INT8 on SM86 across all MOSS-Image DiT shapes (183–220 TOPS).
template <int Count> struct Projections {
  Int8Projection data[Count];
};

// - SM86/89/120 (100 KiB/SM): STAGES=3 (72 KiB dynamic SMEM)
// - SM80        (164 KiB/SM): STAGES=4 (96 KiB dynamic SMEM, 96 KiB L1 left)
template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE,
          bool HAS_3SEG_GATE = false, int SWIZZLE_M = 8, int STAGES = 3,
          int Count = 1>
__global__ __launch_bounds__(256, 1) void int8_gemm_256x128x64_kernel(
    const std::int8_t *__restrict__ A, const float *__restrict__ A_scales,
    const __grid_constant__ Projections<Count> projections,
    const __nv_bfloat16 *__restrict__ bias,
    const __nv_bfloat16 *__restrict__ residual,
    const __nv_bfloat16 *__restrict__ res_gate,
    int M, int N, int K,
    int seg1 = 0, int seg2 = 0, int gate_offset = 0, int row_offset = 0,
    const std::uint8_t *__restrict__ row_mod_ids = nullptr) {
  static_assert(STAGES == 3 || STAGES == 4, "STAGES must be 3 or 4");
#if defined(__CUDA_ARCH__)
  constexpr bool kEnableStage =
      (STAGES == 4) ? (__CUDA_ARCH__ == 800) : (__CUDA_ARCH__ != 800);
#else
  constexpr bool kEnableStage = true;
#endif
  if constexpr (!kEnableStage) {
    return;
  } else {
  const auto proj = projections.data[Count == 1 ? 0 : blockIdx.y];
  const auto *W = proj.weight;
  const auto *W_scales = proj.scales;
  auto *Out = proj.out;
  constexpr int BM = 256;
  constexpr int BN = 128;
  constexpr int BK = 64;

  extern __shared__ uint4 smem[];
  auto sA = reinterpret_cast<uint4(*)[BM][4]>(smem);
  auto sB = reinterpret_cast<uint4(*)[BN][4]>(smem + STAGES * BM * 4);

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = N / BN;
  const int lin = static_cast<int>(blockIdx.x);
  int tile_m = 0;
  int tile_n = 0;
  if constexpr (SWIZZLE_M <= 1) {
    tile_m = lin / num_n_tiles;
    tile_n = lin - tile_m * num_n_tiles;
  } else {
    const int tiles_per_group = SWIZZLE_M * num_n_tiles;
    const int group_id = lin / tiles_per_group;
    const int first_m = group_id * SWIZZLE_M;
    const int group_m = min(SWIZZLE_M, num_m_tiles - first_m);
    const int in_group = lin - group_id * tiles_per_group;
    tile_m = first_m + (in_group % group_m);
    tile_n = in_group / group_m;
  }

  const int block_m = tile_m * BM;
  const int block_n = tile_n * BN;

  const int tid = static_cast<int>(threadIdx.x); // 0..255
  const int warp = tid >> 5;                     // 0..7
  const int lane = tid & 31;
  const int warp_m = warp >> 1; // 0..3 (each covers 64 rows = 4 x m16)
  const int warp_n = warp & 1;  // 0..1 (each covers 64 cols = 8 x n8)

  const int cr0 = tid >> 2; // 0..63
  const int cc = tid & 3;   // 0..3
  const int sc0 = swiz64_i8(cr0, cc);
  const int sc1 = swiz64_i8(cr0 + 64, cc);
  const int sc2 = swiz64_i8(cr0 + 128, cc);
  const int sc3 = swiz64_i8(cr0 + 192, cc);

  const int gm0 = block_m + cr0;
  const int gm1 = block_m + cr0 + 64;
  const int gm2 = block_m + cr0 + 128;
  const int gm3 = block_m + cr0 + 192;
  const bool vm0 = (gm0 < M);
  const bool vm1 = (gm1 < M);
  const bool vm2 = (gm2 < M);
  const bool vm3 = (gm3 < M);

  const std::int8_t *gA0 =
      A + static_cast<std::size_t>(vm0 ? gm0 : 0) * K + cc * 16;
  const std::int8_t *gA1 =
      A + static_cast<std::size_t>(vm1 ? gm1 : 0) * K + cc * 16;
  const std::int8_t *gA2 =
      A + static_cast<std::size_t>(vm2 ? gm2 : 0) * K + cc * 16;
  const std::int8_t *gA3 =
      A + static_cast<std::size_t>(vm3 ? gm3 : 0) * K + cc * 16;
  const std::int8_t *gB0 =
      W + static_cast<std::size_t>(block_n + cr0) * K + cc * 16;
  const std::int8_t *gB1 =
      W + static_cast<std::size_t>(block_n + cr0 + 64) * K + cc * 16;

  auto issue_all = [&](int st) {
    cp_async_cg_16_pred(&sA[st][cr0][sc0], gA0, vm0);
    cp_async_cg_16_pred(&sA[st][cr0 + 64][sc1], gA1, vm1);
    cp_async_cg_16_pred(&sA[st][cr0 + 128][sc2], gA2, vm2);
    cp_async_cg_16_pred(&sA[st][cr0 + 192][sc3], gA3, vm3);
    cp_async_cg_16(&sB[st][cr0][sc0], gB0);
    cp_async_cg_16(&sB[st][cr0 + 64][sc1], gB1);
    cp_async_commit();
    gA0 += BK;
    gA1 += BK;
    gA2 += BK;
    gA3 += BK;
    gB0 += BK;
    gB1 += BK;
  };

  const int num_k_tiles = K / BK;
  if (num_k_tiles > 0) {
    issue_all(0);
  }
  if (num_k_tiles > 1) {
    issue_all(1);
  }
  if constexpr (STAGES == 4) {
    if (num_k_tiles > 2) {
      issue_all(2);
    }
    if (num_k_tiles > 2) {
      cp_async_wait<2>();
    } else if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
  } else {
    if (num_k_tiles > 1) {
      cp_async_wait<1>();
    } else if (num_k_tiles == 1) {
      cp_async_wait<0>();
    }
  }
  __syncthreads();

  std::int32_t acc[4][8][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      acc[mi][ni][0] = 0;
      acc[mi][ni][1] = 0;
      acc[mi][ni][2] = 0;
      acc[mi][ni][3] = 0;
    }
  }

  const int la_r = warp_m * 64 + (lane & 15);
  const int la_c = lane >> 4;
  const int lb_r = warp_n * 64 + (lane & 7) + ((lane >> 4) * 8);
  const int lb_c = (lane >> 3) & 1;

  // Rows spaced by 16 share identical ((row >> 1) & 3), so swizzled col is constant across mi/nb.
  const int a_c0 = swiz64_i8(la_r, 0 + la_c);
  const int a_c1 = swiz64_i8(la_r, 2 + la_c);
  const int b_c0 = swiz64_i8(lb_r, 0 + lb_c);
  const int b_c1 = swiz64_i8(lb_r, 2 + lb_c);

  std::uint32_t af[2][4][4];
  std::uint32_t bf[2][4][4];
  if (num_k_tiles > 0) {
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      ldmatrix_x4(af[0][mi][0], af[0][mi][1], af[0][mi][2], af[0][mi][3],
                  &sA[0][la_r + mi * 16][a_c0]);
    }
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      ldmatrix_x4(bf[0][nb][0], bf[0][nb][1], bf[0][nb][2], bf[0][nb][3],
                  &sB[0][lb_r + nb * 16][b_c0]);
    }
  }

  auto step_stage = [&]<int ST_CUR, int ST_NXT, int ST_PF>(bool do_pf,
                                                           bool has_2ahead,
                                                           bool has_nxt) {
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      ldmatrix_x4(af[1][nb][0], af[1][nb][1], af[1][nb][2], af[1][nb][3],
                  &sA[ST_CUR][la_r + nb * 16][a_c1]);
      ldmatrix_x4(bf[1][nb][0], bf[1][nb][1], bf[1][nb][2], bf[1][nb][3],
                  &sB[ST_CUR][lb_r + nb * 16][b_c1]);
      if (do_pf) {
        if (nb == 0) {
          cp_async_cg_16_pred(&sA[ST_PF][cr0][sc0], gA0, vm0);
          cp_async_cg_16(&sB[ST_PF][cr0][sc0], gB0);
        } else if (nb == 1) {
          cp_async_cg_16_pred(&sA[ST_PF][cr0 + 64][sc1], gA1, vm1);
          cp_async_cg_16(&sB[ST_PF][cr0 + 64][sc1], gB1);
        } else if (nb == 2) {
          cp_async_cg_16_pred(&sA[ST_PF][cr0 + 128][sc2], gA2, vm2);
        } else {
          cp_async_cg_16_pred(&sA[ST_PF][cr0 + 192][sc3], gA3, vm3);
          cp_async_commit();
        }
      }
      const int n2 = nb * 2;
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8_s32(acc[mi][n2 + 0][0], acc[mi][n2 + 0][1],
                            acc[mi][n2 + 0][2], acc[mi][n2 + 0][3],
                            af[0][mi][0], af[0][mi][1], af[0][mi][2],
                            af[0][mi][3], bf[0][nb][0], bf[0][nb][1]);
        mma_m16n8k32_s8_s32(acc[mi][n2 + 1][0], acc[mi][n2 + 1][1],
                            acc[mi][n2 + 1][2], acc[mi][n2 + 1][3],
                            af[0][mi][0], af[0][mi][1], af[0][mi][2],
                            af[0][mi][3], bf[0][nb][2], bf[0][nb][3]);
      }
    }
    if (do_pf) {
      gA0 += BK;
      gA1 += BK;
      gA2 += BK;
      gA3 += BK;
      gB0 += BK;
      gB1 += BK;
    }
    if (has_nxt) {
      if constexpr (STAGES == 4) {
        if (do_pf) {
          cp_async_wait<2>();
        } else if (has_2ahead) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      } else {
        if (do_pf) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
      }
      __syncthreads();
    }
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      if (has_nxt) {
        ldmatrix_x4(af[0][nb][0], af[0][nb][1], af[0][nb][2], af[0][nb][3],
                    &sA[ST_NXT][la_r + nb * 16][a_c0]);
        ldmatrix_x4(bf[0][nb][0], bf[0][nb][1], bf[0][nb][2], bf[0][nb][3],
                    &sB[ST_NXT][lb_r + nb * 16][b_c0]);
      }
      const int n2 = nb * 2;
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8_s32(acc[mi][n2 + 0][0], acc[mi][n2 + 0][1],
                            acc[mi][n2 + 0][2], acc[mi][n2 + 0][3],
                            af[1][mi][0], af[1][mi][1], af[1][mi][2],
                            af[1][mi][3], bf[1][nb][0], bf[1][nb][1]);
        mma_m16n8k32_s8_s32(acc[mi][n2 + 1][0], acc[mi][n2 + 1][1],
                            acc[mi][n2 + 1][2], acc[mi][n2 + 1][3],
                            af[1][mi][0], af[1][mi][1], af[1][mi][2],
                            af[1][mi][3], bf[1][nb][2], bf[1][nb][3]);
      }
    }
  };

  int kt = 0;
  if constexpr (STAGES == 4) {
    for (; kt + 7 <= num_k_tiles; kt += 4) {
      step_stage.template operator()<0, 1, 3>(true, true, true);
      step_stage.template operator()<1, 2, 0>(true, true, true);
      step_stage.template operator()<2, 3, 1>(true, true, true);
      step_stage.template operator()<3, 0, 2>(true, true, true);
    }
    int rem_st = 0;
    for (; kt < num_k_tiles; ++kt) {
      const bool dp = (kt + 3 < num_k_tiles);
      const bool h2 = (kt + 2 < num_k_tiles);
      const bool hn = (kt + 1 < num_k_tiles);
      if (rem_st == 0) {
        step_stage.template operator()<0, 1, 3>(dp, h2, hn);
        rem_st = 1;
      } else if (rem_st == 1) {
        step_stage.template operator()<1, 2, 0>(dp, h2, hn);
        rem_st = 2;
      } else if (rem_st == 2) {
        step_stage.template operator()<2, 3, 1>(dp, h2, hn);
        rem_st = 3;
      } else {
        step_stage.template operator()<3, 0, 2>(dp, h2, hn);
        rem_st = 0;
      }
    }
  } else {
    for (; kt + 5 <= num_k_tiles; kt += 3) {
      step_stage.template operator()<0, 1, 2>(true, true, true);
      step_stage.template operator()<1, 2, 0>(true, true, true);
      step_stage.template operator()<2, 0, 1>(true, true, true);
    }
    int rem_st = 0;
    for (; kt < num_k_tiles; ++kt) {
      const bool dp = (kt + 2 < num_k_tiles);
      const bool hn = (kt + 1 < num_k_tiles);
      if (rem_st == 0) {
        step_stage.template operator()<0, 1, 2>(dp, dp, hn);
        rem_st = 1;
      } else if (rem_st == 1) {
        step_stage.template operator()<1, 2, 0>(dp, dp, hn);
        rem_st = 2;
      } else {
        step_stage.template operator()<2, 0, 1>(dp, dp, hn);
        rem_st = 0;
      }
    }
  }
  __syncthreads();

  // Coalesced 128-byte (uint4 = 8 BF16) SMEM-staged epilogue (fits in 72 KiB SMEM):
  //   !HAS_RESIDUAL: single-pass sOut_bf16[256][136] (69.6 KiB + scales/bias <= 71.7 KiB)
  //   HAS_RESIDUAL:  two-half full-FP32 sOut_f32[128][132] (67.6 KiB + scales/bias/gate <= 70.1 KiB)
  if constexpr (!HAS_RESIDUAL) {
    constexpr int STRIDE = 136;
    auto *sOut = reinterpret_cast<__nv_bfloat16 *>(smem);
    auto *s_as = reinterpret_cast<float *>(sOut + BM * STRIDE);
    auto *s_ws = s_as + BM;
    auto *s_bias = s_ws + BN;
    s_as[tid] = (block_m + tid < M) ? A_scales[block_m + tid] : 0.0F;
    if (tid < BN) {
      const int gn = block_n + tid;
      s_ws[tid] = W_scales[gn];
      if constexpr (HAS_BIAS) {
        s_bias[tid] = __bfloat162float(bias[gn]);
      }
    }
    __syncthreads();

    const int grp = lane >> 2;
    const int t = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int lm0 = warp_m * 64 + mi * 16 + grp;
      const int lm1 = lm0 + 8;
      const float as0 = s_as[lm0];
      const float as1 = s_as[lm1];
      #pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int ln = warp_n * 64 + ni * 8 + t * 2;
        const float ws0 = s_ws[ln + 0];
        const float ws1 = s_ws[ln + 1];
        float v0 = __int2float_rn(acc[mi][ni][0]) * (as0 * ws0);
        float v1 = __int2float_rn(acc[mi][ni][1]) * (as0 * ws1);
        float v2 = __int2float_rn(acc[mi][ni][2]) * (as1 * ws0);
        float v3 = __int2float_rn(acc[mi][ni][3]) * (as1 * ws1);
        if constexpr (HAS_BIAS) {
          const float b0 = s_bias[ln + 0];
          const float b1 = s_bias[ln + 1];
          v0 += b0;
          v1 += b1;
          v2 += b0;
          v3 += b1;
        }
        *reinterpret_cast<__nv_bfloat162 *>(sOut + lm0 * STRIDE + ln) =
            __floats2bfloat162_rn(v0, v1);
        *reinterpret_cast<__nv_bfloat162 *>(sOut + lm1 * STRIDE + ln) =
            __floats2bfloat162_rn(v2, v3);
      }
    }
    __syncthreads();

    const int row_base = tid >> 4; // 0..15
    const int ln = (tid & 15) << 3;
    const int gn = block_n + ln;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int lm = row_base + i * 16;
      const int gm = block_m + lm;
      if (gm < M) {
        *reinterpret_cast<uint4 *>(Out + static_cast<std::size_t>(gm) * N +
                                   gn) =
            *reinterpret_cast<const uint4 *>(sOut + lm * STRIDE + ln);
      }
    }
  } else {
    constexpr int STRIDE = 132;
    auto *sOut = reinterpret_cast<float *>(smem);
    auto *s_as = sOut + 128 * STRIDE;
    auto *s_ws = s_as + BM;
    auto *s_bias = s_ws + BN;
    auto *s_gate = HAS_3SEG_GATE ? s_bias : (s_bias + BN);
    s_as[tid] = (block_m + tid < M) ? A_scales[block_m + tid] : 0.0F;
    if (tid < BN) {
      const int gn = block_n + tid;
      s_ws[tid] = W_scales[gn];
      if constexpr (HAS_BIAS) {
        s_bias[tid] = __bfloat162float(bias[gn]);
      }
      if constexpr (HAS_3SEG_GATE) {
        const std::size_t mod_stride = 6U * static_cast<std::size_t>(N);
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
          s_gate[s * BN + tid] = __bfloat162float(
              res_gate[static_cast<std::size_t>(s) * mod_stride + gate_offset +
                       gn]);
        }
      } else if constexpr (HAS_RES_GATE) {
        s_gate[tid] = __bfloat162float(res_gate[gn]);
      }
    }
    __syncthreads();

    const int grp = lane >> 2;
    const int t = lane & 3;
    const int row_base = tid >> 4;
    const int ln_store = (tid & 15) << 3;
    const int gn_store = block_n + ln_store;
    float gt_r[8];
    if constexpr (HAS_RES_GATE && !HAS_3SEG_GATE) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        gt_r[j] = s_gate[ln_store + j];
      }
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      if ((warp_m >> 1) == half) {
        const int sub_wm = warp_m & 1;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int lm0 = sub_wm * 64 + mi * 16 + grp;
          const int lm1 = lm0 + 8;
          const float as0 = s_as[half * 128 + lm0];
          const float as1 = s_as[half * 128 + lm1];
          #pragma unroll
          for (int ni = 0; ni < 8; ++ni) {
            const int ln = warp_n * 64 + ni * 8 + t * 2;
            const float ws0 = s_ws[ln + 0];
            const float ws1 = s_ws[ln + 1];
            float v0 = __int2float_rn(acc[mi][ni][0]) * (as0 * ws0);
            float v1 = __int2float_rn(acc[mi][ni][1]) * (as0 * ws1);
            float v2 = __int2float_rn(acc[mi][ni][2]) * (as1 * ws0);
            float v3 = __int2float_rn(acc[mi][ni][3]) * (as1 * ws1);
            if constexpr (HAS_BIAS) {
              const float b0 = s_bias[ln + 0];
              const float b1 = s_bias[ln + 1];
              v0 += b0;
              v1 += b1;
              v2 += b0;
              v3 += b1;
            }
            *reinterpret_cast<float2 *>(sOut + lm0 * STRIDE + ln) =
                make_float2(v0, v1);
            *reinterpret_cast<float2 *>(sOut + lm1 * STRIDE + ln) =
                make_float2(v2, v3);
          }
        }
      }
      __syncthreads();

      uint4 r_vec[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int gm = block_m + half * 128 + row_base + i * 16;
        if (gm < M) {
          r_vec[i] = __ldg(reinterpret_cast<const uint4 *>(
              residual + static_cast<std::size_t>(gm) * N + gn_store));
        }
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int lm = row_base + i * 16;
        const int gm = block_m + half * 128 + lm;
        if (gm < M) {
          const float4 v0 = *reinterpret_cast<const float4 *>(
              sOut + lm * STRIDE + ln_store);
          const float4 v1 = *reinterpret_cast<const float4 *>(
              sOut + lm * STRIDE + ln_store + 4);
          auto fma2 = [](float a, float b, float ga, float gb,
                         std::uint32_t rb) -> std::uint32_t {
            const float2 rf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162 *>(&rb));
            __nv_bfloat162 o;
            if constexpr (HAS_RES_GATE) {
              o = __floats2bfloat162_rn(__fmaf_rn(a, ga, rf.x),
                                        __fmaf_rn(b, gb, rf.y));
            } else {
              o = __floats2bfloat162_rn(a + rf.x, b + rf.y);
            }
            return *reinterpret_cast<const std::uint32_t *>(&o);
          };
          const float *gt = gt_r;
          if constexpr (HAS_3SEG_GATE) {
            const int g_row = row_offset + gm;
            const int seg =
                (row_mod_ids != nullptr)
                    ? static_cast<int>(row_mod_ids[g_row])
                    : ((g_row < seg1) ? 0 : ((g_row < seg2) ? 1 : 2));
            gt = s_gate + seg * BN + ln_store;
          }
          uint4 out_v;
          out_v.x = fma2(v0.x, v0.y, HAS_RES_GATE ? gt[0] : 1.0F,
                         HAS_RES_GATE ? gt[1] : 1.0F, r_vec[i].x);
          out_v.y = fma2(v0.z, v0.w, HAS_RES_GATE ? gt[2] : 1.0F,
                         HAS_RES_GATE ? gt[3] : 1.0F, r_vec[i].y);
          out_v.z = fma2(v1.x, v1.y, HAS_RES_GATE ? gt[4] : 1.0F,
                         HAS_RES_GATE ? gt[5] : 1.0F, r_vec[i].z);
          out_v.w = fma2(v1.z, v1.w, HAS_RES_GATE ? gt[6] : 1.0F,
                         HAS_RES_GATE ? gt[7] : 1.0F, r_vec[i].w);
          *reinterpret_cast<uint4 *>(
              Out + static_cast<std::size_t>(gm) * N + gn_store) = out_v;
        }
      }
      __syncthreads();
    }
  }
  }
}

template <typename Fn>
inline void dispatch_int8_swizzle(int sw, Fn &&fn) {
  if (sw <= 1) {
    fn.template operator()<1>();
  } else if (sw <= 4) {
    fn.template operator()<4>();
  } else if (sw <= 8) {
    fn.template operator()<8>();
  } else {
    fn.template operator()<16>();
  }
}

template <typename Fn>
inline void dispatch_int8_stages(Fn &&fn) {
#if defined(MDIT_HAS_SM80) && MDIT_HAS_SM80
  if (current_device_profile().max_smem_per_mp >= 160 * 1024) {
    fn.template operator()<4>();
    return;
  }
#endif
  fn.template operator()<3>();
}

template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
void launch_int8_gemm_cfg(cudaStream_t stream, Int8GemmConfig cfg,
                          const std::int8_t *a_i8, const float *a_scales,
                          const std::int8_t *w_i8, const float *w_scales,
                          const __nv_bfloat16 *bias,
                          const __nv_bfloat16 *residual,
                          const __nv_bfloat16 *res_gate,
                          __nv_bfloat16 *out_bf16, int m, int n, int k) {
  const int sw = std::max<int>(1, static_cast<int>(cfg.swizzle_m));
  if (cfg.tile == Int8GemmTile::TILE_256x128x64 && (n & 127) == 0) {
    const int num_m = (m + 255) / 256;
    const int num_n = n / 128;
    dispatch_int8_stages([&]<int ST>() {
      constexpr int SMEM_BYTES = ST * 24 * 1024;
      dispatch_int8_swizzle(sw, [&]<int SW>() {
        constexpr auto fn =
            int8_gemm_256x128x64_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE,
                                        false, SW, ST>;
        ensure_dynamic_shared_int8<fn, SMEM_BYTES>();
        fn<<<num_m * num_n, 256, SMEM_BYTES, stream>>>(
            a_i8, a_scales, Projections<1>{{{w_i8, w_scales, out_bf16}}},
            bias, residual, res_gate, m, n, k, 0, 0, 0, 0, nullptr);
      });
    });
    check_cuda(cudaPeekAtLastError(), "Launch int8_gemm_256x128x64_kernel");
  } else if (cfg.tile == Int8GemmTile::TILE_128x128x64 && (n & 127) == 0) {
    const int num_m = (m + 127) / 128;
    const int num_n = n / 128;
    dispatch_int8_stages([&]<int ST>() {
      constexpr int SMEM_BYTES = ST * 16 * 1024;
      dispatch_int8_swizzle(sw, [&]<int SW>() {
        constexpr auto fn =
            int8_gemm_128x128x64_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE,
                                        false, SW, ST>;
        if constexpr (SMEM_BYTES > 48 * 1024) {
          ensure_dynamic_shared_int8<fn, SMEM_BYTES>();
        } else {
          ensure_max_shared_int8<fn>();
        }
        fn<<<num_m * num_n, 256, SMEM_BYTES, stream>>>(
            a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate, out_bf16,
            m, n, k, 0, 0, 0, 0, nullptr);
      });
    });
    check_cuda(cudaPeekAtLastError(), "Launch int8_gemm_128x128x64_kernel");
  } else if (cfg.tile == Int8GemmTile::TILE_128x64x64 && (n & 63) == 0) {
    const int num_m = (m + 127) / 128;
    const int num_n = n / 64;
    dispatch_int8_stages([&]<int ST>() {
      dispatch_int8_swizzle(sw, [&]<int SW>() {
        constexpr auto fn =
            int8_gemm_128x64x64_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE, SW,
                                       ST>;
        ensure_max_shared_int8<fn>();
        fn<<<num_m * num_n, 128, 0, stream>>>(a_i8, a_scales, w_i8, w_scales,
                                              bias, residual, res_gate,
                                              out_bf16, m, n, k);
      });
    });
    check_cuda(cudaPeekAtLastError(), "Launch int8_gemm_128x64x64_kernel");
  } else {
    constexpr auto fn =
        int8_gemm_32x128x64_kernel<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE>;
    ensure_max_shared_int8<fn>();
    const dim3 grid(static_cast<unsigned>((n + 127) / 128),
                    static_cast<unsigned>((m + 31) / 32));
    fn<<<grid, 128, 0, stream>>>(a_i8, a_scales, w_i8, w_scales, bias, residual,
                                 res_gate, out_bf16, m, n, k);
    check_cuda(cudaPeekAtLastError(), "Launch int8_gemm_32x128x64_kernel");
  }
}

template <bool HAS_BIAS, bool HAS_RESIDUAL, bool HAS_RES_GATE>
void dispatch_int8_gemm(cudaStream_t stream, const std::int8_t *a_i8,
                        const float *a_scales, const std::int8_t *w_i8,
                        const float *w_scales, const __nv_bfloat16 *bias,
                        const __nv_bfloat16 *residual,
                        const __nv_bfloat16 *res_gate, __nv_bfloat16 *out_bf16,
                        int m, int n, int k) {
  constexpr std::uint32_t kFlags =
      (HAS_BIAS ? 1U : 0U) | (HAS_RESIDUAL ? 2U : 0U) | (HAS_RES_GATE ? 4U : 0U);
  const Int8GemmConfig cfg = autotune_select_int8_gemm(m, n, k, kFlags, stream);
  launch_int8_gemm_cfg<HAS_BIAS, HAS_RESIDUAL, HAS_RES_GATE>(
      stream, cfg, a_i8, a_scales, w_i8, w_scales, bias, residual, res_gate,
      out_bf16, m, n, k);
}

void launch_int8_gemm_3seg_cfg(
    cudaStream_t stream, Int8GemmConfig cfg, const std::int8_t *a_i8,
    const float *a_scales, const std::int8_t *w_i8, const float *w_scales,
    __nv_bfloat16 *residual_io, const __nv_bfloat16 *mod_5seg, int seg1,
    int seg2, int gate_offset, int row_offset, int m, int n, int k,
    const std::uint8_t *row_mod_ids) {
  const int sw = std::max<int>(1, static_cast<int>(cfg.swizzle_m));
  if (cfg.tile == Int8GemmTile::TILE_256x128x64) {
    const int num_m = (m + 255) / 256;
    const int num_n = n / 128;
    dispatch_int8_stages([&]<int ST>() {
      constexpr int SMEM_BYTES = ST * 24 * 1024;
      dispatch_int8_swizzle(sw, [&]<int SW>() {
        constexpr auto fn =
            int8_gemm_256x128x64_kernel<false, true, true, true, SW, ST>;
        ensure_dynamic_shared_int8<fn, SMEM_BYTES>();
        fn<<<num_m * num_n, 256, SMEM_BYTES, stream>>>(
            a_i8, a_scales, Projections<1>{{{w_i8, w_scales, residual_io}}},
            nullptr, residual_io, mod_5seg, m, n, k, seg1, seg2, gate_offset,
            row_offset,
            row_mod_ids);
      });
    });
    check_cuda(cudaPeekAtLastError(),
               "Launch int8_gemm_256x128x64_kernel (3seg gated residual)");
  } else {
    const int num_m = (m + 127) / 128;
    const int num_n = n / 128;
    dispatch_int8_stages([&]<int ST>() {
      constexpr int SMEM_BYTES = ST * 16 * 1024;
      dispatch_int8_swizzle(sw, [&]<int SW>() {
        constexpr auto fn =
            int8_gemm_128x128x64_kernel<false, true, true, true, SW, ST>;
        if constexpr (SMEM_BYTES > 48 * 1024) {
          ensure_dynamic_shared_int8<fn, SMEM_BYTES>();
        } else {
          ensure_max_shared_int8<fn>();
        }
        fn<<<num_m * num_n, 256, SMEM_BYTES, stream>>>(
            a_i8, a_scales, w_i8, w_scales, nullptr, residual_io, mod_5seg,
            residual_io, m, n, k, seg1, seg2, gate_offset, row_offset,
            row_mod_ids);
      });
    });
    check_cuda(cudaPeekAtLastError(),
               "Launch int8_gemm_128x128x64_kernel (3seg gated residual)");
  }
}

} // namespace

void convrot256_host_inplace(float *data, int rows, int cols) {
  if (cols <= 0 || (cols & 255) != 0) {
    throw std::invalid_argument(
        "convrot256_host_inplace requires cols divisible by 256");
  }
  auto h4 = [](float &a0, float &a1, float &a2, float &a3) {
    const float s = (a0 + a1) + (a2 + a3);
    const float y0 = s - 2.0F * a3;
    const float y1 = s - 2.0F * a2;
    const float y2 = s - 2.0F * a1;
    const float y3 = s - 2.0F * a0;
    a0 = y0;
    a1 = y1;
    a2 = y2;
    a3 = y3;
  };
  const int num_groups = cols >> 8;
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<std::size_t>(r) * cols;
    for (int g = 0; g < num_groups; ++g) {
      float *grp = row + (g << 8);
      for (int stride = 1; stride <= 64; stride <<= 2) {
        const int block = stride << 2;
        for (int b = 0; b < 256; b += block) {
          for (int i = 0; i < stride; ++i) {
            h4(grp[b + i], grp[b + i + stride], grp[b + i + 2 * stride],
               grp[b + i + 3 * stride]);
          }
        }
      }
      for (int i = 0; i < 256; ++i) {
        grp[i] *= 0.0625F;
      }
    }
  }
}

void fused_rmsnorm_adaln_3seg_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_5seg,
    std::int8_t *out_i8, float *out_row_scales, int rows, int cols, float eps,
    int seg1, int seg2, int sub_offset, int row_offset, int padded_rows,
    const std::uint8_t *row_mod_ids) {
  const int launch_rows = (padded_rows > rows) ? padded_rows : rows;
  if (launch_rows <= 0) {
    return;
  }
  if (cols != 5376) {
    throw std::invalid_argument(
        "fused_rmsnorm_adaln_3seg_convrot256_quant requires cols == 5376");
  }
  fast_rmsnorm_adaln_3seg_convrot256_quant_i8_kernel<7, 3>
      <<<launch_rows, 224, 0, stream>>>(x_bf16, norm_w, mod_5seg, out_i8,
                                        out_row_scales, rows, eps, seg1, seg2,
                                        sub_offset, row_offset, row_mod_ids);
  check_cuda(cudaPeekAtLastError(),
             "Launch fast_rmsnorm_adaln_3seg_convrot256_quant_i8");
}

void int8_gemm_3seg_gated_residual(
    cudaStream_t stream, const std::int8_t *a_i8, const float *a_scales,
    const std::int8_t *w_i8, const float *w_scales, __nv_bfloat16 *residual_io,
    const __nv_bfloat16 *mod_5seg, int seg1, int seg2, int gate_offset,
    int row_offset, int m, int n, int k, const std::uint8_t *row_mod_ids) {
  if (m <= 0 || n <= 0 || k <= 0) {
    return;
  }
  if ((k & 63) != 0 || (n & 127) != 0) {
    throw std::invalid_argument(
        "int8_gemm_3seg_gated_residual requires K % 64 == 0 and N % 128 == 0");
  }
  const Int8GemmConfig cfg = autotune_select_int8_gemm(m, n, k, 8U, stream);
  launch_int8_gemm_3seg_cfg(stream, cfg, a_i8, a_scales, w_i8, w_scales,
                            residual_io, mod_5seg, seg1, seg2, gate_offset,
                            row_offset, m, n, k, row_mod_ids);
}

void convrot256_quant_rows(cudaStream_t stream, const __nv_bfloat16 *x_bf16,
                              std::int8_t *out_i8, float *out_row_scales,
                              int rows, int cols, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::NONE>(stream, x_bf16, nullptr, nullptr,
                                           nullptr, nullptr, out_i8,
                                           out_row_scales, rows, cols, 0.0F,
                                           padded_rows);
}

void fused_rmsnorm_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::RMSNORM_WEIGHTED>(
      stream, x_bf16, nullptr, norm_w, nullptr, nullptr, out_i8, out_row_scales,
      rows, cols, eps, padded_rows);
}

void fused_rmsnorm_adaln_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_scale,
    const __nv_bfloat16 *mod_shift, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::RMSNORM_ADALN>(
      stream, x_bf16, nullptr, norm_w, mod_scale, mod_shift, out_i8,
      out_row_scales, rows, cols, eps, padded_rows);
}

void fused_situ_convrot256_quant(cudaStream_t stream,
                                    const __nv_bfloat16 *up_gate_bf16,
                                    std::int8_t *out_i8, float *out_row_scales,
                                    int rows, int ffn_dim, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::SITU_CONCAT>(
      stream, up_gate_bf16, nullptr, nullptr, nullptr, nullptr, out_i8,
      out_row_scales, rows, ffn_dim, 0.0F, padded_rows);
}

void fused_rmsnorm_add1_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, float eps, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::RMSNORM_ADD1>(
      stream, x_bf16, nullptr, norm_w, nullptr, nullptr, out_i8, out_row_scales,
      rows, cols, eps, padded_rows);
}

void fused_swiglu_split_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *gate_bf16,
    const __nv_bfloat16 *up_bf16, std::int8_t *out_i8, float *out_row_scales,
    int rows, int cols, int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::SWIGLU_SPLIT>(
      stream, gate_bf16, up_bf16, nullptr, nullptr, nullptr, out_i8,
      out_row_scales, rows, cols, 0.0F, padded_rows);
}

void fused_swiglu_concat_convrot256_quant(
    cudaStream_t stream, const __nv_bfloat16 *gate_up_bf16,
    std::int8_t *out_i8, float *out_row_scales, int rows, int ffn_dim,
    int padded_rows) {
  launch_convrot_quant<ConvRotPreOp::SWIGLU_CONCAT>(
      stream, gate_up_bf16, nullptr, nullptr, nullptr, nullptr, out_i8,
      out_row_scales, rows, ffn_dim, 0.0F, padded_rows);
}

void unpack_w4a8_asym_to_i8(cudaStream_t stream, const std::int8_t *qdata,
                            const std::uint8_t *s_rel_fp8,
                            const float *codebook16, std::int8_t *out_i8, int n,
                            int k) {
  if ((k & 15) != 0) {
    throw std::invalid_argument("unpack_w4a8_asym_to_i8 requires K % 16 == 0");
  }
  const int groups = k >> 4;
  const std::size_t total_groups =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(groups);
  const int threads = 256;
  const int blocks = static_cast<int>((total_groups + threads - 1) / threads);
  unpack_w4a8_asym_to_i8_kernel<<<blocks, threads, 0, stream>>>(
      qdata, s_rel_fp8, codebook16, out_i8, n, groups);
  check_cuda(cudaPeekAtLastError(), "Launch unpack_w4a8_asym_to_i8_kernel");
}

void quant_swiglu_bf16_12288(cudaStream_t stream, const __nv_bfloat16 *gate_up,
                             std::int8_t *out, float *scales, int rows,
                             int padded_rows) {
  if (rows <= 0 || padded_rows < rows)
    throw std::invalid_argument("Invalid SwiGLU row count");
  fast_convrot256_quant_i8_kernel<ConvRotPreOp::SWIGLU_BF16_CONCAT, 16, 3>
      <<<padded_rows, 512, 0, stream>>>(gate_up, nullptr, nullptr, nullptr,
                                       nullptr, out, scales, rows, 0.F);
  check_cuda(cudaPeekAtLastError(), "Launch BF16 SwiGLU ConvRot");
}

void int8_qkv(cudaStream_t stream, const std::int8_t *input,
              const float *scales, const Int8Projection (&qkv)[3], int m,
              int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0 || n % 128 || k % 64)
    throw std::invalid_argument("Invalid INT8 QKV shape");
  const auto cfg = autotune_select_int8_gemm(m, n, k, 0U, stream);
  if (cfg.tile != Int8GemmTile::TILE_256x128x64) {
    for (const auto &p : qkv)
      launch_int8_gemm_cfg<false, false, false>(
          stream, cfg, input, scales, p.weight, p.scales, nullptr, nullptr,
          nullptr, p.out, m, n, k);
    return;
  }
  const Projections<3> proj{{qkv[0], qkv[1], qkv[2]}};
  const dim3 grid(((m + 255) / 256) * (n / 128), 3);
  dispatch_int8_stages([&]<int ST>() {
    constexpr int bytes = ST * 24 * 1024;
    dispatch_int8_swizzle(cfg.swizzle_m, [&]<int SW>() {
      constexpr auto fn =
          int8_gemm_256x128x64_kernel<false, false, false, false, SW, ST, 3>;
      ensure_dynamic_shared_int8<fn, bytes>();
      fn<<<grid, 256, bytes, stream>>>(input, scales, proj, nullptr, nullptr,
                                       nullptr, m, n, k, 0, 0, 0, 0, nullptr);
    });
  });
  check_cuda(cudaPeekAtLastError(), "Launch INT8 QKV");
}

void int8_gemm(cudaStream_t stream, const std::int8_t *a_i8,
                    const float *a_scales, const std::int8_t *w_i8,
                    const float *w_scales, const __nv_bfloat16 *bias,
                    const __nv_bfloat16 *residual,
                    const __nv_bfloat16 *res_gate, __nv_bfloat16 *out_bf16,
                    int m, int n, int k) {
  if (m <= 0 || n <= 0 || k <= 0) {
    return;
  }
  if ((k & 63) != 0 || (n & 15) != 0) {
    throw std::invalid_argument(
        "int8_gemm requires K % 64 == 0 and N % 16 == 0");
  }
  const bool has_bias = (bias != nullptr);
  const bool has_res = (residual != nullptr);
  const bool has_gate = has_res && (res_gate != nullptr);
  if (!has_bias && !has_res) {
    dispatch_int8_gemm<false, false, false>(stream, a_i8, a_scales, w_i8,
                                            w_scales, bias, residual, res_gate,
                                            out_bf16, m, n, k);
  } else if (has_bias && !has_res) {
    dispatch_int8_gemm<true, false, false>(stream, a_i8, a_scales, w_i8,
                                           w_scales, bias, residual, res_gate,
                                           out_bf16, m, n, k);
  } else if (!has_bias && has_res && !has_gate) {
    dispatch_int8_gemm<false, true, false>(stream, a_i8, a_scales, w_i8,
                                           w_scales, bias, residual, res_gate,
                                           out_bf16, m, n, k);
  } else if (!has_bias && has_res && has_gate) {
    dispatch_int8_gemm<false, true, true>(stream, a_i8, a_scales, w_i8,
                                          w_scales, bias, residual, res_gate,
                                          out_bf16, m, n, k);
  } else if (has_bias && has_res && !has_gate) {
    dispatch_int8_gemm<true, true, false>(stream, a_i8, a_scales, w_i8,
                                          w_scales, bias, residual, res_gate,
                                          out_bf16, m, n, k);
  } else {
    dispatch_int8_gemm<true, true, true>(stream, a_i8, a_scales, w_i8, w_scales,
                                         bias, residual, res_gate, out_bf16, m,
                                         n, k);
  }
}

void benchmark_int8_gemm_candidates(DeviceId device, int m, int n, int k,
                                    std::uint32_t flags, int warmup, int iters,
                                    Int8GemmConfig &out_best, float &out_best_ms,
                                    float &out_baseline_ms) {
  DeviceGuard guard(device);
  const DeviceProfile &prof = query_device_profile(device);
  Stream stream(device);

  const bool is_3seg = (flags & 8U) != 0U;
  const bool has_bias = !is_3seg && ((flags & 1U) != 0U);
  const bool has_res = is_3seg || ((flags & 2U) != 0U);
  const bool has_gate = !is_3seg && has_res && ((flags & 4U) != 0U);

  DeviceBuffer<std::int8_t> d_a(device, static_cast<std::size_t>(m) * k);
  DeviceBuffer<float> d_as(device, static_cast<std::size_t>(m));
  DeviceBuffer<std::int8_t> d_w(device, static_cast<std::size_t>(n) * k);
  DeviceBuffer<float> d_ws(device, static_cast<std::size_t>(n));
  DeviceBuffer<__nv_bfloat16> d_out(device, static_cast<std::size_t>(m) * n);
  DeviceBuffer<__nv_bfloat16> d_bias;
  DeviceBuffer<__nv_bfloat16> d_res;
  DeviceBuffer<__nv_bfloat16> d_gate;

  check_cuda(cudaMemsetAsync(d_a.data(), 1, d_a.bytes(), stream.get()),
             "Init bench INT8 A");
  check_cuda(cudaMemsetAsync(d_w.data(), 1, d_w.bytes(), stream.get()),
             "Init bench INT8 W");
  check_cuda(cudaMemsetAsync(d_as.data(), 0, d_as.bytes(), stream.get()),
             "Init bench INT8 A scales");
  check_cuda(cudaMemsetAsync(d_ws.data(), 0, d_ws.bytes(), stream.get()),
             "Init bench INT8 W scales");
  check_cuda(cudaMemsetAsync(d_out.data(), 0, d_out.bytes(), stream.get()),
             "Init bench INT8 Out");
  if (has_bias) {
    d_bias = DeviceBuffer<__nv_bfloat16>(device, static_cast<std::size_t>(n));
    check_cuda(cudaMemsetAsync(d_bias.data(), 0, d_bias.bytes(), stream.get()),
               "Init bench INT8 bias");
  }
  if (has_res && !is_3seg) {
    d_res =
        DeviceBuffer<__nv_bfloat16>(device, static_cast<std::size_t>(m) * n);
    check_cuda(cudaMemsetAsync(d_res.data(), 0, d_res.bytes(), stream.get()),
               "Init bench INT8 residual");
  }
  if (is_3seg) {
    d_gate = DeviceBuffer<__nv_bfloat16>(device,
                                         static_cast<std::size_t>(5 * 6) * n);
    check_cuda(cudaMemsetAsync(d_gate.data(), 0, d_gate.bytes(), stream.get()),
               "Init bench INT8 3seg mod");
  } else if (has_gate) {
    d_gate = DeviceBuffer<__nv_bfloat16>(device, static_cast<std::size_t>(n));
    check_cuda(cudaMemsetAsync(d_gate.data(), 0, d_gate.bytes(), stream.get()),
               "Init bench INT8 gate");
  }

  auto run_once = [&](Int8GemmConfig cfg) {
    if (is_3seg) {
      launch_int8_gemm_3seg_cfg(stream.get(), cfg, d_a.data(), d_as.data(),
                                d_w.data(), d_ws.data(), d_out.data(),
                                d_gate.data(), m / 4, m / 2, 0, 0, m, n, k,
                                nullptr);
    } else if (!has_bias && !has_res) {
      launch_int8_gemm_cfg<false, false, false>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          nullptr, nullptr, nullptr, d_out.data(), m, n, k);
    } else if (has_bias && !has_res) {
      launch_int8_gemm_cfg<true, false, false>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          d_bias.data(), nullptr, nullptr, d_out.data(), m, n, k);
    } else if (!has_bias && has_res && !has_gate) {
      launch_int8_gemm_cfg<false, true, false>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          nullptr, d_res.data(), nullptr, d_out.data(), m, n, k);
    } else if (!has_bias && has_res && has_gate) {
      launch_int8_gemm_cfg<false, true, true>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          nullptr, d_res.data(), d_gate.data(), d_out.data(), m, n, k);
    } else if (has_bias && has_res && !has_gate) {
      launch_int8_gemm_cfg<true, true, false>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          d_bias.data(), d_res.data(), nullptr, d_out.data(), m, n, k);
    } else {
      launch_int8_gemm_cfg<true, true, true>(
          stream.get(), cfg, d_a.data(), d_as.data(), d_w.data(), d_ws.data(),
          d_bias.data(), d_res.data(), d_gate.data(), d_out.data(), m, n, k);
    }
  };

  std::vector<Int8GemmConfig> candidates;
  const std::array<std::uint8_t, 4> swizzles = {1, 4, 8, 16};
  auto push_tile = [&](Int8GemmTile tile, int bm) {
    const int tm = (m + bm - 1) / bm;
    for (std::uint8_t sw : swizzles) {
      if (sw > 1 && static_cast<int>(sw) > tm * 2) {
        continue;
      }
      candidates.push_back(Int8GemmConfig{tile, sw});
    }
  };

  if (is_3seg) {
    if ((n & 127) == 0) {
      push_tile(Int8GemmTile::TILE_128x128x64, 128);
      if (prof.max_smem_per_block_optin >= 72 * 1024) {
        push_tile(Int8GemmTile::TILE_256x128x64, 256);
      }
    }
  } else {
    if (m <= 256) {
      candidates.push_back(Int8GemmConfig{Int8GemmTile::TILE_32x128x64, 1});
    }
    if ((n & 63) == 0) {
      push_tile(Int8GemmTile::TILE_128x64x64, 128);
    }
    if ((n & 127) == 0) {
      push_tile(Int8GemmTile::TILE_128x128x64, 128);
      if (m >= 256 && prof.max_smem_per_block_optin >= 72 * 1024) {
        push_tile(Int8GemmTile::TILE_256x128x64, 256);
      }
    }
  }
  if (candidates.empty()) {
    candidates.push_back(heuristic_int8_gemm(prof, m, n, k, flags));
  }

  const Int8GemmConfig base_cfg = heuristic_int8_gemm(prof, m, n, k, flags);
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  check_cuda(cudaEventCreate(&ev0), "Create tune ev0");
  check_cuda(cudaEventCreate(&ev1), "Create tune ev1");

  auto measure = [&](Int8GemmConfig cfg) -> float {
    for (int w = 0; w < warmup; ++w) {
      run_once(cfg);
    }
    stream.synchronize();
    std::vector<float> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int it = 0; it < iters; ++it) {
      check_cuda(cudaEventRecord(ev0, stream.get()), "Record tune ev0");
      run_once(cfg);
      check_cuda(cudaEventRecord(ev1, stream.get()), "Record tune ev1");
      check_cuda(cudaEventSynchronize(ev1), "Sync tune ev1");
      float ms = 0.0F;
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "Elapsed tune time");
      samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };

  float best_ms = 1.0e30F;
  float base_ms = -1.0F;
  Int8GemmConfig best_cfg = base_cfg;

  for (const auto &cfg : candidates) {
    const float ms = measure(cfg);
    if (cfg.tile == base_cfg.tile && cfg.swizzle_m == base_cfg.swizzle_m) {
      base_ms = ms;
    }
    if (ms < best_ms) {
      best_ms = ms;
      best_cfg = cfg;
    }
  }
  if (base_ms < 0.0F) {
    base_ms = measure(base_cfg);
    if (base_ms < best_ms) {
      best_ms = base_ms;
      best_cfg = base_cfg;
    }
  }

  (void)cudaEventDestroy(ev0);
  (void)cudaEventDestroy(ev1);

  out_best = best_cfg;
  out_best_ms = best_ms;
  out_baseline_ms = base_ms;
}

} // namespace mdit::gpu
