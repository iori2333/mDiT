#include "models/minimax_h3/ops/dit.hpp"
#include "cuda/runtime.hpp"

#include <cub/block/block_reduce.cuh>

#include <cmath>
#include <stdexcept>

namespace mdit::models::minimax_h3::ops {

using namespace mdit::gpu;
namespace {

constexpr int THREADS = 256;

__global__ void add_bias_f32_kernel(float *__restrict__ out,
                                    const float *__restrict__ bias, int rows,
                                    int cols) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    out[idx] += bias[idx % static_cast<std::size_t>(cols)];
  }
}

__global__ void adaln_proj_5seg_kernel(const __half *__restrict__ w_f16,
                                       const __half *__restrict__ b_f16,
                                       const float *__restrict__ t_4x8,
                                       __nv_bfloat16 *__restrict__ out_bf16,
                                       int hidden) {
  // 5 active segments:
  //   seg 0 = text (mod 1, t_v), seg 1 = audio (mod 2, t_a),
  //   seg 2 = video/vision (mod 0, t_v), seg 3 = cond/ref video (mod 0, t_cv),
  //   seg 4 = cond/ref audio (mod 2, t_ca).
  const int stride = 6 * hidden;
  const int idx = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= 5 * stride) {
    return;
  }
  const int seg = idx / stride;
  const int off = idx - seg * stride;
  constexpr int MOD_TAG[5] = {1, 2, 0, 0, 2};
  constexpr int T_SLOT[5] = {0, 1, 0, 2, 3};
  const int mod_tag = MOD_TAG[seg];
  const float *t_vec = t_4x8 + T_SLOT[seg] * 8;
  const int w_row = mod_tag * stride + off;
  const __half *w_ptr = w_f16 + static_cast<std::size_t>(w_row) * 8U;

  float acc = __half2float(b_f16[w_row]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    acc += __half2float(w_ptr[k]) * t_vec[k];
  }
  out_bf16[idx] = __float2bfloat16(acc);
}

__global__ void final_adaln_proj_kernel(const __half *__restrict__ w_f16,
                                        const __half *__restrict__ b_f16,
                                        const float *__restrict__ t_8,
                                        float *__restrict__ out_shift,
                                        float *__restrict__ out_scale,
                                        int hidden) {
  const int idx = static_cast<int>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= 2 * hidden) {
    return;
  }
  const __half *w_ptr = w_f16 + static_cast<std::size_t>(idx) * 8U;
  float acc = __half2float(b_f16[idx]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    acc += __half2float(w_ptr[k]) * t_8[k];
  }
  if (idx < hidden) {
    out_shift[idx] = acc;
  } else {
    out_scale[idx - hidden] = acc;
  }
}

__global__ void rmsnorm_adaln_3seg_vec8_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ mod_5seg,
    __nv_bfloat16 *__restrict__ out, int rows, int hidden, float eps, int seg1,
    int seg2, int sub_offset, int row_offset,
    const std::uint8_t *__restrict__ row_mod_ids) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  const int g = row_offset + r;
  const int seg = (row_mod_ids != nullptr)
                      ? static_cast<int>(row_mod_ids[g])
                      : ((g < seg1) ? 0 : (g < seg2 ? 1 : 2));
  const int hidden_v8 = hidden >> 3;
  const std::size_t mod_stride = static_cast<std::size_t>(6) * hidden;
  const uint4 *shift_v8 = reinterpret_cast<const uint4 *>(
      mod_5seg + static_cast<std::size_t>(seg) * mod_stride + sub_offset);
  const uint4 *scale_v8 = shift_v8 + hidden_v8;
  const uint4 *nw_v8 = reinterpret_cast<const uint4 *>(norm_w);
  const uint4 *x_v8 =
      reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(r) * hidden);
  uint4 *o_v8 =
      reinterpret_cast<uint4 *>(out + static_cast<std::size_t>(r) * hidden);

  auto sum_sq_u4 = [](uint4 v) -> float {
    const float2 a =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.x));
    const float2 b =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.y));
    const float2 c =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.z));
    const float2 d =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v.w));
    return (a.x * a.x + a.y * a.y) + (b.x * b.x + b.y * b.y) +
           (c.x * c.x + c.y * c.y) + (d.x * d.x + d.y * d.y);
  };

  float sum_sq = 0.0F;
  for (int c = threadIdx.x; c < hidden_v8; c += THREADS) {
    sum_sq += sum_sq_u4(x_v8[c]);
  }
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const float total_sq = BlockReduce(temp).Sum(sum_sq);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float r_inv = inv_rms;

  auto mod_pair = [&](std::uint32_t xv, std::uint32_t wv, std::uint32_t scv,
                      std::uint32_t shv) -> std::uint32_t {
    const float2 xf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv));
    const float2 wf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&wv));
    const float2 scf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&scv));
    const float2 shf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&shv));
    const float m0 = (xf.x * r_inv * wf.x) * (1.0F + scf.x) + shf.x;
    const float m1 = (xf.y * r_inv * wf.y) * (1.0F + scf.y) + shf.y;
    const __nv_bfloat162 out_p = __floats2bfloat162_rn(m0, m1);
    return *reinterpret_cast<const std::uint32_t *>(&out_p);
  };

  for (int c = threadIdx.x; c < hidden_v8; c += THREADS) {
    const uint4 xv = x_v8[c];
    const uint4 wv = nw_v8[c];
    const uint4 scv = scale_v8[c];
    const uint4 shv = shift_v8[c];
    uint4 ov;
    ov.x = mod_pair(xv.x, wv.x, scv.x, shv.x);
    ov.y = mod_pair(xv.y, wv.y, scv.y, shv.y);
    ov.z = mod_pair(xv.z, wv.z, scv.z, shv.z);
    ov.w = mod_pair(xv.w, wv.w, scv.w, shv.w);
    o_v8[c] = ov;
  }
}

__global__ void rmsnorm_adaln_3seg_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ norm_w,
    const __nv_bfloat16 *__restrict__ mod_5seg,
    __nv_bfloat16 *__restrict__ out, int rows, int hidden, float eps, int seg1,
    int seg2, int sub_offset, int row_offset,
    const std::uint8_t *__restrict__ row_mod_ids) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  const int g = row_offset + r;
  const int seg = (row_mod_ids != nullptr)
                      ? static_cast<int>(row_mod_ids[g])
                      : ((g < seg1) ? 0 : (g < seg2 ? 1 : 2));
  const int mod_stride = 6 * hidden;
  const __nv_bfloat16 *shift = mod_5seg + seg * mod_stride + sub_offset;
  const __nv_bfloat16 *scale = shift + hidden;

  const __nv_bfloat16 *x_row = x + static_cast<std::size_t>(r) * hidden;
  __nv_bfloat16 *o_row = out + static_cast<std::size_t>(r) * hidden;

  float sum_sq = 0.0F;
  for (int c = threadIdx.x; c < hidden; c += THREADS) {
    const float v = __bfloat162float(x_row[c]);
    sum_sq += v * v;
  }
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const float total_sq = BlockReduce(temp).Sum(sum_sq);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float r_inv = inv_rms;

  for (int c = threadIdx.x; c < hidden; c += THREADS) {
    const float n = __bfloat162float(x_row[c]) * r_inv *
                    __bfloat162float(norm_w[c]);
    const float m = n * (1.0F + __bfloat162float(scale[c])) +
                    __bfloat162float(shift[c]);
    o_row[c] = __float2bfloat16(m);
  }
}

__global__ void gated_residual_3seg_vec8_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ res,
    const __nv_bfloat16 *__restrict__ mod_5seg, int rows, int hidden, int seg1,
    int seg2, int gate_offset, int row_offset,
    const std::uint8_t *__restrict__ row_mod_ids) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  const int g = row_offset + r;
  const int seg = (row_mod_ids != nullptr)
                      ? static_cast<int>(row_mod_ids[g])
                      : ((g < seg1) ? 0 : (g < seg2 ? 1 : 2));
  const int hidden_v8 = hidden >> 3;
  const uint4 *gate_v8 = reinterpret_cast<const uint4 *>(
      mod_5seg + static_cast<std::size_t>(seg) * (6 * hidden) + gate_offset);
  uint4 *x_v8 =
      reinterpret_cast<uint4 *>(x + static_cast<std::size_t>(r) * hidden);
  const uint4 *res_v8 = reinterpret_cast<const uint4 *>(
      res + static_cast<std::size_t>(r) * hidden);

  auto add_pair = [](std::uint32_t xv, std::uint32_t rv,
                     std::uint32_t gv) -> std::uint32_t {
    const float2 xf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xv));
    const float2 rf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&rv));
    const float2 gf =
        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&gv));
    const __nv_bfloat162 out_p =
        __floats2bfloat162_rn(xf.x + rf.x * gf.x, xf.y + rf.y * gf.y);
    return *reinterpret_cast<const std::uint32_t *>(&out_p);
  };

  for (int c = threadIdx.x; c < hidden_v8; c += THREADS) {
    const uint4 xv = x_v8[c];
    const uint4 rv = res_v8[c];
    const uint4 gv = gate_v8[c];
    uint4 ov;
    ov.x = add_pair(xv.x, rv.x, gv.x);
    ov.y = add_pair(xv.y, rv.y, gv.y);
    ov.z = add_pair(xv.z, rv.z, gv.z);
    ov.w = add_pair(xv.w, rv.w, gv.w);
    x_v8[c] = ov;
  }
}

__global__ void gated_residual_3seg_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ res,
    const __nv_bfloat16 *__restrict__ mod_5seg, int rows, int hidden, int seg1,
    int seg2, int gate_offset, int row_offset,
    const std::uint8_t *__restrict__ row_mod_ids) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int r = static_cast<int>(idx / static_cast<std::size_t>(hidden));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(hidden));
  const int g = row_offset + r;
  const int seg = (row_mod_ids != nullptr)
                      ? static_cast<int>(row_mod_ids[g])
                      : ((g < seg1) ? 0 : (g < seg2 ? 1 : 2));
  const __nv_bfloat16 *gate = mod_5seg + seg * (6 * hidden) + gate_offset;
  const float xv = __bfloat162float(x[idx]);
  const float rv = __bfloat162float(res[idx]);
  const float gv = __bfloat162float(gate[c]);
  x[idx] = __float2bfloat16(xv + rv * gv);
}

// One warp (32 threads) handles one (token, head) of size head_dim = 128 (4 elems/thread).
__global__ void qkv_split_rmsnorm_partial_rope_kernel(
    const __nv_bfloat16 *__restrict__ qkv,
    const __nv_bfloat16 *__restrict__ q_norm,
    const __nv_bfloat16 *__restrict__ k_norm,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    __nv_bfloat16 *__restrict__ q_out, __nv_bfloat16 *__restrict__ k_out,
    __nv_bfloat16 *__restrict__ v_out, int tokens, int num_heads, int head_dim,
    int rot_dim, float eps) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = THREADS >> 5;
  const int th = static_cast<int>(blockIdx.x) * warps_per_block + warp_in_block;
  const int total_th = tokens * num_heads;
  if (th >= total_th) {
    return;
  }

  const int tok = th / num_heads;
  const int head = th - tok * num_heads;
  const int inner = num_heads * head_dim;
  const std::size_t qkv_base = static_cast<std::size_t>(tok) * (3 * inner);
  const std::size_t out_base =
      static_cast<std::size_t>(tok) * inner + static_cast<std::size_t>(head) * head_dim;

  const __nv_bfloat16 *q_src = qkv + qkv_base + static_cast<std::size_t>(head) * head_dim;
  const __nv_bfloat16 *k_src =
      qkv + qkv_base + inner + static_cast<std::size_t>(head) * head_dim;
  const __nv_bfloat16 *v_src =
      qkv + qkv_base + 2 * inner + static_cast<std::size_t>(head) * head_dim;

  // Copy V directly (4 elements per lane for head_dim = 128).
  __nv_bfloat16 *v_dst = v_out + out_base;
  for (int d = lane; d < head_dim; d += 32) {
    v_dst[d] = v_src[d];
  }

  // Load Q and K into registers and compute per-head RMSNorm across all head_dim.
  // Supports head_dim == 128 (4 elements/lane).
  float qv[4];
  float kv[4];
  float q_sq = 0.0F;
  float k_sq = 0.0F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    const float qf = (d < head_dim) ? __bfloat162float(q_src[d]) : 0.0F;
    const float kf = (d < head_dim) ? __bfloat162float(k_src[d]) : 0.0F;
    qv[j] = qf;
    kv[j] = kf;
    q_sq += qf * qf;
    k_sq += kf * kf;
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, offset);
    k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, offset);
  }
  const float q_inv = rsqrtf(q_sq / static_cast<float>(head_dim) + eps);
  const float k_inv = rsqrtf(k_sq / static_cast<float>(head_dim) + eps);

  // Store normalized Q/K into shared memory per warp for clean partial split-half RoPE.
  __shared__ float smem_q[THREADS / 32][128];
  __shared__ float smem_k[THREADS / 32][128];
  float *sq = smem_q[warp_in_block];
  float *sk = smem_k[warp_in_block];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + j * 32;
    if (d < head_dim) {
      sq[d] = qv[j] * q_inv * __bfloat162float(q_norm[d]);
      sk[d] = kv[j] * k_inv * __bfloat162float(k_norm[d]);
    }
  }
  __syncwarp();

  __nv_bfloat16 *q_dst = q_out + out_base;
  __nv_bfloat16 *k_dst = k_out + out_base;

  if (rope_cos != nullptr && rot_dim > 0) {
    const int half_rot = rot_dim >> 1;
    const float *c_row = rope_cos + static_cast<std::size_t>(tok) * half_rot;
    const float *s_row = rope_sin + static_cast<std::size_t>(tok) * half_rot;
    for (int d = lane; d < half_rot; d += 32) {
      const float c = c_row[d];
      const float s = s_row[d];
      const float q0 = sq[d];
      const float q1 = sq[d + half_rot];
      q_dst[d] = __float2bfloat16(q0 * c - q1 * s);
      q_dst[d + half_rot] = __float2bfloat16(q0 * s + q1 * c);

      const float k0 = sk[d];
      const float k1 = sk[d + half_rot];
      k_dst[d] = __float2bfloat16(k0 * c - k1 * s);
      k_dst[d + half_rot] = __float2bfloat16(k0 * s + k1 * c);
    }
    for (int d = rot_dim + lane; d < head_dim; d += 32) {
      q_dst[d] = __float2bfloat16(sq[d]);
      k_dst[d] = __float2bfloat16(sk[d]);
    }
  } else {
    for (int d = lane; d < head_dim; d += 32) {
      q_dst[d] = __float2bfloat16(sq[d]);
      k_dst[d] = __float2bfloat16(sk[d]);
    }
  }
}

__global__ void final_norm_modulate_f32_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ norm_w,
    const float *__restrict__ shift_f32, const float *__restrict__ scale_f32,
    float *__restrict__ out_f32, int rows, int hidden, float eps) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  const __nv_bfloat16 *x_row = x + static_cast<std::size_t>(r) * hidden;
  float *o_row = out_f32 + static_cast<std::size_t>(r) * hidden;

  float sum_sq = 0.0F;
  for (int c = threadIdx.x; c < hidden; c += THREADS) {
    const float v = __bfloat162float(x_row[c]);
    sum_sq += v * v;
  }
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const float total_sq = BlockReduce(temp).Sum(sum_sq);
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float r_inv = inv_rms;

  for (int c = threadIdx.x; c < hidden; c += THREADS) {
    const float n =
        __bfloat162float(x_row[c]) * r_inv * __bfloat162float(norm_w[c]);
    o_row[c] = n * (1.0F + scale_f32[c]) + shift_f32[c];
  }
}

__global__ void video_patchify_kernel(const float *__restrict__ src_cthw,
                                      float *__restrict__ dst_rows, int c,
                                      int t, int h, int w) {
  // src: [c, t, h, w] -> dst: [t * (h/2) * (w/2), c * 4]
  // Exact einsum("nctrhpwq->nthwcrpq") with pt=1, ph=2, pw=2.
  const int hp = h >> 1;
  const int wp = w >> 1;
  const std::size_t total = static_cast<std::size_t>(c) * t * h * w;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int pdim = c * 4;
  const int row = static_cast<int>(idx / static_cast<std::size_t>(pdim));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(pdim));
  const int ti = row / (hp * wp);
  const int rem = row - ti * (hp * wp);
  const int hi = rem / wp;
  const int wi = rem - hi * wp;

  const int ci = col >> 2;
  const int pq = col & 3;
  const int pi = pq >> 1;
  const int qi = pq & 1;

  const int y = (hi << 1) + pi;
  const int x = (wi << 1) + qi;
  const std::size_t src_idx =
      ((static_cast<std::size_t>(ci) * t + ti) * h + y) * w + x;
  dst_rows[idx] = src_cthw[src_idx];
}

__global__ void video_unpatchify_kernel(const float *__restrict__ src_rows,
                                        float *__restrict__ dst_cthw, int c,
                                        int t, int h, int w, bool negate) {
  const int hp = h >> 1;
  const int wp = w >> 1;
  const std::size_t total = static_cast<std::size_t>(c) * t * h * w;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int pdim = c * 4;
  const int row = static_cast<int>(idx / static_cast<std::size_t>(pdim));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(pdim));
  const int ti = row / (hp * wp);
  const int rem = row - ti * (hp * wp);
  const int hi = rem / wp;
  const int wi = rem - hi * wp;

  const int ci = col >> 2;
  const int pq = col & 3;
  const int pi = pq >> 1;
  const int qi = pq & 1;

  const int y = (hi << 1) + pi;
  const int x = (wi << 1) + qi;
  const std::size_t dst_idx =
      ((static_cast<std::size_t>(ci) * t + ti) * h + y) * w + x;
  const float val = src_rows[idx];
  dst_cthw[dst_idx] = negate ? -val : val;
}

__global__ void audio_pack_kernel(const float *__restrict__ src_c2t,
                                  float *__restrict__ dst_rows, int c,
                                  int audio_t) {
  // src: [c, 2, audio_t] -> dst: [2 * audio_t, c] (ch0 t0..T-1, ch1 t0..T-1)
  const std::size_t total =
      static_cast<std::size_t>(2) * audio_t * static_cast<std::size_t>(c);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = static_cast<int>(idx / static_cast<std::size_t>(c));
  const int ci = static_cast<int>(idx % static_cast<std::size_t>(c));
  const int ch = row / audio_t;
  const int ti = row - ch * audio_t;
  const std::size_t src_idx =
      (static_cast<std::size_t>(ci) * 2U + ch) * audio_t + ti;
  dst_rows[idx] = src_c2t[src_idx];
}

__global__ void audio_unpack_kernel(const float *__restrict__ src_rows,
                                    float *__restrict__ dst_c2t, int c,
                                    int audio_t, bool negate) {
  const std::size_t total =
      static_cast<std::size_t>(2) * audio_t * static_cast<std::size_t>(c);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int row = static_cast<int>(idx / static_cast<std::size_t>(c));
  const int ci = static_cast<int>(idx % static_cast<std::size_t>(c));
  const int ch = row / audio_t;
  const int ti = row - ch * audio_t;
  const std::size_t dst_idx =
      (static_cast<std::size_t>(ci) * 2U + ch) * audio_t + ti;
  const float val = src_rows[idx];
  dst_c2t[dst_idx] = negate ? -val : val;
}

__global__ void flow_axpy_kernel(float *__restrict__ x,
                                 const float *__restrict__ v, float scale,
                                 std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < count) {
    x[idx] += scale * v[idx];
  }
}

// Each thread independently rotates a 4-cycle of rows within [48..111]:
//   old [48..63]  -> new [64..79]
//   old [64..79]  -> new [80..95]
//   old [80..95]  -> new [96..111]
//   old [96..111] -> new [48..63]
// 100% in-place, zero shared memory, zero sync, coalesced across col_lane.
template <typename Elem>
__global__ void permute_qk_partial96_rows_kernel(Elem *__restrict__ data,
                                                 int num_heads_total,
                                                 std::size_t row_elems) {
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int r_lane = tid >> 4; // 0..15
  const std::size_t col =
      static_cast<std::size_t>(blockIdx.x) * 16U + static_cast<std::size_t>(tid & 15);
  if (h >= num_heads_total || col >= row_elems) {
    return;
  }
  const std::size_t base_row = static_cast<std::size_t>(h) * 128U + 48U +
                               static_cast<std::size_t>(r_lane);
  Elem *p0 = data + (base_row + 0U) * row_elems + col;
  Elem *p1 = data + (base_row + 16U) * row_elems + col;
  Elem *p2 = data + (base_row + 32U) * row_elems + col;
  Elem *p3 = data + (base_row + 48U) * row_elems + col;
  const Elem v0 = *p0;
  const Elem v1 = *p1;
  const Elem v2 = *p2;
  const Elem v3 = *p3;
  *p0 = v3;
  *p1 = v0;
  *p2 = v1;
  *p3 = v2;
}

} // namespace

void f32_linear(cublasHandle_t blas, cudaStream_t stream,
                           const float *in_f32, const float *w_f32,
                           const float *bias_f32, float *out_f32, int rows,
                           int in_features, int out_features) {
  if (rows <= 0) {
    return;
  }
  check_cublas(cublasSetStream(blas, stream),
               "Bind cuBLAS stream for H3 FP32 linear");
  const float alpha = 1.0F;
  const float beta = 0.0F;
  check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_features, rows,
                            in_features, &alpha, w_f32, CUDA_R_32F, in_features,
                            in_f32, CUDA_R_32F, in_features, &beta, out_f32,
                            CUDA_R_32F, out_features, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT),
               "H3 FP32 linear GEMM");
  if (bias_f32 != nullptr) {
    const std::size_t total =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(out_features);
    const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
    add_bias_f32_kernel<<<grid, THREADS, 0, stream>>>(out_f32, bias_f32, rows,
                                                      out_features);
    check_cuda(cudaGetLastError(), "Launch add_bias_f32_kernel");
  }
}

void adaln_proj_5seg(cudaStream_t stream, const __half *w_f16,
                                const __half *b_f16, const float *t_4x8,
                                __nv_bfloat16 *out_bf16, int hidden) {
  const int total = 5 * 6 * hidden;
  const int grid = (total + THREADS - 1) / THREADS;
  adaln_proj_5seg_kernel<<<grid, THREADS, 0, stream>>>(w_f16, b_f16, t_4x8,
                                                       out_bf16, hidden);
  check_cuda(cudaGetLastError(), "Launch adaln_proj_5seg_kernel");
}

void final_adaln_proj(cudaStream_t stream, const __half *w_f16,
                                 const __half *b_f16, const float *t_8,
                                 float *out_shift_f32, float *out_scale_f32,
                                 int hidden) {
  const int total = 2 * hidden;
  const int grid = (total + THREADS - 1) / THREADS;
  final_adaln_proj_kernel<<<grid, THREADS, 0, stream>>>(
      w_f16, b_f16, t_8, out_shift_f32, out_scale_f32, hidden);
  check_cuda(cudaGetLastError(), "Launch final_adaln_proj_kernel");
}

void rmsnorm_adaln_3seg(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const __nv_bfloat16 *mod_5seg,
    __nv_bfloat16 *out_bf16, int rows, int hidden, float eps, int seg1,
    int seg2, int sub_offset, int row_offset,
    const std::uint8_t *row_mod_ids) {
  if (rows <= 0) {
    return;
  }
  if ((hidden & 7) == 0 && (sub_offset & 7) == 0) {
    rmsnorm_adaln_3seg_vec8_kernel<<<rows, THREADS, 0, stream>>>(
        x_bf16, norm_w, mod_5seg, out_bf16, rows, hidden, eps, seg1, seg2,
        sub_offset, row_offset, row_mod_ids);
    check_cuda(cudaGetLastError(), "Launch rmsnorm_adaln_3seg_vec8_kernel");
    return;
  }
  rmsnorm_adaln_3seg_kernel<<<rows, THREADS, 0, stream>>>(
      x_bf16, norm_w, mod_5seg, out_bf16, rows, hidden, eps, seg1, seg2,
      sub_offset, row_offset, row_mod_ids);
  check_cuda(cudaGetLastError(), "Launch rmsnorm_adaln_3seg_kernel");
}

void gated_residual_add_3seg(
    cudaStream_t stream, __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *residual_bf16, const __nv_bfloat16 *mod_5seg,
    int rows, int hidden, int seg1, int seg2, int gate_offset, int row_offset,
    const std::uint8_t *row_mod_ids) {
  if (rows <= 0) {
    return;
  }
  if ((hidden & 7) == 0 && (gate_offset & 7) == 0) {
    gated_residual_3seg_vec8_kernel<<<rows, THREADS, 0, stream>>>(
        x_bf16, residual_bf16, mod_5seg, rows, hidden, seg1, seg2, gate_offset,
        row_offset, row_mod_ids);
    check_cuda(cudaGetLastError(), "Launch gated_residual_3seg_vec8_kernel");
    return;
  }
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(hidden);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  gated_residual_3seg_kernel<<<grid, THREADS, 0, stream>>>(
      x_bf16, residual_bf16, mod_5seg, rows, hidden, seg1, seg2, gate_offset,
      row_offset, row_mod_ids);
  check_cuda(cudaGetLastError(), "Launch gated_residual_3seg_kernel");
}

void qkv_split_rmsnorm_partial_rope(
    cudaStream_t stream, const __nv_bfloat16 *qkv_bf16,
    const __nv_bfloat16 *q_norm, const __nv_bfloat16 *k_norm,
    const float *rope_cos, const float *rope_sin, __nv_bfloat16 *q_out,
    __nv_bfloat16 *k_out, __nv_bfloat16 *v_out, int tokens, int num_heads,
    int head_dim, int rot_dim, float eps) {
  if (head_dim != 128) {
    throw std::invalid_argument(
        "qkv_split_rmsnorm_partial_rope requires head_dim == 128");
  }
  const int warps_per_block = THREADS >> 5;
  const int total_th = tokens * num_heads;
  const int grid = (total_th + warps_per_block - 1) / warps_per_block;
  qkv_split_rmsnorm_partial_rope_kernel<<<grid, THREADS, 0, stream>>>(
      qkv_bf16, q_norm, k_norm, rope_cos, rope_sin, q_out, k_out, v_out, tokens,
      num_heads, head_dim, rot_dim, eps);
  check_cuda(cudaGetLastError(),
             "Launch qkv_split_rmsnorm_partial_rope_kernel");
}

void final_norm_modulate_f32(
    cudaStream_t stream, const __nv_bfloat16 *x_bf16,
    const __nv_bfloat16 *norm_w, const float *shift_f32, const float *scale_f32,
    float *out_f32, int rows, int hidden, float eps) {
  if (rows <= 0) {
    return;
  }
  final_norm_modulate_f32_kernel<<<rows, THREADS, 0, stream>>>(
      x_bf16, norm_w, shift_f32, scale_f32, out_f32, rows, hidden, eps);
  check_cuda(cudaGetLastError(), "Launch final_norm_modulate_f32_kernel");
}

void video_patchify(cudaStream_t stream, const float *latent_cthw,
                               float *rows_f32, int c, int t, int h, int w) {
  const std::size_t total = static_cast<std::size_t>(c) * t * h * w;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  video_patchify_kernel<<<grid, THREADS, 0, stream>>>(latent_cthw, rows_f32, c,
                                                      t, h, w);
  check_cuda(cudaGetLastError(), "Launch video_patchify_kernel");
}

void video_unpatchify(cudaStream_t stream, const float *rows_f32,
                                 float *latent_cthw, int c, int t, int h,
                                 int w, bool negate) {
  const std::size_t total = static_cast<std::size_t>(c) * t * h * w;
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  video_unpatchify_kernel<<<grid, THREADS, 0, stream>>>(rows_f32, latent_cthw,
                                                        c, t, h, w, negate);
  check_cuda(cudaGetLastError(), "Launch video_unpatchify_kernel");
}

void audio_pack(cudaStream_t stream, const float *audio_c2t,
                           float *rows_f32, int c, int audio_t) {
  const std::size_t total =
      static_cast<std::size_t>(2) * audio_t * static_cast<std::size_t>(c);
  if (total == 0) {
    return;
  }
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_pack_kernel<<<grid, THREADS, 0, stream>>>(audio_c2t, rows_f32, c,
                                                  audio_t);
  check_cuda(cudaGetLastError(), "Launch audio_pack_kernel");
}

void audio_unpack(cudaStream_t stream, const float *rows_f32,
                             float *audio_c2t, int c, int audio_t,
                             bool negate) {
  const std::size_t total =
      static_cast<std::size_t>(2) * audio_t * static_cast<std::size_t>(c);
  if (total == 0) {
    return;
  }
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  audio_unpack_kernel<<<grid, THREADS, 0, stream>>>(rows_f32, audio_c2t, c,
                                                    audio_t, negate);
  check_cuda(cudaGetLastError(), "Launch audio_unpack_kernel");
}

void permute_qk_partial96_rows(cudaStream_t stream, void *data,
                                          int num_heads_total,
                                          std::size_t row_bytes) {
  if (num_heads_total <= 0 || row_bytes == 0U) {
    return;
  }
  if ((row_bytes & 15U) == 0U) {
    const std::size_t row_elems = row_bytes >> 4;
    const dim3 grid(static_cast<unsigned>((row_elems + 15U) / 16U),
                    static_cast<unsigned>(num_heads_total));
    permute_qk_partial96_rows_kernel<uint4><<<grid, 256, 0, stream>>>(
        static_cast<uint4 *>(data), num_heads_total, row_elems);
  } else if ((row_bytes & 3U) == 0U) {
    const std::size_t row_elems = row_bytes >> 2;
    const dim3 grid(static_cast<unsigned>((row_elems + 15U) / 16U),
                    static_cast<unsigned>(num_heads_total));
    permute_qk_partial96_rows_kernel<std::uint32_t><<<grid, 256, 0, stream>>>(
        static_cast<std::uint32_t *>(data), num_heads_total, row_elems);
  } else if ((row_bytes & 1U) == 0U) {
    const std::size_t row_elems = row_bytes >> 1;
    const dim3 grid(static_cast<unsigned>((row_elems + 15U) / 16U),
                    static_cast<unsigned>(num_heads_total));
    permute_qk_partial96_rows_kernel<std::uint16_t><<<grid, 256, 0, stream>>>(
        static_cast<std::uint16_t *>(data), num_heads_total, row_elems);
  } else {
    throw std::invalid_argument(
        "permute_qk_partial96_rows requires even row_bytes");
  }
  check_cuda(cudaGetLastError(), "Launch permute_qk_partial96_rows_kernel");
}

void flow_axpy(cudaStream_t stream, float *x_f32,
                          const float *v_f32, float step_scale,
                          std::size_t count) {
  if (count == 0) {
    return;
  }
  const int grid = static_cast<int>((count + THREADS - 1) / THREADS);
  flow_axpy_kernel<<<grid, THREADS, 0, stream>>>(x_f32, v_f32, step_scale,
                                                 count);
  check_cuda(cudaGetLastError(), "Launch flow_axpy_kernel");
}

} // namespace mdit::models::minimax_h3::ops
