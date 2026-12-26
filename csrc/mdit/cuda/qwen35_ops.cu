#include "cuda/qwen35_ops.hpp"
#include "cuda/runtime.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__global__ void qwen35_rmsnorm_add1_kernel(const __nv_bfloat16 *__restrict__ x,
                                           const __nv_bfloat16 *__restrict__ w,
                                           __nv_bfloat16 *__restrict__ out,
                                           int cols, float eps) {
  __shared__ float s_warp[8];
  __shared__ float s_inv;
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16 *xr = x + static_cast<std::size_t>(row) * cols;
  __nv_bfloat16 *orow = out + static_cast<std::size_t>(row) * cols;

  float sq = 0.0F;
  for (int c = tid; c < cols; c += THREADS) {
    const float v = __bfloat162float(xr[c]);
    sq = __fmaf_rn(v, v, sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  if (lane == 0) {
    s_warp[warp] = sq;
  }
  __syncthreads();
  if (tid == 0) {
    float total = 0.0F;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      total += s_warp[i];
    }
    s_inv = rsqrtf(total / static_cast<float>(cols) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (int c = tid; c < cols; c += THREADS) {
    const float v =
        __bfloat162float(xr[c]) * inv * (1.0F + __bfloat162float(w[c]));
    orow[c] = __float2bfloat16(v);
  }
}

__global__ void qwen35_causal_conv1d_silu_kernel(
    const __nv_bfloat16 *__restrict__ in_qkv,
    const __nv_bfloat16 *__restrict__ weight,
    __nv_bfloat16 *__restrict__ out_qkv, int seq_len, int conv_dim) {
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(conv_dim);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % conv_dim);
  const int t = static_cast<int>(idx / conv_dim);
  const __nv_bfloat16 *wc = weight + static_cast<std::size_t>(c) * 4U;

  // PyTorch Conv1d(padding=3) sliced [:seq_len]:
  //   out[t] = w[0]*x[t-3] + w[1]*x[t-2] + w[2]*x[t-1] + w[3]*x[t]
  float acc = 0.0F;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int src_t = t - (3 - k);
    if (src_t >= 0) {
      const float xv = __bfloat162float(
          in_qkv[static_cast<std::size_t>(src_t) * conv_dim + c]);
      const float wv = __bfloat162float(wc[k]);
      acc = __fmaf_rn(xv, wv, acc);
    }
  }
  const float y = acc / (1.0F + __expf(-acc));
  out_qkv[idx] = __float2bfloat16(y);
}

// Exact FP32 GatedDeltaNet recurrent kernel + fused RMSNormGated (D = 128).
// Grid: (num_v_heads, 4) -> 128 CTAs for 32 heads, 128 threads/CTA.
// Each CTA handles 1 value head and a tile of 32 columns of S[128, 128]:
//   - thread `tid` (0..127) owns row `tid` of S[128, 32] in registers (32 FP32 regs!)
//   - ZERO global traffic for S!
//   - After computing out[t, v_tile], a warp/block pass applies RMSNormGated
//     across the full 128 dims (Wait: RMSNormGated needs full 128-dim sum-of-sq,
//     so we write FP32 out[t, head, d] or run 1 CTA/head with 128 threads x 128
//     regs, OR split into 2 clean kernels: delta_rule_f32 + rmsnorm_gated_bf16).
// Splitting 4 CTAs/head for S[128, 32] (only ~48 regs -> 100% occupancy, 0 spills!)
// + tiny rmsnorm_gated kernel keeps register usage tiny and 100% spill-free!
__global__ void qwen35_gated_delta_rule_f32_kernel(
    const __nv_bfloat16 *__restrict__ qkv_conv,
    const __nv_bfloat16 *__restrict__ a_in,
    const __nv_bfloat16 *__restrict__ b_in, const float *__restrict__ a_log,
    const __nv_bfloat16 *__restrict__ dt_bias, float *__restrict__ out_f32,
    int seq_len, int num_k_heads, int num_v_heads) {
  constexpr int D = 128;
  constexpr int V_TILE = 32;
  __shared__ float s_v[V_TILE];
  __shared__ float s_red[4]; // 4 warps = 128 threads
  __shared__ float s_warp_tile[4][V_TILE];
  __shared__ float s_vpred[V_TILE];
  __shared__ float s_g_exp;
  __shared__ float s_beta;

  const int v_head = static_cast<int>(blockIdx.x);
  const int v_blk = static_cast<int>(blockIdx.y); // 0..3 -> 32 v-cols
  const int v_col0 = v_blk * V_TILE;
  const int rep = num_v_heads / num_k_heads;
  const int k_head = v_head / rep;

  const int tid = static_cast<int>(threadIdx.x); // 0..127 (k-dim index)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int key_dim = num_k_heads * D;
  const int val_dim = num_v_heads * D;
  const int conv_dim = 2 * key_dim + val_dim;

  const float neg_exp_a = -expf(a_log[v_head]);
  const float dt_b = __bfloat162float(dt_bias[v_head]);
  constexpr float Q_SCALE = 0.08838834764831845F; // 1 / sqrt(128)

  float state[V_TILE];
  #pragma unroll
  for (int j = 0; j < V_TILE; ++j) {
    state[j] = 0.0F;
  }

  for (int t = 0; t < seq_len; ++t) {
    const __nv_bfloat16 *row =
        qkv_conv + static_cast<std::size_t>(t) * conv_dim;
    const float q_raw = __bfloat162float(row[k_head * D + tid]);
    const float k_raw = __bfloat162float(row[key_dim + k_head * D + tid]);

    // L2 normalize q and k across D=128 (matching torch.nn.functional.normalize eps=1e-12)
    float q_sq = q_raw * q_raw;
    float k_sq = k_raw * k_raw;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      q_sq += __shfl_xor_sync(0xFFFFFFFFU, q_sq, off);
      k_sq += __shfl_xor_sync(0xFFFFFFFFU, k_sq, off);
    }
    if (lane == 0) {
      s_red[warp] = q_sq;
    }
    __syncthreads();
    const float q_norm = sqrtf(
        fmaxf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]), 1.0e-24F));
    __syncthreads();
    if (lane == 0) {
      s_red[warp] = k_sq;
    }
    __syncthreads();
    const float k_norm = sqrtf(
        fmaxf((s_red[0] + s_red[1]) + (s_red[2] + s_red[3]), 1.0e-24F));

    const float q_val = (q_raw / q_norm) * Q_SCALE;
    const float k_val = k_raw / k_norm;

    if (tid < V_TILE) {
      s_v[tid] = __bfloat162float(
          row[2 * key_dim + v_head * D + v_col0 + tid]);
    }
    if (tid == 0) {
      const float av =
          __bfloat162float(a_in[static_cast<std::size_t>(t) * num_v_heads + v_head]);
      const float bv =
          __bfloat162float(b_in[static_cast<std::size_t>(t) * num_v_heads + v_head]);
      const float x_sp = av + dt_b;
      const float sp = (x_sp > 20.0F) ? x_sp : log1pf(expf(x_sp));
      const float g = neg_exp_a * sp;
      s_g_exp = expf(g);
      s_beta = 1.0F / (1.0F + expf(-bv));
    }
    __syncthreads();

    const float g_exp = s_g_exp;
    const float beta = s_beta;

    // 1. Decay state & compute v_pred[j] = sum_i state[i, j] * k[i] deterministically
    #pragma unroll
    for (int j = 0; j < V_TILE; ++j) {
      state[j] *= g_exp;
      float prod = state[j] * k_val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xFFFFFFFFU, prod, off);
      }
      if (lane == 0) {
        s_warp_tile[warp][j] = prod;
      }
    }
    __syncthreads();
    if (tid < V_TILE) {
      s_vpred[tid] = (s_warp_tile[0][tid] + s_warp_tile[1][tid]) +
                     (s_warp_tile[2][tid] + s_warp_tile[3][tid]);
    }
    __syncthreads();

    // 2. Rank-1 delta update & deterministic output dot product out[j] = sum_i state[i, j] * q[i]
    #pragma unroll
    for (int j = 0; j < V_TILE; ++j) {
      const float delta = beta * (s_v[j] - s_vpred[j]);
      state[j] = __fmaf_rn(k_val, delta, state[j]);
      float oprod = state[j] * q_val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        oprod += __shfl_xor_sync(0xFFFFFFFFU, oprod, off);
      }
      if (lane == 0) {
        s_warp_tile[warp][j] = oprod;
      }
    }
    __syncthreads();

    if (tid < V_TILE) {
      const float out_val = (s_warp_tile[0][tid] + s_warp_tile[1][tid]) +
                            (s_warp_tile[2][tid] + s_warp_tile[3][tid]);
      out_f32[(static_cast<std::size_t>(t) * num_v_heads + v_head) * D +
              v_col0 + tid] = out_val;
    }
    __syncthreads();
  }
}

// Fused RMSNormGated: out = rmsnorm(in_f32, norm_w, eps, add=false) * silu(z_bf16)
__global__ void qwen35_rmsnorm_gated_128_kernel(
    const float *__restrict__ in_f32, const __nv_bfloat16 *__restrict__ z_bf16,
    const float *__restrict__ norm_w, __nv_bfloat16 *__restrict__ out_bf16,
    int total_heads, float eps) {
  const int warp_id =
      static_cast<int>(blockIdx.x) * (THREADS / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= total_heads) {
    return;
  }
  const float *x = in_f32 + static_cast<std::size_t>(warp_id) * 128U;
  const __nv_bfloat16 *z = z_bf16 + static_cast<std::size_t>(warp_id) * 128U;
  __nv_bfloat16 *o = out_bf16 + static_cast<std::size_t>(warp_id) * 128U;

  float xv[4];
  float sq = 0.0F;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    xv[i] = x[d];
    sq = __fmaf_rn(xv[i], xv[i], sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0F / 128.0F) + eps);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + i * 32;
    const float zv = __bfloat162float(z[d]);
    const float silu_z = zv / (1.0F + __expf(-zv));
    const float y = xv[i] * inv_rms * norm_w[d] * silu_z;
    o[d] = __float2bfloat16(y);
  }
}

// Qwen3.5 GatedAttention preprocessing: per-head zero-centered RMSNorm (1+w)
// + partial split-half RoPE on first `rotary_dim` (64) dims of `head_dim` (256).
// When `stride_per_head == 512`, operates on Q inside interleaved [Q(256), Gate(256)].
__global__ void qwen35_qk_norm_partial_rope_256_kernel(
    __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ weight,
    const float *__restrict__ rope_cos, const float *__restrict__ rope_sin,
    int seq_len, int num_heads, int stride_per_head, int rotary_dim,
    float eps) {
  const int warp_id =
      static_cast<int>(blockIdx.x) * (THREADS / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= seq_len * num_heads) {
    return;
  }
  const int tok = warp_id / num_heads;
  const int head = warp_id % num_heads;
  __nv_bfloat16 *ptr =
      x + (static_cast<std::size_t>(tok) * num_heads + head) * stride_per_head;

  float vals[8];
  float sq = 0.0F;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    vals[i] = __bfloat162float(ptr[d]);
    sq = __fmaf_rn(vals[i], vals[i], sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xFFFFFFFFU, sq, off);
  }
  const float inv_rms = rsqrtf(sq * (1.0F / 256.0F) + eps);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    vals[i] *= inv_rms * (1.0F + __bfloat162float(weight[d]));
  }

  // Partial split-half RoPE on [0..63]: pair (lane, lane + 32)
  const int half_rot = rotary_dim >> 1; // 32
  if (lane < half_rot) {
    const float c = rope_cos[static_cast<std::size_t>(tok) * half_rot + lane];
    const float s = rope_sin[static_cast<std::size_t>(tok) * half_rot + lane];
    const float a = vals[0];
    const float b = vals[1];
    vals[0] = a * c - b * s;
    vals[1] = b * c + a * s;
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    ptr[d] = __float2bfloat16(vals[i]);
  }
}

// Causal GQA Attention (head_dim=256) with fused output * sigmoid(gate).
// Grid: (seq_len, num_heads), Block: 128 threads (4 warps).
// 1 block computes 1 (q_row, q_head) output vector [256] using exact FP32
// online softmax across all causal keys 0..q_row.
__global__ void qwen35_causal_gated_attn_d256_kernel(
    const __nv_bfloat16 *__restrict__ qg, const __nv_bfloat16 *__restrict__ k,
    const __nv_bfloat16 *__restrict__ v, __nv_bfloat16 *__restrict__ out,
    int seq_len, int num_heads, int num_kv_heads) {
  constexpr int D = 256;
  constexpr float INV_SQRT_D = 0.0625F; // 1 / sqrt(256)
  __shared__ float s_q[D];
  __shared__ float s_red[4];

  const int q_row = static_cast<int>(blockIdx.x);
  const int q_head = static_cast<int>(blockIdx.y);
  const int gqa = num_heads / num_kv_heads;
  const int kv_head = q_head / gqa;
  const int tid = static_cast<int>(threadIdx.x); // 0..127 (each owns 2 dims: d0=tid, d1=tid+128)
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16 *qg_ptr =
      qg + (static_cast<std::size_t>(q_row) * num_heads + q_head) * (2U * D);
  s_q[tid] = __bfloat162float(qg_ptr[tid]) * INV_SQRT_D;
  s_q[tid + 128] = __bfloat162float(qg_ptr[tid + 128]) * INV_SQRT_D;
  __syncthreads();

  const float q0 = s_q[tid];
  const float q1 = s_q[tid + 128];

  const std::size_t kv_stride = static_cast<std::size_t>(num_kv_heads) * D;
  const std::size_t kv_head_off = static_cast<std::size_t>(kv_head) * D;

  float m = -1.0e30F;
  float l = 0.0F;
  float o0 = 0.0F;
  float o1 = 0.0F;

  for (int kv_row = 0; kv_row <= q_row; ++kv_row) {
    const __nv_bfloat16 *kr =
        k + static_cast<std::size_t>(kv_row) * kv_stride + kv_head_off;
    float dot = q0 * __bfloat162float(kr[tid]) +
                q1 * __bfloat162float(kr[tid + 128]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFU, dot, off);
    }
    if (lane == 0) {
      s_red[warp] = dot;
    }
    __syncthreads();
    const float score = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float new_m = fmaxf(m, score);
    const float scale_prev = (kv_row == 0) ? 0.0F : expf(m - new_m);
    const float w = expf(score - new_m);
    l = l * scale_prev + w;
    const __nv_bfloat16 *vr =
        v + static_cast<std::size_t>(kv_row) * kv_stride + kv_head_off;
    o0 = o0 * scale_prev + w * __bfloat162float(vr[tid]);
    o1 = o1 * scale_prev + w * __bfloat162float(vr[tid + 128]);
    m = new_m;
    __syncthreads();
  }

  const float inv_l = (l > 0.0F) ? (1.0F / l) : 0.0F;
  const float g0 = __bfloat162float(qg_ptr[D + tid]);
  const float g1 = __bfloat162float(qg_ptr[D + tid + 128]);
  const float y0 = (o0 * inv_l) * (1.0F / (1.0F + __expf(-g0)));
  const float y1 = (o1 * inv_l) * (1.0F / (1.0F + __expf(-g1)));

  __nv_bfloat16 *out_ptr =
      out + (static_cast<std::size_t>(q_row) * num_heads + q_head) * D;
  out_ptr[tid] = __float2bfloat16(y0);
  out_ptr[tid + 128] = __float2bfloat16(y1);
}

} // namespace

void qwen35_rmsnorm_add1_bf16(cudaStream_t stream, const __nv_bfloat16 *x,
                              const __nv_bfloat16 *weight, __nv_bfloat16 *out,
                              int rows, int cols, float eps) {
  if (rows <= 0) {
    return;
  }
  qwen35_rmsnorm_add1_kernel<<<rows, THREADS, 0, stream>>>(x, weight, out, cols,
                                                           eps);
  check_cuda(cudaPeekAtLastError(), "Launch qwen35_rmsnorm_add1_kernel");
}

void qwen35_causal_conv1d_silu_bf16(cudaStream_t stream,
                                    const __nv_bfloat16 *in_qkv,
                                    const __nv_bfloat16 *weight,
                                    __nv_bfloat16 *out_qkv, int seq_len,
                                    int conv_dim) {
  const std::size_t total =
      static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(conv_dim);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  qwen35_causal_conv1d_silu_kernel<<<grid, THREADS, 0, stream>>>(
      in_qkv, weight, out_qkv, seq_len, conv_dim);
  check_cuda(cudaPeekAtLastError(), "Launch qwen35_causal_conv1d_silu_kernel");
}

void qwen35_gated_delta_rule_bf16(
    cudaStream_t stream, const __nv_bfloat16 *qkv_conv,
    const __nv_bfloat16 *a_in, const __nv_bfloat16 *b_in, const float *a_log,
    const __nv_bfloat16 *dt_bias, const __nv_bfloat16 *z_gate,
    const float *norm_w, __nv_bfloat16 *out, int seq_len, int num_k_heads,
    int num_v_heads, int head_dim, float eps, float *workspace_f32) {
  if (head_dim != 128) {
    throw std::invalid_argument(
        "qwen35_gated_delta_rule_bf16 requires head_dim=128");
  }
  const bool owns_tmp = (workspace_f32 == nullptr);
  float *tmp_f32 = workspace_f32;
  if (owns_tmp) {
    const std::size_t elems = static_cast<std::size_t>(seq_len) *
                              static_cast<std::size_t>(num_v_heads) * 128U;
    check_cuda(cudaMallocAsync(&tmp_f32, elems * sizeof(float), stream),
               "Alloc tmp_f32 for qwen35_gated_delta_rule");
  }
  const dim3 grid(static_cast<unsigned>(num_v_heads), 4U);
  qwen35_gated_delta_rule_f32_kernel<<<grid, 128, 0, stream>>>(
      qkv_conv, a_in, b_in, a_log, dt_bias, tmp_f32, seq_len, num_k_heads,
      num_v_heads);
  check_cuda(cudaPeekAtLastError(),
             "Launch qwen35_gated_delta_rule_f32_kernel");

  const int total_heads = seq_len * num_v_heads;
  const int warps_per_cta = THREADS / 32;
  const int n_blocks = (total_heads + warps_per_cta - 1) / warps_per_cta;
  qwen35_rmsnorm_gated_128_kernel<<<n_blocks, THREADS, 0, stream>>>(
      tmp_f32, z_gate, norm_w, out, total_heads, eps);
  check_cuda(cudaPeekAtLastError(), "Launch qwen35_rmsnorm_gated_128_kernel");
  if (owns_tmp) {
    check_cuda(cudaFreeAsync(tmp_f32, stream),
               "Free tmp_f32 for qwen35_gated_delta_rule");
  }
}

void qwen35_gated_attention_d256_bf16(
    cudaStream_t stream, __nv_bfloat16 *qg, __nv_bfloat16 *k,
    const __nv_bfloat16 *v, const __nv_bfloat16 *q_norm,
    const __nv_bfloat16 *k_norm, const float *rope_cos, const float *rope_sin,
    __nv_bfloat16 *out, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, int rotary_dim, float eps) {
  if (head_dim != 256 || rotary_dim != 64) {
    throw std::invalid_argument(
        "qwen35_gated_attention_d256_bf16 requires head_dim=256, rotary_dim=64");
  }
  const int warps_per_cta = THREADS / 32;
  const int q_blocks = (seq_len * num_heads + warps_per_cta - 1) / warps_per_cta;
  qwen35_qk_norm_partial_rope_256_kernel<<<q_blocks, THREADS, 0, stream>>>(
      qg, q_norm, rope_cos, rope_sin, seq_len, num_heads, 2 * head_dim,
      rotary_dim, eps);
  check_cuda(cudaPeekAtLastError(),
             "Launch qwen35_qk_norm_partial_rope_256_kernel (Q)");

  const int k_blocks =
      (seq_len * num_kv_heads + warps_per_cta - 1) / warps_per_cta;
  qwen35_qk_norm_partial_rope_256_kernel<<<k_blocks, THREADS, 0, stream>>>(
      k, k_norm, rope_cos, rope_sin, seq_len, num_kv_heads, head_dim,
      rotary_dim, eps);
  check_cuda(cudaPeekAtLastError(),
             "Launch qwen35_qk_norm_partial_rope_256_kernel (K)");

  const dim3 attn_grid(static_cast<unsigned>(seq_len),
                       static_cast<unsigned>(num_heads));
  qwen35_causal_gated_attn_d256_kernel<<<attn_grid, 128, 0, stream>>>(
      qg, k, v, out, seq_len, num_heads, num_kv_heads);
  check_cuda(cudaPeekAtLastError(),
             "Launch qwen35_causal_gated_attn_d256_kernel");
}

} // namespace mdit::gpu
