#include "cuda/quant/nvfp4.hpp"

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace mdit::gpu {
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ std::uint8_t quantize_fp4_e2m1_rn(float x) {
  const std::uint8_t sign = (x < 0.0F) ? 0x8U : 0x0U;
  const float a = fabsf(x);
  std::uint8_t mag = 0U;
  if (a <= 0.25F) {
    mag = 0U;
  } else if (a < 0.75F) {
    mag = 1U;
  } else if (a <= 1.25F) {
    mag = 2U;
  } else if (a < 1.75F) {
    mag = 3U;
  } else if (a <= 2.50F) {
    mag = 4U;
  } else if (a < 3.50F) {
    mag = 5U;
  } else if (a <= 5.00F) {
    mag = 6U;
  } else {
    mag = 7U;
  }
  return (mag == 0U) ? 0U : static_cast<std::uint8_t>(sign | mag);
}

__device__ __forceinline__ float dequantize_fp4_e2m1(std::uint8_t code) {
  // Single-PRMT register LUT for 2*mag: {0, 1, 2, 3, 4, 6, 8, 12} -> 0 local mem.
  const unsigned int mag2 =
      __byte_perm(0x03020100U, 0x0C080604U, static_cast<unsigned int>(code & 7U));
  const float mag = __uint2float_rn(mag2) * 0.5F;
  return (code & 0x8U) ? -mag : mag;
}

__device__ __forceinline__ std::uint8_t encode_e4m3_scale(float s) {
  return static_cast<std::uint8_t>(
      __nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float decode_e4m3_scale(std::uint8_t bits) {
  return __half2float(__nv_cvt_fp8_to_halfraw(
      static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3));
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float *addr, float val) {
  atomicMax(reinterpret_cast<unsigned int *>(addr), __float_as_uint(val));
}

__global__ void swap_nvfp4_nibbles_kernel(std::uint8_t *__restrict__ data,
                                          std::size_t nbytes) {
  const std::size_t idx4 =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  const std::size_t off = idx4 * 4U;
  if (off + 4U <= nbytes) {
    auto *p = reinterpret_cast<std::uint32_t *>(data + off);
    const std::uint32_t v = *p;
    *p = ((v & 0x0F0F0F0FU) << 4) | ((v >> 4) & 0x0F0F0F0FU);
  } else {
    for (std::size_t i = off; i < nbytes; ++i) {
      const std::uint8_t b = data[i];
      data[i] = static_cast<std::uint8_t>(((b & 0x0FU) << 4) | (b >> 4));
    }
  }
}

__global__ void unblock_comfy_scales_kernel(
    const std::uint8_t *__restrict__ src_blocked,
    std::uint8_t *__restrict__ dst_rowmajor, int rows, int cols_blocks,
    int n_col_blocks) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols_blocks);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int r = static_cast<int>(idx / static_cast<std::size_t>(cols_blocks));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(cols_blocks));
  const int rb = r >> 7;
  const int r_in = r & 127;
  const int r_grp = r_in >> 5;
  const int r_mod = r_in & 31;
  const int cb = c >> 2;
  const int c_in = c & 3;
  const std::size_t block_idx =
      static_cast<std::size_t>(rb) * static_cast<std::size_t>(n_col_blocks) +
      static_cast<std::size_t>(cb);
  const std::size_t src_off = block_idx * 512U +
                              static_cast<std::size_t>(r_mod) * 16U +
                              static_cast<std::size_t>(r_grp) * 4U +
                              static_cast<std::size_t>(c_in);
  dst_rowmajor[idx] = src_blocked[src_off];
}

__global__ void block_comfy_scales_kernel(
    const std::uint8_t *__restrict__ src_rowmajor,
    std::uint8_t *__restrict__ dst_blocked, int rows, int cols_blocks,
    int padded_rows, int padded_cols, int n_col_blocks) {
  const std::size_t total = static_cast<std::size_t>(padded_rows) *
                            static_cast<std::size_t>(padded_cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int r = static_cast<int>(idx / static_cast<std::size_t>(padded_cols));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(padded_cols));
  const int rb = r >> 7;
  const int r_in = r & 127;
  const int r_grp = r_in >> 5;
  const int r_mod = r_in & 31;
  const int cb = c >> 2;
  const int c_in = c & 3;
  const std::size_t block_idx =
      static_cast<std::size_t>(rb) * static_cast<std::size_t>(n_col_blocks) +
      static_cast<std::size_t>(cb);
  const std::size_t dst_off = block_idx * 512U +
                              static_cast<std::size_t>(r_mod) * 16U +
                              static_cast<std::size_t>(r_grp) * 4U +
                              static_cast<std::size_t>(c_in);
  dst_blocked[dst_off] =
      (r < rows && c < cols_blocks)
          ? src_rowmajor[static_cast<std::size_t>(r) * cols_blocks + c]
          : 0U;
}

__global__ void reduce_amax_f32_kernel(const float *__restrict__ src,
                                       std::size_t count,
                                       float *__restrict__ out_amax) {
  float local_max = 0.0F;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * THREADS;
  for (std::size_t idx =
           static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
       idx < count; idx += stride) {
    local_max = fmaxf(local_max, fabsf(src[idx]));
  }
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const float block_max = BlockReduce(temp).Reduce(
      local_max, [](float a, float b) { return fmaxf(a, b); });
  if (threadIdx.x == 0 && block_max > 0.0F) {
    atomic_max_nonneg_f32(out_amax, block_max);
  }
}

__global__ void finalize_scale_2_kernel(float *__restrict__ amax_to_scale2) {
  const float amax = *amax_to_scale2;
  const float s2 = (amax > 0.0F) ? (amax / (NVFP4_E4M3_MAX * NVFP4_MAX)) : 1.0F;
  *amax_to_scale2 = s2;
}

__global__ void quantize_f32_to_nvfp4_kernel(
    const float *__restrict__ src, std::uint8_t *__restrict__ dst_packed,
    std::uint8_t *__restrict__ dst_scales, const float *__restrict__ d_scale_2,
    std::size_t num_blocks) {
  const std::size_t block_idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (block_idx >= num_blocks) {
    return;
  }

  const float scale_2 = *d_scale_2;
  const float *in = src + block_idx * NVFP4_BLOCK_SIZE;
  float vals[NVFP4_BLOCK_SIZE];
  float block_amax = 0.0F;
#pragma unroll
  for (int i = 0; i < NVFP4_BLOCK_SIZE; ++i) {
    const float v = in[i];
    vals[i] = v;
    block_amax = fmaxf(block_amax, fabsf(v));
  }

  std::uint8_t e4m3_bits = 0U;
  float inv_eff = 0.0F;
  if (block_amax > 0.0F && scale_2 > 0.0F) {
    const float ideal_block_scale = block_amax / (NVFP4_MAX * scale_2);
    e4m3_bits = encode_e4m3_scale(ideal_block_scale);
    const float eff_scale = decode_e4m3_scale(e4m3_bits) * scale_2;
    if (eff_scale > 0.0F) {
      inv_eff = 1.0F / eff_scale;
    }
  }
  dst_scales[block_idx] = e4m3_bits;

  std::uint8_t *out = dst_packed + block_idx * (NVFP4_BLOCK_SIZE / 2);
#pragma unroll
  for (int p = 0; p < NVFP4_BLOCK_SIZE / 2; ++p) {
    const std::uint8_t q0 = quantize_fp4_e2m1_rn(vals[2 * p + 0] * inv_eff);
    const std::uint8_t q1 = quantize_fp4_e2m1_rn(vals[2 * p + 1] * inv_eff);
    out[p] = static_cast<std::uint8_t>((q1 << 4) | q0);
  }
}

__global__ void dequantize_comfy_nvfp4_to_bf16_kernel(
    const std::uint8_t *__restrict__ src_packed_hi_first,
    const std::uint8_t *__restrict__ src_scales_blocked, float scale_2,
    __nv_bfloat16 *__restrict__ dst_bf16, int rows, int cols_blocks,
    int n_col_blocks) {
  const std::size_t num_blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols_blocks);
  const std::size_t block_idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (block_idx >= num_blocks) {
    return;
  }

  const int r = static_cast<int>(block_idx / static_cast<std::size_t>(cols_blocks));
  const int c = static_cast<int>(block_idx % static_cast<std::size_t>(cols_blocks));
  const int rb = r >> 7;
  const int r_in = r & 127;
  const int r_grp = r_in >> 5;
  const int r_mod = r_in & 31;
  const int cb = c >> 2;
  const int c_in = c & 3;
  const std::size_t scale_off =
      (static_cast<std::size_t>(rb) * static_cast<std::size_t>(n_col_blocks) +
       static_cast<std::size_t>(cb)) *
          512U +
      static_cast<std::size_t>(r_mod) * 16U +
      static_cast<std::size_t>(r_grp) * 4U + static_cast<std::size_t>(c_in);

  const float eff_scale =
      decode_e4m3_scale(src_scales_blocked[scale_off]) * scale_2;
  // Vectorized 8B packed load (16 FP4 elements) -> two 16B BF16 stores.
  // ComfyUI comfy_kitchen hi_first=True: high nibble is even element, low nibble is odd.
  const uint2 packed8 =
      *reinterpret_cast<const uint2 *>(src_packed_hi_first + block_idx * 8U);
  auto decode_byte_bf162 = [&](std::uint32_t b) -> std::uint32_t {
    const float v0 = dequantize_fp4_e2m1((b >> 4) & 0xFU) * eff_scale;
    const float v1 = dequantize_fp4_e2m1(b & 0xFU) * eff_scale;
    const __nv_bfloat162 pair = __floats2bfloat162_rn(v0, v1);
    return *reinterpret_cast<const std::uint32_t *>(&pair);
  };
  uint4 out_lo;
  out_lo.x = decode_byte_bf162(packed8.x & 0xFFU);
  out_lo.y = decode_byte_bf162((packed8.x >> 8) & 0xFFU);
  out_lo.z = decode_byte_bf162((packed8.x >> 16) & 0xFFU);
  out_lo.w = decode_byte_bf162((packed8.x >> 24) & 0xFFU);
  uint4 out_hi;
  out_hi.x = decode_byte_bf162(packed8.y & 0xFFU);
  out_hi.y = decode_byte_bf162((packed8.y >> 8) & 0xFFU);
  out_hi.z = decode_byte_bf162((packed8.y >> 16) & 0xFFU);
  out_hi.w = decode_byte_bf162((packed8.y >> 24) & 0xFFU);
  auto *out16 = reinterpret_cast<uint4 *>(dst_bf16 + block_idx * 16U);
  out16[0] = out_lo;
  out16[1] = out_hi;
}

__global__ void mul_rowwise_bf16_kernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ scale, __nv_bfloat16 *__restrict__ out,
    int rows, int cols) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int c = static_cast<int>(idx % static_cast<std::size_t>(cols));
  out[idx] = __float2bfloat16(__bfloat162float(x[idx]) *
                              __bfloat162float(scale[c]));
}

__global__ void dequantize_fp8_to_f32_kernel(
    const std::uint8_t *__restrict__ src_fp8, float scale,
    float *__restrict__ dst_f32, std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    dst_f32[idx] = decode_e4m3_scale(src_fp8[idx]) * scale;
  }
}

__global__ void cast_bf16_to_f32_kernel(const __nv_bfloat16 *__restrict__ src,
                                        float *__restrict__ dst,
                                        std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    dst[idx] = __bfloat162float(src[idx]);
  }
}

__global__ void cast_f32_to_bf16_kernel(const float *__restrict__ src,
                                        __nv_bfloat16 *__restrict__ dst,
                                        std::size_t total) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx < total) {
    dst[idx] = __float2bfloat16(src[idx]);
  }
}

template <typename T>
__device__ __forceinline__ float load_as_f32(const T *ptr, std::size_t idx);

template <>
__device__ __forceinline__ float load_as_f32<__half>(const __half *ptr,
                                                     std::size_t idx) {
  return __half2float(ptr[idx]);
}

template <>
__device__ __forceinline__ float
load_as_f32<__nv_bfloat16>(const __nv_bfloat16 *ptr, std::size_t idx) {
  return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_as_f32<float>(const float *ptr,
                                                    std::size_t idx) {
  return ptr[idx];
}

template <typename T>
__global__ void reduce_sum_sq_kernel(const T *__restrict__ src,
                                     std::size_t count,
                                     double *__restrict__ out_sum_sq) {
  double local = 0.0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * THREADS;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
       i < count; i += stride) {
    const double v = static_cast<double>(load_as_f32(src, i));
    local += v * v;
  }
  using BlockReduce = cub::BlockReduce<double, THREADS>;
  __shared__ BlockReduce::TempStorage temp;
  const double blk = BlockReduce(temp).Sum(local);
  if (threadIdx.x == 0 && blk > 0.0) {
    atomicAdd(out_sum_sq, blk);
  }
}

template <typename T>
__global__ void scatter_balanced_lora_a_kernel(
    const T *__restrict__ src_a, float *__restrict__ dst_a_f32,
    const double *__restrict__ d_sum_sq, std::size_t count,
    std::size_t dst_elem_offset) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= count) {
    return;
  }
  const float rms = static_cast<float>(sqrt(*d_sum_sq / static_cast<double>(count)));
  const float mul = (rms > 1.0e-12F) ? (1.0F / rms) : 0.0F;
  dst_a_f32[dst_elem_offset + idx] = load_as_f32(src_a, idx) * mul;
}

template <typename T>
__global__ void scatter_balanced_lora_b_kernel(
    const T *__restrict__ src_b, float *__restrict__ dst_b_f32,
    const double *__restrict__ d_sum_sq, std::size_t a_count, int out_features,
    int rank, int dst_padded_rank, int dst_col_off, float scale) {
  const std::size_t total =
      static_cast<std::size_t>(out_features) * static_cast<std::size_t>(rank);
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const float rms =
      static_cast<float>(sqrt(*d_sum_sq / static_cast<double>(a_count)));
  const float mul = (rms > 1.0e-12F) ? (scale * rms) : 0.0F;
  const int o = static_cast<int>(idx / static_cast<std::size_t>(rank));
  const int r = static_cast<int>(idx % static_cast<std::size_t>(rank));
  dst_b_f32[static_cast<std::size_t>(o) * dst_padded_rank + dst_col_off + r] =
      load_as_f32(src_b, idx) * mul;
}

__global__ void nvfp4_error_stats_kernel(
    const float *__restrict__ ref_f32, const std::uint8_t *__restrict__ packed,
    const std::uint8_t *__restrict__ scales_e4m3, float scale_2,
    std::size_t num_blocks, double *__restrict__ out_sig_sq,
    double *__restrict__ out_err_sq, float *__restrict__ out_max_err) {
  double local_sig = 0.0;
  double local_err = 0.0;
  float local_max = 0.0F;

  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * THREADS;
  for (std::size_t block_idx =
           static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
       block_idx < num_blocks; block_idx += stride) {
    const float eff_scale = decode_e4m3_scale(scales_e4m3[block_idx]) * scale_2;
    const std::uint8_t *in = packed + block_idx * (NVFP4_BLOCK_SIZE / 2);
    const float *ref = ref_f32 + block_idx * NVFP4_BLOCK_SIZE;
#pragma unroll
    for (int p = 0; p < NVFP4_BLOCK_SIZE / 2; ++p) {
      const std::uint8_t byte = in[p];
      const float r0 = ref[2 * p + 0];
      const float r1 = ref[2 * p + 1];
      const float q0 = dequantize_fp4_e2m1(byte & 0xFU) * eff_scale;
      const float q1 = dequantize_fp4_e2m1((byte >> 4) & 0xFU) * eff_scale;
      const float e0 = fabsf(r0 - q0);
      const float e1 = fabsf(r1 - q1);
      local_sig += static_cast<double>(r0) * r0 + static_cast<double>(r1) * r1;
      local_err += static_cast<double>(e0) * e0 + static_cast<double>(e1) * e1;
      local_max = fmaxf(local_max, fmaxf(e0, e1));
    }
  }

  using BlockReduceD = cub::BlockReduce<double, THREADS>;
  using BlockReduceF = cub::BlockReduce<float, THREADS>;
  __shared__ union {
    BlockReduceD::TempStorage d_temp;
    BlockReduceF::TempStorage f_temp;
  } temp;

  const double block_sig = BlockReduceD(temp.d_temp).Sum(local_sig);
  __syncthreads();
  const double block_err = BlockReduceD(temp.d_temp).Sum(local_err);
  __syncthreads();
  const float block_max =
      BlockReduceF(temp.f_temp).Reduce(local_max, [](float a, float b) {
        return fmaxf(a, b);
      });

  if (threadIdx.x == 0) {
    atomicAdd(out_sig_sq, block_sig);
    atomicAdd(out_err_sq, block_err);
    if (block_max > 0.0F) {
      atomic_max_nonneg_f32(out_max_err, block_max);
    }
  }
}

void validate_nvfp4_shape(int rows, int cols) {
  if (rows <= 0 || cols <= 0 || (cols % NVFP4_BLOCK_SIZE) != 0) {
    throw std::invalid_argument(
        "NVFP4 requires positive rows/cols and cols divisible by 16.");
  }
}

cudaDataType_t to_cuda_dtype(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::F16:
    return CUDA_R_16F;
  case TensorDType::BF16:
    return CUDA_R_16BF;
  case TensorDType::F32:
    return CUDA_R_32F;
  default:
    throw std::invalid_argument("Unsupported LoRA tensor dtype.");
  }
}

Nvfp4QuantResult finalize_nvfp4_on_device(DeviceId device, Stream &stream,
                                          const float *d_src_f32, int rows,
                                          int cols, bool comfy_blocked_scales) {
  const int cols_blocks = cols / NVFP4_BLOCK_SIZE;
  const std::size_t num_blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols_blocks);
  const std::size_t packed_bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2);

  DeviceBuffer<std::uint8_t> d_packed(device, packed_bytes);
  DeviceBuffer<std::uint8_t> d_scales(device, num_blocks);
  DeviceBuffer<float> d_scale_2(device, 1);

  quantize_f32_to_nvfp4(stream.get(), d_src_f32, d_packed.data(),
                        d_scales.data(), d_scale_2.data(), rows, cols);

  float h_scale_2 = 0.0F;
  check_cuda(cudaMemcpyAsync(&h_scale_2, d_scale_2.data(), sizeof(float),
                             cudaMemcpyDeviceToHost, stream.get()),
             "Read NVFP4 scale_2");

  DeviceBuffer<double> d_sig(device, 1);
  DeviceBuffer<double> d_err(device, 1);
  DeviceBuffer<float> d_max(device, 1);
  check_cuda(cudaMemsetAsync(d_sig.data(), 0, sizeof(double), stream.get()),
             "Zero sig_sq");
  check_cuda(cudaMemsetAsync(d_err.data(), 0, sizeof(double), stream.get()),
             "Zero err_sq");
  check_cuda(cudaMemsetAsync(d_max.data(), 0, sizeof(float), stream.get()),
             "Zero max_err");
  stream.synchronize();

  const int stat_blocks =
      static_cast<int>(std::min<std::size_t>(1024, (num_blocks + THREADS - 1) / THREADS));
  nvfp4_error_stats_kernel<<<stat_blocks, THREADS, 0, stream.get()>>>(
      d_src_f32, d_packed.data(), d_scales.data(), h_scale_2, num_blocks,
      d_sig.data(), d_err.data(), d_max.data());
  check_cuda(cudaGetLastError(), "Launch nvfp4_error_stats_kernel");

  double h_sig = 0.0;
  double h_err = 0.0;
  float h_max = 0.0F;
  check_cuda(cudaMemcpyAsync(&h_sig, d_sig.data(), sizeof(double),
                             cudaMemcpyDeviceToHost, stream.get()),
             "Copy sig_sq");
  check_cuda(cudaMemcpyAsync(&h_err, d_err.data(), sizeof(double),
                             cudaMemcpyDeviceToHost, stream.get()),
             "Copy err_sq");
  check_cuda(cudaMemcpyAsync(&h_max, d_max.data(), sizeof(float),
                             cudaMemcpyDeviceToHost, stream.get()),
             "Copy max_err");

  Nvfp4QuantResult res;
  if (comfy_blocked_scales) {
    // ComfyUI comfy_kitchen packs NVFP4 with hi_first=True (even col in high nibble).
    swap_nvfp4_nibbles_inplace(stream.get(), d_packed.data(), packed_bytes);
  }
  res.packed.resize(packed_bytes);
  check_cuda(cudaMemcpyAsync(res.packed.data(), d_packed.data(), packed_bytes,
                             cudaMemcpyDeviceToHost, stream.get()),
             "Copy packed NVFP4");

  if (comfy_blocked_scales) {
    const int padded_rows = ((rows + 127) / 128) * 128;
    const int padded_cols = ((cols_blocks + 3) / 4) * 4;
    const std::size_t blocked_bytes = static_cast<std::size_t>(padded_rows) *
                                      static_cast<std::size_t>(padded_cols);
    DeviceBuffer<std::uint8_t> d_blocked(device, blocked_bytes);
    block_comfy_scales_e4m3(stream.get(), d_scales.data(), d_blocked.data(),
                            rows, cols_blocks);
    res.scales_e4m3.resize(blocked_bytes);
    check_cuda(cudaMemcpyAsync(res.scales_e4m3.data(), d_blocked.data(),
                               blocked_bytes, cudaMemcpyDeviceToHost,
                               stream.get()),
               "Copy blocked NVFP4 scales");
  } else {
    res.scales_e4m3.resize(num_blocks);
    check_cuda(cudaMemcpyAsync(res.scales_e4m3.data(), d_scales.data(),
                               num_blocks, cudaMemcpyDeviceToHost,
                               stream.get()),
               "Copy row-major NVFP4 scales");
  }

  stream.synchronize();
  res.scale_2 = h_scale_2;
  res.max_abs_err = static_cast<double>(h_max);
  res.rel_l2_err = (h_sig > 0.0) ? std::sqrt(h_err / h_sig) : 0.0;
  res.snr_db =
      (h_err > 0.0 && h_sig > 0.0) ? (10.0 * std::log10(h_sig / h_err)) : 120.0;
  return res;
}

} // namespace

void swap_nvfp4_nibbles_inplace(cudaStream_t stream, std::uint8_t *data,
                                std::size_t nbytes) {
  if (nbytes == 0) {
    return;
  }
  const std::size_t quads = (nbytes + 3U) / 4U;
  const int grid = static_cast<int>((quads + THREADS - 1) / THREADS);
  swap_nvfp4_nibbles_kernel<<<grid, THREADS, 0, stream>>>(data, nbytes);
  check_cuda(cudaGetLastError(), "Launch swap_nvfp4_nibbles_kernel");
}

void unblock_comfy_scales_e4m3(cudaStream_t stream,
                               const std::uint8_t *src_blocked,
                               std::uint8_t *dst_rowmajor, int rows,
                               int cols_blocks) {
  const int n_col_blocks = (cols_blocks + 3) / 4;
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols_blocks);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  unblock_comfy_scales_kernel<<<grid, THREADS, 0, stream>>>(
      src_blocked, dst_rowmajor, rows, cols_blocks, n_col_blocks);
  check_cuda(cudaGetLastError(), "Launch unblock_comfy_scales_kernel");
}

void block_comfy_scales_e4m3(cudaStream_t stream,
                             const std::uint8_t *src_rowmajor,
                             std::uint8_t *dst_blocked, int rows,
                             int cols_blocks) {
  const int padded_rows = ((rows + 127) / 128) * 128;
  const int n_col_blocks = (cols_blocks + 3) / 4;
  const int padded_cols = n_col_blocks * 4;
  const std::size_t total = static_cast<std::size_t>(padded_rows) *
                            static_cast<std::size_t>(padded_cols);
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  block_comfy_scales_kernel<<<grid, THREADS, 0, stream>>>(
      src_rowmajor, dst_blocked, rows, cols_blocks, padded_rows, padded_cols,
      n_col_blocks);
  check_cuda(cudaGetLastError(), "Launch block_comfy_scales_kernel");
}

void quantize_f32_to_nvfp4(cudaStream_t stream, const float *src_f32,
                           std::uint8_t *dst_packed,
                           std::uint8_t *dst_scales_e4m3, float *d_scale_2,
                           int rows, int cols) {
  validate_nvfp4_shape(rows, cols);
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  const std::size_t num_blocks = total / NVFP4_BLOCK_SIZE;

  check_cuda(cudaMemsetAsync(d_scale_2, 0, sizeof(float), stream),
             "Zero d_scale_2");
  const int red_blocks =
      static_cast<int>(std::min<std::size_t>(1024, (total + THREADS - 1) / THREADS));
  reduce_amax_f32_kernel<<<red_blocks, THREADS, 0, stream>>>(src_f32, total,
                                                             d_scale_2);
  check_cuda(cudaGetLastError(), "Launch reduce_amax_f32_kernel");
  finalize_scale_2_kernel<<<1, 1, 0, stream>>>(d_scale_2);
  check_cuda(cudaGetLastError(), "Launch finalize_scale_2_kernel");

  const int q_blocks = static_cast<int>((num_blocks + THREADS - 1) / THREADS);
  quantize_f32_to_nvfp4_kernel<<<q_blocks, THREADS, 0, stream>>>(
      src_f32, dst_packed, dst_scales_e4m3, d_scale_2, num_blocks);
  check_cuda(cudaGetLastError(), "Launch quantize_f32_to_nvfp4_kernel");
}

void dequantize_comfy_nvfp4_to_bf16(cudaStream_t stream,
                                    const std::uint8_t *src_packed_hi_first,
                                    const std::uint8_t *src_scales_blocked,
                                    float scale_2, __nv_bfloat16 *dst_bf16,
                                    int rows, int cols) {
  validate_nvfp4_shape(rows, cols);
  const int cols_blocks = cols / NVFP4_BLOCK_SIZE;
  const int n_col_blocks = (cols_blocks + 3) / 4;
  const std::size_t num_blocks =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols_blocks);
  const int grid = static_cast<int>((num_blocks + THREADS - 1) / THREADS);
  dequantize_comfy_nvfp4_to_bf16_kernel<<<grid, THREADS, 0, stream>>>(
      src_packed_hi_first, src_scales_blocked, scale_2, dst_bf16, rows,
      cols_blocks, n_col_blocks);
  check_cuda(cudaGetLastError(),
             "Launch dequantize_comfy_nvfp4_to_bf16_kernel");
}

void mul_rowwise_bf16(cudaStream_t stream, const __nv_bfloat16 *x_bf16,
                      const __nv_bfloat16 *scale_bf16, __nv_bfloat16 *out_bf16,
                      int rows, int cols) {
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (total == 0) {
    return;
  }
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  mul_rowwise_bf16_kernel<<<grid, THREADS, 0, stream>>>(x_bf16, scale_bf16,
                                                        out_bf16, rows, cols);
  check_cuda(cudaGetLastError(), "Launch mul_rowwise_bf16_kernel");
}

void dequantize_fp8_to_f32(cudaStream_t stream, const std::uint8_t *src_fp8,
                           float scale, float *dst_f32, std::size_t total) {
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  dequantize_fp8_to_f32_kernel<<<grid, THREADS, 0, stream>>>(src_fp8, scale,
                                                             dst_f32, total);
  check_cuda(cudaGetLastError(), "Launch dequantize_fp8_to_f32_kernel");
}

void cast_bf16_to_f32(cudaStream_t stream, const __nv_bfloat16 *src,
                      float *dst, std::size_t total) {
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  cast_bf16_to_f32_kernel<<<grid, THREADS, 0, stream>>>(src, dst, total);
  check_cuda(cudaGetLastError(), "Launch cast_bf16_to_f32_kernel");
}

void cast_f32_to_bf16(cudaStream_t stream, const float *src,
                      __nv_bfloat16 *dst, std::size_t total) {
  const int grid = static_cast<int>((total + THREADS - 1) / THREADS);
  cast_f32_to_bf16_kernel<<<grid, THREADS, 0, stream>>>(src, dst, total);
  check_cuda(cudaGetLastError(), "Launch cast_f32_to_bf16_kernel");
}

void accumulate_loras_into_f32(cublasHandle_t blas, cudaStream_t stream,
                               float *d_merged,
                               std::span<const LoraDevicePatch> patches,
                               int rows, int cols) {
  check_cublas(cublasSetStream(blas, stream), "Bind cuBLAS stream for LoRA");
  for (const LoraDevicePatch &p : patches) {
    if (p.rank <= 0 || p.scale == 0.0F || p.down == nullptr ||
        p.up == nullptr) {
      continue;
    }
    const cudaDataType_t dt = to_cuda_dtype(p.dtype);
    const float alpha = p.scale;
    const float beta = 1.0F;
    check_cublas(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows,
                              p.rank, &alpha, p.down, dt, cols, p.up, dt,
                              p.rank, &beta, d_merged, CUDA_R_32F, cols,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "Accumulate LoRA delta into FP32 weight");
  }
}

void scatter_balanced_lora_gpu(cudaStream_t stream, TensorDType dtype,
                               const void *d_src_a, const void *d_src_b,
                               float *d_dst_a_f32, float *d_dst_b_f32,
                               double *d_sum_sq, int rank, int in_features,
                               int out_features, int dst_row_off,
                               int dst_col_off, int dst_padded_rank,
                               float scale) {
  const std::size_t a_count =
      static_cast<std::size_t>(rank) * static_cast<std::size_t>(in_features);
  const std::size_t b_count =
      static_cast<std::size_t>(out_features) * static_cast<std::size_t>(rank);
  const std::size_t dst_a_off =
      static_cast<std::size_t>(dst_row_off) * static_cast<std::size_t>(in_features);

  check_cuda(cudaMemsetAsync(d_sum_sq, 0, sizeof(double), stream),
             "Zero LoRA d_sum_sq");
  const int red_blocks =
      static_cast<int>(std::min<std::size_t>(256, (a_count + THREADS - 1) / THREADS));
  const int a_grid = static_cast<int>((a_count + THREADS - 1) / THREADS);
  const int b_grid = static_cast<int>((b_count + THREADS - 1) / THREADS);

  auto launch = [&]<typename T>() {
    reduce_sum_sq_kernel<T><<<red_blocks, THREADS, 0, stream>>>(
        static_cast<const T *>(d_src_a), a_count, d_sum_sq);
    scatter_balanced_lora_a_kernel<T><<<a_grid, THREADS, 0, stream>>>(
        static_cast<const T *>(d_src_a), d_dst_a_f32, d_sum_sq, a_count,
        dst_a_off);
    scatter_balanced_lora_b_kernel<T><<<b_grid, THREADS, 0, stream>>>(
        static_cast<const T *>(d_src_b), d_dst_b_f32, d_sum_sq, a_count,
        out_features, rank, dst_padded_rank, dst_col_off, scale);
  };

  if (dtype == TensorDType::F16) {
    launch.template operator()<__half>();
  } else if (dtype == TensorDType::BF16) {
    launch.template operator()<__nv_bfloat16>();
  } else if (dtype == TensorDType::F32) {
    launch.template operator()<float>();
  } else {
    throw std::invalid_argument("Unsupported LoRA dtype for GPU scatter.");
  }
  check_cuda(cudaPeekAtLastError(), "Launch scatter_balanced_lora_gpu");
}

Nvfp4QuantResult quantize_fp8_to_nvfp4_host(DeviceId device,
                                            std::span<const std::byte> fp8_data,
                                            float weight_scale, int rows,
                                            int cols,
                                            bool comfy_blocked_scales) {
  validate_nvfp4_shape(rows, cols);
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (fp8_data.size() != total) {
    throw std::invalid_argument("FP8 weight buffer size mismatch.");
  }
  DeviceGuard guard(device);
  Stream stream(device);
  DeviceBuffer<std::uint8_t> d_fp8(device, total);
  DeviceBuffer<float> d_f32(device, total);
  check_cuda(cudaMemcpyAsync(d_fp8.data(), fp8_data.data(), total,
                             cudaMemcpyHostToDevice, stream.get()),
             "Upload FP8 weight");
  dequantize_fp8_to_f32(stream.get(), d_fp8.data(), weight_scale, d_f32.data(),
                        total);
  d_fp8.reset();
  return finalize_nvfp4_on_device(device, stream, d_f32.data(), rows, cols,
                                  comfy_blocked_scales);
}

Nvfp4QuantResult
quantize_bf16_to_nvfp4_host(DeviceId device,
                            std::span<const std::byte> bf16_data, int rows,
                            int cols, bool comfy_blocked_scales) {
  validate_nvfp4_shape(rows, cols);
  const std::size_t total =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (bf16_data.size() != total * sizeof(__nv_bfloat16)) {
    throw std::invalid_argument("BF16 weight buffer size mismatch.");
  }
  DeviceGuard guard(device);
  Stream stream(device);
  DeviceBuffer<__nv_bfloat16> d_bf16(device, total);
  DeviceBuffer<float> d_f32(device, total);
  check_cuda(cudaMemcpyAsync(d_bf16.data(), bf16_data.data(),
                             bf16_data.size(), cudaMemcpyHostToDevice,
                             stream.get()),
             "Upload BF16 weight");
  cast_bf16_to_f32(stream.get(), d_bf16.data(), d_f32.data(), total);
  d_bf16.reset();
  return finalize_nvfp4_on_device(device, stream, d_f32.data(), rows, cols,
                                  comfy_blocked_scales);
}

} // namespace mdit::gpu
