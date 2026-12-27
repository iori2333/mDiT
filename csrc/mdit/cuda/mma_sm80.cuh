#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mdit::gpu {

__device__ __forceinline__ float fast_exp2f(float x) {
  // Hardware SFU exp2 (1 MUFU.EX2 instruction, flushes x < -126 to +0.0F).
  // Safe for online softmax where x = score - row_max <= 0.0F.
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ std::uint32_t smem_addr_u32(const void *ptr) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ int swizzle_chunk_16b(int row, int chunk) {
  // Bijective XOR swizzle on 16-byte chunks eliminates both STS.128 and LDSM
  // bank conflicts.
  return chunk ^ (row & 7);
}

__device__ __forceinline__ void
cp_async_ca_16(void *smem_dst, const void *gmem_src, bool in_bounds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // SM80+ async global -> shared copy; src_size=0 zero-fills out-of-bounds
  // tails in hardware.
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_bytes));
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)in_bounds;
  __trap();
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_dst,
                                               const void *gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(addr), "l"(gmem_src));
#else
  (void)smem_dst;
  (void)gmem_src;
  __trap();
#endif
}

__device__ __forceinline__ void
cp_async_cg_16_pred(void *smem_dst, const void *gmem_src, bool in_bounds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const std::uint32_t addr = smem_addr_u32(smem_dst);
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(addr), "l"(gmem_src), "r"(src_bytes));
#else
  (void)smem_dst;
  (void)gmem_src;
  (void)in_bounds;
  __trap();
#endif
}

__device__ __forceinline__ void cp_async_cg_16_addr(std::uint32_t smem_addr,
                                                    const void *gmem_src,
                                                    bool in_bounds) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int src_bytes = in_bounds ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
#else
  (void)smem_addr;
  (void)gmem_src;
  (void)in_bounds;
  __trap();
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
  __trap();
#endif
}

template <int N_WAIT> __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
#else
  __trap();
#endif
}

__device__ __forceinline__ void
ldmatrix_x4(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
            std::uint32_t &r3, const void *smem_ptr) {
  const std::uint32_t addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void
ldmatrix_x4_addr(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
                 std::uint32_t &r3, std::uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void
ldmatrix_x4_trans(std::uint32_t &r0, std::uint32_t &r1, std::uint32_t &r2,
                  std::uint32_t &r3, const void *smem_ptr) {
  const std::uint32_t addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
}

__device__ __forceinline__ void
mma_m16n8k16_bf16_f32(float &d0, float &d1, float &d2, float &d3,
                      std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                      std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void
mma_m16n8k16_f16_f32(float &d0, float &d1, float &d2, float &d3,
                     std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                     std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};\n"
               : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

template <typename HalfT>
__device__ __forceinline__ void
mma_m16n8k16_f32(float &d0, float &d1, float &d2, float &d3, std::uint32_t a0,
                 std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                 std::uint32_t b0, std::uint32_t b1);

template <>
__device__ __forceinline__ void
mma_m16n8k16_f32<__nv_bfloat16>(float &d0, float &d1, float &d2, float &d3,
                                std::uint32_t a0, std::uint32_t a1,
                                std::uint32_t a2, std::uint32_t a3,
                                std::uint32_t b0, std::uint32_t b1) {
  mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

template <>
__device__ __forceinline__ void
mma_m16n8k16_f32<__half>(float &d0, float &d1, float &d2, float &d3,
                         std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                         std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

} // namespace mdit::gpu
