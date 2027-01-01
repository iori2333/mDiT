#pragma once

#include "cuda/arch_dispatch.hpp"
#include "types.hpp"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace mdit::gpu {

// ============================================================================
// Hardware Device Profile (queried once per CUDA device)
// ============================================================================
struct DeviceProfile {
  int device_id = 0;
  int arch = 0; // major * 10 + minor (e.g. 86, 89, 120)
  std::string name;
  int sm_count = 0;
  std::uint64_t total_vram_bytes = 0;
  int l2_cache_bytes = 0;
  int max_smem_per_block = 0;
  int max_smem_per_block_optin = 0;
  int max_smem_per_mp = 0;
  int regs_per_mp = 0;
  int warp_size = 32;
  bool has_kernel_timeout = false;

  // Stable filesystem-safe identifier, e.g. "sm120_rtx_5060_ti_36sm_32ml2".
  std::string signature() const;
};

const DeviceProfile &query_device_profile(DeviceId device);
const DeviceProfile &current_device_profile();

// ============================================================================
// Autotuner Key & Tunable Config PODs
// ============================================================================
enum class AutotuneOp : std::uint8_t {
  INT8_GEMM = 0,
  NVFP4_W4A4 = 1,
  NVFP4_W4A8_BK128 = 2,
  NVFP4_W4A8_BK64 = 3,
  NVFP4_W8A8 = 4,
  FLASH_ATTN_D128 = 5,
  VAE_CONV2D_3X3 = 6,
};

enum class AutotuneMode : std::uint8_t {
  OFF = 0,        // Always use hardware-aware analytical heuristic
  CACHE_ONLY = 1, // Default: use loaded disk cache, fallback to heuristic
  ONLINE = 2,     // Benchmark cache misses on the fly (outside Graph capture)
};

// INT8 ConvRot GEMM tile variants.
enum class Int8GemmTile : std::uint8_t {
  TILE_32x128x64 = 0,
  TILE_128x64x64 = 1,
  TILE_128x128x64 = 2,
  TILE_256x128x64 = 3,
};

struct Int8GemmConfig {
  Int8GemmTile tile = Int8GemmTile::TILE_128x128x64;
  std::uint8_t swizzle_m = 8;
};

struct Nvfp4GemmConfig {
  std::uint8_t cta_group_m = 8;
};

// FlashAttention-2 (d=128) host launch schedule:
// - SM89/SM120: `v_red_blocks` in {8, 16, 32, 64}, `variant` = 0.
// - SM80/SM86 : `v_red_blocks` = `kv_stats_split_t` in {4, 8, 16},
//               `variant` = 0 (br64) | 1 (br128).
struct AttentionConfig {
  std::uint8_t v_red_blocks = 32;
  std::uint8_t variant = 0;
};

struct VaeConv2dConfig {
  std::uint8_t swizzle_m = 8;
};

struct AutotuneKey {
  AutotuneOp op = AutotuneOp::INT8_GEMM;
  std::uint16_t arch = 0;
  std::int32_t m_bucket = 0; // For FA2: q_tokens bucket
  std::int32_t n = 0;        // For FA2: kv_tokens bucket
  std::int32_t k = 0;        // For FA2: num_heads
  std::uint32_t flags = 0;   // Op-specific flags (e.g. epilogue / causal / qkv)

  bool operator==(const AutotuneKey &o) const noexcept {
    return op == o.op && arch == o.arch && m_bucket == o.m_bucket && n == o.n &&
           k == o.k && flags == o.flags;
  }
};

struct AutotuneEntry {
  AutotuneKey key;
  std::uint8_t cfg_a = 0; // tile_id / cta_group_m / grid_order
  std::uint8_t cfg_b = 0; // swizzle_m / reserved / v_red_blocks
  float best_ms = 0.0F;
  float baseline_ms = 0.0F;
};

// Quantize dynamic sequence / batch dimension `m` into coarse Triton-style
// buckets so arbitrary prompt lengths & resolutions reuse tuned configs cleanly.
inline int autotune_bucket_dim(int v) noexcept {
  if (v <= 32) return 32;
  if (v <= 64) return 64;
  if (v <= 128) return 128;
  if (v <= 256) return 256;
  if (v <= 512) return 512;
  if (v <= 1024) return 1024;
  if (v <= 2048) return 2048;
  if (v <= 4096) return 4096;
  if (v <= 8192) return 8192;
  if (v <= 16384) return 16384;
  if (v <= 32768) return 32768;
  return 65536;
}

// ============================================================================
// Global Registry API (thread-safe, CUDA-Graph-safe, zero-alloc on hit)
// ============================================================================
void autotune_set_mode(AutotuneMode mode) noexcept;
AutotuneMode autotune_get_mode() noexcept;

void autotune_clear_cache();
void autotune_load_entries(const std::vector<AutotuneEntry> &entries);
std::vector<AutotuneEntry> autotune_export_entries();
std::size_t autotune_cache_size();
bool autotune_take_dirty_flag() noexcept;

// Fast lookup with hardware-aware analytical heuristic fallback.
Int8GemmConfig autotune_select_int8_gemm(int m, int n, int k,
                                         std::uint32_t flags,
                                         cudaStream_t stream = nullptr);

Nvfp4GemmConfig autotune_select_nvfp4_gemm(AutotuneOp op, int m, int n, int k,
                                           std::uint32_t flags,
                                           cudaStream_t stream = nullptr);

AttentionConfig autotune_select_attention(int q_tokens, int kv_tokens,
                                          int num_heads, std::uint32_t flags,
                                          cudaStream_t stream = nullptr);

VaeConv2dConfig autotune_select_vae_conv2d(int pixels, int in_channels,
                                           int out_channels,
                                           std::uint32_t flags,
                                           cudaStream_t stream = nullptr);

// Low-level cache lookup/insert helpers (used by offline & online tuners).
bool autotune_lookup(const AutotuneKey &key, std::uint8_t &cfg_a,
                     std::uint8_t &cfg_b);
void autotune_store(const AutotuneEntry &entry, bool mark_dirty = true);

// Thread-local scoped overrides used strictly by benchmark harnesses so they
// can time candidate configs through the production dispatchers without
// mutating global state or duplicating kernel launch signatures.
struct ScopedNvfp4Override {
  explicit ScopedNvfp4Override(Nvfp4GemmConfig cfg) noexcept;
  ~ScopedNvfp4Override() noexcept;
  ScopedNvfp4Override(const ScopedNvfp4Override &) = delete;
  ScopedNvfp4Override &operator=(const ScopedNvfp4Override &) = delete;
};

struct ScopedAttentionOverride {
  explicit ScopedAttentionOverride(AttentionConfig cfg) noexcept;
  ~ScopedAttentionOverride() noexcept;
  ScopedAttentionOverride(const ScopedAttentionOverride &) = delete;
  ScopedAttentionOverride &operator=(const ScopedAttentionOverride &) = delete;
};

struct ScopedVaeConv2dOverride {
  explicit ScopedVaeConv2dOverride(VaeConv2dConfig cfg) noexcept;
  ~ScopedVaeConv2dOverride() noexcept;
  ScopedVaeConv2dOverride(const ScopedVaeConv2dOverride &) = delete;
  ScopedVaeConv2dOverride &operator=(const ScopedVaeConv2dOverride &) = delete;
};

// Hardware-aware analytical heuristics (exposed so `mdit tune` can report
// exact speedup over the analytical default baseline).
Int8GemmConfig heuristic_int8_gemm(const DeviceProfile &prof, int m, int n,
                                   int k, std::uint32_t flags) noexcept;
Nvfp4GemmConfig heuristic_nvfp4_gemm(const DeviceProfile &prof, AutotuneOp op,
                                     int m, int n, int k) noexcept;
AttentionConfig heuristic_attention(const DeviceProfile &prof, int q_tokens,
                                    int kv_tokens, int num_heads,
                                    std::uint32_t flags = 0U) noexcept;
VaeConv2dConfig heuristic_vae_conv2d(const DeviceProfile &prof, int pixels,
                                     int in_channels,
                                     int out_channels) noexcept;

// ============================================================================
// Offline Tuner Runner (invoked by `mdit tune` CLI)
// ============================================================================
struct TuneCaseResult {
  AutotuneEntry entry;
  std::string op_name;
  std::string label;
  std::string best_cfg_desc;
  std::string baseline_cfg_desc;
};

struct TuneRequest {
  DeviceId device = 0;
  std::string scope = "all"; // "all" | "minimax_h3" | "krea2" | "flux3_klein" | "moss_image"
  bool quick = false;
  int warmup = 2;
  int iters = 7;
};

using TuneProgressCallback =
    std::function<void(int done, int total, const TuneCaseResult &last)>;
using TuneCancelCheck = std::function<bool()>;

std::vector<TuneCaseResult>
run_device_autotune(const TuneRequest &req,
                    const TuneProgressCallback &on_progress = nullptr,
                    const TuneCancelCheck &on_cancel = nullptr);

// Single-op benchmark hooks implemented by each kernel compilation unit so
// `autotune.cpp` stays decoupled from CUDA kernel launch syntax.
void benchmark_int8_gemm_candidates(DeviceId device, int m, int n, int k,
                                    std::uint32_t flags, int warmup, int iters,
                                    Int8GemmConfig &out_best, float &out_best_ms,
                                    float &out_baseline_ms);

void benchmark_nvfp4_gemm_candidates(DeviceId device, AutotuneOp op, int m,
                                     int n, int k, int warmup, int iters,
                                     Nvfp4GemmConfig &out_best,
                                     float &out_best_ms,
                                     float &out_baseline_ms);

void benchmark_attention_candidates(DeviceId device, int q_tokens,
                                    int kv_tokens, int num_heads,
                                    std::uint32_t flags, int warmup, int iters,
                                    AttentionConfig &out_best,
                                    float &out_best_ms,
                                    float &out_baseline_ms);

void benchmark_vae_conv2d_candidates(DeviceId device, int pixels,
                                     int in_channels, int out_channels,
                                     std::uint32_t flags, int warmup, int iters,
                                     VaeConv2dConfig &out_best,
                                     float &out_best_ms,
                                     float &out_baseline_ms);

// String helpers for JSON / CLI reporting.
const char *autotune_op_name(AutotuneOp op) noexcept;
bool parse_autotune_op_name(const std::string &name, AutotuneOp &out) noexcept;
std::string format_autotune_config(AutotuneOp op, std::uint8_t cfg_a,
                                   std::uint8_t cfg_b);

} // namespace mdit::gpu
