#include "cuda/autotune.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>

namespace mdit::gpu {
namespace {

struct AutotuneKeyHash {
  std::size_t operator()(const AutotuneKey &k) const noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    auto mix = [&](std::uint64_t v) {
      h ^= v;
      h *= 1099511628211ULL;
    };
    mix(static_cast<std::uint64_t>(k.op));
    mix(static_cast<std::uint64_t>(k.arch));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.m_bucket)));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.n)));
    mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.k)));
    mix(static_cast<std::uint64_t>(k.flags));
    return static_cast<std::size_t>(h);
  }
};

struct AutotuneState {
  std::shared_mutex mu;
  std::unordered_map<AutotuneKey, AutotuneEntry, AutotuneKeyHash> map;
  std::atomic<std::uint8_t> mode{
      static_cast<std::uint8_t>(AutotuneMode::CACHE_ONLY)};
  std::atomic<bool> dirty{false};
};

thread_local bool tls_nvfp4_override_active = false;
thread_local Nvfp4GemmConfig tls_nvfp4_override_cfg{};
thread_local bool tls_attn_override_active = false;
thread_local AttentionConfig tls_attn_override_cfg{};
thread_local bool tls_vae_override_active = false;
thread_local VaeConv2dConfig tls_vae_override_cfg{};

AutotuneState &global_state() {
  static AutotuneState state;
  return state;
}

std::mutex &profile_mutex() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<int, DeviceProfile> &profile_cache() {
  static std::unordered_map<int, DeviceProfile> cache;
  return cache;
}

bool stream_is_capturing(cudaStream_t stream) noexcept {
  if (stream == nullptr) {
    return false;
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
    return false;
  }
  return status != cudaStreamCaptureStatusNone;
}

std::string sanitize_gpu_slug(const std::string &raw) {
  std::string s = raw;
  // Trim common vendor prefixes for compact filenames.
  for (const char *prefix : {"NVIDIA GeForce ", "NVIDIA ", "GeForce "}) {
    const std::string p(prefix);
    if (s.rfind(p, 0) == 0) {
      s = s.substr(p.size());
      break;
    }
  }
  std::string out;
  out.reserve(s.size());
  bool prev_us = false;
  for (unsigned char c : s) {
    if (std::isalnum(c)) {
      out.push_back(static_cast<char>(std::tolower(c)));
      prev_us = false;
    } else if (!prev_us && !out.empty()) {
      out.push_back('_');
      prev_us = true;
    }
  }
  while (!out.empty() && out.back() == '_') {
    out.pop_back();
  }
  return out.empty() ? "gpu" : out;
}

int ceil_div(int a, int b) noexcept { return (a + b - 1) / b; }

std::uint8_t choose_l2_swizzle(const DeviceProfile &prof, int num_m_tiles,
                               int num_n_tiles) noexcept {
  if (num_m_tiles <= 1 || num_n_tiles <= 1) {
    return 1;
  }
  const int l2_mb = prof.l2_cache_bytes / (1024 * 1024);
  int target = 4;
  if (l2_mb >= 64) {
    target = 16;
  } else if (l2_mb >= 24) {
    target = 8;
  } else {
    target = 4;
  }
  // Compile-time power-of-2 swizzle set: {16, 8, 4, 1}.
  constexpr std::array<int, 3> kCandidates = {16, 8, 4};
  for (int c : kCandidates) {
    if (c <= target && c <= num_m_tiles) {
      return static_cast<std::uint8_t>(c);
    }
  }
  return 1;
}

} // namespace

std::string DeviceProfile::signature() const {
  std::ostringstream oss;
  const int l2_mb = std::max(1, l2_cache_bytes / (1024 * 1024));
  oss << "sm" << arch << "_" << sanitize_gpu_slug(name) << "_" << sm_count
      << "sm_" << l2_mb << "ml2";
  return oss.str();
}

const DeviceProfile &query_device_profile(DeviceId device) {
  const int dev_id = static_cast<int>(device);
  std::lock_guard<std::mutex> lock(profile_mutex());
  auto &cache = profile_cache();
  auto it = cache.find(dev_id);
  if (it != cache.end()) {
    return it->second;
  }

  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, dev_id),
             "Query cudaDeviceProp for DeviceProfile");

  DeviceProfile prof;
  prof.device_id = dev_id;
  prof.arch = prop.major * 10 + prop.minor;
  prof.name = prop.name;
  prof.sm_count = std::max(1, prop.multiProcessorCount);
  prof.total_vram_bytes = static_cast<std::uint64_t>(prop.totalGlobalMem);
  prof.l2_cache_bytes = prop.l2CacheSize;
  prof.max_smem_per_block = static_cast<int>(prop.sharedMemPerBlock);
  prof.max_smem_per_block_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
  prof.max_smem_per_mp = static_cast<int>(prop.sharedMemPerMultiprocessor);
  prof.regs_per_mp = prop.regsPerMultiprocessor;
  prof.warp_size = prop.warpSize;
  prof.has_kernel_timeout = device_has_kernel_timeout(device);

  auto [ins, _] = cache.emplace(dev_id, std::move(prof));
  return ins->second;
}

const DeviceProfile &current_device_profile() {
  int dev = 0;
  check_cuda(cudaGetDevice(&dev), "Query current CUDA device for profile");
  return query_device_profile(static_cast<DeviceId>(dev));
}

void autotune_set_mode(AutotuneMode mode) noexcept {
  global_state().mode.store(static_cast<std::uint8_t>(mode),
                            std::memory_order_relaxed);
}

AutotuneMode autotune_get_mode() noexcept {
  return static_cast<AutotuneMode>(
      global_state().mode.load(std::memory_order_relaxed));
}

void autotune_clear_cache() {
  auto &st = global_state();
  std::unique_lock<std::shared_mutex> lock(st.mu);
  st.map.clear();
  st.dirty.store(false, std::memory_order_relaxed);
}

void autotune_load_entries(const std::vector<AutotuneEntry> &entries) {
  auto &st = global_state();
  std::unique_lock<std::shared_mutex> lock(st.mu);
  for (const auto &e : entries) {
    st.map[e.key] = e;
  }
}

std::vector<AutotuneEntry> autotune_export_entries() {
  auto &st = global_state();
  std::shared_lock<std::shared_mutex> lock(st.mu);
  std::vector<AutotuneEntry> out;
  out.reserve(st.map.size());
  for (const auto &kv : st.map) {
    out.push_back(kv.second);
  }
  std::sort(out.begin(), out.end(),
            [](const AutotuneEntry &a, const AutotuneEntry &b) {
              if (a.key.op != b.key.op) return a.key.op < b.key.op;
              if (a.key.arch != b.key.arch) return a.key.arch < b.key.arch;
              if (a.key.m_bucket != b.key.m_bucket)
                return a.key.m_bucket < b.key.m_bucket;
              if (a.key.n != b.key.n) return a.key.n < b.key.n;
              if (a.key.k != b.key.k) return a.key.k < b.key.k;
              return a.key.flags < b.key.flags;
            });
  return out;
}

std::size_t autotune_cache_size() {
  auto &st = global_state();
  std::shared_lock<std::shared_mutex> lock(st.mu);
  return st.map.size();
}

bool autotune_take_dirty_flag() noexcept {
  return global_state().dirty.exchange(false, std::memory_order_acq_rel);
}

bool autotune_lookup(const AutotuneKey &key, std::uint8_t &cfg_a,
                     std::uint8_t &cfg_b) {
  auto &st = global_state();
  std::shared_lock<std::shared_mutex> lock(st.mu);
  auto it = st.map.find(key);
  if (it == st.map.end()) {
    return false;
  }
  cfg_a = it->second.cfg_a;
  cfg_b = it->second.cfg_b;
  return true;
}

void autotune_store(const AutotuneEntry &entry, bool mark_dirty) {
  auto &st = global_state();
  std::unique_lock<std::shared_mutex> lock(st.mu);
  st.map[entry.key] = entry;
  if (mark_dirty) {
    st.dirty.store(true, std::memory_order_release);
  }
}

// ============================================================================
// Hardware-Aware Analytical Heuristics (fallback when cache misses)
// ============================================================================
Int8GemmConfig heuristic_int8_gemm(const DeviceProfile &prof, int m, int n,
                                   int /*k*/, std::uint32_t flags) noexcept {
  // flags bit 3 = 3-segment gated residual (supported by 128x128 & 256x128)
  const bool is_3seg = (flags & 8U) != 0U;
  if (is_3seg) {
    const int ctas_256 = ceil_div(m, 256) * (n / 128);
    const bool smem_ok = prof.max_smem_per_block_optin >= 72 * 1024;
    if (smem_ok && m >= 512 && ctas_256 >= prof.sm_count * 2) {
      return Int8GemmConfig{Int8GemmTile::TILE_256x128x64,
                            choose_l2_swizzle(prof, ceil_div(m, 256), n / 128)};
    }
    return Int8GemmConfig{Int8GemmTile::TILE_128x128x64,
                          choose_l2_swizzle(prof, ceil_div(m, 128), n / 128)};
  }

  if (m <= 64 || (n & 63) != 0) {
    return Int8GemmConfig{Int8GemmTile::TILE_32x128x64, 1};
  }

  struct TileSpec {
    Int8GemmTile tile;
    int bm;
    int bn;
    int smem_bytes_3stage;
    int reg_ctas_per_sm;
    float ai_bonus; // Relative compute/bandwidth efficiency of tile shape
  };
  constexpr std::array<TileSpec, 3> kTiles = {{
      {Int8GemmTile::TILE_128x64x64, 128, 64, 36 * 1024, 3, 0.90F},
      {Int8GemmTile::TILE_128x128x64, 128, 128, 48 * 1024, 2, 1.00F},
      {Int8GemmTile::TILE_256x128x64, 256, 128, 72 * 1024, 1, 1.12F},
  }};

  const int sm = std::max(1, prof.sm_count);
  const bool sm80_large_smem = prof.max_smem_per_mp >= 160 * 1024;
  Int8GemmTile best_tile = Int8GemmTile::TILE_128x128x64;
  int best_bm = 128;
  int best_bn = 128;
  float best_score = -1.0F;

  for (const auto &ts : kTiles) {
    if ((n % ts.bn) != 0) {
      continue;
    }
    const int smem_bytes =
        (sm80_large_smem && (ts.tile == Int8GemmTile::TILE_128x64x64 ||
                             ts.tile == Int8GemmTile::TILE_128x128x64 ||
                             ts.tile == Int8GemmTile::TILE_256x128x64))
            ? (ts.smem_bytes_3stage * 4 / 3)
            : ts.smem_bytes_3stage;
    if (smem_bytes > prof.max_smem_per_block_optin) {
      continue;
    }
    if (ts.tile == Int8GemmTile::TILE_256x128x64 && m < 384) {
      continue;
    }
    const int smem_ctas =
        (prof.max_smem_per_mp > 0)
            ? std::max(1, prof.max_smem_per_mp / smem_bytes)
            : ts.reg_ctas_per_sm;
    const int ctas_per_sm = std::min(ts.reg_ctas_per_sm, smem_ctas);
    const int tm = ceil_div(m, ts.bm);
    const int tn = n / ts.bn;
    const int total_ctas = tm * tn;
    const int cap = sm * std::max(1, ctas_per_sm);
    const int waves = ceil_div(total_ctas, cap);
    // Wave-quantization utilization in (0, 1] + padded-M waste penalty.
    const float wave_eff =
        static_cast<float>(total_ctas) / static_cast<float>(waves * cap);
    const float m_eff = static_cast<float>(m) / static_cast<float>(tm * ts.bm);
    // Prefer higher effective occupancy when a single wave can't saturate SMs.
    const float sm_fill =
        std::min(1.0F, static_cast<float>(total_ctas) / static_cast<float>(sm));
    const float score =
        ts.ai_bonus * (0.55F * wave_eff + 0.45F * sm_fill) * (0.75F + 0.25F * m_eff);
    if (score > best_score) {
      best_score = score;
      best_tile = ts.tile;
      best_bm = ts.bm;
      best_bn = ts.bn;
    }
  }

  const std::uint8_t sw =
      choose_l2_swizzle(prof, ceil_div(m, best_bm), std::max(1, n / best_bn));
  return Int8GemmConfig{best_tile, sw};
}

Nvfp4GemmConfig heuristic_nvfp4_gemm(const DeviceProfile &prof, AutotuneOp op,
                                     int m, int n, int /*k*/) noexcept {
  const int bm = (op == AutotuneOp::NVFP4_W8A8) ? 64 : 128;
  const int bn =
      (op == AutotuneOp::NVFP4_W4A8_BK64 || op == AutotuneOp::NVFP4_W8A8) ? 64
                                                                          : 128;
  const int tm = ceil_div(m, bm);
  const int tn = std::max(1, ceil_div(n, bn));
  return Nvfp4GemmConfig{choose_l2_swizzle(prof, tm, tn)};
}

AttentionConfig heuristic_attention(const DeviceProfile &prof, int q_tokens,
                                    int kv_tokens, int num_heads,
                                    std::uint32_t flags) noexcept {
  if (prof.arch == 80 || prof.arch == 86) {
    // SM80/SM86 SageAttention: `v_red_blocks` = KV stats split_t in {4, 8, 16},
    // `variant` = 1 (br128) when non-causal, kv <= 65536, and enough CTAs.
    const bool causal = (flags & 1U) != 0U;
    const int max_split = std::max(1, kv_tokens / 32);
    std::uint8_t split_t = 8U;
    if (prof.sm_count >= 96 && max_split >= 16 && kv_tokens >= 2048) {
      split_t = 16U;
    } else if (prof.sm_count <= 40 && num_heads >= 32) {
      split_t = 4U;
    }
    if (static_cast<int>(split_t) > max_split) {
      split_t = (max_split >= 8) ? 8U : 4U;
    }
    const int q_tiles_128 = ceil_div(q_tokens, 128);
    const std::uint8_t variant =
        (!causal && kv_tokens <= 65536 &&
         q_tiles_128 * num_heads >= prof.sm_count)
            ? 1U
            : 0U;
    return AttentionConfig{split_t, variant};
  }
  const int chunks = std::max(1, ceil_div(kv_tokens, 64));
  const int target_red = std::clamp(prof.sm_count / 2, 8, 64);
  const std::uint8_t v_red =
      static_cast<std::uint8_t>(std::min(chunks, target_red));
  return AttentionConfig{std::max<std::uint8_t>(1U, v_red), 0U};
}

VaeConv2dConfig heuristic_vae_conv2d(const DeviceProfile &prof, int pixels,
                                     int /*in_channels*/,
                                     int out_channels) noexcept {
  const int bn = ((out_channels % 128) != 0 &&
                  ((out_channels % 96) == 0 || out_channels <= 96))
                     ? 96
                     : 128;
  const int tm = ceil_div(pixels, 128);
  const int tn = std::max(1, ceil_div(out_channels, bn));
  return VaeConv2dConfig{choose_l2_swizzle(prof, tm, tn)};
}

// ============================================================================
// Hot-Path Selectors
// ============================================================================
Int8GemmConfig autotune_select_int8_gemm(int m, int n, int k,
                                         std::uint32_t flags,
                                         cudaStream_t stream) {
  const DeviceProfile &prof = current_device_profile();
  const AutotuneMode mode = autotune_get_mode();
  if (mode == AutotuneMode::OFF) {
    return heuristic_int8_gemm(prof, m, n, k, flags);
  }

  const AutotuneKey key{AutotuneOp::INT8_GEMM,
                        static_cast<std::uint16_t>(prof.arch),
                        autotune_bucket_dim(m), n, k, flags};
  std::uint8_t a = 0, b = 0;
  if (autotune_lookup(key, a, b)) {
    const auto tile = static_cast<Int8GemmTile>(a);
    // Guard against stale cache entries on unaligned N or insufficient SMEM.
    const bool valid =
        (tile == Int8GemmTile::TILE_32x128x64) ||
        (tile == Int8GemmTile::TILE_128x64x64 && (n & 63) == 0 &&
         (flags & 8U) == 0U) ||
        (tile == Int8GemmTile::TILE_128x128x64 && (n & 127) == 0) ||
        (tile == Int8GemmTile::TILE_256x128x64 && (n & 127) == 0 &&
         prof.max_smem_per_block_optin >= 72 * 1024);
    if (valid) {
      return Int8GemmConfig{tile, std::max<std::uint8_t>(1U, b)};
    }
  }

  if (mode == AutotuneMode::ONLINE && !stream_is_capturing(stream) &&
      (n & 63) == 0 && (k & 63) == 0) {
    Int8GemmConfig best{};
    float best_ms = 0.0F;
    float base_ms = 0.0F;
    benchmark_int8_gemm_candidates(static_cast<DeviceId>(prof.device_id),
                                   key.m_bucket, n, k, flags, 1, 5, best,
                                   best_ms, base_ms);
    autotune_store(AutotuneEntry{key, static_cast<std::uint8_t>(best.tile),
                                 best.swizzle_m, best_ms, base_ms},
                   true);
    return best;
  }

  return heuristic_int8_gemm(prof, m, n, k, flags);
}

ScopedNvfp4Override::ScopedNvfp4Override(Nvfp4GemmConfig cfg) noexcept {
  tls_nvfp4_override_cfg = cfg;
  tls_nvfp4_override_active = true;
}

ScopedNvfp4Override::~ScopedNvfp4Override() noexcept {
  tls_nvfp4_override_active = false;
}

ScopedAttentionOverride::ScopedAttentionOverride(AttentionConfig cfg) noexcept {
  tls_attn_override_cfg = cfg;
  tls_attn_override_active = true;
}

ScopedAttentionOverride::~ScopedAttentionOverride() noexcept {
  tls_attn_override_active = false;
}

ScopedVaeConv2dOverride::ScopedVaeConv2dOverride(VaeConv2dConfig cfg) noexcept {
  tls_vae_override_cfg = cfg;
  tls_vae_override_active = true;
}

ScopedVaeConv2dOverride::~ScopedVaeConv2dOverride() noexcept {
  tls_vae_override_active = false;
}

Nvfp4GemmConfig autotune_select_nvfp4_gemm(AutotuneOp op, int m, int n, int k,
                                           std::uint32_t flags,
                                           cudaStream_t stream) {
  if (tls_nvfp4_override_active) {
    return tls_nvfp4_override_cfg;
  }
  const DeviceProfile &prof = current_device_profile();
  const AutotuneMode mode = autotune_get_mode();
  if (mode == AutotuneMode::OFF) {
    return heuristic_nvfp4_gemm(prof, op, m, n, k);
  }

  const AutotuneKey key{op, static_cast<std::uint16_t>(prof.arch),
                        autotune_bucket_dim(m), n, k, flags};
  std::uint8_t a = 0, b = 0;
  if (autotune_lookup(key, a, b) && a >= 1U) {
    return Nvfp4GemmConfig{a};
  }

  if (mode == AutotuneMode::ONLINE && !stream_is_capturing(stream) &&
      (n & 127) == 0 && (k & 127) == 0 &&
      (op == AutotuneOp::NVFP4_W4A4 || op == AutotuneOp::NVFP4_W4A8_BK128 ||
       op == AutotuneOp::NVFP4_W4A8_BK64)) {
    Nvfp4GemmConfig best{};
    float best_ms = 0.0F;
    float base_ms = 0.0F;
    benchmark_nvfp4_gemm_candidates(static_cast<DeviceId>(prof.device_id), op,
                                    key.m_bucket, n, k, 1, 5, best, best_ms,
                                    base_ms);
    autotune_store(
        AutotuneEntry{key, best.cta_group_m, 0U, best_ms, base_ms}, true);
    return best;
  }

  return heuristic_nvfp4_gemm(prof, op, m, n, k);
}

AttentionConfig autotune_select_attention(int q_tokens, int kv_tokens,
                                          int num_heads, std::uint32_t flags,
                                          cudaStream_t stream) {
  if (tls_attn_override_active) {
    return tls_attn_override_cfg;
  }
  const DeviceProfile &prof = current_device_profile();
  const AutotuneMode mode = autotune_get_mode();
  if (mode == AutotuneMode::OFF) {
    return heuristic_attention(prof, q_tokens, kv_tokens, num_heads, flags);
  }

  const AutotuneKey key{AutotuneOp::FLASH_ATTN_D128,
                        static_cast<std::uint16_t>(prof.arch),
                        autotune_bucket_dim(q_tokens),
                        autotune_bucket_dim(kv_tokens), num_heads, flags};
  std::uint8_t a = 0, b = 0;
  if (autotune_lookup(key, a, b) && a >= 1U) {
    return AttentionConfig{a, b};
  }

  if (mode == AutotuneMode::ONLINE && !stream_is_capturing(stream)) {
    AttentionConfig best{};
    float best_ms = 0.0F;
    float base_ms = 0.0F;
    benchmark_attention_candidates(static_cast<DeviceId>(prof.device_id),
                                   key.m_bucket, key.n, num_heads, flags, 1, 5,
                                   best, best_ms, base_ms);
    autotune_store(
        AutotuneEntry{key, best.v_red_blocks, best.variant, best_ms, base_ms},
        true);
    return best;
  }

  return heuristic_attention(prof, q_tokens, kv_tokens, num_heads, flags);
}

VaeConv2dConfig autotune_select_vae_conv2d(int pixels, int in_channels,
                                           int out_channels,
                                           std::uint32_t flags,
                                           cudaStream_t stream) {
  if (tls_vae_override_active) {
    return tls_vae_override_cfg;
  }
  const DeviceProfile &prof = current_device_profile();
  const AutotuneMode mode = autotune_get_mode();
  if (mode == AutotuneMode::OFF) {
    return heuristic_vae_conv2d(prof, pixels, in_channels, out_channels);
  }

  const AutotuneKey key{AutotuneOp::VAE_CONV2D_3X3,
                        static_cast<std::uint16_t>(prof.arch),
                        autotune_bucket_dim(pixels), out_channels, in_channels,
                        flags};
  std::uint8_t a = 0, b = 0;
  if (autotune_lookup(key, a, b) && a >= 1U) {
    return VaeConv2dConfig{a};
  }

  if (mode == AutotuneMode::ONLINE && !stream_is_capturing(stream) &&
      (in_channels % 32) == 0 && (out_channels % 16) == 0 && pixels >= 1024) {
    VaeConv2dConfig best{};
    float best_ms = 0.0F;
    float base_ms = 0.0F;
    benchmark_vae_conv2d_candidates(static_cast<DeviceId>(prof.device_id),
                                    key.m_bucket, in_channels, out_channels,
                                    flags, 1, 5, best, best_ms, base_ms);
    autotune_store(AutotuneEntry{key, best.swizzle_m, 0U, best_ms, base_ms},
                   true);
    return best;
  }

  return heuristic_vae_conv2d(prof, pixels, in_channels, out_channels);
}

// ============================================================================
// String Formatters
// ============================================================================
const char *autotune_op_name(AutotuneOp op) noexcept {
  switch (op) {
  case AutotuneOp::INT8_GEMM:
    return "int8_gemm";
  case AutotuneOp::NVFP4_W4A4:
    return "nvfp4_w4a4";
  case AutotuneOp::NVFP4_W4A8_BK128:
    return "nvfp4_w4a8_bk128";
  case AutotuneOp::NVFP4_W4A8_BK64:
    return "nvfp4_w4a8_bk64";
  case AutotuneOp::NVFP4_W8A8:
    return "nvfp4_w8a8";
  case AutotuneOp::FLASH_ATTN_D128:
    return "flash_attn_d128";
  case AutotuneOp::VAE_CONV2D_3X3:
    return "vae_conv2d_3x3";
  }
  return "unknown";
}

bool parse_autotune_op_name(const std::string &name, AutotuneOp &out) noexcept {
  if (name == "int8_gemm") {
    out = AutotuneOp::INT8_GEMM;
    return true;
  }
  if (name == "nvfp4_w4a4") {
    out = AutotuneOp::NVFP4_W4A4;
    return true;
  }
  if (name == "nvfp4_w4a8_bk128") {
    out = AutotuneOp::NVFP4_W4A8_BK128;
    return true;
  }
  if (name == "nvfp4_w4a8_bk64") {
    out = AutotuneOp::NVFP4_W4A8_BK64;
    return true;
  }
  if (name == "nvfp4_w8a8") {
    out = AutotuneOp::NVFP4_W8A8;
    return true;
  }
  if (name == "flash_attn_d128") {
    out = AutotuneOp::FLASH_ATTN_D128;
    return true;
  }
  if (name == "vae_conv2d_3x3") {
    out = AutotuneOp::VAE_CONV2D_3X3;
    return true;
  }
  return false;
}

std::string format_autotune_config(AutotuneOp op, std::uint8_t cfg_a,
                                   std::uint8_t cfg_b) {
  std::ostringstream oss;
  switch (op) {
  case AutotuneOp::INT8_GEMM: {
    const char *tile_str = "128x128x64";
    switch (static_cast<Int8GemmTile>(cfg_a)) {
    case Int8GemmTile::TILE_32x128x64:
      tile_str = "32x128x64";
      break;
    case Int8GemmTile::TILE_128x64x64:
      tile_str = "128x64x64";
      break;
    case Int8GemmTile::TILE_128x128x64:
      tile_str = "128x128x64";
      break;
    case Int8GemmTile::TILE_256x128x64:
      tile_str = "256x128x64";
      break;
    }
    oss << "tile=" << tile_str << ", swizzle_m=" << static_cast<int>(cfg_b);
    break;
  }
  case AutotuneOp::NVFP4_W4A4:
  case AutotuneOp::NVFP4_W4A8_BK128:
  case AutotuneOp::NVFP4_W4A8_BK64:
  case AutotuneOp::NVFP4_W8A8:
    oss << "cta_group_m=" << static_cast<int>(cfg_a);
    break;
  case AutotuneOp::FLASH_ATTN_D128:
    if (cfg_b != 0U || cfg_a == 4U) {
      oss << "split_t=" << static_cast<int>(cfg_a)
          << ", kernel=" << (cfg_b != 0U ? "br128" : "br64");
    } else {
      oss << "v_red=" << static_cast<int>(cfg_a);
    }
    break;
  case AutotuneOp::VAE_CONV2D_3X3:
    oss << "swizzle_m=" << static_cast<int>(cfg_a);
    break;
  }
  return oss.str();
}

// ============================================================================
// Offline Multi-Op Autotuner Runner (`mdit tune`)
// ============================================================================
std::vector<TuneCaseResult>
run_device_autotune(const TuneRequest &req,
                    const TuneProgressCallback &on_progress,
                    const TuneCancelCheck &on_cancel) {
  DeviceGuard guard(req.device);
  const DeviceProfile &prof = query_device_profile(req.device);

  struct Spec {
    AutotuneOp op;
    int m;
    int n;
    int k;
    std::uint32_t flags;
    std::string label;
  };
  std::vector<Spec> specs;

  const bool want_all = (req.scope.empty() || req.scope == "all");
  const bool want_h3 = want_all || req.scope == "minimax_h3" ||
                       req.scope == "minimax_h3/t2v" ||
                       req.scope == "minimax_h3/r2v";
  const bool want_moss = want_all || req.scope == "moss_image" ||
                         req.scope == "moss_image/t2i" ||
                         req.scope == "moss_image/i2i";
  const bool want_krea = want_all || req.scope == "krea2" ||
                         req.scope == "krea2/t2i" || req.scope == "krea2/i2i";
  const bool want_flux3 = want_all || req.scope == "flux3_klein" ||
                          req.scope == "flux3_klein/t2i" ||
                          req.scope == "flux3_klein/i2i";

  auto add_int8 = [&](int m, int n, int k, std::uint32_t flags,
                      const std::string &tag) {
    specs.push_back(Spec{AutotuneOp::INT8_GEMM, autotune_bucket_dim(m), n, k,
                         flags, tag});
  };
  auto add_nvfp4 = [&](AutotuneOp op, int m, int n, int k,
                       const std::string &tag) {
    specs.push_back(
        Spec{op, autotune_bucket_dim(m), n, k, 0U, tag});
  };
  auto add_fa2 = [&](int q, int kv, int heads, std::uint32_t flags,
                     const std::string &tag) {
    specs.push_back(Spec{AutotuneOp::FLASH_ATTN_D128, autotune_bucket_dim(q),
                         autotune_bucket_dim(kv), heads, flags, tag});
  };
  auto add_vae_conv = [&](int pixels, int cin, int cout,
                          const std::string &tag) {
    specs.push_back(Spec{AutotuneOp::VAE_CONV2D_3X3,
                         autotune_bucket_dim(pixels), cout, cin, 0U, tag});
  };

  // --- INT8 ConvRot GEMM representative shapes ---
  if (want_h3) {
    const std::vector<int> ms =
        req.quick ? std::vector<int>{1024, 4096, 16384}
                  : std::vector<int>{256, 1024, 4096, 8192, 16384};
    for (int m : ms) {
      // Actual MiniMax H3 DiT dims: hidden=5376, inner=7168 (56*128), ffn=14336.
      add_int8(m, 21504, 5376, 0U, "minimax_h3 qkv");
      add_int8(m, 28672, 5376, 0U, "minimax_h3 mlp_up");
      add_int8(m, 5376, 14336, 8U, "minimax_h3 mlp_down_3seg");
      add_int8(m, 5376, 7168, 8U, "minimax_h3 attn_out_3seg");
      // Default 8-step Turbo LoRA path runs unfused flags=0 for out_proj & fc2.
      add_int8(m, 5376, 14336, 0U, "minimax_h3 mlp_down_lora");
      add_int8(m, 5376, 7168, 0U, "minimax_h3 attn_out_lora");
    }
    if (!req.quick) {
      // Sol-H3-VAE (hidden=2048, ffn=8192): to_qkv, ff_w1, to_out, ff_w2.
      add_int8(4096, 6144, 2048, 0U, "minimax_h3 sol_vae qkv");
      add_int8(4096, 16384, 2048, 0U, "minimax_h3 sol_vae mlp_up");
      add_int8(4096, 2048, 2048, 6U, "minimax_h3 sol_vae attn_out_gate");
      add_int8(4096, 2048, 8192, 6U, "minimax_h3 sol_vae mlp_down_gate");
    }
  }
  if (want_moss) {
    const std::vector<int> ms = req.quick ? std::vector<int>{1024, 4096}
                                          : std::vector<int>{512, 1024, 4096, 8192};
    for (int m : ms) {
      // Actual MOSS-Image DiT dims: dim=3072, ffn_dim=8192; o & ffn_down use
      // fused gated residual (HAS_RESIDUAL|HAS_RES_GATE = flags 6).
      add_int8(m, 9216, 3072, 0U, "moss qkv");
      add_int8(m, 3072, 3072, 6U, "moss attn_out_gate");
      add_int8(m, 16384, 3072, 0U, "moss mlp_up");
      add_int8(m, 3072, 8192, 6U, "moss mlp_down_gate");
    }
  }

  // --- NVFP4 GEMM representative shapes ---
  if (want_krea) {
    const std::vector<int> ms =
        req.quick ? std::vector<int>{4096, 16384}
                  : std::vector<int>{1024, 4096, 8192, 16384};
    const AutotuneOp primary_op =
        (prof.arch >= 120) ? AutotuneOp::NVFP4_W4A4 : AutotuneOp::NVFP4_W4A8_BK128;
    for (int m : ms) {
      add_nvfp4(primary_op, m, 6144, 6144, "krea2 attn/wo");
      add_nvfp4(primary_op, m, 16384, 6144, "krea2 mlp_up");
      add_nvfp4(primary_op, m, 6144, 16384, "krea2 mlp_down");
    }
    if (prof.arch >= 120 && !req.quick) {
      add_nvfp4(AutotuneOp::NVFP4_W4A8_BK128, 4096, 6144, 6144,
                "krea2 w4a8 sensitive");
    }
  }
  if (want_flux3) {
    const std::vector<int> ms =
        req.quick ? std::vector<int>{4096} : std::vector<int>{1024, 4096, 8192};
    const AutotuneOp primary_op =
        (prof.arch >= 120) ? AutotuneOp::NVFP4_W4A4 : AutotuneOp::NVFP4_W4A8_BK128;
    for (int m : ms) {
      // Actual FLUX.3 Klein DiT dims: separate q/k/v/out [3072,3072],
      // mlp_in [18432,3072], mlp_out [3072,9216].
      add_nvfp4(primary_op, m, 3072, 3072, "flux3 q/k/v/out");
      add_nvfp4(primary_op, m, 18432, 3072, "flux3 mlp_in");
      add_nvfp4(primary_op, m, 3072, 9216, "flux3 mlp_out");
    }
  }

  // --- FlashAttention-2 (d=128) representative shapes ---
  if (want_h3) {
    add_fa2(4096, 4096, 56, 0U, "minimax_h3 480p attn");
    if (!req.quick) {
      add_fa2(8192, 8192, 56, 0U, "minimax_h3 mid attn");
    }
    add_fa2(16384, 16384, 56, 0U, "minimax_h3 720p attn");
  }
  if (want_krea) {
    add_fa2(4096, 4096, 48, 0U, "krea2 1K attn");
    if (!req.quick) {
      add_fa2(16384, 16384, 48, 0U, "krea2 2K attn");
      add_fa2(32768, 32768, 48, 0U, "krea2 4K attn");
    }
  }
  if (want_flux3 || want_moss) {
    add_fa2(4096, 4096, 24, 0U, "flux3/moss 1K attn");
    if (!req.quick) {
      add_fa2(8192, 8192, 24, 0U, "flux3/moss 1.5K attn");
    }
  }

  // --- 2D VAE Implicit-GEMM 3x3 Conv representative shapes ---
  if (want_krea || want_flux3 || want_moss) {
    add_vae_conv(65536, 256, 256, "vae conv 256->256");
    add_vae_conv(65536, 128, 128, "vae conv 128->128");
    if (!req.quick) {
      add_vae_conv(16384, 512, 512, "vae conv 512->512");
      add_vae_conv(65536, 96, 96, "vae conv 96->96");
    }
  }

  // Deduplicate identical keys while preserving order.
  std::vector<Spec> unique_specs;
  std::unordered_map<AutotuneKey, bool, AutotuneKeyHash> seen;
  for (const auto &s : specs) {
    AutotuneKey key{s.op, static_cast<std::uint16_t>(prof.arch), s.m, s.n, s.k,
                    s.flags};
    if (seen.emplace(key, true).second) {
      unique_specs.push_back(s);
    }
  }

  std::vector<TuneCaseResult> results;
  results.reserve(unique_specs.size());
  const int total = static_cast<int>(unique_specs.size());
  const int warmup = std::max(1, req.warmup);
  const int iters = std::max(3, req.iters);

  for (int idx = 0; idx < total; ++idx) {
    if (on_cancel && on_cancel()) {
      break;
    }
    const auto &s = unique_specs[idx];
    AutotuneKey key{s.op, static_cast<std::uint16_t>(prof.arch), s.m, s.n, s.k,
                    s.flags};
    TuneCaseResult res;
    res.op_name = autotune_op_name(s.op);
    res.label = s.label;

    if (s.op == AutotuneOp::INT8_GEMM) {
      const Int8GemmConfig base =
          heuristic_int8_gemm(prof, s.m, s.n, s.k, s.flags);
      Int8GemmConfig best{};
      float best_ms = 0.0F, base_ms = 0.0F;
      benchmark_int8_gemm_candidates(req.device, s.m, s.n, s.k, s.flags, warmup,
                                     iters, best, best_ms, base_ms);
      res.entry = AutotuneEntry{key, static_cast<std::uint8_t>(best.tile),
                                best.swizzle_m, best_ms, base_ms};
      res.best_cfg_desc = format_autotune_config(
          s.op, static_cast<std::uint8_t>(best.tile), best.swizzle_m);
      res.baseline_cfg_desc = format_autotune_config(
          s.op, static_cast<std::uint8_t>(base.tile), base.swizzle_m);
    } else if (s.op == AutotuneOp::FLASH_ATTN_D128) {
      const AttentionConfig base =
          heuristic_attention(prof, s.m, s.n, s.k, s.flags);
      AttentionConfig best{};
      float best_ms = 0.0F, base_ms = 0.0F;
      benchmark_attention_candidates(req.device, s.m, s.n, s.k, s.flags, warmup,
                                     iters, best, best_ms, base_ms);
      res.entry = AutotuneEntry{key, best.v_red_blocks, best.variant, best_ms,
                                base_ms};
      res.best_cfg_desc =
          format_autotune_config(s.op, best.v_red_blocks, best.variant);
      res.baseline_cfg_desc =
          format_autotune_config(s.op, base.v_red_blocks, base.variant);
    } else if (s.op == AutotuneOp::VAE_CONV2D_3X3) {
      const VaeConv2dConfig base = heuristic_vae_conv2d(prof, s.m, s.k, s.n);
      VaeConv2dConfig best{};
      float best_ms = 0.0F, base_ms = 0.0F;
      benchmark_vae_conv2d_candidates(req.device, s.m, s.k, s.n, s.flags,
                                      warmup, iters, best, best_ms, base_ms);
      res.entry = AutotuneEntry{key, best.swizzle_m, 0U, best_ms, base_ms};
      res.best_cfg_desc = format_autotune_config(s.op, best.swizzle_m, 0U);
      res.baseline_cfg_desc =
          format_autotune_config(s.op, base.swizzle_m, 0U);
    } else {
      const Nvfp4GemmConfig base =
          heuristic_nvfp4_gemm(prof, s.op, s.m, s.n, s.k);
      Nvfp4GemmConfig best{};
      float best_ms = 0.0F, base_ms = 0.0F;
      benchmark_nvfp4_gemm_candidates(req.device, s.op, s.m, s.n, s.k, warmup,
                                      iters, best, best_ms, base_ms);
      res.entry =
          AutotuneEntry{key, best.cta_group_m, 0U, best_ms, base_ms};
      res.best_cfg_desc = format_autotune_config(s.op, best.cta_group_m, 0U);
      res.baseline_cfg_desc =
          format_autotune_config(s.op, base.cta_group_m, 0U);
    }

    autotune_store(res.entry, /*mark_dirty=*/false);
    results.push_back(res);
    if (on_progress) {
      on_progress(idx + 1, total, results.back());
    }
  }

  return results;
}

} // namespace mdit::gpu
