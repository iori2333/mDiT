#include "models/minimax_h3/dit.hpp"
#include "models/minimax_h3/ops/dit.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace mdit::models::minimax_h3 {
namespace {

constexpr int FRAME_PER_TOKEN[5] = {1, 4, 4, 4, 4};
constexpr double FRAME_RESCALE = 5.0 / 3.0;
constexpr int LORA_FC2_SUBCHUNK = 2048;

std::size_t query_avail_system_commit_bytes() {
#ifdef _WIN32
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    return static_cast<std::size_t>(ms.ullAvailPageFile);
  }
#endif
  return ~static_cast<std::size_t>(0);
}

std::string normalize_h3_lora_key(const std::string &raw) {
  std::string k = raw;
  for (const char *prefix : {"diffusion_model.", "transformer.", "model."}) {
    const std::size_t len = std::strlen(prefix);
    if (k.rfind(prefix, 0) == 0) {
      k.erase(0, len);
      break;
    }
  }
  return k;
}

void read_tensor_to_f32(const SafeTensorsFile &st, const std::string &key,
                        float *dst, std::size_t expected_elems) {
  const TensorMeta &tm = st.meta(key);
  std::vector<std::byte> raw_buf;
  const std::byte *src_ptr = nullptr;
  if (st.is_mapped()) {
    src_ptr = st.data(key).data();
  } else {
    raw_buf.resize(tm.nbytes);
    st.read_into(key, raw_buf.data(), tm.nbytes);
    src_ptr = raw_buf.data();
  }
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  if (count != expected_elems) {
    throw std::runtime_error("Unexpected element count for tensor " + key);
  }
  if (tm.dtype == TensorDType::F32) {
    std::memcpy(dst, src_ptr, count * sizeof(float));
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(src_ptr);
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
      std::memcpy(&dst[i], &bits, sizeof(float));
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const __half *>(src_ptr);
    for (std::size_t i = 0; i < count; ++i) {
      dst[i] = __half2float(src[i]);
    }
  } else {
    throw std::runtime_error("Unsupported dtype for F32 read: " + key);
  }
}

gpu::DeviceBuffer<float> load_f32_tensor(DeviceId dev, cudaStream_t stream,
                                         const SafeTensorsFile &st,
                                         const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<float> buf(dev, count);
  if (tm.dtype == TensorDType::F32 && st.is_mapped()) {
    const auto span = st.data(key);
    gpu::check_cuda(cudaMemcpyAsync(buf.data(), span.data(), span.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 F32 tensor");
  } else {
    std::vector<float> tmp(count);
    read_tensor_to_f32(st, key, tmp.data(), count);
    gpu::check_cuda(cudaMemcpyAsync(buf.data(), tmp.data(),
                                    tmp.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload converted H3 F32 tensor");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync H3 F32 tensor upload");
  }
  return buf;
}

gpu::DeviceBuffer<__half> load_f16_tensor(DeviceId dev, cudaStream_t stream,
                                          const SafeTensorsFile &st,
                                          const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  std::size_t count = 1;
  for (std::int64_t d : tm.shape) {
    count *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<__half> buf(dev, count);
  if (tm.dtype == TensorDType::F16 && st.is_mapped()) {
    const auto span = st.data(key);
    gpu::check_cuda(cudaMemcpyAsync(buf.data(), span.data(), span.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 F16 tensor");
  } else {
    const auto u16 = read_tensor_as_half_u16(st, key, gpu::HalfDType::FP16);
    gpu::check_cuda(cudaMemcpyAsync(buf.data(), u16.data(),
                                    u16.size() * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload converted H3 F16 tensor");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync H3 F16 tensor upload");
  }
  return buf;
}

template <typename Ring>
void copy_raw_via_pinned(DeviceId dev, cudaStream_t stream,
                         const SafeTensorsFile &st, const std::string &key,
                         void *dst_gpu, std::size_t nbytes, Ring &ring) {
  if (st.is_mapped()) {
    gpu::check_cuda(cudaMemcpyAsync(dst_gpu, st.data(key).data(), nbytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Upload mapped H3 tensor");
    return;
  }
  ring.ensure_init(dev);
  auto *dst_bytes = static_cast<std::byte *>(dst_gpu);
  std::size_t off = 0;
  while (off < nbytes) {
    const std::size_t chunk = std::min(Ring::kChunkBytes, nbytes - off);
    const std::size_t s = ring.cursor;
    if (ring.busy[s]) {
      ring.done[s]->synchronize();
    }
    st.read_slice_into(key, off, ring.bufs[s].data(), chunk);
    gpu::check_cuda(cudaMemcpyAsync(dst_bytes + off, ring.bufs[s].data(), chunk,
                                    cudaMemcpyHostToDevice, stream),
                    "Pinned DMA ring H3 tensor");
    ring.done[s]->record(stream);
    ring.busy[s] = true;
    ring.cursor = (s + 1U) % Ring::kSlots;
    off += chunk;
  }
}

template <typename Ring>
void copy_bf16_tensor_into(DeviceId dev, cudaStream_t stream,
                           const SafeTensorsFile &st, const std::string &key,
                           __nv_bfloat16 *dst, std::size_t expected_elems,
                           Ring &ring) {
  const TensorMeta &tm = st.meta(key);
  if (tm.dtype == TensorDType::BF16) {
    copy_raw_via_pinned(dev, stream, st, key, dst,
                        expected_elems * sizeof(__nv_bfloat16), ring);
  } else {
    const auto u16 = read_tensor_as_half_u16(st, key, gpu::HalfDType::BF16);
    gpu::check_cuda(cudaMemcpyAsync(dst, u16.data(),
                                    expected_elems * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Stream converted H3 BF16 tensor");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync converted H3 BF16");
  }
}

template <typename Ring>
void copy_f16_tensor_into(DeviceId dev, cudaStream_t stream,
                          const SafeTensorsFile &st, const std::string &key,
                          __half *dst, std::size_t expected_elems, Ring &ring) {
  const TensorMeta &tm = st.meta(key);
  if (tm.dtype == TensorDType::F16) {
    copy_raw_via_pinned(dev, stream, st, key, dst,
                        expected_elems * sizeof(__half), ring);
  } else {
    const auto u16 = read_tensor_as_half_u16(st, key, gpu::HalfDType::FP16);
    gpu::check_cuda(cudaMemcpyAsync(dst, u16.data(),
                                    expected_elems * sizeof(std::uint16_t),
                                    cudaMemcpyHostToDevice, stream),
                    "Stream converted H3 F16 tensor");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync converted H3 F16");
  }
}

std::size_t align256(std::size_t v) { return (v + 255U) & ~255U; }
int pad_rows_256(int rows) { return (rows + 255) & ~255; }

} // namespace

DiT::DiT(DeviceId dev, cublasHandle_t /*blas*/, cudaStream_t stream,
         const std::string &safetensors_path,
         const std::vector<LoraSpec> &loras, DiTConfig cfg, StageSlice slice)
    : dev_(dev), cfg_(cfg), block_start_(slice.block_start),
      block_end_(slice.block_end < 0 ? cfg.num_layers : slice.block_end),
      has_input_head_(slice.load_input_head),
      has_output_head_(slice.load_output_head),
      arch_(gpu::query_device_arch(dev)),
      st_(safetensors_path, /*map_file=*/false) {
  if (block_start_ < 0 || block_start_ >= block_end_ ||
      block_end_ > cfg_.num_layers) {
    throw std::invalid_argument("Invalid DiT StageSlice block range");
  }
  gpu::DeviceGuard guard(dev_);

  if (!loras.empty()) {
    loras_ = std::make_unique<LoraIndex>(loras, normalize_h3_lora_key);

    auto scan_caps = [&](const std::string &suffix, int in_f, int out_f,
                         std::vector<int> &caps) {
      for (int i = block_start_; i < block_end_; ++i) {
        const std::string key = "blocks." + std::to_string(i) + suffix;
        const auto *es = loras_->find(key);
        if (es == nullptr) {
          continue;
        }
        if (caps.size() < es->size()) {
          caps.resize(es->size(), 0);
        }
        for (std::size_t k = 0; k < es->size(); ++k) {
          const int r = (*es)[k].rank;
          caps[k] = std::max(caps[k], r);
          max_lora_rank_any_ = std::max(max_lora_rank_any_, r);
        }
      }
      for (int r : caps) {
        per_stream_slot_lora_bytes_ +=
            (static_cast<std::size_t>(r) * in_f +
             static_cast<std::size_t>(out_f) * r) *
            sizeof(__nv_bfloat16);
      }
    };
    scan_caps(".attn.qkv_proj", cfg_.hidden_size, 3 * cfg_.inner_dim,
              qkv_lora_cap_ranks_);
    scan_caps(".attn.out_proj", cfg_.inner_dim, cfg_.hidden_size,
              out_lora_cap_ranks_);
    scan_caps(".mlp.fc1", cfg_.hidden_size, 2 * cfg_.ffn_dim,
              fc1_lora_cap_ranks_);
    scan_caps(".mlp.fc2", cfg_.ffn_dim, cfg_.hidden_size, fc2_lora_cap_ranks_);
  }

  // Validate official pruned INT8 ConvRot256 checkpoint format.
  if (!st_.has("adaln_t_table")) {
    throw std::invalid_argument(
        "DiT requires a pruned checkpoint with adaln_t_table: " +
        safetensors_path);
  }
  const std::string probe_w = "blocks.0.attn.qkv_proj.weight";
  if (!st_.has(probe_w) || st_.meta(probe_w).dtype != TensorDType::I8 ||
      !st_.has("blocks.0.attn.qkv_proj.weight_scale")) {
    throw std::invalid_argument(
        "DiT requires the official INT8 ConvRot256 checkpoint "
        "(minimax_h3_fl2va_pruned_int8_convrot.safetensors): " +
        safetensors_path);
  }

  const TensorMeta &tbl_meta = st_.meta("adaln_t_table");
  if (tbl_meta.dtype != TensorDType::F32 || tbl_meta.shape.size() != 2 ||
      tbl_meta.shape[1] != 8) {
    throw std::invalid_argument("Invalid adaln_t_table shape/dtype in " +
                                safetensors_path);
  }
  adaln_grid_len_ = static_cast<int>(tbl_meta.shape[0]);
  adaln_t_table_.resize(static_cast<std::size_t>(adaln_grid_len_) * 8U);
  st_.read_into("adaln_t_table", adaln_t_table_.data(),
                adaln_t_table_.size() * sizeof(float));

  rope_inv_freq_.resize(static_cast<std::size_t>(cfg_.rope_inv_freq_len));
  st_.read_into("rope.inv_freq", rope_inv_freq_.data(),
                rope_inv_freq_.size() * sizeof(float));

  // Estimate per-block GPU footprint from block 0 (~369 MiB for INT8 ConvRot).
  per_block_bytes_ =
      st_.meta("blocks.0.attn.qkv_proj.weight").nbytes +
      st_.meta("blocks.0.attn.qkv_proj.weight_scale").nbytes +
      st_.meta("blocks.0.attn.out_proj.weight").nbytes +
      st_.meta("blocks.0.attn.out_proj.weight_scale").nbytes +
      st_.meta("blocks.0.mlp.fc1.weight").nbytes +
      st_.meta("blocks.0.mlp.fc1.weight_scale").nbytes +
      st_.meta("blocks.0.mlp.fc2.weight").nbytes +
      st_.meta("blocks.0.mlp.fc2.weight_scale").nbytes +
      st_.meta("blocks.0.adaln_proj.linear.weight").nbytes +
      st_.meta("blocks.0.adaln_proj.linear.bias").nbytes +
      256U * 1024U; // norms + alignment slack

  // Load small always-resident patch projections (Stage 0) and/or final layer (Last Stage).
  if (has_input_head_) {
    video_patch_w_ = load_f32_tensor(dev_, stream, st_, "video_patch_proj.weight");
    video_patch_b_ = load_f32_tensor(dev_, stream, st_, "video_patch_proj.bias");
    audio_patch_w_ = load_f32_tensor(dev_, stream, st_, "audio_patch_proj.weight");
    audio_patch_b_ = load_f32_tensor(dev_, stream, st_, "audio_patch_proj.bias");
  }
  if (has_output_head_) {
    final_norm_w_ = load_bf16_tensor(dev_, stream, st_, "final_layer.norm.weight");
    final_adaln_w_ =
        load_f16_tensor(dev_, stream, st_, "final_layer.adaln_proj.linear.weight");
    final_adaln_b_ =
        load_f16_tensor(dev_, stream, st_, "final_layer.adaln_proj.linear.bias");
    final_video_w_ =
        load_f32_tensor(dev_, stream, st_, "final_layer.video_out.weight");
    final_video_b_ =
        load_f32_tensor(dev_, stream, st_, "final_layer.video_out.bias");
    final_audio_w_ =
        load_f32_tensor(dev_, stream, st_, "final_layer.audio_out.weight");
    final_audio_b_ =
        load_f32_tensor(dev_, stream, st_, "final_layer.audio_out.bias");
  }

  total_weight_bytes_ = video_patch_w_.bytes() + video_patch_b_.bytes() +
                        audio_patch_w_.bytes() + audio_patch_b_.bytes() +
                        final_norm_w_.bytes() + final_adaln_w_.bytes() +
                        final_adaln_b_.bytes() + final_video_w_.bytes() +
                        final_video_b_.bytes() + final_audio_w_.bytes() +
                        final_audio_b_.bytes();

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync DiT head weights");
}

DiT::Int8ConvRotLinear
DiT::load_i8_linear(cudaStream_t stream, const std::string &prefix) {
  const std::string wk = prefix + ".weight";
  const std::string sk = prefix + ".weight_scale";
  const TensorMeta &wm = st_.meta(wk);
  if (wm.shape.size() != 2 || wm.dtype != TensorDType::I8) {
    throw std::runtime_error(
        "DiT expects 2D INT8 ConvRot weight for " + wk);
  }
  Int8ConvRotLinear out;
  out.n = static_cast<int>(wm.shape[0]);
  out.k = static_cast<int>(wm.shape[1]);
  const std::size_t w_elems =
      static_cast<std::size_t>(out.n) * static_cast<std::size_t>(out.k);
  out.weight = gpu::DeviceBuffer<std::int8_t>(dev_, w_elems);
  out.scale = gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(out.n));

  copy_raw_via_pinned(dev_, stream, st_, wk, out.weight.data(),
                      w_elems * sizeof(std::int8_t), stream_pinned_);
  const TensorMeta &sm = st_.meta(sk);
  if (sm.dtype != TensorDType::F32 ||
      sm.nbytes != static_cast<std::size_t>(out.n) * sizeof(float)) {
    throw std::runtime_error(
        "DiT expects F32 per-channel weight_scale for " + sk);
  }
  copy_raw_via_pinned(dev_, stream, st_, sk, out.scale.data(),
                      static_cast<std::size_t>(out.n) * sizeof(float),
                      stream_pinned_);
  return out;
}

DiT::BlockWeights
DiT::load_resident_block(cudaStream_t stream, int block_idx) {
  const std::string p = "blocks." + std::to_string(block_idx);
  BlockWeights bw;
  bw.norm1 = load_bf16_tensor(dev_, stream, st_, p + ".norm1.weight");
  bw.norm2 = load_bf16_tensor(dev_, stream, st_, p + ".norm2.weight");
  bw.q_norm = load_bf16_tensor(dev_, stream, st_, p + ".attn.q_norm.weight");
  bw.k_norm = load_bf16_tensor(dev_, stream, st_, p + ".attn.k_norm.weight");
  bw.adaln_w =
      load_f16_tensor(dev_, stream, st_, p + ".adaln_proj.linear.weight");
  bw.adaln_b =
      load_f16_tensor(dev_, stream, st_, p + ".adaln_proj.linear.bias");
  bw.qkv_proj = load_i8_linear(stream, p + ".attn.qkv_proj");
  bw.out_proj = load_i8_linear(stream, p + ".attn.out_proj");
  bw.fc1 = load_i8_linear(stream, p + ".mlp.fc1");
  bw.fc2 = load_i8_linear(stream, p + ".mlp.fc2");

  const LoraIndex *lptr = loras_.get();
  bw.qkv_loras = load_bf16_lora_patches(
      dev_, stream, lptr, p + ".attn.qkv_proj", cfg_.hidden_size,
      3 * cfg_.inner_dim);
  bw.out_loras = load_bf16_lora_patches(
      dev_, stream, lptr, p + ".attn.out_proj", cfg_.inner_dim,
      cfg_.hidden_size);
  bw.fc1_loras = load_bf16_lora_patches(dev_, stream, lptr, p + ".mlp.fc1",
                                        cfg_.hidden_size, 2 * cfg_.ffn_dim);
  bw.fc2_loras = load_bf16_lora_patches(dev_, stream, lptr, p + ".mlp.fc2",
                                        cfg_.ffn_dim, cfg_.hidden_size);

  // Permute Q/K head dims [48..111] once at load so generic `RopeLayout::SPLIT_HALF`
  // executes exact partial-96 3D MM-RoPE with zero FA2 modifications.
  const int qk_heads = 2 * cfg_.num_heads;
  ops::permute_qk_partial96_rows(stream, bw.q_norm.data(), 1,
                                            sizeof(__nv_bfloat16));
  ops::permute_qk_partial96_rows(stream, bw.k_norm.data(), 1,
                                            sizeof(__nv_bfloat16));
  ops::permute_qk_partial96_rows(
      stream, bw.qkv_proj.weight.data(), qk_heads,
      static_cast<std::size_t>(bw.qkv_proj.k) * sizeof(std::int8_t));
  ops::permute_qk_partial96_rows(stream, bw.qkv_proj.scale.data(),
                                            qk_heads, sizeof(float));
  for (auto &lp : bw.qkv_loras) {
    ops::permute_qk_partial96_rows(
        stream, lp.b.data(), qk_heads,
        static_cast<std::size_t>(lp.rank) * sizeof(__nv_bfloat16));
  }
  return bw;
}

DiT::BlockWeights DiT::allocate_stream_slot() const {
  const int H = cfg_.hidden_size;
  const int I = cfg_.inner_dim;
  const int F = cfg_.ffn_dim;
  const std::size_t adaln_rows = static_cast<std::size_t>(3 * 6 * H);

  BlockWeights bw;
  bw.norm1 = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  bw.norm2 = gpu::DeviceBuffer<__nv_bfloat16>(dev_, H);
  bw.q_norm = gpu::DeviceBuffer<__nv_bfloat16>(dev_, cfg_.head_dim);
  bw.k_norm = gpu::DeviceBuffer<__nv_bfloat16>(dev_, cfg_.head_dim);
  bw.adaln_w = gpu::DeviceBuffer<__half>(dev_, adaln_rows * 8U);
  bw.adaln_b = gpu::DeviceBuffer<__half>(dev_, adaln_rows);

  auto alloc_lin = [&](int n, int k) -> Int8ConvRotLinear {
    Int8ConvRotLinear l;
    l.n = n;
    l.k = k;
    l.weight = gpu::DeviceBuffer<std::int8_t>(
        dev_, static_cast<std::size_t>(n) * static_cast<std::size_t>(k));
    l.scale = gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(n));
    return l;
  };
  bw.qkv_proj = alloc_lin(3 * I, H);
  bw.out_proj = alloc_lin(H, I);
  bw.fc1 = alloc_lin(2 * F, H);
  bw.fc2 = alloc_lin(H, F);

  auto alloc_loras = [&](const std::vector<int> &caps, int in_f, int out_f,
                         std::vector<Bf16LoraPatch> &dst) {
    dst.reserve(caps.size());
    for (int cap_r : caps) {
      Bf16LoraPatch p;
      p.cap_rank = cap_r;
      p.rank = 0;
      p.row_offset = 0;
      p.out_slice = out_f;
      p.scale = 0.0F;
      p.a = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(cap_r) * in_f);
      p.b = gpu::DeviceBuffer<__nv_bfloat16>(
          dev_, static_cast<std::size_t>(out_f) * cap_r);
      dst.push_back(std::move(p));
    }
  };
  alloc_loras(qkv_lora_cap_ranks_, H, 3 * I, bw.qkv_loras);
  alloc_loras(out_lora_cap_ranks_, I, H, bw.out_loras);
  alloc_loras(fc1_lora_cap_ranks_, H, 2 * F, bw.fc1_loras);
  alloc_loras(fc2_lora_cap_ranks_, F, H, bw.fc2_loras);
  return bw;
}

void DiT::preload_resident_blocks(cublasHandle_t blas, cudaStream_t stream,
                                  std::size_t reserve_workspace_bytes) {
  ensure_residency(blas, stream, reserve_workspace_bytes);
}

void DiT::ensure_residency(cublasHandle_t blas, cudaStream_t stream,
                           std::size_t extra_reserve_bytes) {
  gpu::DeviceGuard guard(dev_);
  std::size_t free_b = 0;
  std::size_t total_b = 0;
  gpu::check_cuda(cudaMemGetInfo(&free_b, &total_b),
                  "Query free VRAM for DiT residency");

  // Keep healthy headroom on BOTH GPU VRAM (avoid WDDM Shared GPU Memory spill
  // while desktop DWM + browser WebUI are active) AND Windows system Commit
  // Charge (each GB of cudaMalloc consumes 1 GB of WDDM commit on Windows).
#ifdef _WIN32
  const std::size_t safety_margin = 2560ULL * 1024ULL * 1024ULL;
#else
  const std::size_t safety_margin = 1024ULL * 1024ULL * 1024ULL;
#endif
  const std::size_t reserve_total = safety_margin + extra_reserve_bytes;
  const int stage_layers = block_end_ - block_start_;
  const std::size_t slot_bytes = per_block_bytes_ + per_stream_slot_lora_bytes_;
  const std::size_t already_res_bytes =
      static_cast<std::size_t>(resident_blocks_) * slot_bytes;
  const std::size_t already_slot_bytes =
      stream_slots_allocated_ ? (2U * slot_bytes) : 0U;
  const std::size_t vram_avail =
      (free_b + already_res_bytes + already_slot_bytes > reserve_total)
          ? (free_b + already_res_bytes + already_slot_bytes - reserve_total)
          : 0U;

  constexpr std::size_t COMMIT_HEADROOM = 3584ULL * 1024ULL * 1024ULL;
  const std::size_t sys_commit_free = query_avail_system_commit_bytes();
  const std::size_t commit_avail =
      (sys_commit_free == ~static_cast<std::size_t>(0))
          ? vram_avail
          : ((sys_commit_free + already_res_bytes + already_slot_bytes >
              COMMIT_HEADROOM)
                 ? (sys_commit_free + already_res_bytes + already_slot_bytes -
                    COMMIT_HEADROOM)
                 : 0U);
  const std::size_t avail_for_blocks = std::min(vram_avail, commit_avail);

  int target_resident = 0;
  if (avail_for_blocks >=
      static_cast<std::size_t>(stage_layers) * slot_bytes) {
    target_resident = stage_layers;
  } else {
    const std::size_t stream_reserve =
        2U * slot_bytes + 128ULL * 1024ULL * 1024ULL;
    if (avail_for_blocks > stream_reserve) {
      target_resident =
          static_cast<int>((avail_for_blocks - stream_reserve) / slot_bytes);
    }
    target_resident = std::clamp(target_resident, 0, stage_layers - 1);
  }
  (void)blas;

  if (target_resident < resident_blocks_) {
    while (resident_blocks_ > target_resident) {
      total_weight_bytes_ -= resident_block_weights_.back().allocated_bytes();
      resident_block_weights_.pop_back();
      --resident_blocks_;
    }
  } else if (target_resident > resident_blocks_) {
    resident_block_weights_.reserve(static_cast<std::size_t>(target_resident));
    for (int i = resident_blocks_; i < target_resident; ++i) {
      BlockWeights bw = load_resident_block(stream, block_start_ + i);
      total_weight_bytes_ += bw.allocated_bytes();
      resident_block_weights_.push_back(std::move(bw));
      ++resident_blocks_;
    }
    gpu::check_cuda(cudaStreamSynchronize(stream),
                    "Sync DiT resident block load");
  }

  if (resident_blocks_ < stage_layers) {
    if (!copy_stream_) {
      copy_stream_ = std::make_unique<gpu::Stream>(dev_);
      h2d_done_[0] = std::make_unique<gpu::Event>(dev_);
      h2d_done_[1] = std::make_unique<gpu::Event>(dev_);
      compute_done_[0] = std::make_unique<gpu::Event>(dev_);
      compute_done_[1] = std::make_unique<gpu::Event>(dev_);
    }
    if (!stream_slots_allocated_) {
      stream_slots_[0] = allocate_stream_slot();
      stream_slots_[1] = allocate_stream_slot();
      stream_slots_allocated_ = true;
    }
  } else if (stream_slots_allocated_) {
    stream_slots_[0] = {};
    stream_slots_[1] = {};
    stream_slots_allocated_ = false;
  }
}

void DiT::ensure_free_vram(std::size_t min_free_bytes) {
  if (resident_blocks_ <= 0) {
    return;
  }
  gpu::DeviceGuard guard(dev_);
#ifdef _WIN32
  constexpr std::size_t kMargin = 2048ULL * 1024ULL * 1024ULL;
#else
  constexpr std::size_t kMargin = 512ULL * 1024ULL * 1024ULL;
#endif
  const std::size_t target_free = min_free_bytes + kMargin;
  std::size_t free_b = 0;
  std::size_t total_b = 0;
  gpu::check_cuda(cudaMemGetInfo(&free_b, &total_b),
                  "Query free VRAM for DiT headroom trim");
  while (free_b < target_free && resident_blocks_ > 0) {
    total_weight_bytes_ -= resident_block_weights_.back().allocated_bytes();
    resident_block_weights_.pop_back();
    --resident_blocks_;
    gpu::check_cuda(cudaMemGetInfo(&free_b, &total_b),
                    "Re-query free VRAM after DiT block trim");
  }
}

void DiT::stage_streamed_block(int block_idx, int slot_idx) {
  cudaStream_t cs = copy_stream_->get();
  if (slot_in_use_[slot_idx]) {
    // Order next H2D into stream_slots_[slot_idx] after previous compute on
    // this slot without stalling host pread into the pinned DMA ring.
    gpu::check_cuda(
        cudaStreamWaitEvent(cs, compute_done_[slot_idx]->get(), 0),
        "Wait streamed H3 block compute before staging");
  }
  BlockWeights &dst = stream_slots_[slot_idx];
  const std::string p = "blocks." + std::to_string(block_idx);

  copy_bf16_tensor_into(dev_, cs, st_, p + ".norm1.weight", dst.norm1.data(),
                        dst.norm1.size(), stream_pinned_);
  copy_bf16_tensor_into(dev_, cs, st_, p + ".norm2.weight", dst.norm2.data(),
                        dst.norm2.size(), stream_pinned_);
  copy_bf16_tensor_into(dev_, cs, st_, p + ".attn.q_norm.weight",
                        dst.q_norm.data(), dst.q_norm.size(), stream_pinned_);
  copy_bf16_tensor_into(dev_, cs, st_, p + ".attn.k_norm.weight",
                        dst.k_norm.data(), dst.k_norm.size(), stream_pinned_);
  copy_f16_tensor_into(dev_, cs, st_, p + ".adaln_proj.linear.weight",
                       dst.adaln_w.data(), dst.adaln_w.size(), stream_pinned_);
  copy_f16_tensor_into(dev_, cs, st_, p + ".adaln_proj.linear.bias",
                       dst.adaln_b.data(), dst.adaln_b.size(), stream_pinned_);

  auto copy_lin = [&](const std::string &key, Int8ConvRotLinear &lin,
                      std::vector<Bf16LoraPatch> &lora_slots) {
    copy_raw_via_pinned(dev_, cs, st_, key + ".weight", lin.weight.data(),
                        lin.weight.bytes(), stream_pinned_);
    copy_raw_via_pinned(dev_, cs, st_, key + ".weight_scale", lin.scale.data(),
                        lin.scale.bytes(), stream_pinned_);

    for (auto &lp : lora_slots) {
      lp.rank = 0;
      lp.scale = 0.0F;
    }
    if (loras_) {
      const auto *es = loras_->find(key);
      if (es != nullptr) {
        for (std::size_t idx = 0; idx < es->size() && idx < lora_slots.size();
             ++idx) {
          const LoraEntry &e = (*es)[idx];
          Bf16LoraPatch &lp = lora_slots[idx];
          lp.rank = e.rank;
          lp.row_offset = 0;
          lp.out_slice = lin.n;
          lp.scale = e.scale;
          copy_bf16_tensor_into(dev_, cs, *e.file, e.a_key, lp.a.data(),
                                static_cast<std::size_t>(e.rank) * lin.k,
                                stream_pinned_);
          copy_bf16_tensor_into(dev_, cs, *e.file, e.b_key, lp.b.data(),
                                static_cast<std::size_t>(lin.n) * e.rank,
                                stream_pinned_);
        }
      }
    }
  };

  copy_lin(p + ".attn.qkv_proj", dst.qkv_proj, dst.qkv_loras);
  copy_lin(p + ".attn.out_proj", dst.out_proj, dst.out_loras);
  copy_lin(p + ".mlp.fc1", dst.fc1, dst.fc1_loras);
  copy_lin(p + ".mlp.fc2", dst.fc2, dst.fc2_loras);

  // Permute Q/K head dims [48..111] directly on `copy_stream_` (overlapped with
  // previous block compute) to match generic `RopeLayout::SPLIT_HALF`.
  const int qk_heads = 2 * cfg_.num_heads;
  ops::permute_qk_partial96_rows(cs, dst.q_norm.data(), 1,
                                            sizeof(__nv_bfloat16));
  ops::permute_qk_partial96_rows(cs, dst.k_norm.data(), 1,
                                            sizeof(__nv_bfloat16));
  ops::permute_qk_partial96_rows(
      cs, dst.qkv_proj.weight.data(), qk_heads,
      static_cast<std::size_t>(dst.qkv_proj.k) * sizeof(std::int8_t));
  ops::permute_qk_partial96_rows(cs, dst.qkv_proj.scale.data(),
                                            qk_heads, sizeof(float));
  for (const auto &lp : dst.qkv_loras) {
    if (lp.rank > 0 && lp.scale != 0.0F) {
      ops::permute_qk_partial96_rows(
          cs, const_cast<__nv_bfloat16 *>(lp.b.data()), qk_heads,
          static_cast<std::size_t>(lp.rank) * sizeof(__nv_bfloat16));
    }
  }

  h2d_done_[slot_idx]->record(cs);
  slot_in_use_[slot_idx] = true;
}

Conditioning DiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream,
    const __nv_bfloat16 *qwen_hidden_bf16, int txt_len, int latent_t, int lat_h,
    int lat_w, int audio_t, std::span<const std::uint8_t> text_token_tags,
    const std::vector<KeyframeInput> &keyframes,
    const std::vector<RefBlockInput> &refs, std::uint64_t cond_seed) {
  gpu::DeviceGuard guard(dev_);
  if (txt_len <= 0 || latent_t <= 0 || lat_h <= 0 || lat_w <= 0 ||
      (lat_h % cfg_.patch_h) != 0 || (lat_w % cfg_.patch_w) != 0 ||
      audio_t < 0) {
    throw std::invalid_argument(
        "DiT::prepare_conditioning: invalid dimensions");
  }

  const int hidden = cfg_.hidden_size;
  const int inner = cfg_.inner_dim;
  const int ffn = cfg_.ffn_dim;

  // 1. condition_proj: [txt_len, 5120] -> [txt_len, 5376] BF16
  gpu::DeviceBuffer<__nv_bfloat16> x(dev_,
                                     static_cast<std::size_t>(txt_len) * hidden);
  {
    auto cond_w = load_bf16_tensor(dev_, stream, st_, "condition_proj.weight");
    auto cond_b = load_bf16_tensor(dev_, stream, st_, "condition_proj.bias");
    gpu::bf16_linear(blas, stream, qwen_hidden_bf16, cond_w.data(),
                     cond_b.data(), x.data(), txt_len, cfg_.text_dim, hidden);
  }

  // 2. TokenRefiner (2 BF16 layers, no RoPE) + final_norm.
  {
    gpu::DeviceBuffer<__nv_bfloat16> norm_buf(
        dev_, static_cast<std::size_t>(txt_len) * hidden);
    gpu::DeviceBuffer<__nv_bfloat16> qkv_buf(
        dev_, static_cast<std::size_t>(txt_len) * (3 * inner));
    gpu::DeviceBuffer<__nv_bfloat16> q_buf(
        dev_, static_cast<std::size_t>(txt_len) * inner);
    gpu::DeviceBuffer<__nv_bfloat16> k_buf(
        dev_, static_cast<std::size_t>(txt_len) * inner);
    gpu::DeviceBuffer<__nv_bfloat16> v_buf(
        dev_, static_cast<std::size_t>(txt_len) * inner);
    gpu::DeviceBuffer<__nv_bfloat16> attn_out(
        dev_, static_cast<std::size_t>(txt_len) * inner);
    gpu::DeviceBuffer<__nv_bfloat16> fc1_out(
        dev_, static_cast<std::size_t>(txt_len) * (2 * ffn));
    gpu::DeviceBuffer<__nv_bfloat16> mlp_act(
        dev_, static_cast<std::size_t>(txt_len) * ffn);

    gpu::DeviceBuffer<std::uint8_t> k_fp8(
        dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, txt_len, cfg_.num_heads));
    gpu::DeviceBuffer<float> k_sc(
        dev_, gpu::AttentionWorkspace::k_sc_bytes(1, txt_len, cfg_.num_heads) /
                  sizeof(float));
    gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
        dev_,
        gpu::AttentionWorkspace::v_fp8_t_bytes(1, txt_len, cfg_.num_heads));
    gpu::DeviceBuffer<float> v_sc(
        dev_,
        gpu::AttentionWorkspace::v_sc_bytes(1, txt_len, cfg_.num_heads, arch_) /
            sizeof(float));
    gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                    v_sc.data()};

    for (int i = 0; i < cfg_.token_refiner_layers; ++i) {
      const std::string p = "token_refiner.blocks." + std::to_string(i);
      auto norm1 = load_bf16_tensor(dev_, stream, st_, p + ".norm1.weight");
      auto qkv_w =
          load_bf16_tensor(dev_, stream, st_, p + ".attn.qkv_proj.weight");
      auto q_norm =
          load_bf16_tensor(dev_, stream, st_, p + ".attn.q_norm.weight");
      auto k_norm =
          load_bf16_tensor(dev_, stream, st_, p + ".attn.k_norm.weight");
      auto out_w =
          load_bf16_tensor(dev_, stream, st_, p + ".attn.out_proj.weight");

      gpu::rms_norm(stream, x.data(), norm1.data(), norm_buf.data(), txt_len,
                    hidden, cfg_.norm_eps);
      gpu::bf16_linear(blas, stream, norm_buf.data(), qkv_w.data(), nullptr,
                       qkv_buf.data(), txt_len, hidden, 3 * inner);
      ops::qkv_split_rmsnorm_partial_rope(
          stream, qkv_buf.data(), q_norm.data(), k_norm.data(), nullptr,
          nullptr, q_buf.data(), k_buf.data(), v_buf.data(), txt_len,
          cfg_.num_heads, cfg_.head_dim, 0, cfg_.qk_norm_eps);
      gpu::flash_attention_d128(q_buf.data(), k_buf.data(), v_buf.data(),
                                nullptr, attn_out.data(), attn_ws, 1, txt_len,
                                txt_len, cfg_.num_heads, cfg_.num_heads,
                                gpu::GateMode::NONE, /*causal=*/false,
                                /*prequantized_kv=*/false, stream);
      gpu::bf16_linear(blas, stream, attn_out.data(), out_w.data(), nullptr,
                       norm_buf.data(), txt_len, inner, hidden);
      gpu::residual_add(stream, x.data(), norm_buf.data(),
                        static_cast<std::size_t>(txt_len) * hidden);

      qkv_w = {};
      out_w = {};

      auto norm2 = load_bf16_tensor(dev_, stream, st_, p + ".norm2.weight");
      auto fc1_w = load_bf16_tensor(dev_, stream, st_, p + ".mlp.fc1.weight");
      auto fc2_w = load_bf16_tensor(dev_, stream, st_, p + ".mlp.fc2.weight");

      gpu::rms_norm(stream, x.data(), norm2.data(), norm_buf.data(), txt_len,
                    hidden, cfg_.norm_eps);
      gpu::bf16_linear(blas, stream, norm_buf.data(), fc1_w.data(), nullptr,
                       fc1_out.data(), txt_len, hidden, 2 * ffn);
      gpu::swiglu_concat(stream, fc1_out.data(), mlp_act.data(), txt_len, ffn);
      gpu::bf16_linear(blas, stream, mlp_act.data(), fc2_w.data(), nullptr,
                       norm_buf.data(), txt_len, ffn, hidden);
      gpu::residual_add(stream, x.data(), norm_buf.data(),
                        static_cast<std::size_t>(txt_len) * hidden);
      gpu::check_cuda(cudaStreamSynchronize(stream),
                      "Sync TokenRefiner block");
    }

    auto final_n =
        load_bf16_tensor(dev_, stream, st_, "token_refiner.final_norm.weight");
    gpu::rms_norm(stream, x.data(), final_n.data(), norm_buf.data(), txt_len,
                  hidden, cfg_.final_norm_eps);
    x = std::move(norm_buf);
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync TokenRefiner final");
  }

  // 3. Build generalized PackedLayout:
  //      [text | keyframes (cond / cond_audio) | refs (ref_img / ref_audio) | audio | video]
  //    plus exact 3D MM-RoPE tables [total_tokens, 64] and per-token AdaLN slot IDs.
  const int hp = lat_h / cfg_.patch_h;
  const int wp = lat_w / cfg_.patch_w;
  const int frame_rows = hp * wp;
  const int audio_tokens = 2 * audio_t;
  const int video_tokens = latent_t * frame_rows;

  auto build_axes = [&](int lh, int lw, std::vector<double> &ha,
                        std::vector<double> &wa) {
    const int nh = lh / cfg_.patch_h;
    const int nw = lw / cfg_.patch_w;
    const double sq =
        std::sqrt(static_cast<double>(lh) * static_cast<double>(lw));
    const double hr = static_cast<double>(lh) / sq;
    const double wr = static_cast<double>(lw) / sq;
    ha.resize(static_cast<std::size_t>(nh));
    wa.resize(static_cast<std::size_t>(nw));
    for (int i = 0; i < nh; ++i) {
      ha[static_cast<std::size_t>(i)] =
          (static_cast<double>(i) * (hr / nh) + (1.0 - hr) * 0.5) * 32.0;
    }
    for (int j = 0; j < nw; ++j) {
      wa[static_cast<std::size_t>(j)] =
          (static_cast<double>(j) * (wr / nw) + (1.0 - wr) * 0.5) * 32.0;
    }
  };

  auto sum_video_t_spans = [](int vt) -> double {
    double s = 0.0;
    for (int k = 0; k < vt; ++k) {
      s += FRAME_RESCALE * static_cast<double>(FRAME_PER_TOKEN[k % 5]);
    }
    return s;
  };

  auto ref_t_span = [&](const RefBlockInput &blk) -> double {
    switch (blk.kind) {
    case RefBlockInput::Kind::IMAGE:
      return 1.0;
    case RefBlockInput::Kind::AUDIO:
      return static_cast<double>(blk.ref_audio_t);
    case RefBlockInput::Kind::VIDEO:
    case RefBlockInput::Kind::VIDEO_AUDIO:
      return std::max(static_cast<double>(blk.ref_audio_t),
                      sum_video_t_spans(blk.latent_t));
    }
    return 0.0;
  };

  std::vector<double> h_axis;
  std::vector<double> w_axis;
  build_axes(lat_h, lat_w, h_axis, w_axis);

  // Count condition rows (keyframes + refs).
  int cond_tokens = 0;
  for (const auto &kf : keyframes) {
    if (!kf.video_latent.empty() && kf.latent_t > 0) {
      cond_tokens += kf.latent_t * frame_rows;
    }
    if (!kf.audio_latent.empty() && kf.audio_t > 0) {
      cond_tokens += 2 * kf.audio_t;
    }
  }
  for (const auto &blk : refs) {
    if (blk.kind == RefBlockInput::Kind::IMAGE) {
      cond_tokens += (blk.latent_h / cfg_.patch_h) * (blk.latent_w / cfg_.patch_w);
    } else if (blk.kind == RefBlockInput::Kind::AUDIO) {
      cond_tokens += 2 * blk.ref_audio_t;
    } else {
      if (blk.ref_audio_t > 0 && !blk.audio_latent.empty()) {
        cond_tokens += 2 * blk.ref_audio_t;
      }
      cond_tokens += blk.latent_t * (blk.latent_h / cfg_.patch_h) *
                     (blk.latent_w / cfg_.patch_w);
    }
  }

  const int audio_offset = txt_len + cond_tokens;
  const int video_offset = audio_offset + audio_tokens;
  const int total_tokens = video_offset + video_tokens;

  bool has_vision_text_tags = false;
  if (!text_token_tags.empty()) {
    if (static_cast<int>(text_token_tags.size()) != txt_len) {
      throw std::invalid_argument(
          "DiT::prepare_conditioning: text_token_tags size mismatch");
    }
    for (std::uint8_t tag : text_token_tags) {
      if (tag == 0U) {
        has_vision_text_tags = true;
        break;
      }
    }
  }
  const bool need_row_mod_ids = (cond_tokens > 0) || has_vision_text_tags;
  std::vector<std::uint8_t> h_row_mod_ids;
  if (need_row_mod_ids) {
    h_row_mod_ids.assign(static_cast<std::size_t>(total_tokens), 0U);
  }

  // Pad [total_tokens, 48] -> [total_tokens, 64] with identity (cos=1, sin=0)
  // on cols [48..63] so permuted Q/K heads run unmodified generic SPLIT_HALF FA2.
  const int half_rot_full = cfg_.head_dim / 2; // 64
  const int n_freq = cfg_.rope_inv_freq_len;   // 16
  std::vector<float> h_cos(static_cast<std::size_t>(total_tokens) *
                               half_rot_full,
                           1.0F);
  std::vector<float> h_sin(static_cast<std::size_t>(total_tokens) *
                               half_rot_full,
                           0.0F);

  auto fill_pos = [&](int row, double pt, double ph, double pw) {
    float *c_dst = h_cos.data() + static_cast<std::size_t>(row) * half_rot_full;
    float *s_dst = h_sin.data() + static_cast<std::size_t>(row) * half_rot_full;
    const float coords[3] = {static_cast<float>(pt), static_cast<float>(ph),
                             static_cast<float>(pw)};
    for (int axis = 0; axis < 3; ++axis) {
      const float p = coords[axis];
      for (int f = 0; f < n_freq; ++f) {
        const float ang = p * rope_inv_freq_[static_cast<std::size_t>(f)];
        c_dst[axis * n_freq + f] = std::cos(ang);
        s_dst[axis * n_freq + f] = std::sin(ang);
      }
    }
  };

  auto fill_video_grid = [&](int start_row, int vt, const std::vector<double> &ha,
                             const std::vector<double> &wa, double t0,
                             std::uint8_t mod_slot) {
    const int nh = static_cast<int>(ha.size());
    const int nw = static_cast<int>(wa.size());
    const int frows = nh * nw;
    double tc = t0;
    for (int ti = 0; ti < vt; ++ti) {
      for (int hi = 0; hi < nh; ++hi) {
        for (int wi = 0; wi < nw; ++wi) {
          const int row = start_row + ti * frows + hi * nw + wi;
          fill_pos(row, tc, ha[static_cast<std::size_t>(hi)],
                   wa[static_cast<std::size_t>(wi)]);
          if (need_row_mod_ids) {
            h_row_mod_ids[static_cast<std::size_t>(row)] = mod_slot;
          }
        }
      }
      tc += FRAME_RESCALE * static_cast<double>(FRAME_PER_TOKEN[ti % 5]);
    }
  };

  auto fill_audio_grid = [&](int start_row, int rt, double t0, double w_low,
                             double w_high, std::uint8_t mod_slot) {
    for (int ch = 0; ch < 2; ++ch) {
      const double aw = (ch == 0) ? w_low : w_high;
      for (int ti = 0; ti < rt; ++ti) {
        const int row = start_row + ch * rt + ti;
        fill_pos(row, t0 + static_cast<double>(ti), 0.0, aw);
        if (need_row_mod_ids) {
          h_row_mod_ids[static_cast<std::size_t>(row)] = mod_slot;
        }
      }
    }
  };

  // Segment 0: text (vision-pad spans carry VIDEO modality slot 2; text carries slot 0).
  for (int i = 0; i < txt_len; ++i) {
    fill_pos(i, static_cast<double>(i), 0.0, 0.0);
    if (need_row_mod_ids) {
      const bool is_vis =
          !text_token_tags.empty() && text_token_tags[static_cast<std::size_t>(i)] == 0U;
      h_row_mod_ids[static_cast<std::size_t>(i)] = is_vis ? 2U : 0U;
    }
  }

  double target_cursor = static_cast<double>(txt_len);
  for (const auto &blk : refs) {
    target_cursor += ref_t_span(blk);
  }

  // Embed condition rows (keyframes then refs) into cond_embeds [cond_tokens, 5376].
  gpu::DeviceBuffer<__nv_bfloat16> cond_embeds;
  if (cond_tokens > 0) {
    cond_embeds = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(cond_tokens) * hidden);
  }

  constexpr float VISUAL_COND_AUG = 0.999F;
  auto embed_visual_cond = [&](const std::vector<float> &z_cthw, int vt, int lh,
                               int lw, int cond_row_off) {
    const int nh = lh / cfg_.patch_h;
    const int nw = lw / cfg_.patch_w;
    const int n_rows = vt * nh * nw;
    const int pdim = cfg_.video_patch_dim; // 96
    // Patchify [24, vt, lh, lw] -> [n_rows, 96] + condition noise augmentation (0.999).
    std::vector<float> patch_rows(static_cast<std::size_t>(n_rows) * pdim);
    std::mt19937_64 rng(cond_seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    const std::size_t t_stride = static_cast<std::size_t>(lh) * lw;
    const std::size_t c_stride = static_cast<std::size_t>(vt) * t_stride;
    for (int ti = 0; ti < vt; ++ti) {
      for (int hi = 0; hi < nh; ++hi) {
        for (int wi = 0; wi < nw; ++wi) {
          const int row = (ti * nh + hi) * nw + wi;
          float *dst = patch_rows.data() + static_cast<std::size_t>(row) * pdim;
          int col = 0;
          for (int c = 0; c < cfg_.video_latent_ch; ++c) {
            const float *base =
                z_cthw.data() + static_cast<std::size_t>(c) * c_stride +
                static_cast<std::size_t>(ti) * t_stride;
            for (int ph = 0; ph < 2; ++ph) {
              for (int pw = 0; pw < 2; ++pw) {
                const float v =
                    base[static_cast<std::size_t>(hi * 2 + ph) * lw +
                         (wi * 2 + pw)];
                dst[col++] =
                    VISUAL_COND_AUG * v + (1.0F - VISUAL_COND_AUG) * dist(rng);
              }
            }
          }
        }
      }
    }
    gpu::DeviceBuffer<float> d_in(dev_, patch_rows.size());
    gpu::DeviceBuffer<float> d_emb(dev_,
                                   static_cast<std::size_t>(n_rows) * hidden);
    gpu::check_cuda(cudaMemcpyAsync(d_in.data(), patch_rows.data(),
                                    patch_rows.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 visual cond patch rows");
    ops::f32_linear(blas, stream, d_in.data(), video_patch_w_.data(),
                               video_patch_b_.data(), d_emb.data(), n_rows,
                               pdim, hidden);
    gpu::cast_f32_to_bf16(
        stream, d_emb.data(),
        cond_embeds.data() + static_cast<std::size_t>(cond_row_off) * hidden,
        static_cast<std::size_t>(n_rows) * hidden);
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync H3 cond embed");
  };

  auto embed_audio_cond = [&](const std::vector<float> &a_c2t, int rt,
                              int cond_row_off) {
    const int n_rows = 2 * rt;
    const int c_dim = cfg_.audio_latent_ch; // 32
    std::vector<float> pack_rows(static_cast<std::size_t>(n_rows) * c_dim);
    for (int ch = 0; ch < 2; ++ch) {
      for (int ti = 0; ti < rt; ++ti) {
        float *dst =
            pack_rows.data() + static_cast<std::size_t>(ch * rt + ti) * c_dim;
        for (int c = 0; c < c_dim; ++c) {
          dst[c] = a_c2t[(static_cast<std::size_t>(c) * 2 + ch) * rt + ti];
        }
      }
    }
    gpu::DeviceBuffer<float> d_in(dev_, pack_rows.size());
    gpu::DeviceBuffer<float> d_emb(dev_,
                                   static_cast<std::size_t>(n_rows) * hidden);
    gpu::check_cuda(cudaMemcpyAsync(d_in.data(), pack_rows.data(),
                                    pack_rows.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 audio cond rows");
    ops::f32_linear(blas, stream, d_in.data(), audio_patch_w_.data(),
                               audio_patch_b_.data(), d_emb.data(), n_rows,
                               c_dim, hidden);
    gpu::cast_f32_to_bf16(
        stream, d_emb.data(),
        cond_embeds.data() + static_cast<std::size_t>(cond_row_off) * hidden,
        static_cast<std::size_t>(n_rows) * hidden);
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync H3 cond embed");
  };

  int row_cursor = txt_len;
  int cond_off = 0;

  // Segment 1: keyframes (fl2va / AddGuide)
  for (const auto &kf : keyframes) {
    const double cond_t =
        target_cursor + FRAME_RESCALE * static_cast<double>(kf.resolved_frame_index);
    if (!kf.video_latent.empty() && kf.latent_t > 0) {
      const int n = kf.latent_t * frame_rows;
      fill_video_grid(row_cursor, kf.latent_t, h_axis, w_axis, cond_t, 3U);
      embed_visual_cond(kf.video_latent, kf.latent_t, lat_h, lat_w, cond_off);
      row_cursor += n;
      cond_off += n;
    }
    if (!kf.audio_latent.empty() && kf.audio_t > 0) {
      const int n = 2 * kf.audio_t;
      fill_audio_grid(row_cursor, kf.audio_t, cond_t, w_axis.front(),
                      w_axis.back(), 4U);
      embed_audio_cond(kf.audio_latent, kf.audio_t, cond_off);
      row_cursor += n;
      cond_off += n;
    }
  }

  // Segment 2: reference blocks (ref2va)
  double ref_cursor = static_cast<double>(txt_len);
  for (const auto &blk : refs) {
    if (blk.kind == RefBlockInput::Kind::IMAGE) {
      std::vector<double> rha, rwa;
      build_axes(blk.latent_h, blk.latent_w, rha, rwa);
      const int n = static_cast<int>(rha.size() * rwa.size());
      fill_video_grid(row_cursor, 1, rha, rwa, ref_cursor, 3U);
      embed_visual_cond(blk.video_latent, 1, blk.latent_h, blk.latent_w,
                        cond_off);
      row_cursor += n;
      cond_off += n;
      ref_cursor += 1.0;
    } else if (blk.kind == RefBlockInput::Kind::AUDIO) {
      if (blk.ref_audio_t > 0 && !blk.audio_latent.empty()) {
        const int n = 2 * blk.ref_audio_t;
        fill_audio_grid(row_cursor, blk.ref_audio_t, ref_cursor, w_axis.front(),
                        w_axis.back(), 4U);
        embed_audio_cond(blk.audio_latent, blk.ref_audio_t, cond_off);
        row_cursor += n;
        cond_off += n;
      }
      ref_cursor += static_cast<double>(blk.ref_audio_t);
    } else {
      std::vector<double> rha, rwa;
      build_axes(blk.latent_h, blk.latent_w, rha, rwa);
      if (blk.ref_audio_t > 0 && !blk.audio_latent.empty()) {
        const int n = 2 * blk.ref_audio_t;
        fill_audio_grid(row_cursor, blk.ref_audio_t, ref_cursor, rwa.front(),
                        rwa.back(), 4U);
        embed_audio_cond(blk.audio_latent, blk.ref_audio_t, cond_off);
        row_cursor += n;
        cond_off += n;
      }
      const int n = blk.latent_t * static_cast<int>(rha.size() * rwa.size());
      fill_video_grid(row_cursor, blk.latent_t, rha, rwa, ref_cursor, 3U);
      embed_visual_cond(blk.video_latent, blk.latent_t, blk.latent_h,
                        blk.latent_w, cond_off);
      row_cursor += n;
      cond_off += n;
      ref_cursor += std::max(static_cast<double>(blk.ref_audio_t),
                             sum_video_t_spans(blk.latent_t));
    }
  }

  // Segment 3: target audio (slot 1)
  if (audio_tokens > 0) {
    fill_audio_grid(audio_offset, audio_t, target_cursor, w_axis.front(),
                    w_axis.back(), 1U);
  }

  // Segment 4: target video (slot 2)
  fill_video_grid(video_offset, latent_t, h_axis, w_axis, target_cursor, 2U);

  Conditioning cond;
  cond.txt_len = txt_len;
  cond.cond_tokens = cond_tokens;
  cond.latent_t = latent_t;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;
  cond.audio_t = audio_t;
  cond.audio_tokens = audio_tokens;
  cond.video_tokens = video_tokens;
  cond.audio_offset = audio_offset;
  cond.video_offset = video_offset;
  cond.total_tokens = total_tokens;
  cond.txt_cond = std::move(x);
  cond.cond_embeds = std::move(cond_embeds);
  if (need_row_mod_ids) {
    cond.row_mod_ids = gpu::DeviceBuffer<std::uint8_t>(dev_, h_row_mod_ids.size());
    gpu::check_cuda(cudaMemcpyAsync(cond.row_mod_ids.data(), h_row_mod_ids.data(),
                                    h_row_mod_ids.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload H3 row_mod_ids");
  }
  cond.rope_cos = gpu::DeviceBuffer<float>(dev_, h_cos.size());
  cond.rope_sin = gpu::DeviceBuffer<float>(dev_, h_sin.size());
  gpu::check_cuda(cudaMemcpyAsync(cond.rope_cos.data(), h_cos.data(),
                                  h_cos.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 3D MM-RoPE cos");
  gpu::check_cuda(cudaMemcpyAsync(cond.rope_sin.data(), h_sin.data(),
                                  h_sin.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 3D MM-RoPE sin");
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync DiT conditioning");
  return cond;
}

DiTWorkspace DiT::allocate_workspace(
    cublasHandle_t blas, cudaStream_t stream, int txt_len, int latent_t,
    int lat_h, int lat_w, int audio_t, int extra_cond_tokens) {
  gpu::DeviceGuard guard(dev_);
  const int hp = lat_h / cfg_.patch_h;
  const int wp = lat_w / cfg_.patch_w;
  const int audio_tokens = 2 * audio_t;
  const int video_tokens = latent_t * hp * wp;
  const int S = txt_len + extra_cond_tokens + audio_tokens + video_tokens;
  const int hidden = cfg_.hidden_size;
  const int inner = cfg_.inner_dim;
  const int ffn = cfg_.ffn_dim;
  const int mlp_chunk = std::min(S, cfg_.mlp_chunk_tokens);

  DiTWorkspace ws;
  ws.max_total_tokens = S;
  ws.max_video_tokens = video_tokens;
  ws.max_audio_tokens = audio_tokens;
  ws.mlp_chunk_size = mlp_chunk;

  // Compute aliased shared_scratch size: max(attention layout, MLP layout).
  // Using generic flash_attention_d128_qkv(..., SPLIT_HALF) with permuted Q/K
  // heads avoids materializing separate q_buf / k_buf / v_buf (~1.0 GB VRAM
  // saved at 720p).
  const std::size_t qkv_bytes =
      align256(static_cast<std::size_t>(S) * (3 * inner) * sizeof(__nv_bfloat16));
  const std::size_t attn_out_bytes =
      align256(static_cast<std::size_t>(S) * inner * sizeof(__nv_bfloat16));
  const std::size_t attn_qkv_scratch_bytes = align256(
      gpu::flash_attention_d128_qkv_scratch_bytes(S, 0, cfg_.num_heads, arch_));
  const std::size_t attn_total =
      qkv_bytes + attn_out_bytes + attn_qkv_scratch_bytes;

  const std::size_t mlp_total = align256(
      static_cast<std::size_t>(mlp_chunk) * (2 * ffn) * sizeof(__nv_bfloat16));

  // Release trailing resident blocks if a larger Pass-2 workspace needs room
  // before allocating workspace buffers (prevents OOM when reusing DiT across
  // Pass-1 -> Pass-2 at higher resolution).
  const std::size_t est_ws_bytes =
      static_cast<std::size_t>(S) * hidden * sizeof(__nv_bfloat16) * 2U +
      std::max(attn_total, mlp_total) +
      std::max(static_cast<std::size_t>(pad_rows_256(S)) * inner,
               static_cast<std::size_t>(pad_rows_256(mlp_chunk)) * ffn) +
      256ULL * 1024ULL * 1024ULL;
  if (resident_blocks_ > 0) {
    ensure_free_vram(est_ws_bytes);
  }

  ws.h_buf =
      gpu::DeviceBuffer<__nv_bfloat16>(dev_, static_cast<std::size_t>(S) * hidden);
  ws.shared_scratch =
      gpu::DeviceBuffer<std::byte>(dev_, std::max(attn_total, mlp_total));

  std::byte *base = ws.shared_scratch.data();
  std::size_t off = 0;
  ws.qkv_buf = reinterpret_cast<__nv_bfloat16 *>(base + off);
  off += qkv_bytes;
  ws.attn_out = reinterpret_cast<__nv_bfloat16 *>(base + off);
  off += attn_out_bytes;
  ws.attn_qkv_scratch = static_cast<void *>(base + off);
  ws.mlp_fc1_out = reinterpret_cast<__nv_bfloat16 *>(base);

  const bool need_full_tmp_hidden =
      (max_lora_rank_any_ > 0) || (S < 512) || (hidden != 5376);
  const int tmp_rows = need_full_tmp_hidden ? S : 512;
  ws.tmp_hidden = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(tmp_rows) * hidden);

  // Single shared ConvRot256 INT8 activation scratch buffer.
  const int s_pad = pad_rows_256(S);
  const int chunk_pad = pad_rows_256(mlp_chunk);
  const std::size_t max_act_bytes =
      std::max(static_cast<std::size_t>(s_pad) * inner,
               static_cast<std::size_t>(chunk_pad) * ffn);
  ws.act_i8 = gpu::DeviceBuffer<std::int8_t>(dev_, max_act_bytes);
  ws.act_scales =
      gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(std::max(s_pad, chunk_pad)));

  if (max_lora_rank_any_ > 0) {
    ws.lora_mid = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(std::max(S, mlp_chunk)) *
                  static_cast<std::size_t>(max_lora_rank_any_));
    ws.lora_fc2_subchunk = std::min(mlp_chunk, LORA_FC2_SUBCHUNK);
    ws.lora_fc2_act = gpu::DeviceBuffer<__nv_bfloat16>(
        dev_, static_cast<std::size_t>(ws.lora_fc2_subchunk) * ffn);
  }

  ws.d_t_4x8 = gpu::DeviceBuffer<float>(dev_, 32);
  ws.mod_5seg = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(5 * 6 * hidden));
  if (has_output_head_) {
    ws.final_shift = gpu::DeviceBuffer<float>(dev_, hidden);
    ws.final_scale = gpu::DeviceBuffer<float>(dev_, hidden);
  }

  if (has_input_head_ || has_output_head_) {
    const std::size_t max_patch_io = std::max(
        static_cast<std::size_t>(video_tokens) * cfg_.video_patch_dim,
        static_cast<std::size_t>(audio_tokens) * cfg_.audio_latent_ch);
    const int max_stream_toks = std::max(video_tokens, audio_tokens);
    if (has_input_head_) {
      ws.patch_in_f32 =
          gpu::DeviceBuffer<float>(dev_, std::max<std::size_t>(1, max_patch_io));
    }
    ws.patch_emb_f32 = gpu::DeviceBuffer<float>(
        dev_, std::max<std::size_t>(
                  1, static_cast<std::size_t>(max_stream_toks) * hidden));
    if (has_output_head_) {
      ws.final_out_f32 =
          gpu::DeviceBuffer<float>(dev_, std::max<std::size_t>(1, max_patch_io));
    }
  }

  ws.total_bytes = ws.h_buf.bytes() + ws.tmp_hidden.bytes() +
                   ws.shared_scratch.bytes() + ws.act_i8.bytes() +
                   ws.act_scales.bytes() + ws.lora_mid.bytes() +
                   ws.lora_fc2_act.bytes() + ws.mod_5seg.bytes() +
                   ws.patch_in_f32.bytes() + ws.patch_emb_f32.bytes() +
                   ws.final_out_f32.bytes();

  // Configure hybrid residency for assigned DiT blocks using remaining VRAM.
  ensure_residency(blas, stream, /*extra_reserve_bytes=*/0U);
  return ws;
}

bool DiT::workspace_fits(const DiTWorkspace &ws,
                         const Conditioning &cond) const noexcept {
  if (ws.max_total_tokens < cond.total_tokens ||
      ws.max_video_tokens < cond.video_tokens ||
      ws.max_audio_tokens < cond.audio_tokens) {
    return false;
  }
  const int need_mlp_chunk = std::min(cond.total_tokens, cfg_.mlp_chunk_tokens);
  if (ws.mlp_chunk_size < need_mlp_chunk) {
    return false;
  }
  return true;
}

Conditioning mirror_conditioning_to_device(DeviceId dst_dev,
                                           cudaStream_t src_stream,
                                           const Conditioning &src) {
  Conditioning dst;
  dst.txt_len = src.txt_len;
  dst.cond_tokens = src.cond_tokens;
  dst.latent_t = src.latent_t;
  dst.lat_h = src.lat_h;
  dst.lat_w = src.lat_w;
  dst.audio_t = src.audio_t;
  dst.audio_tokens = src.audio_tokens;
  dst.video_tokens = src.video_tokens;
  dst.audio_offset = src.audio_offset;
  dst.video_offset = src.video_offset;
  dst.total_tokens = src.total_tokens;

  auto copy_buf = [&]<typename T>(const gpu::DeviceBuffer<T> &in,
                                  gpu::DeviceBuffer<T> &out) {
    if (in.empty()) {
      return;
    }
    std::vector<T> host(in.size());
    {
      gpu::DeviceGuard gs(in.device());
      gpu::check_cuda(cudaMemcpyAsync(host.data(), in.data(), in.bytes(),
                                      cudaMemcpyDeviceToHost, src_stream),
                      "Mirror Conditioning D2H");
      gpu::check_cuda(cudaStreamSynchronize(src_stream),
                      "Mirror Conditioning D2H sync");
    }
    {
      gpu::DeviceGuard gd(dst_dev);
      out = gpu::DeviceBuffer<T>(dst_dev, in.size());
      gpu::check_cuda(
          cudaMemcpy(out.data(), host.data(), in.bytes(), cudaMemcpyHostToDevice),
          "Mirror Conditioning H2D");
    }
  };

  copy_buf(src.row_mod_ids, dst.row_mod_ids);
  copy_buf(src.rope_cos, dst.rope_cos);
  copy_buf(src.rope_sin, dst.rope_sin);
  return dst;
}

void DiT::eval_adaln_curve(float t, float out8[8]) const {
  const float tc = std::clamp(t, 0.0F, 1.0F);
  const float pos = tc * static_cast<float>(adaln_grid_len_ - 1);
  const int i0 =
      std::min(static_cast<int>(std::floor(pos)), adaln_grid_len_ - 2);
  const float frac = pos - static_cast<float>(i0);
  const float *r0 = adaln_t_table_.data() + static_cast<std::size_t>(i0) * 8U;
  const float *r1 = r0 + 8U;
  for (int k = 0; k < 8; ++k) {
    out8[k] = r0[k] + (r1[k] - r0[k]) * frac;
  }
}

void DiT::run_block(int /*block_idx*/, const BlockWeights &bw,
                             cublasHandle_t blas, cudaStream_t stream,
                             const Conditioning &cond,
                             DiTWorkspace &ws) {
  const int S = cond.total_tokens;
  const int S_pad = pad_rows_256(S);
  const int seg1 = cond.audio_offset;
  const int seg2 = cond.video_offset;
  const std::uint8_t *row_mod_ids =
      cond.row_mod_ids.empty() ? nullptr : cond.row_mod_ids.data();
  const int hidden = cfg_.hidden_size;
  const int inner = cfg_.inner_dim;
  const int ffn = cfg_.ffn_dim;

  const bool has_qkv_lora = has_active_bf16_loras(bw.qkv_loras);
  const bool has_out_lora = has_active_bf16_loras(bw.out_loras);
  const bool has_fc1_lora = has_active_bf16_loras(bw.fc1_loras);
  const bool has_fc2_lora = has_active_bf16_loras(bw.fc2_loras);

  // 1. Evaluate 5-segment AdaLN [5, 6, 5376] BF16.
  ops::adaln_proj_5seg(stream, bw.adaln_w.data(), bw.adaln_b.data(),
                                  ws.d_t_4x8.data(), ws.mod_5seg.data(),
                                  hidden);

  // 2. MSA: multi-segment RMSNorm + AdaLN -> ConvRot256 INT8 quant -> W8A8 qkv_proj
  if (!has_qkv_lora && hidden == 5376) {
    gpu::fused_rmsnorm_adaln_3seg_convrot256_quant(
        stream, ws.h_buf.data(), bw.norm1.data(), ws.mod_5seg.data(),
        ws.act_i8.data(), ws.act_scales.data(), S, hidden, cfg_.norm_eps, seg1,
        seg2, /*sub_offset=*/0, /*row_offset=*/0, S_pad, row_mod_ids);
    gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                   bw.qkv_proj.weight.data(), bw.qkv_proj.scale.data(), nullptr,
                   nullptr, nullptr, ws.qkv_buf, S, 3 * inner, hidden);
  } else {
    ops::rmsnorm_adaln_3seg(
        stream, ws.h_buf.data(), bw.norm1.data(), ws.mod_5seg.data(),
        ws.tmp_hidden.data(), S, hidden, cfg_.norm_eps, seg1, seg2,
        /*sub_offset=*/0, /*row_offset=*/0, row_mod_ids);
    gpu::convrot256_quant_rows(stream, ws.tmp_hidden.data(), ws.act_i8.data(),
                               ws.act_scales.data(), S, hidden, S_pad);
    gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                   bw.qkv_proj.weight.data(), bw.qkv_proj.scale.data(), nullptr,
                   nullptr, nullptr, ws.qkv_buf, S, 3 * inner, hidden);
    apply_bf16_loras(blas, stream, bw.qkv_loras, ws.tmp_hidden.data(),
                     ws.qkv_buf, ws.lora_mid.data(), S, hidden, 3 * inner);
  }

  // 3. Generic packed-QKV per-head QK RMSNorm + SPLIT_HALF RoPE + D=128 FA2
  gpu::flash_attention_d128_qkv(
      ws.qkv_buf, bw.q_norm.data(), bw.k_norm.data(), cond.rope_cos.data(),
      cond.rope_sin.data(), cfg_.qk_norm_eps, gpu::RopeLayout::SPLIT_HALF,
      ws.attn_out, ws.attn_qkv_scratch, nullptr, 0, S, cfg_.num_heads, stream);

  // 4. out_proj + multi-segment gated residual add
  gpu::convrot256_quant_rows(stream, ws.attn_out, ws.act_i8.data(),
                             ws.act_scales.data(), S, inner, S_pad);
  if (!has_out_lora && S >= 512 && (hidden & 127) == 0) {
    gpu::int8_gemm_3seg_gated_residual(
        stream, ws.act_i8.data(), ws.act_scales.data(),
        bw.out_proj.weight.data(), bw.out_proj.scale.data(), ws.h_buf.data(),
        ws.mod_5seg.data(), seg1, seg2, /*gate_offset=*/2 * hidden,
        /*row_offset=*/0, S, hidden, inner, row_mod_ids);
  } else {
    gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                   bw.out_proj.weight.data(), bw.out_proj.scale.data(), nullptr,
                   nullptr, nullptr, ws.tmp_hidden.data(), S, hidden, inner);
    apply_bf16_loras(blas, stream, bw.out_loras, ws.attn_out,
                     ws.tmp_hidden.data(), ws.lora_mid.data(), S, inner,
                     hidden);
    ops::gated_residual_add_3seg(
        stream, ws.h_buf.data(), ws.tmp_hidden.data(), ws.mod_5seg.data(), S,
        hidden, seg1, seg2, /*gate_offset=*/2 * hidden, /*row_offset=*/0,
        row_mod_ids);
  }

  // 5. MLP (chunked when S > mlp_chunk_tokens to cap peak VRAM on long videos)
  const int chunk = ws.mlp_chunk_size;
  for (int row_off = 0; row_off < S; row_off += chunk) {
    const int n_rows = std::min(chunk, S - row_off);
    const int n_pad = pad_rows_256(n_rows);
    __nv_bfloat16 *h_slice =
        ws.h_buf.data() + static_cast<std::size_t>(row_off) * hidden;
    if (!has_fc1_lora && hidden == 5376) {
      gpu::fused_rmsnorm_adaln_3seg_convrot256_quant(
          stream, h_slice, bw.norm2.data(), ws.mod_5seg.data(),
          ws.act_i8.data(), ws.act_scales.data(), n_rows, hidden, cfg_.norm_eps,
          seg1, seg2, /*sub_offset=*/3 * hidden, row_off, n_pad, row_mod_ids);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     bw.fc1.weight.data(), bw.fc1.scale.data(), nullptr,
                     nullptr, nullptr, ws.mlp_fc1_out, n_rows, 2 * ffn, hidden);
    } else {
      ops::rmsnorm_adaln_3seg(
          stream, h_slice, bw.norm2.data(), ws.mod_5seg.data(),
          ws.tmp_hidden.data(), n_rows, hidden, cfg_.norm_eps, seg1, seg2,
          /*sub_offset=*/3 * hidden, row_off, row_mod_ids);
      gpu::convrot256_quant_rows(stream, ws.tmp_hidden.data(), ws.act_i8.data(),
                                 ws.act_scales.data(), n_rows, hidden, n_pad);
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     bw.fc1.weight.data(), bw.fc1.scale.data(), nullptr,
                     nullptr, nullptr, ws.mlp_fc1_out, n_rows, 2 * ffn, hidden);
      apply_bf16_loras(blas, stream, bw.fc1_loras, ws.tmp_hidden.data(),
                       ws.mlp_fc1_out, ws.lora_mid.data(), n_rows, hidden,
                       2 * ffn);
    }
    gpu::fused_swiglu_concat_convrot256_quant(
        stream, ws.mlp_fc1_out, ws.act_i8.data(), ws.act_scales.data(), n_rows,
        ffn, n_pad);
    if (!has_fc2_lora && n_rows >= 512 && (hidden & 127) == 0) {
      gpu::int8_gemm_3seg_gated_residual(
          stream, ws.act_i8.data(), ws.act_scales.data(), bw.fc2.weight.data(),
          bw.fc2.scale.data(), h_slice, ws.mod_5seg.data(), seg1, seg2,
          /*gate_offset=*/5 * hidden, row_off, n_rows, hidden, ffn,
          row_mod_ids);
    } else {
      gpu::int8_gemm(stream, ws.act_i8.data(), ws.act_scales.data(),
                     bw.fc2.weight.data(), bw.fc2.scale.data(), nullptr,
                     nullptr, nullptr, ws.tmp_hidden.data(), n_rows, hidden,
                     ffn);
      if (has_fc2_lora) {
        const int sub = ws.lora_fc2_subchunk;
        for (int s0 = 0; s0 < n_rows; s0 += sub) {
          const int nr = std::min(sub, n_rows - s0);
          gpu::swiglu_concat(
              stream, ws.mlp_fc1_out + static_cast<std::size_t>(s0) * (2 * ffn),
              ws.lora_fc2_act.data(), nr, ffn);
          apply_bf16_loras(
              blas, stream, bw.fc2_loras, ws.lora_fc2_act.data(),
              ws.tmp_hidden.data() + static_cast<std::size_t>(s0) * hidden,
              ws.lora_mid.data(), nr, ffn, hidden);
        }
      }
      ops::gated_residual_add_3seg(
          stream, h_slice, ws.tmp_hidden.data(), ws.mod_5seg.data(), n_rows,
          hidden, seg1, seg2, /*gate_offset=*/5 * hidden, row_off, row_mod_ids);
    }
  }
}

void DiT::upload_step_adaln(cudaStream_t stream, float sigma_v, float sigma_a,
                            DiTWorkspace &ws) const {
  const float t_v = 1.0F - sigma_v;
  const float t_a = 1.0F - sigma_a;
  float h_t4x8[32];
  eval_adaln_curve(t_v, h_t4x8 + 0);
  eval_adaln_curve(t_a, h_t4x8 + 8);
  eval_adaln_curve(std::max(t_v, 0.999F), h_t4x8 + 16);
  eval_adaln_curve(std::max(t_a, 1.0F), h_t4x8 + 24);
  gpu::check_cuda(cudaMemcpyAsync(ws.d_t_4x8.data(), h_t4x8, sizeof(h_t4x8),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload H3 t_4x8");
}

void DiT::embed_inputs(cublasHandle_t blas, cudaStream_t stream,
                       const float *video_latent_f32,
                       const float *audio_latent_f32, float sigma_v,
                       float sigma_a, const Conditioning &cond,
                       DiTWorkspace &ws) {
  gpu::DeviceGuard guard(dev_);
  if (!has_input_head_) {
    throw std::logic_error("DiT::embed_inputs called on stage without input head");
  }
  const int hidden = cfg_.hidden_size;
  const int txt_len = cond.txt_len;
  const int cond_tokens = cond.cond_tokens;
  const int audio_tokens = cond.audio_tokens;
  const int video_tokens = cond.video_tokens;

  // 1. Upload interpolated AdaLN curve coordinates for [t_v, t_a, t_cond_v, t_cond_a].
  upload_step_adaln(stream, sigma_v, sigma_a, ws);

  // 2. Embed & pack sequence: [text | cond_embeds | audio | video] into ws.h_buf.
  gpu::check_cuda(cudaMemcpyAsync(ws.h_buf.data(), cond.txt_cond.data(),
                                  static_cast<std::size_t>(txt_len) * hidden *
                                      sizeof(__nv_bfloat16),
                                  cudaMemcpyDeviceToDevice, stream),
                  "Copy H3 text tokens");

  if (cond_tokens > 0) {
    gpu::check_cuda(
        cudaMemcpyAsync(ws.h_buf.data() +
                            static_cast<std::size_t>(txt_len) * hidden,
                        cond.cond_embeds.data(),
                        static_cast<std::size_t>(cond_tokens) * hidden *
                            sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream),
        "Copy H3 cond/ref tokens");
  }

  if (audio_tokens > 0) {
    ops::audio_pack(stream, audio_latent_f32, ws.patch_in_f32.data(),
                    cfg_.audio_latent_ch, cond.audio_t);
    ops::f32_linear(blas, stream, ws.patch_in_f32.data(),
                    audio_patch_w_.data(), audio_patch_b_.data(),
                    ws.patch_emb_f32.data(), audio_tokens,
                    cfg_.audio_latent_ch, hidden);
    gpu::cast_f32_to_bf16(
        stream, ws.patch_emb_f32.data(),
        ws.h_buf.data() + static_cast<std::size_t>(cond.audio_offset) * hidden,
        static_cast<std::size_t>(audio_tokens) * hidden);
  }

  ops::video_patchify(stream, video_latent_f32, ws.patch_in_f32.data(),
                      cfg_.video_latent_ch, cond.latent_t, cond.lat_h,
                      cond.lat_w);
  ops::f32_linear(blas, stream, ws.patch_in_f32.data(), video_patch_w_.data(),
                  video_patch_b_.data(), ws.patch_emb_f32.data(), video_tokens,
                  cfg_.video_patch_dim, hidden);
  gpu::cast_f32_to_bf16(
      stream, ws.patch_emb_f32.data(),
      ws.h_buf.data() + static_cast<std::size_t>(cond.video_offset) * hidden,
      static_cast<std::size_t>(video_tokens) * hidden);
}

void DiT::run_assigned_blocks(cublasHandle_t blas, cudaStream_t stream,
                              float sigma_v, float sigma_a,
                              const Conditioning &cond, DiTWorkspace &ws) {
  gpu::DeviceGuard guard(dev_);
  if (!has_input_head_) {
    upload_step_adaln(stream, sigma_v, sigma_a, ws);
  }
  const int stage_layers = block_end_ - block_start_;
  const bool has_streamed = (resident_blocks_ < stage_layers);
  if (has_streamed) {
    slot_in_use_[0] = false;
    slot_in_use_[1] = false;
  }

  for (int i = 0; i < resident_blocks_; ++i) {
    run_block(block_start_ + i,
              resident_block_weights_[static_cast<std::size_t>(i)], blas,
              stream, cond, ws);
#ifdef _WIN32
    // Periodically yield to Windows WDDM scheduler so DWM / browser frames can
    // preempt between short (<1s) compute bursts and never trigger 0x141 TDR.
    if (((i + 1) & 3) == 0 && i + 1 < resident_blocks_) {
      gpu::check_cuda(cudaStreamSynchronize(stream),
                      "WDDM yield sync during resident H3 DiT blocks");
    }
#endif
    // Enqueue final resident block FIRST so GPU is busy while CPU reads first streamed block.
    if (has_streamed && i == resident_blocks_ - 1) {
      stage_streamed_block(block_start_ + resident_blocks_, 0);
    }
  }

  if (has_streamed) {
    if (resident_blocks_ == 0) {
      stage_streamed_block(block_start_, 0);
    }
    for (int i = resident_blocks_; i < stage_layers; ++i) {
      const int cur_slot = (i - resident_blocks_) & 1;
      const int nxt_slot = cur_slot ^ 1;
      gpu::check_cuda(
          cudaStreamWaitEvent(stream, h2d_done_[cur_slot]->get(), 0),
          "Wait streamed H3 block H2D");
      // Launch GPU compute for block i BEFORE staging block i+1 so pread +
      // pinned DMA on copy_stream_ overlaps completely with GPU execution!
      run_block(block_start_ + i, stream_slots_[cur_slot], blas, stream, cond,
                ws);
      compute_done_[cur_slot]->record(stream);
      if (i + 1 < stage_layers) {
        stage_streamed_block(block_start_ + i + 1, nxt_slot);
      }
    }
    copy_stream_->synchronize();
  }
}

void DiT::run_final_head(cublasHandle_t blas, cudaStream_t stream,
                         const Conditioning &cond, DiTWorkspace &ws,
                         float *video_vel_out_f32, float *audio_vel_out_f32) {
  gpu::DeviceGuard guard(dev_);
  if (!has_output_head_) {
    throw std::logic_error(
        "DiT::run_final_head called on stage without output head");
  }
  const int hidden = cfg_.hidden_size;
  const int audio_tokens = cond.audio_tokens;
  const int video_tokens = cond.video_tokens;

  {
    const __nv_bfloat16 *video_h =
        ws.h_buf.data() + static_cast<std::size_t>(cond.video_offset) * hidden;
    ops::final_adaln_proj(stream, final_adaln_w_.data(),
                          final_adaln_b_.data(), ws.d_t_4x8.data(),
                          ws.final_shift.data(), ws.final_scale.data(), hidden);
    ops::final_norm_modulate_f32(
        stream, video_h, final_norm_w_.data(), ws.final_shift.data(),
        ws.final_scale.data(), ws.patch_emb_f32.data(), video_tokens, hidden,
        cfg_.final_norm_eps);
    ops::f32_linear(blas, stream, ws.patch_emb_f32.data(),
                    final_video_w_.data(), final_video_b_.data(),
                    ws.final_out_f32.data(), video_tokens, hidden,
                    cfg_.video_patch_dim);
    ops::video_unpatchify(
        stream, ws.final_out_f32.data(), video_vel_out_f32,
        cfg_.video_latent_ch, cond.latent_t, cond.lat_h, cond.lat_w,
        /*negate=*/false);
  }

  if (audio_tokens > 0 && audio_vel_out_f32 != nullptr) {
    const __nv_bfloat16 *audio_h =
        ws.h_buf.data() + static_cast<std::size_t>(cond.audio_offset) * hidden;
    ops::final_adaln_proj(stream, final_adaln_w_.data(),
                          final_adaln_b_.data(), ws.d_t_4x8.data() + 8,
                          ws.final_shift.data(), ws.final_scale.data(), hidden);
    ops::final_norm_modulate_f32(
        stream, audio_h, final_norm_w_.data(), ws.final_shift.data(),
        ws.final_scale.data(), ws.patch_emb_f32.data(), audio_tokens, hidden,
        cfg_.final_norm_eps);
    ops::f32_linear(blas, stream, ws.patch_emb_f32.data(),
                    final_audio_w_.data(), final_audio_b_.data(),
                    ws.final_out_f32.data(), audio_tokens, hidden,
                    cfg_.audio_latent_ch);
    ops::audio_unpack(stream, ws.final_out_f32.data(), audio_vel_out_f32,
                      cfg_.audio_latent_ch, cond.audio_t, /*negate=*/false);
  }
}

void DiT::forward_step(cublasHandle_t blas, cudaStream_t stream,
                       const float *video_latent_f32,
                       const float *audio_latent_f32, float sigma_v,
                       float sigma_a, const Conditioning &cond,
                       DiTWorkspace &ws, float *video_vel_out_f32,
                       float *audio_vel_out_f32) {
  embed_inputs(blas, stream, video_latent_f32, audio_latent_f32, sigma_v,
               sigma_a, cond, ws);
  run_assigned_blocks(blas, stream, sigma_v, sigma_a, cond, ws);
  run_final_head(blas, stream, cond, ws, video_vel_out_f32, audio_vel_out_f32);
}

} // namespace mdit::models::minimax_h3
