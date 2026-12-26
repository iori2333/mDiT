#include "models/moss_dit.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/half_traits.hpp"
#include "cuda/int8_convrot.hpp"
#include "cuda/runtime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace mdit::models {
namespace {

gpu::DeviceBuffer<std::int8_t> load_i8_buf(DeviceId dev, cudaStream_t stream,
                                           const SafeTensorsFile &st,
                                           const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::I8) {
    throw std::runtime_error("Expected I8 tensor for: " + key);
  }
  const auto raw = st.data(key);
  gpu::DeviceBuffer<std::int8_t> dst(dev, raw.size());
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D I8 tensor " + key);
  return dst;
}

gpu::DeviceBuffer<float> load_f32_buf(DeviceId dev, cudaStream_t stream,
                                      const SafeTensorsFile &st,
                                      const std::string &key) {
  const auto &m = st.meta(key);
  if (m.dtype != TensorDType::F32) {
    throw std::runtime_error("Expected F32 tensor for: " + key);
  }
  const auto raw = st.data(key);
  const std::size_t count = raw.size() / sizeof(float);
  gpu::DeviceBuffer<float> dst(dev, count);
  gpu::check_cuda(cudaMemcpyAsync(dst.data(), raw.data(), raw.size(),
                                  cudaMemcpyHostToDevice, stream),
                  "H2D F32 tensor " + key);
  return dst;
}

bool ends_with(const std::string &s, const char *suffix) {
  const std::size_t n = std::strlen(suffix);
  return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool starts_with(const std::string &s, const char *prefix) {
  const std::size_t n = std::strlen(prefix);
  return s.size() >= n && s.compare(0, n, prefix) == 0;
}

// Extract per-module `"alpha"` floats from `moss-edit-lora` JSON `adapter_config`.
// Handles `"modules": { "<name>": { ..., "alpha": 64.0, ... }, ... }` without
// pulling in an external JSON library.
std::unordered_map<std::string, float>
parse_moss_adapter_alphas(const std::string &json) {
  std::unordered_map<std::string, float> out;
  const std::size_t mod_pos = json.find("\"modules\"");
  if (mod_pos == std::string::npos) {
    return out;
  }
  std::size_t p = json.find('{', mod_pos + 9);
  if (p == std::string::npos) {
    return out;
  }
  ++p;
  const std::size_t n = json.size();
  auto skip_ws = [&]() {
    while (p < n && std::isspace(static_cast<unsigned char>(json[p]))) {
      ++p;
    }
  };
  auto read_str = [&]() -> std::string {
    skip_ws();
    if (p >= n || json[p] != '"') {
      return {};
    }
    ++p;
    std::string s;
    while (p < n && json[p] != '"') {
      if (json[p] == '\\' && p + 1 < n) {
        ++p;
      }
      s.push_back(json[p++]);
    }
    if (p < n && json[p] == '"') {
      ++p;
    }
    return s;
  };

  while (p < n) {
    skip_ws();
    if (p >= n || json[p] == '}') {
      break;
    }
    if (json[p] == ',') {
      ++p;
      continue;
    }
    const std::string mod_name = read_str();
    if (mod_name.empty()) {
      break;
    }
    skip_ws();
    if (p >= n || json[p] != ':') {
      break;
    }
    ++p;
    skip_ws();
    if (p >= n || json[p] != '{') {
      break;
    }
    // Find matching '}' for this module object (flat key/value map).
    const std::size_t obj_start = p;
    int depth = 0;
    bool in_str = false;
    while (p < n) {
      const char c = json[p++];
      if (in_str) {
        if (c == '\\' && p < n) {
          ++p;
        } else if (c == '"') {
          in_str = false;
        }
      } else {
        if (c == '"') {
          in_str = true;
        } else if (c == '{') {
          ++depth;
        } else if (c == '}') {
          --depth;
          if (depth == 0) {
            break;
          }
        }
      }
    }
    const std::string obj = json.substr(obj_start, p - obj_start);
    const std::size_t ap = obj.find("\"alpha\"");
    if (ap != std::string::npos) {
      const std::size_t colon = obj.find(':', ap + 7);
      if (colon != std::string::npos) {
        const char *num_start = obj.c_str() + colon + 1;
        char *end_ptr = nullptr;
        const float val = std::strtof(num_start, &end_ptr);
        if (end_ptr != num_start && std::isfinite(val)) {
          out.emplace(mod_name, val);
        }
      }
    }
  }
  return out;
}

struct MossLoraPatch {
  const SafeTensorsFile *file = nullptr;
  std::string a_key;
  std::string b_key;
  int rank = 0;
  int in_features = 0;
  int out_slice = 0;
  int row_offset = 0;
  float scale = 1.0F;
};

struct MossLoraMap {
  std::vector<std::unique_ptr<SafeTensorsFile>> files;
  std::unordered_map<std::string, std::vector<MossLoraPatch>> by_target;
};

// Map a MOSS-Image DiT LoRA module key to (canonical_weight_prefix, row_offset).
// Splits `layers.<i>.proj.{q,k,v}` into the fused `layers.<i>.proj.qkv` rows
// [0..dim), [dim..2*dim), [2*dim..3*dim).
bool resolve_moss_lora_target(const std::string &raw_base, int dim,
                              std::string &out_prefix, int &out_row_offset) {
  std::string k = raw_base;
  if (starts_with(k, "diffusion_model.")) {
    k.erase(0, std::strlen("diffusion_model."));
  } else if (starts_with(k, "transformer.")) {
    k.erase(0, std::strlen("transformer."));
  } else if (starts_with(k, "model.")) {
    k.erase(0, std::strlen("model."));
  }
  if (!starts_with(k, "layers.")) {
    return false;
  }
  if (ends_with(k, ".proj.q")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = 0;
    return true;
  }
  if (ends_with(k, ".proj.k")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = dim;
    return true;
  }
  if (ends_with(k, ".proj.v")) {
    out_prefix = k.substr(0, k.size() - 1) + "qkv";
    out_row_offset = 2 * dim;
    return true;
  }
  if (ends_with(k, ".proj.qkv") || ends_with(k, ".proj.o") ||
      ends_with(k, ".proj.ffn_up_gate") || ends_with(k, ".proj.ffn_down")) {
    out_prefix = k;
    out_row_offset = 0;
    return true;
  }
  return false;
}

MossLoraMap build_moss_lora_map(const std::vector<LoraSpec> &loras, int dim) {
  MossLoraMap map;
  for (const LoraSpec &spec : loras) {
    if (spec.strength == 0.0F || spec.path.empty()) {
      continue;
    }
    auto st = std::make_unique<SafeTensorsFile>(spec.path);
    const SafeTensorsFile *st_ptr = st.get();

    std::unordered_map<std::string, float> cfg_alphas;
    const auto meta_it = st->metadata().find("adapter_config");
    if (meta_it != st->metadata().end()) {
      cfg_alphas = parse_moss_adapter_alphas(meta_it->second);
    }

    std::size_t matched = 0;
    for (const std::string &k : st->keys()) {
      std::string raw_base;
      std::string b_key;
      if (ends_with(k, ".lora_A")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A"));
        b_key = raw_base + ".lora_B";
      } else if (ends_with(k, ".lora_A.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_A.weight"));
        b_key = raw_base + ".lora_B.weight";
      } else if (ends_with(k, ".lora_down.weight")) {
        raw_base = k.substr(0, k.size() - std::strlen(".lora_down.weight"));
        b_key = raw_base + ".lora_up.weight";
      } else {
        continue;
      }
      if (!st->has(b_key)) {
        continue;
      }
      std::string target_prefix;
      int row_offset = 0;
      if (!resolve_moss_lora_target(raw_base, dim, target_prefix, row_offset)) {
        continue;
      }
      const TensorMeta &am = st->meta(k);
      const TensorMeta &bm = st->meta(b_key);
      if (am.shape.size() != 2 || bm.shape.size() != 2 ||
          am.shape[0] != bm.shape[1]) {
        throw std::runtime_error("Mismatched MOSS-Image LoRA shapes for " + k +
                                 " in " + spec.path);
      }
      const int rank = static_cast<int>(am.shape[0]);
      const int in_f = static_cast<int>(am.shape[1]);
      const int out_slice = static_cast<int>(bm.shape[0]);
      const float alpha_default = static_cast<float>(rank);
      float alpha = alpha_default;
      const std::string alpha_key = raw_base + ".alpha";
      if (st->has(alpha_key)) {
        alpha = st->read_scalar_f32(alpha_key);
      } else {
        auto ait = cfg_alphas.find(raw_base);
        if (ait == cfg_alphas.end()) {
          std::string stripped = raw_base;
          if (starts_with(stripped, "diffusion_model.")) {
            stripped.erase(0, std::strlen("diffusion_model."));
          } else if (starts_with(stripped, "transformer.")) {
            stripped.erase(0, std::strlen("transformer."));
          } else if (starts_with(stripped, "model.")) {
            stripped.erase(0, std::strlen("model."));
          }
          ait = cfg_alphas.find(stripped);
        }
        if (ait != cfg_alphas.end()) {
          alpha = ait->second;
        }
      }
      const float scale = spec.strength * (alpha / static_cast<float>(rank));
      map.by_target[target_prefix].push_back(MossLoraPatch{
          st_ptr, k, b_key, rank, in_f, out_slice, row_offset, scale});
      ++matched;
    }
    if (matched == 0) {
      throw std::runtime_error(
          "LoRA file contains no recognized MOSS-Image DiT weights: " +
          spec.path);
    }
    map.files.push_back(std::move(st));
  }
  return map;
}

void read_tensor_to_f32(const SafeTensorsFile &st, const std::string &key,
                        float *dst, std::size_t expected_elems) {
  const TensorMeta &tm = st.meta(key);
  const auto bytes = st.data(key);
  std::size_t elems = 1;
  for (std::int64_t d : tm.shape) {
    elems *= static_cast<std::size_t>(d);
  }
  if (elems != expected_elems) {
    throw std::runtime_error("Unexpected tensor element count for " + key);
  }
  if (tm.dtype == TensorDType::F32) {
    std::memcpy(dst, bytes.data(), elems * sizeof(float));
  } else if (tm.dtype == TensorDType::BF16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(bytes.data());
    for (std::size_t i = 0; i < elems; ++i) {
      dst[i] = gpu::bf16_bits_to_float(src[i]);
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(bytes.data());
    for (std::size_t i = 0; i < elems; ++i) {
      dst[i] = gpu::f16_bits_to_float(src[i]);
    }
  } else {
    throw std::runtime_error("Unsupported MOSS-Image LoRA dtype for " + key);
  }
}

struct LoraMergeScratch {
  gpu::DeviceBuffer<float> w_f32;
  gpu::DeviceBuffer<float> a_f32;
  gpu::DeviceBuffer<float> b_f32;
  gpu::PinnedBuffer<float> h_a;
  gpu::PinnedBuffer<float> h_b;
  std::unique_ptr<gpu::Event> h2d_done;

  void ensure(DeviceId dev, std::size_t w_elems, std::size_t a_elems,
              std::size_t b_elems) {
    if (w_f32.size() < w_elems) {
      w_f32 = gpu::DeviceBuffer<float>(dev, w_elems);
    }
    if (a_f32.size() < a_elems) {
      a_f32 = gpu::DeviceBuffer<float>(dev, a_elems);
    }
    if (b_f32.size() < b_elems) {
      b_f32 = gpu::DeviceBuffer<float>(dev, b_elems);
    }
    if (h_a.size() < a_elems) {
      h_a = gpu::PinnedBuffer<float>(a_elems);
    }
    if (h_b.size() < b_elems) {
      h_b = gpu::PinnedBuffer<float>(b_elems);
    }
    if (!h2d_done) {
      h2d_done = std::make_unique<gpu::Event>(dev);
    }
  }
};

} // namespace

MossImageDiT::MossImageDiT(DeviceId dev, cudaStream_t stream,
                           const std::string &safetensors_path,
                           MossDiTConfig cfg, cublasHandle_t blas,
                           const std::vector<LoraSpec> &loras)
    : dev_(dev), cfg_(cfg), arch_(gpu::query_device_arch(dev)) {
  gpu::DeviceGuard guard(dev_);
  SafeTensorsFile st(safetensors_path);

  const MossLoraMap lora_map = build_moss_lora_map(loras, cfg_.dim);
  std::unique_ptr<gpu::CublasHandle> local_blas;
  cublasHandle_t blas_handle = blas;
  if (!lora_map.by_target.empty() && blas_handle == nullptr) {
    local_blas = std::make_unique<gpu::CublasHandle>(dev_);
    blas_handle = local_blas->get();
  }
  LoraMergeScratch merge_scratch;

  auto load_b = [&](const std::string &key) {
    auto buf = load_bf16_tensor(dev_, stream, st, key);
    total_weight_bytes_ += buf.bytes();
    return buf;
  };

  auto load_i8 = [&](const std::string &prefix) -> Int8ConvRotLinear {
    Int8ConvRotLinear w;
    const std::string wk = prefix + ".weight";
    const auto &wm = st.meta(wk);
    if (wm.shape.size() != 2 || wm.dtype != TensorDType::I8) {
      throw std::runtime_error(
          "MossImageDiT requires INT8 ConvRot checkpoint (expected 2D I8 for " +
          wk + ")");
    }
    w.n = static_cast<int>(wm.shape[0]);
    w.k = static_cast<int>(wm.shape[1]);
    w.weight = load_i8_buf(dev_, stream, st, wk);
    w.scale = load_f32_buf(dev_, stream, st, prefix + ".weight_scale");

    const auto it = lora_map.by_target.find(prefix);
    if (it != lora_map.by_target.end() && !it->second.empty()) {
      const std::size_t w_elems =
          static_cast<std::size_t>(w.n) * static_cast<std::size_t>(w.k);
      if (merge_scratch.w_f32.size() < w_elems) {
        merge_scratch.w_f32 = gpu::DeviceBuffer<float>(dev_, w_elems);
      }
      gpu::dequant_i8_rowwise_to_f32(stream, w.weight.data(), w.scale.data(),
                                     merge_scratch.w_f32.data(), w.n, w.k);
      gpu::check_cublas(cublasSetStream(blas_handle, stream),
                        "Set cuBLAS stream for MOSS LoRA merge");

      // In ConvRot256 basis: (W + scale * B @ A) @ H_256 = W_rot + scale * B @ (A @ H_256).
      for (const MossLoraPatch &patch : it->second) {
        if (patch.in_features != w.k || (w.k & 255) != 0 ||
            patch.row_offset < 0 || patch.row_offset + patch.out_slice > w.n) {
          throw std::runtime_error(
              "MOSS-Image LoRA dimensions incompatible with " + prefix);
        }
        const std::size_t a_elems =
            static_cast<std::size_t>(patch.rank) * w.k;
        const std::size_t b_elems =
            static_cast<std::size_t>(patch.out_slice) * patch.rank;
        if (merge_scratch.h2d_done) {
          merge_scratch.h2d_done->synchronize();
        }
        merge_scratch.ensure(dev_, w_elems, a_elems, b_elems);

        read_tensor_to_f32(*patch.file, patch.a_key, merge_scratch.h_a.data(),
                           a_elems);
        gpu::convrot256_host_inplace(merge_scratch.h_a.data(), patch.rank, w.k);
        read_tensor_to_f32(*patch.file, patch.b_key, merge_scratch.h_b.data(),
                           b_elems);

        gpu::check_cuda(
            cudaMemcpyAsync(merge_scratch.a_f32.data(),
                            merge_scratch.h_a.data(), a_elems * sizeof(float),
                            cudaMemcpyHostToDevice, stream),
            "H2D rotated MOSS LoRA A");
        gpu::check_cuda(
            cudaMemcpyAsync(merge_scratch.b_f32.data(),
                            merge_scratch.h_b.data(), b_elems * sizeof(float),
                            cudaMemcpyHostToDevice, stream),
            "H2D MOSS LoRA B");
        merge_scratch.h2d_done->record(stream);

        // Row-major: W_slice[out_slice, K] += scale * B[out_slice, R] @ A_rot[R, K]
        // Col-major: W_cm[K, out_slice]    += scale * A_cm[K, R]      @ B_cm[R, out_slice]
        const float alpha_f = patch.scale;
        const float beta_f = 1.0F;
        float *w_slice = merge_scratch.w_f32.data() +
                         static_cast<std::size_t>(patch.row_offset) * w.k;
        gpu::check_cublas(
            cublasSgemm(blas_handle, CUBLAS_OP_N, CUBLAS_OP_N, w.k,
                        patch.out_slice, patch.rank, &alpha_f,
                        merge_scratch.a_f32.data(), w.k,
                        merge_scratch.b_f32.data(), patch.rank, &beta_f,
                        w_slice, w.k),
            "cuBLAS SGEMM MOSS ConvRot LoRA merge");
        ++merged_lora_patches_;
      }
      gpu::quant_f32_rowwise_to_i8(stream, merge_scratch.w_f32.data(),
                                   w.weight.data(), w.scale.data(), w.n, w.k);
    }

    total_weight_bytes_ += w.allocated_bytes();
    return w;
  };

  video_embedder_w_ = load_b("video_embedder.weight");
  video_embedder_b_ = load_b("video_embedder.bias");
  text_proj_w_ = load_b("text_embedder.proj.weight");
  text_proj_b_ = load_b("text_embedder.proj.bias");

  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b);
    auto &tb = text_blocks_[b];
    tb.norm1 = load_b(p + ".norm1.weight");
    tb.norm2 = load_b(p + ".norm2.weight");
    tb.q_norm = load_b(p + ".q_norm.weight");
    tb.k_norm = load_b(p + ".k_norm.weight");
    tb.qkv_w = load_b(p + ".qkv.weight");
    tb.qkv_b = load_b(p + ".qkv.bias");
    tb.proj_w = load_b(p + ".proj.weight");
    tb.proj_b = load_b(p + ".proj.bias");
    tb.ffn_up_w = load_b(p + ".ffn_up.weight");
    tb.ffn_up_b = load_b(p + ".ffn_up.bias");
    tb.ffn_gate_w = load_b(p + ".ffn_gate.weight");
    tb.ffn_gate_b = load_b(p + ".ffn_gate.bias");
    tb.ffn_down_w = load_b(p + ".ffn_down.weight");
    tb.ffn_down_b = load_b(p + ".ffn_down.bias");
  }

  time_emb_w0_ = load_b("time_embedding.0.weight");
  time_emb_b0_ = load_b("time_embedding.0.bias");
  time_emb_w2_ = load_b("time_embedding.2.weight");
  time_emb_b2_ = load_b("time_embedding.2.bias");
  shared_mod_w_ = load_b("shared_block_modulation.weight");
  shared_mod_b_ = load_b("shared_block_modulation.bias");
  head_mod_w_ = load_b("video_head_modulation.weight");
  head_mod_b_ = load_b("video_head_modulation.bias");
  final_norm_w_ = load_b("final_norm_video.weight");
  final_linear_w_ = load_b("final_linear_video.weight");

  layers_.reserve(static_cast<std::size_t>(cfg_.num_layers));
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    DiTBlockWeights blk;
    blk.norm1 = load_b(p + ".norm1.weight");
    blk.norm2 = load_b(p + ".norm2.weight");
    blk.q_norm = load_b(p + ".q_norm.weight");
    blk.k_norm = load_b(p + ".k_norm.weight");
    blk.qkv = load_i8(p + ".proj.qkv");
    blk.o = load_i8(p + ".proj.o");
    blk.ffn_up_gate = load_i8(p + ".proj.ffn_up_gate");
    blk.ffn_down = load_i8(p + ".proj.ffn_down");
    layers_.push_back(std::move(blk));
  }

  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync MossImageDiT load");
}

MossDiTWorkspace MossImageDiT::allocate_workspace_tokens(
    int max_total_tokens, int max_img_tokens, int max_ref_tokens) const {
  gpu::DeviceGuard guard(dev_);
  MossDiTWorkspace ws;
  const int total_tokens = max_total_tokens;
  const int padded_tokens = (total_tokens + 127) & ~127;
  const int kv_tokens = total_tokens + std::max(0, max_ref_tokens);
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;

  ws.max_img_tokens = max_img_tokens;
  ws.max_total_tokens = total_tokens;
  ws.padded_total_tokens = padded_tokens;
  ws.max_ref_tokens = std::max(0, max_ref_tokens);
  ws.max_kv_tokens = kv_tokens;

  ws.joint = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * D);
  ws.attn_out = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(total_tokens) * D);
  ws.lat_io = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(max_img_tokens) * cfg_.latent_channels);

  ws.act_i8 = gpu::DeviceBuffer<std::int8_t>(
      dev_, static_cast<std::size_t>(padded_tokens) * F);
  ws.act_scales =
      gpu::DeviceBuffer<float>(dev_, static_cast<std::size_t>(padded_tokens));

  // Shared phase scratch:
  //   Attention phase:
  //     region A: q_buf [total_tokens, D], k_buf [kv_tokens, D], v_buf [kv_tokens, D]
  //     region B: max(qkv_buf [total_tokens, 3*D], AttentionWorkspace(kv_tokens))
  //   MLP phase:
  //     up_gate_buf [total_tokens, 2 * F] BF16 (aliases region A + B).
  const std::size_t q_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * D * sizeof(__nv_bfloat16));
  const std::size_t kv_bytes = gpu::align_up_256(
      static_cast<std::size_t>(kv_tokens) * D * sizeof(__nv_bfloat16));
  const std::size_t qkv_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * (3U * D) *
      sizeof(__nv_bfloat16));
  const std::size_t k_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_fp8_bytes(1, kv_tokens, cfg_.num_heads));
  const std::size_t k_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::k_sc_bytes(1, kv_tokens, cfg_.num_heads));
  const std::size_t v_fp8_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_fp8_t_bytes(1, kv_tokens, cfg_.num_heads));
  const std::size_t v_sc_b = gpu::align_up_256(
      gpu::AttentionWorkspace::v_sc_bytes(1, kv_tokens, cfg_.num_heads, arch_));
  const std::size_t attn_ws_bytes = k_fp8_b + k_sc_b + v_fp8_b + v_sc_b;
  const std::size_t attn_total_bytes =
      q_bytes + 2U * kv_bytes + std::max(qkv_bytes, attn_ws_bytes);
  const std::size_t mlp_total_bytes = gpu::align_up_256(
      static_cast<std::size_t>(total_tokens) * (2U * F) *
      sizeof(__nv_bfloat16));

  ws.shared_scratch = gpu::DeviceBuffer<std::byte>(
      dev_, std::max(attn_total_bytes, mlp_total_bytes));
  std::byte *base = ws.shared_scratch.data();

  ws.q_buf = reinterpret_cast<__nv_bfloat16 *>(base);
  ws.k_buf = reinterpret_cast<__nv_bfloat16 *>(base + q_bytes);
  ws.v_buf = reinterpret_cast<__nv_bfloat16 *>(base + q_bytes + kv_bytes);
  std::byte *reg_b = base + q_bytes + 2U * kv_bytes;
  ws.qkv_buf = reinterpret_cast<__nv_bfloat16 *>(reg_b);
  ws.k_fp8 = reinterpret_cast<std::uint8_t *>(reg_b);
  ws.k_sc = reinterpret_cast<float *>(reg_b + k_fp8_b);
  ws.v_fp8_t = reinterpret_cast<std::uint8_t *>(reg_b + k_fp8_b + k_sc_b);
  ws.v_sc = reinterpret_cast<float *>(reg_b + k_fp8_b + k_sc_b + v_fp8_b);

  ws.up_gate_buf = reinterpret_cast<__nv_bfloat16 *>(base);

  ws.t_emb = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 256);
  ws.t_hidden = gpu::DeviceBuffer<__nv_bfloat16>(dev_, D);
  ws.vec = gpu::DeviceBuffer<__nv_bfloat16>(dev_, D);
  ws.mod6 = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 6U * D);
  ws.head_mod = gpu::DeviceBuffer<__nv_bfloat16>(dev_, 2U * D);

  ws.total_bytes = ws.joint.bytes() + ws.attn_out.bytes() + ws.lat_io.bytes() +
                   ws.act_i8.bytes() + ws.act_scales.bytes() +
                   ws.shared_scratch.bytes() + ws.t_emb.bytes() +
                   ws.t_hidden.bytes() + ws.vec.bytes() + ws.mod6.bytes() +
                   ws.head_mod.bytes();
  return ws;
}

MossDiTWorkspace MossImageDiT::allocate_workspace(int max_txt_len, int lat_h,
                                                  int lat_w,
                                                  int max_ref_tokens) const {
  const int img_tokens = lat_h * lat_w;
  return allocate_workspace_tokens(img_tokens + max_txt_len, img_tokens,
                                   max_ref_tokens);
}

MossConditioning MossImageDiT::prepare_conditioning(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16 *qwen_hidden,
    int txt_len, int lat_h, int lat_w) const {
  gpu::DeviceGuard guard(dev_);
  if (txt_len <= 0 || lat_h <= 0 || lat_w <= 0) {
    throw std::invalid_argument(
        "MossImageDiT::prepare_conditioning requires positive dimensions");
  }
  const int img_tokens = lat_h * lat_w;
  const int total_tokens = img_tokens + txt_len;
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;

  MossConditioning cond;
  cond.txt_len = txt_len;
  cond.lat_h = lat_h;
  cond.lat_w = lat_w;
  cond.txt_emb = gpu::DeviceBuffer<__nv_bfloat16>(
      dev_, static_cast<std::size_t>(txt_len) * D);
  cond.rope_cos = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);
  cond.rope_sin = gpu::DeviceBuffer<float>(
      dev_, static_cast<std::size_t>(total_tokens) * 64U);

  // 1. Build 4D centered split-half RoPE tables for [image (0..H*W), text (H*W..total)].
  gpu::build_moss_rope_tables(stream, cond.rope_cos.data(),
                              cond.rope_sin.data(), lat_h, lat_w, txt_len,
                              cfg_.rope_theta);

  // 2. text_embedder.proj: [txt_len, 4096] -> [txt_len, 3072]
  gpu::bf16_linear(blas, stream, qwen_hidden, text_proj_w_.data(),
                   text_proj_b_.data(), cond.txt_emb.data(), txt_len,
                   cfg_.text_dim, D);

  // 3. Two BF16 TextBlocks using text slice of RoPE.
  const float *txt_cos =
      cond.rope_cos.data() + static_cast<std::size_t>(img_tokens) * 64U;
  const float *txt_sin =
      cond.rope_sin.data() + static_cast<std::size_t>(img_tokens) * 64U;

  gpu::DeviceBuffer<__nv_bfloat16> h(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> qkv(dev_,
                                       static_cast<std::size_t>(txt_len) * 3U * D);
  gpu::DeviceBuffer<__nv_bfloat16> q(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> k(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> v(dev_, static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> a_out(dev_,
                                         static_cast<std::size_t>(txt_len) * D);
  gpu::DeviceBuffer<__nv_bfloat16> ffn_up(dev_,
                                          static_cast<std::size_t>(txt_len) * F);
  gpu::DeviceBuffer<__nv_bfloat16> ffn_gate(
      dev_, static_cast<std::size_t>(txt_len) * F);

  gpu::DeviceBuffer<std::uint8_t> k_fp8(
      dev_, gpu::AttentionWorkspace::k_fp8_bytes(1, txt_len, cfg_.num_heads));
  gpu::DeviceBuffer<float> k_sc(
      dev_, gpu::AttentionWorkspace::k_sc_bytes(1, txt_len, cfg_.num_heads) /
                sizeof(float));
  gpu::DeviceBuffer<std::uint8_t> v_fp8(
      dev_, gpu::AttentionWorkspace::v_fp8_t_bytes(1, txt_len, cfg_.num_heads));
  gpu::DeviceBuffer<float> v_sc(
      dev_,
      gpu::AttentionWorkspace::v_sc_bytes(1, txt_len, cfg_.num_heads, arch_) /
          sizeof(float));
  const gpu::AttentionWorkspace attn_ws{k_fp8.data(), k_sc.data(), v_fp8.data(),
                                        v_sc.data()};

  for (int b = 0; b < 2; ++b) {
    const auto &tb = text_blocks_[b];
    gpu::rms_norm_bf16(stream, cond.txt_emb.data(), tb.norm1.data(), h.data(),
                       txt_len, D, cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, h.data(), tb.qkv_w.data(), tb.qkv_b.data(),
                     qkv.data(), txt_len, D, 3 * D);
    gpu::split_qkv_rmsnorm_rope_128_bf16(
        stream, qkv.data(), tb.q_norm.data(), tb.k_norm.data(), txt_cos,
        txt_sin, q.data(), k.data(), v.data(), txt_len, cfg_.num_heads,
        cfg_.norm_eps);
    gpu::flash_attention_d128_bf16(
        q.data(), k.data(), v.data(), nullptr, a_out.data(), attn_ws, 1,
        txt_len, txt_len, cfg_.num_heads, cfg_.num_heads, gpu::GateMode::NONE,
        /*causal=*/false, /*prequantized_kv=*/false, stream);
    gpu::bf16_linear(blas, stream, a_out.data(), tb.proj_w.data(),
                     tb.proj_b.data(), h.data(), txt_len, D, D);
    gpu::residual_add_bf16(stream, cond.txt_emb.data(), h.data(),
                           static_cast<std::size_t>(txt_len) * D);

    gpu::rms_norm_bf16(stream, cond.txt_emb.data(), tb.norm2.data(), h.data(),
                       txt_len, D, cfg_.norm_eps);
    gpu::bf16_linear(blas, stream, h.data(), tb.ffn_up_w.data(),
                     tb.ffn_up_b.data(), ffn_up.data(), txt_len, D, F);
    gpu::bf16_linear(blas, stream, h.data(), tb.ffn_gate_w.data(),
                     tb.ffn_gate_b.data(), ffn_gate.data(), txt_len, D, F);
    gpu::situ_split_bf16(stream, ffn_up.data(), ffn_gate.data(), ffn_up.data(),
                         txt_len, F);
    gpu::bf16_linear(blas, stream, ffn_up.data(), tb.ffn_down_w.data(),
                     tb.ffn_down_b.data(), h.data(), txt_len, F, D);
    gpu::residual_add_bf16(stream, cond.txt_emb.data(), h.data(),
                           static_cast<std::size_t>(txt_len) * D);
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MossImageDiT prepare_conditioning");
  return cond;
}

MossRefKV MossImageDiT::preprocess_refs(
    cublasHandle_t blas, cudaStream_t stream,
    const std::vector<MossRefLatentView> &refs) const {
  gpu::DeviceGuard guard(dev_);
  if (refs.empty()) {
    return MossRefKV{};
  }
  int ref_tokens = 0;
  int max_single_ref = 0;
  for (const auto &r : refs) {
    if (r.data_nchw_f32 == nullptr || r.lat_h <= 0 || r.lat_w <= 0) {
      throw std::invalid_argument(
          "MossImageDiT::preprocess_refs requires valid non-empty reference latents");
    }
    const int n = r.lat_h * r.lat_w;
    ref_tokens += n;
    max_single_ref = std::max(max_single_ref, n);
  }

  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;
  const int padded_tokens = (ref_tokens + 127) & ~127;

  MossRefKV out;
  out.ref_tokens = ref_tokens;
  out.num_layers = cfg_.num_layers;
  out.dim = D;
  const std::size_t kv_total =
      static_cast<std::size_t>(cfg_.num_layers) *
      static_cast<std::size_t>(ref_tokens) * static_cast<std::size_t>(D);
  out.k = gpu::DeviceBuffer<__nv_bfloat16>(dev_, kv_total);
  out.v = gpu::DeviceBuffer<__nv_bfloat16>(dev_, kv_total);

  // Local self-contained workspace sized strictly to ref_tokens (freed on return).
  auto ws = allocate_workspace_tokens(ref_tokens, max_single_ref, 0);

  gpu::DeviceBuffer<float> rope_cos(dev_,
                                    static_cast<std::size_t>(ref_tokens) * 64U);
  gpu::DeviceBuffer<float> rope_sin(dev_,
                                    static_cast<std::size_t>(ref_tokens) * 64U);

  // 1. Embed each reference latent via video_embedder and build 4D ref RoPE (r = idx + 1, f = 0).
  int tok_offset = 0;
  for (std::size_t r_idx = 0; r_idx < refs.size(); ++r_idx) {
    const auto &r = refs[r_idx];
    const int n = r.lat_h * r.lat_w;
    gpu::nchw_f32_to_nhwc_bf16(stream, r.data_nchw_f32, ws.lat_io.data(),
                               cfg_.latent_channels, r.lat_h, r.lat_w);
    gpu::bf16_linear(blas, stream, ws.lat_io.data(), video_embedder_w_.data(),
                     video_embedder_b_.data(),
                     ws.joint.data() + static_cast<std::size_t>(tok_offset) * D,
                     n, cfg_.latent_channels, D);
    gpu::build_moss_rope_ref_segment(
        stream, rope_cos.data() + static_cast<std::size_t>(tok_offset) * 64U,
        rope_sin.data() + static_cast<std::size_t>(tok_offset) * 64U, r.lat_h,
        r.lat_w, static_cast<int>(r_idx) + 1, cfg_.rope_theta);
    tok_offset += n;
  }

  // 2. Evaluate t = 0.0F shared block modulation.
  gpu::DeviceBuffer<float> d_zero(dev_, 1);
  gpu::check_cuda(cudaMemsetAsync(d_zero.data(), 0, sizeof(float), stream),
                  "Zero timestep for MOSS preprocess_refs");
  gpu::flux_timestep_embed_ptr_bf16(stream, d_zero.data(), ws.t_emb.data(),
                                    256);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), time_emb_w0_.data(),
                   time_emb_b0_.data(), ws.t_hidden.data(), 1, 256, D);
  gpu::silu_bf16_inplace(stream, ws.t_hidden.data(), D);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), time_emb_w2_.data(),
                   time_emb_b2_.data(), ws.vec.data(), 1, D, D);
  gpu::bf16_linear(blas, stream, ws.vec.data(), shared_mod_w_.data(),
                   shared_mod_b_.data(), ws.mod6.data(), 1, D, 6 * D);

  const __nv_bfloat16 *shift1 = ws.mod6.data() + 0 * D;
  const __nv_bfloat16 *scale1 = ws.mod6.data() + 1 * D;
  const __nv_bfloat16 *gate1 = ws.mod6.data() + 2 * D;
  const __nv_bfloat16 *shift2 = ws.mod6.data() + 3 * D;
  const __nv_bfloat16 *scale2 = ws.mod6.data() + 4 * D;
  const __nv_bfloat16 *gate2 = ws.mod6.data() + 5 * D;

  const std::size_t layer_kv_bytes =
      static_cast<std::size_t>(ref_tokens) * D * sizeof(__nv_bfloat16);
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();

  // 3. Run all 42 layers on reference tokens, caching post-norm+RoPE K and V per layer.
  for (int i = 0; i < cfg_.num_layers; ++i) {
    const auto &blk = layers_[static_cast<std::size_t>(i)];

    gpu::fused_rmsnorm_adaln_convrot256_quant_i8(
        stream, ws.joint.data(), blk.norm1.data(), scale1, shift1,
        ws.act_i8.data(), ws.act_scales.data(), ref_tokens, D, cfg_.norm_eps,
        padded_tokens);
    gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                        blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                        nullptr, nullptr, ws.qkv_buf, ref_tokens, 3 * D, D);
    gpu::split_qkv_rmsnorm_rope_128_bf16(
        stream, ws.qkv_buf, blk.q_norm.data(), blk.k_norm.data(),
        rope_cos.data(), rope_sin.data(), ws.q_buf, ws.k_buf, ws.v_buf,
        ref_tokens, cfg_.num_heads, cfg_.norm_eps);

    gpu::check_cuda(cudaMemcpyAsync(out.k_layer_mut(i), ws.k_buf,
                                    layer_kv_bytes, cudaMemcpyDeviceToDevice,
                                    stream),
                    "Store MOSS ref_kv K");
    gpu::check_cuda(cudaMemcpyAsync(out.v_layer_mut(i), ws.v_buf,
                                    layer_kv_bytes, cudaMemcpyDeviceToDevice,
                                    stream),
                    "Store MOSS ref_kv V");

    if (i + 1 < cfg_.num_layers) {
      gpu::flash_attention_d128_bf16(
          ws.q_buf, ws.k_buf, ws.v_buf, nullptr, ws.attn_out.data(), attn_ws, 1,
          ref_tokens, ref_tokens, cfg_.num_heads, cfg_.num_heads,
          gpu::GateMode::NONE, /*causal=*/false, /*prequantized_kv=*/false,
          stream);
      gpu::convrot256_quant_rows_i8(stream, ws.attn_out.data(),
                                    ws.act_i8.data(), ws.act_scales.data(),
                                    ref_tokens, D, padded_tokens);
      gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                          blk.o.weight.data(), blk.o.scale.data(), nullptr,
                          ws.joint.data(), gate1, ws.joint.data(), ref_tokens,
                          D, D);

      gpu::fused_rmsnorm_adaln_convrot256_quant_i8(
          stream, ws.joint.data(), blk.norm2.data(), scale2, shift2,
          ws.act_i8.data(), ws.act_scales.data(), ref_tokens, D, cfg_.norm_eps,
          padded_tokens);
      gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                          blk.ffn_up_gate.weight.data(),
                          blk.ffn_up_gate.scale.data(), nullptr, nullptr,
                          nullptr, ws.up_gate_buf, ref_tokens, 2 * F, D);
      gpu::fused_situ_convrot256_quant_i8(stream, ws.up_gate_buf,
                                          ws.act_i8.data(),
                                          ws.act_scales.data(), ref_tokens, F,
                                          padded_tokens);
      gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                          blk.ffn_down.weight.data(), blk.ffn_down.scale.data(),
                          nullptr, ws.joint.data(), gate2, ws.joint.data(),
                          ref_tokens, D, F);
    }
  }

  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync MossImageDiT preprocess_refs");
  return out;
}

void MossImageDiT::forward_step_ptr(cublasHandle_t blas, cudaStream_t stream,
                                    const float *latent_in_f32,
                                    const float *d_timestep_x1000,
                                    const MossConditioning &cond,
                                    MossDiTWorkspace &ws,
                                    float *velocity_out_f32, int skip_layer,
                                    const MossRefKV *ref_kv) const {
  const int D = cfg_.dim;
  const int F = cfg_.ffn_dim;
  const int img_tokens = cond.lat_h * cond.lat_w;
  const int txt_len = cond.txt_len;
  const int total_tokens = img_tokens + txt_len;
  const int padded_tokens = (total_tokens + 127) & ~127;
  const int ref_tokens = (ref_kv != nullptr) ? ref_kv->ref_tokens : 0;
  const int kv_tokens = total_tokens + ref_tokens;

  if (total_tokens > ws.max_total_tokens || img_tokens > ws.max_img_tokens ||
      padded_tokens > ws.padded_total_tokens || kv_tokens > ws.max_kv_tokens) {
    throw std::invalid_argument("MossDiTWorkspace too small for sequence");
  }
  if (ref_tokens > 0 &&
      (ref_kv->num_layers != cfg_.num_layers || ref_kv->dim != D)) {
    throw std::invalid_argument("MossRefKV shape mismatch with MossImageDiT");
  }

  // 1. Timestep embedding & shared block/head modulations (NO SiLU after time_embedding).
  gpu::flux_timestep_embed_ptr_bf16(stream, d_timestep_x1000, ws.t_emb.data(),
                                    256);
  gpu::bf16_linear(blas, stream, ws.t_emb.data(), time_emb_w0_.data(),
                   time_emb_b0_.data(), ws.t_hidden.data(), 1, 256, D);
  gpu::silu_bf16_inplace(stream, ws.t_hidden.data(), D);
  gpu::bf16_linear(blas, stream, ws.t_hidden.data(), time_emb_w2_.data(),
                   time_emb_b2_.data(), ws.vec.data(), 1, D, D);

  gpu::bf16_linear(blas, stream, ws.vec.data(), shared_mod_w_.data(),
                   shared_mod_b_.data(), ws.mod6.data(), 1, D, 6 * D);
  gpu::bf16_linear(blas, stream, ws.vec.data(), head_mod_w_.data(),
                   head_mod_b_.data(), ws.head_mod.data(), 1, D, 2 * D);

  const __nv_bfloat16 *shift1 = ws.mod6.data() + 0 * D;
  const __nv_bfloat16 *scale1 = ws.mod6.data() + 1 * D;
  const __nv_bfloat16 *gate1 = ws.mod6.data() + 2 * D;
  const __nv_bfloat16 *shift2 = ws.mod6.data() + 3 * D;
  const __nv_bfloat16 *scale2 = ws.mod6.data() + 4 * D;
  const __nv_bfloat16 *gate2 = ws.mod6.data() + 5 * D;
  const __nv_bfloat16 *head_shift = ws.head_mod.data() + 0 * D;
  const __nv_bfloat16 *head_scale = ws.head_mod.data() + 1 * D;

  // 2. Embed noisy latent [128, H, W] -> [H*W, 3072] and concat precomputed text tokens.
  gpu::nchw_f32_to_nhwc_bf16(stream, latent_in_f32, ws.lat_io.data(),
                             cfg_.latent_channels, cond.lat_h, cond.lat_w);
  gpu::bf16_linear(blas, stream, ws.lat_io.data(), video_embedder_w_.data(),
                   video_embedder_b_.data(), ws.joint.data(), img_tokens,
                   cfg_.latent_channels, D);
  gpu::check_cuda(
      cudaMemcpyAsync(ws.joint.data() + static_cast<std::size_t>(img_tokens) * D,
                      cond.txt_emb.data(),
                      static_cast<std::size_t>(txt_len) * D *
                          sizeof(__nv_bfloat16),
                      cudaMemcpyDeviceToDevice, stream),
      "Concat text embeddings into MOSS joint sequence");

  // 3. 42 single-stream DiT blocks (INT8 ConvRot256 + FlashAttention/SageAttention D=128).
  const std::size_t ref_kv_bytes =
      static_cast<std::size_t>(ref_tokens) * D * sizeof(__nv_bfloat16);
  const gpu::AttentionWorkspace attn_ws = ws.attn_ws();
  for (int i = 0; i < cfg_.num_layers; ++i) {
    if (i == skip_layer) {
      continue;
    }
    const auto &blk = layers_[static_cast<std::size_t>(i)];

    // Attention sub-block
    gpu::fused_rmsnorm_adaln_convrot256_quant_i8(
        stream, ws.joint.data(), blk.norm1.data(), scale1, shift1,
        ws.act_i8.data(), ws.act_scales.data(), total_tokens, D, cfg_.norm_eps,
        padded_tokens);
    gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                        blk.qkv.weight.data(), blk.qkv.scale.data(), nullptr,
                        nullptr, nullptr, ws.qkv_buf, total_tokens, 3 * D, D);
    gpu::split_qkv_rmsnorm_rope_128_bf16(
        stream, ws.qkv_buf, blk.q_norm.data(), blk.k_norm.data(),
        cond.rope_cos.data(), cond.rope_sin.data(), ws.q_buf, ws.k_buf,
        ws.v_buf, total_tokens, cfg_.num_heads, cfg_.norm_eps);
    if (ref_tokens > 0) {
      gpu::check_cuda(
          cudaMemcpyAsync(ws.k_buf + static_cast<std::size_t>(total_tokens) * D,
                          ref_kv->k_layer(i), ref_kv_bytes,
                          cudaMemcpyDeviceToDevice, stream),
          "Append MOSS ref_kv K");
      gpu::check_cuda(
          cudaMemcpyAsync(ws.v_buf + static_cast<std::size_t>(total_tokens) * D,
                          ref_kv->v_layer(i), ref_kv_bytes,
                          cudaMemcpyDeviceToDevice, stream),
          "Append MOSS ref_kv V");
    }
    gpu::flash_attention_d128_bf16(
        ws.q_buf, ws.k_buf, ws.v_buf, nullptr, ws.attn_out.data(), attn_ws, 1,
        total_tokens, kv_tokens, cfg_.num_heads, cfg_.num_heads,
        gpu::GateMode::NONE, /*causal=*/false, /*prequantized_kv=*/false,
        stream);
    gpu::convrot256_quant_rows_i8(stream, ws.attn_out.data(), ws.act_i8.data(),
                                  ws.act_scales.data(), total_tokens, D,
                                  padded_tokens);
    gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                        blk.o.weight.data(), blk.o.scale.data(), nullptr,
                        ws.joint.data(), gate1, ws.joint.data(), total_tokens,
                        D, D);

    // SiTU FFN sub-block
    gpu::fused_rmsnorm_adaln_convrot256_quant_i8(
        stream, ws.joint.data(), blk.norm2.data(), scale2, shift2,
        ws.act_i8.data(), ws.act_scales.data(), total_tokens, D, cfg_.norm_eps,
        padded_tokens);
    gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                        blk.ffn_up_gate.weight.data(),
                        blk.ffn_up_gate.scale.data(), nullptr, nullptr, nullptr,
                        ws.up_gate_buf, total_tokens, 2 * F, D);
    gpu::fused_situ_convrot256_quant_i8(stream, ws.up_gate_buf,
                                        ws.act_i8.data(), ws.act_scales.data(),
                                        total_tokens, F, padded_tokens);
    gpu::int8_gemm_bf16(stream, ws.act_i8.data(), ws.act_scales.data(),
                        blk.ffn_down.weight.data(), blk.ffn_down.scale.data(),
                        nullptr, ws.joint.data(), gate2, ws.joint.data(),
                        total_tokens, D, F);
  }

  // 4. Final video head (image tokens 0..img_tokens-1 only).
  gpu::rmsnorm_modulate_bf16(stream, ws.joint.data(), final_norm_w_.data(),
                             head_scale, head_shift, ws.attn_out.data(),
                             img_tokens, D, cfg_.norm_eps);
  gpu::bf16_linear(blas, stream, ws.attn_out.data(), final_linear_w_.data(),
                   nullptr, ws.lat_io.data(), img_tokens, D,
                   cfg_.latent_channels);
  gpu::nhwc_bf16_to_nchw_f32(stream, ws.lat_io.data(), velocity_out_f32,
                             cfg_.latent_channels, cond.lat_h, cond.lat_w);
}

} // namespace mdit::models
