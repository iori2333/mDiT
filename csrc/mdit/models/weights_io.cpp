#include "models/weights_io.hpp"
#include "cuda/runtime.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mdit::models {
namespace {

TensorDType parse_dtype(const std::string &s) {
  if (s == "BF16") return TensorDType::BF16;
  if (s == "F16") return TensorDType::F16;
  if (s == "F32") return TensorDType::F32;
  if (s == "F64") return TensorDType::F64;
  if (s == "U8") return TensorDType::U8;
  if (s == "I8") return TensorDType::I8;
  if (s == "I32") return TensorDType::I32;
  if (s == "I64") return TensorDType::I64;
  if (s == "F8_E4M3") return TensorDType::F8_E4M3;
  if (s == "F8_E5M2") return TensorDType::F8_E5M2;
  return TensorDType::UNKNOWN;
}

// Minimal fast JSON reader specialized for SafeTensors headers.
class JsonCursor {
public:
  JsonCursor(const char *data, std::size_t len) : p_(data), end_(data + len) {}

  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
      ++p_;
    }
  }

  char peek() {
    skip_ws();
    return (p_ < end_) ? *p_ : '\0';
  }

  void expect(char c) {
    skip_ws();
    if (p_ >= end_ || *p_ != c) {
      throw std::runtime_error(std::string("SafeTensors JSON expected '") + c + "'");
    }
    ++p_;
  }

  std::string read_string() {
    expect('"');
    std::string out;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) {
          throw std::runtime_error("SafeTensors JSON truncated escape");
        }
        switch (*p_) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          // Skip \uXXXX escape (only appears in __metadata__ strings).
          if (end_ - p_ >= 5) {
            p_ += 4;
          }
          out.push_back('?');
          break;
        }
        default: out.push_back(*p_); break;
        }
        ++p_;
      } else {
        out.push_back(*p_++);
      }
    }
    expect('"');
    return out;
  }

  std::int64_t read_int() {
    skip_ws();
    bool neg = false;
    if (p_ < end_ && *p_ == '-') {
      neg = true;
      ++p_;
    }
    if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) {
      throw std::runtime_error("SafeTensors JSON expected integer");
    }
    std::int64_t val = 0;
    while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) {
      val = val * 10 + (*p_ - '0');
      ++p_;
    }
    return neg ? -val : val;
  }

  void skip_value() {
    const char c = peek();
    if (c == '"') {
      (void)read_string();
    } else if (c == '{') {
      ++p_;
      if (peek() == '}') {
        ++p_;
        return;
      }
      while (true) {
        (void)read_string();
        expect(':');
        skip_value();
        if (peek() == ',') {
          ++p_;
        } else {
          break;
        }
      }
      expect('}');
    } else if (c == '[') {
      ++p_;
      if (peek() == ']') {
        ++p_;
        return;
      }
      while (true) {
        skip_value();
        if (peek() == ',') {
          ++p_;
        } else {
          break;
        }
      }
      expect(']');
    } else {
      while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
             *p_ != ' ' && *p_ != '\t' && *p_ != '\r' && *p_ != '\n') {
        ++p_;
      }
    }
  }

private:
  const char *p_;
  const char *end_;
};

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string &s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(),
                                    static_cast<int>(s.size()), nullptr, 0);
  std::wstring out(static_cast<std::size_t>(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                      out.data(), n);
  return out;
}
#endif

template <typename T>
void ensure_buf(gpu::DeviceBuffer<T> &buf, DeviceId dev, std::size_t count) {
  if (buf.size() < count) {
    buf = gpu::DeviceBuffer<T>(dev, count);
  }
}

std::uint16_t float_to_bf16_bits(float v) {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

float f16_bits_to_float(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  std::uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000U | (mant << 13);
  } else {
    f = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0F;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

float bf16_bits_to_float(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float out = 0.0F;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

bool ends_with(const std::string &s, const std::string &suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string &s, const std::string &prefix) {
  return s.size() >= prefix.size() &&
         s.compare(0, prefix.size(), prefix) == 0;
}

void replace_once(std::string &s, const std::string &from,
                  const std::string &to) {
  const std::size_t pos = s.find(from);
  if (pos != std::string::npos) {
    s.replace(pos, from.size(), to);
  }
}

void ensure_pinned(gpu::PinnedBuffer<std::byte> &buf, std::size_t nbytes) {
  if (buf.size() < nbytes) {
    buf = gpu::PinnedBuffer<std::byte>(nbytes);
  }
}

void wait_pinned_dma(WeightLoadScratch &scratch) {
  if (scratch.pinned_dma_done) {
    scratch.pinned_dma_done->synchronize();
  }
}

void mark_pinned_dma(DeviceId dev, cudaStream_t stream,
                     WeightLoadScratch &scratch) {
  if (!scratch.pinned_dma_done) {
    scratch.pinned_dma_done = std::make_unique<gpu::Event>(dev);
  }
  scratch.pinned_dma_done->record(stream);
}

// Fast PCIe DMA H2D upload via reusable pinned staging buffer with Event-only
// synchronization (overlaps CPU memcpy with GPU dequant/LoRA/requant kernels!).
void upload_via_pinned(DeviceId dev, cudaStream_t stream, void *dst_dev,
                       const void *src_host, std::size_t nbytes,
                       WeightLoadScratch &scratch) {
  constexpr std::size_t CHUNK = 64ULL * 1024ULL * 1024ULL;
  const std::size_t stage_cap = std::min(nbytes, CHUNK);
  wait_pinned_dma(scratch);
  ensure_pinned(scratch.pinned_h2d, stage_cap);
  auto *dst = static_cast<std::byte *>(dst_dev);
  const auto *src = static_cast<const std::byte *>(src_host);
  std::size_t off = 0;
  while (off < nbytes) {
    if (off > 0) {
      wait_pinned_dma(scratch);
    }
    const std::size_t cur = std::min(nbytes - off, stage_cap);
    std::memcpy(scratch.pinned_h2d.data(), src + off, cur);
    gpu::check_cuda(cudaMemcpyAsync(dst + off, scratch.pinned_h2d.data(), cur,
                                    cudaMemcpyHostToDevice, stream),
                    "Pinned H2D chunk copy");
    mark_pinned_dma(dev, stream, scratch);
    off += cur;
  }
}

void apply_lora_entries_to_f32(DeviceId dev, cublasHandle_t blas,
                               cudaStream_t stream, float *d_weight_f32,
                               int out_features, int in_features,
                               const std::vector<LoraEntry> &entries,
                               WeightLoadScratch &scratch) {
  std::size_t total_bytes = 0;
  for (const LoraEntry &e : entries) {
    const std::size_t ab = e.file->data(e.a_key).size();
    const std::size_t bb = e.file->data(e.b_key).size();
    total_bytes += ((ab + 15U) & ~15U) + ((bb + 15U) & ~15U);
  }
  ensure_buf(scratch.lora_buf, dev, total_bytes);
  wait_pinned_dma(scratch);
  ensure_pinned(scratch.pinned_h2d, total_bytes);
  std::vector<gpu::LoraDevicePatch> patches;
  patches.reserve(entries.size());
  std::size_t offset = 0;
  for (const LoraEntry &e : entries) {
    const auto a_span = e.file->data(e.a_key);
    const auto b_span = e.file->data(e.b_key);
    const std::size_t a_off = offset;
    std::memcpy(scratch.pinned_h2d.data() + a_off, a_span.data(), a_span.size());
    offset += (a_span.size() + 15U) & ~15U;
    const std::size_t b_off = offset;
    std::memcpy(scratch.pinned_h2d.data() + b_off, b_span.data(), b_span.size());
    offset += (b_span.size() + 15U) & ~15U;
    patches.push_back(gpu::LoraDevicePatch{scratch.lora_buf.data() + a_off,
                                           scratch.lora_buf.data() + b_off,
                                           e.dtype, e.rank, e.scale});
  }
  gpu::check_cuda(cudaMemcpyAsync(scratch.lora_buf.data(),
                                  scratch.pinned_h2d.data(), total_bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "Batched pinned H2D LoRA tensors");
  mark_pinned_dma(dev, stream, scratch);
  gpu::accumulate_loras_into_f32(blas, stream, d_weight_f32, patches,
                                 out_features, in_features);
}

} // namespace

// ============================================================================
// SafeTensorsFile
// ============================================================================

SafeTensorsFile::SafeTensorsFile(const std::string &path) : path_(path) {
#ifdef _WIN32
  const std::wstring wpath = utf8_to_wide(path);
  HANDLE fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (fh == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("Failed to open SafeTensors file: " + path);
  }
  LARGE_INTEGER fsz{};
  if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 8) {
    CloseHandle(fh);
    throw std::runtime_error("Invalid SafeTensors file size: " + path);
  }
  file_size_ = static_cast<std::size_t>(fsz.QuadPart);
  HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mh == nullptr) {
    CloseHandle(fh);
    throw std::runtime_error("CreateFileMappingW failed for: " + path);
  }
  void *view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    CloseHandle(mh);
    CloseHandle(fh);
    throw std::runtime_error("MapViewOfFile failed for: " + path);
  }
  file_handle_ = fh;
  map_handle_ = mh;
  mapped_ = static_cast<const std::byte *>(view);
#else
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open SafeTensors file: " + path);
  }
  struct stat st{};
  if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("Invalid SafeTensors file size: " + path);
  }
  file_size_ = static_cast<std::size_t>(st.st_size);
  void *view = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (view == MAP_FAILED) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("mmap failed for: " + path);
  }
  mapped_ = static_cast<const std::byte *>(view);
#endif

  std::uint64_t header_len = 0;
  std::memcpy(&header_len, mapped_, sizeof(header_len));
  if (header_len + 8U > file_size_) {
    close();
    throw std::runtime_error("Corrupt SafeTensors header length in: " + path);
  }
  data_base_ = 8U + static_cast<std::size_t>(header_len);
  parse_header(reinterpret_cast<const char *>(mapped_ + 8U),
               static_cast<std::size_t>(header_len));
}

SafeTensorsFile::~SafeTensorsFile() { close(); }

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile &&other) noexcept
    : path_(std::move(other.path_)), mapped_(other.mapped_),
      file_size_(other.file_size_), data_base_(other.data_base_),
#ifdef _WIN32
      file_handle_(other.file_handle_), map_handle_(other.map_handle_),
#else
      fd_(other.fd_),
#endif
      tensors_(std::move(other.tensors_)) {
  other.mapped_ = nullptr;
  other.file_size_ = 0;
  other.data_base_ = 0;
#ifdef _WIN32
  other.file_handle_ = nullptr;
  other.map_handle_ = nullptr;
#else
  other.fd_ = -1;
#endif
}

SafeTensorsFile &SafeTensorsFile::operator=(SafeTensorsFile &&other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    mapped_ = other.mapped_;
    file_size_ = other.file_size_;
    data_base_ = other.data_base_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    map_handle_ = other.map_handle_;
    other.file_handle_ = nullptr;
    other.map_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    tensors_ = std::move(other.tensors_);
    other.mapped_ = nullptr;
    other.file_size_ = 0;
    other.data_base_ = 0;
  }
  return *this;
}

void SafeTensorsFile::close() noexcept {
#ifdef _WIN32
  if (mapped_ != nullptr) {
    UnmapViewOfFile(mapped_);
    mapped_ = nullptr;
  }
  if (map_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (mapped_ != nullptr) {
    ::munmap(const_cast<std::byte *>(mapped_), file_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
#endif
}

void SafeTensorsFile::parse_header(const char *json, std::size_t len) {
  JsonCursor cur(json, len);
  cur.expect('{');
  if (cur.peek() == '}') {
    return;
  }
  while (true) {
    std::string key = cur.read_string();
    cur.expect(':');
    if (key == "__metadata__") {
      cur.skip_value();
    } else {
      TensorMeta tm;
      cur.expect('{');
      while (true) {
        std::string field = cur.read_string();
        cur.expect(':');
        if (field == "dtype") {
          tm.dtype = parse_dtype(cur.read_string());
        } else if (field == "shape") {
          cur.expect('[');
          if (cur.peek() != ']') {
            while (true) {
              tm.shape.push_back(cur.read_int());
              if (cur.peek() == ',') {
                cur.expect(',');
              } else {
                break;
              }
            }
          }
          cur.expect(']');
        } else if (field == "data_offsets") {
          cur.expect('[');
          const std::size_t begin = static_cast<std::size_t>(cur.read_int());
          cur.expect(',');
          const std::size_t end = static_cast<std::size_t>(cur.read_int());
          cur.expect(']');
          if (end < begin || data_base_ + end > file_size_) {
            throw std::runtime_error("Out-of-bounds tensor offsets for " + key +
                                     " in " + path_);
          }
          tm.data_offset = begin;
          tm.nbytes = end - begin;
        } else {
          cur.skip_value();
        }
        if (cur.peek() == ',') {
          cur.expect(',');
        } else {
          break;
        }
      }
      cur.expect('}');
      tensors_.emplace(std::move(key), std::move(tm));
    }
    if (cur.peek() == ',') {
      cur.expect(',');
    } else {
      break;
    }
  }
  cur.expect('}');
}

bool SafeTensorsFile::has(const std::string &name) const {
  return tensors_.find(name) != tensors_.end();
}

const TensorMeta &SafeTensorsFile::meta(const std::string &name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    throw std::runtime_error("Missing tensor '" + name + "' in " + path_);
  }
  return it->second;
}

std::span<const std::byte> SafeTensorsFile::data(const std::string &name) const {
  const TensorMeta &tm = meta(name);
  return {mapped_ + data_base_ + tm.data_offset, tm.nbytes};
}

std::vector<std::string> SafeTensorsFile::keys() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto &kv : tensors_) {
    out.push_back(kv.first);
  }
  return out;
}

float SafeTensorsFile::read_scalar_f32(const std::string &name) const {
  const TensorMeta &tm = meta(name);
  const auto bytes = data(name);
  if (tm.dtype == TensorDType::F32 && bytes.size() >= 4) {
    float v = 0.0F;
    std::memcpy(&v, bytes.data(), sizeof(v));
    return v;
  }
  if (tm.dtype == TensorDType::BF16 && bytes.size() >= 2) {
    std::uint16_t b = 0;
    std::memcpy(&b, bytes.data(), sizeof(b));
    return bf16_bits_to_float(b);
  }
  if (tm.dtype == TensorDType::F16 && bytes.size() >= 2) {
    std::uint16_t h = 0;
    std::memcpy(&h, bytes.data(), sizeof(h));
    return f16_bits_to_float(h);
  }
  if (tm.dtype == TensorDType::F64 && bytes.size() >= 8) {
    double d = 0.0;
    std::memcpy(&d, bytes.data(), sizeof(d));
    return static_cast<float>(d);
  }
  throw std::runtime_error("Unsupported scalar dtype for tensor " + name);
}

// ============================================================================
// LoraIndex
// ============================================================================

std::string LoraIndex::normalize_krea2_key(const std::string &raw_base) {
  std::string k = raw_base;
  if (starts_with(k, "diffusion_model.")) {
    k.erase(0, std::strlen("diffusion_model."));
  } else if (starts_with(k, "transformer.")) {
    k.erase(0, std::strlen("transformer."));
  }

  // Exact mapping matching ComfyUI comfy/utils.py:krea2_to_diffusers.
  if (k == "img_in") return "first";
  if (k == "time_embed.linear_1") return "tmlp.0";
  if (k == "time_embed.linear_2") return "tmlp.2";
  if (k == "time_mod_proj") return "tproj.1";
  if (k == "txt_in.linear_1") return "txtmlp.1";
  if (k == "txt_in.linear_2") return "txtmlp.3";
  if (k == "text_fusion.projector") return "txtfusion.projector";
  if (k == "final_layer.linear") return "last.linear";

  if (starts_with(k, "transformer_blocks.")) {
    replace_once(k, "transformer_blocks.", "blocks.");
  } else if (starts_with(k, "text_fusion.layerwise_blocks.")) {
    replace_once(k, "text_fusion.layerwise_blocks.",
                 "txtfusion.layerwise_blocks.");
  } else if (starts_with(k, "text_fusion.refiner_blocks.")) {
    replace_once(k, "text_fusion.refiner_blocks.", "txtfusion.refiner_blocks.");
  }

  if (ends_with(k, ".attn.to_q")) {
    k.replace(k.size() - 10, 10, ".attn.wq");
  } else if (ends_with(k, ".attn.to_k")) {
    k.replace(k.size() - 10, 10, ".attn.wk");
  } else if (ends_with(k, ".attn.to_v")) {
    k.replace(k.size() - 10, 10, ".attn.wv");
  } else if (ends_with(k, ".attn.to_gate")) {
    k.replace(k.size() - 13, 13, ".attn.gate");
  } else if (ends_with(k, ".attn.to_out.0")) {
    k.replace(k.size() - 14, 14, ".attn.wo");
  } else if (ends_with(k, ".attn.to_out")) {
    k.replace(k.size() - 12, 12, ".attn.wo");
  } else if (ends_with(k, ".ff.gate")) {
    k.replace(k.size() - 8, 8, ".mlp.gate");
  } else if (ends_with(k, ".ff.up")) {
    k.replace(k.size() - 6, 6, ".mlp.up");
  } else if (ends_with(k, ".ff.down")) {
    k.replace(k.size() - 8, 8, ".mlp.down");
  }
  return k;
}

LoraIndex::LoraIndex(const std::vector<LoraSpec> &specs) {
  for (const LoraSpec &spec : specs) {
    if (spec.strength == 0.0F) {
      continue;
    }
    auto st = std::make_unique<SafeTensorsFile>(spec.path);
    const SafeTensorsFile *st_ptr = st.get();
    const auto all_keys = st->keys();
    for (const std::string &k : all_keys) {
      std::string raw_base;
      std::string b_key;
      if (ends_with(k, ".lora_A.weight")) {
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
      const TensorMeta &am = st->meta(k);
      const TensorMeta &bm = st->meta(b_key);
      if (am.shape.size() != 2 || bm.shape.size() != 2 ||
          am.shape[0] != bm.shape[1]) {
        throw std::runtime_error("Mismatched LoRA shapes for " + k + " in " +
                                 spec.path);
      }
      if (am.dtype != bm.dtype) {
        throw std::runtime_error("Mismatched LoRA dtypes for " + k + " in " +
                                 spec.path);
      }
      WeightDType ldt;
      if (am.dtype == TensorDType::F16) {
        ldt = WeightDType::F16;
      } else if (am.dtype == TensorDType::BF16) {
        ldt = WeightDType::BF16;
      } else if (am.dtype == TensorDType::F32) {
        ldt = WeightDType::F32;
      } else {
        throw std::runtime_error("Unsupported LoRA dtype for " + k + " in " +
                                 spec.path);
      }

      const int rank = static_cast<int>(am.shape[0]);
      float scale = spec.strength;
      const std::string alpha_key = raw_base + ".alpha";
      if (st->has(alpha_key)) {
        const float alpha = st->read_scalar_f32(alpha_key);
        scale *= alpha / static_cast<float>(rank);
      }

      const std::string canonical = normalize_krea2_key(raw_base);
      entries_[canonical].push_back(
          LoraEntry{st_ptr, k, b_key, ldt, rank, scale});
    }
    files_.push_back(std::move(st));
  }
}

const std::vector<LoraEntry> *
LoraIndex::find(const std::string &canonical_key) const {
  auto it = entries_.find(canonical_key);
  return (it == entries_.end()) ? nullptr : &it->second;
}

// ============================================================================
// GPU Weight Loaders
// ============================================================================

gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_tensor(DeviceId dev, cudaStream_t stream, const SafeTensorsFile &st,
                 const std::string &key) {
  const TensorMeta &tm = st.meta(key);
  const auto bytes = st.data(key);
  std::size_t elems = 1;
  for (std::int64_t d : tm.shape) {
    elems *= static_cast<std::size_t>(d);
  }
  gpu::DeviceBuffer<__nv_bfloat16> out(dev, elems);
  if (tm.dtype == TensorDType::BF16) {
    gpu::check_cuda(cudaMemcpyAsync(out.data(), bytes.data(), bytes.size(),
                                    cudaMemcpyHostToDevice, stream),
                    "Upload BF16 tensor " + key);
    return out;
  }
  std::vector<std::uint16_t> host_bf16(elems);
  if (tm.dtype == TensorDType::F32) {
    const auto *src = reinterpret_cast<const float *>(bytes.data());
    for (std::size_t i = 0; i < elems; ++i) {
      host_bf16[i] = float_to_bf16_bits(src[i]);
    }
  } else if (tm.dtype == TensorDType::F16) {
    const auto *src = reinterpret_cast<const std::uint16_t *>(bytes.data());
    for (std::size_t i = 0; i < elems; ++i) {
      host_bf16[i] = float_to_bf16_bits(f16_bits_to_float(src[i]));
    }
  } else {
    throw std::runtime_error("Unsupported dtype for BF16 load: " + key);
  }
  gpu::check_cuda(cudaMemcpyAsync(out.data(), host_bf16.data(),
                                  host_bf16.size() * sizeof(std::uint16_t),
                                  cudaMemcpyHostToDevice, stream),
                  "Upload converted BF16 tensor " + key);
  gpu::check_cuda(cudaStreamSynchronize(stream),
                  "Sync host temp BF16 upload " + key);
  return out;
}

gpu::DeviceBuffer<__nv_bfloat16>
load_bf16_linear_with_loras(DeviceId dev, cublasHandle_t blas,
                            cudaStream_t stream, const SafeTensorsFile &st,
                            const std::string &base_key,
                            const LoraIndex *loras,
                            WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  auto w_bf16 = load_bf16_tensor(dev, stream, st, wkey);
  const auto *entries = (loras != nullptr) ? loras->find(base_key) : nullptr;
  if (entries == nullptr || entries->empty()) {
    return w_bf16;
  }
  const TensorMeta &tm = st.meta(wkey);
  const int out_f = static_cast<int>(tm.shape[0]);
  const int in_f = static_cast<int>(tm.shape[1]);
  const std::size_t elems =
      static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
  ensure_buf(scratch.f32_w, dev, elems);
  gpu::cast_bf16_to_f32(stream, w_bf16.data(), scratch.f32_w.data(), elems);
  apply_lora_entries_to_f32(dev, blas, stream, scratch.f32_w.data(), out_f,
                            in_f, *entries, scratch);
  gpu::cast_f32_to_bf16(stream, scratch.f32_w.data(), w_bf16.data(), elems);
  return w_bf16;
}

gpu::Nvfp4PreparedWeight
load_nvfp4_linear(DeviceId dev, cublasHandle_t blas, cudaStream_t stream,
                  const SafeTensorsFile &st, const std::string &base_key,
                  const LoraIndex *loras, gpu::Nvfp4ActMode act_mode,
                  WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  const std::string skey = base_key + ".weight_scale";
  const std::string s2key = base_key + ".weight_scale_2";

  const TensorMeta &wm = st.meta(wkey);
  if (wm.dtype != TensorDType::U8 || wm.shape.size() != 2) {
    throw std::runtime_error("Expected U8 2D NVFP4 weight for " + wkey);
  }
  const int out_f = static_cast<int>(wm.shape[0]);
  const int in_f = static_cast<int>(wm.shape[1]) * 2;
  const float scale_2 = st.read_scalar_f32(s2key);

  const auto w_span = st.data(wkey);
  const auto s_span = st.data(skey);
  const std::size_t linear_scale_bytes =
      static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f / 16);

  gpu::DeviceBuffer<std::uint8_t> packed_buf(dev, w_span.size());
  gpu::DeviceBuffer<std::uint8_t> scales_buf(dev, linear_scale_bytes);
  ensure_buf(scratch.u8_tmp, dev, s_span.size());

  upload_via_pinned(dev, stream, packed_buf.data(), w_span.data(),
                    w_span.size(), scratch);
  // ComfyUI comfy_kitchen stores NVFP4 with hi_first=True; convert to SM120 lo_first.
  gpu::swap_nvfp4_nibbles_inplace(stream, packed_buf.data(), w_span.size());
  upload_via_pinned(dev, stream, scratch.u8_tmp.data(), s_span.data(),
                    s_span.size(), scratch);

  // ComfyUI stores scales in 128x4 blocked layout; unblock to row-major [out, in/16].
  gpu::unblock_comfy_scales_e4m3(stream, scratch.u8_tmp.data(),
                                 scales_buf.data(), out_f, in_f / 16);

  float final_scale_2 = scale_2;
  const auto *entries = (loras != nullptr) ? loras->find(base_key) : nullptr;
  if (entries != nullptr && !entries->empty()) {
    const std::size_t elems =
        static_cast<std::size_t>(out_f) * static_cast<std::size_t>(in_f);
    ensure_buf(scratch.f32_w, dev, elems);
    ensure_buf(scratch.d_scale_2, dev, 1);
    if (scratch.pinned_scale_2.size() < 1) {
      scratch.pinned_scale_2 = gpu::PinnedBuffer<float>(1);
    }
    gpu::dequantize_nvfp4_to_f32(stream, packed_buf.data(), scales_buf.data(),
                                 scale_2, scratch.f32_w.data(), out_f, in_f);
    apply_lora_entries_to_f32(dev, blas, stream, scratch.f32_w.data(), out_f,
                              in_f, *entries, scratch);
    gpu::quantize_f32_to_nvfp4(stream, scratch.f32_w.data(), packed_buf.data(),
                               scales_buf.data(), scratch.d_scale_2.data(),
                               out_f, in_f);
    gpu::check_cuda(cudaMemcpyAsync(scratch.pinned_scale_2.data(),
                                    scratch.d_scale_2.data(), sizeof(float),
                                    cudaMemcpyDeviceToHost, stream),
                    "Copy re-quantized scale_2");
    gpu::check_cuda(cudaStreamSynchronize(stream), "Sync re-quantized scale_2");
    final_scale_2 = scratch.pinned_scale_2.data()[0];
  }

  return gpu::prepare_nvfp4_weight(dev, stream, act_mode, packed_buf,
                                   scales_buf, final_scale_2, in_f, out_f);
}

gpu::Nvfp4PreparedWeight
load_nvfp4_concat2_linear(DeviceId dev, cublasHandle_t blas,
                          cudaStream_t stream, const SafeTensorsFile &st,
                          const std::string &base_key0,
                          const std::string &base_key1, const LoraIndex *loras,
                          gpu::Nvfp4ActMode act_mode,
                          WeightLoadScratch &scratch) {
  const TensorMeta &m0 = st.meta(base_key0 + ".weight");
  const TensorMeta &m1 = st.meta(base_key1 + ".weight");
  const int out0 = static_cast<int>(m0.shape[0]);
  const int out1 = static_cast<int>(m1.shape[0]);
  const int in_f = static_cast<int>(m0.shape[1]) * 2;
  if (static_cast<int>(m1.shape[1]) * 2 != in_f) {
    throw std::runtime_error("Concat2 NVFP4 in_features mismatch: " +
                             base_key0 + " vs " + base_key1);
  }
  const int total_out = out0 + out1;
  const std::size_t total_elems =
      static_cast<std::size_t>(total_out) * static_cast<std::size_t>(in_f);
  ensure_buf(scratch.f32_w, dev, total_elems);
  ensure_buf(scratch.d_scale_2, dev, 1);

  const std::size_t total_packed =
      static_cast<std::size_t>(total_out) * static_cast<std::size_t>(in_f / 2);
  const std::size_t total_scales =
      static_cast<std::size_t>(total_out) * static_cast<std::size_t>(in_f / 16);
  gpu::DeviceBuffer<std::uint8_t> packed_buf(dev, total_packed);
  gpu::DeviceBuffer<std::uint8_t> scales_buf(dev, total_scales);

  auto decode_half = [&](const std::string &bkey, int rows, float *dst_f32) {
    const auto w_span = st.data(bkey + ".weight");
    const auto s_span = st.data(bkey + ".weight_scale");
    const float s2 = st.read_scalar_f32(bkey + ".weight_scale_2");
    ensure_buf(scratch.u8_tmp, dev, s_span.size());
    upload_via_pinned(dev, stream, packed_buf.data(), w_span.data(),
                      w_span.size(), scratch);
    gpu::swap_nvfp4_nibbles_inplace(stream, packed_buf.data(), w_span.size());
    upload_via_pinned(dev, stream, scratch.u8_tmp.data(), s_span.data(),
                      s_span.size(), scratch);
    gpu::unblock_comfy_scales_e4m3(stream, scratch.u8_tmp.data(),
                                   scales_buf.data(), rows, in_f / 16);
    gpu::dequantize_nvfp4_to_f32(stream, packed_buf.data(), scales_buf.data(),
                                 s2, dst_f32, rows, in_f);
    if (loras != nullptr) {
      if (const auto *entries = loras->find(bkey);
          entries != nullptr && !entries->empty()) {
        apply_lora_entries_to_f32(dev, blas, stream, dst_f32, rows, in_f,
                                  *entries, scratch);
      }
    }
  };

  decode_half(base_key0, out0, scratch.f32_w.data());
  decode_half(base_key1, out1,
              scratch.f32_w.data() + static_cast<std::size_t>(out0) * in_f);

  if (scratch.pinned_scale_2.size() < 1) {
    scratch.pinned_scale_2 = gpu::PinnedBuffer<float>(1);
  }
  gpu::quantize_f32_to_nvfp4(stream, scratch.f32_w.data(), packed_buf.data(),
                             scales_buf.data(), scratch.d_scale_2.data(),
                             total_out, in_f);
  gpu::check_cuda(cudaMemcpyAsync(scratch.pinned_scale_2.data(),
                                  scratch.d_scale_2.data(), sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Copy joint concat scale_2");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync joint concat scale_2");
  const float joint_scale_2 = scratch.pinned_scale_2.data()[0];

  return gpu::prepare_nvfp4_weight(dev, stream, act_mode, packed_buf,
                                   scales_buf, joint_scale_2, in_f, total_out);
}

namespace {

gpu::Nvfp4PreparedWeight
quantize_dev_f32_to_nvfp4(DeviceId dev, cudaStream_t stream,
                          const float *d_src_f32, int rows, int cols,
                          gpu::Nvfp4ActMode mode, WeightLoadScratch &scratch) {
  ensure_buf(scratch.d_scale_2, dev, 1);
  if (scratch.pinned_scale_2.size() < 1) {
    scratch.pinned_scale_2 = gpu::PinnedBuffer<float>(1);
  }
  gpu::DeviceBuffer<std::uint8_t> packed(
      dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2));
  gpu::DeviceBuffer<std::uint8_t> scales(
      dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16));
  gpu::quantize_f32_to_nvfp4(stream, d_src_f32, packed.data(), scales.data(),
                             scratch.d_scale_2.data(), rows, cols);
  gpu::check_cuda(cudaMemcpyAsync(scratch.pinned_scale_2.data(),
                                  scratch.d_scale_2.data(), sizeof(float),
                                  cudaMemcpyDeviceToHost, stream),
                  "Copy LoRA NVFP4 scale_2");
  gpu::check_cuda(cudaStreamSynchronize(stream), "Sync LoRA NVFP4 scale_2");
  const float s2 = scratch.pinned_scale_2.data()[0];

  return gpu::prepare_nvfp4_weight(dev, stream, mode, packed, scales, s2, cols,
                                   rows);
}

template <std::size_t N>
Nvfp4LoraGroup<N>
load_nvfp4_lora_group_impl(DeviceId dev, cudaStream_t stream,
                           const std::array<std::string, N> &base_keys,
                           int in_features,
                           const std::array<int, N> &out_features,
                           const std::array<gpu::Nvfp4ActMode, N> &b_modes,
                           const LoraIndex *loras, WeightLoadScratch &scratch) {
  Nvfp4LoraGroup<N> grp;
  if (loras == nullptr) {
    return grp;
  }

  std::array<const std::vector<LoraEntry> *, N> entry_lists{};
  int max_rank = 0;
  for (std::size_t t = 0; t < N; ++t) {
    entry_lists[t] = loras->find(base_keys[t]);
    if (entry_lists[t] == nullptr || entry_lists[t]->empty()) {
      continue;
    }
    int sum_r = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      sum_r += ((e.rank + 15) / 16) * 16;
    }
    max_rank = std::max(max_rank, sum_r);
  }
  if (max_rank == 0) {
    return grp;
  }

  // Align padded_rank to 128 so both W4A4 (BK=128) and W4A8 (BK=64) fused
  // LoRA-B kernels always hit their fastest full-tile paths!
  const int padded_rank = ((max_rank + 127) / 128) * 128;
  grp.padded_rank = padded_rank;

  const std::size_t a_elems = static_cast<std::size_t>(N) *
                              static_cast<std::size_t>(padded_rank) *
                              static_cast<std::size_t>(in_features);
  ensure_buf(scratch.f32_lora_a, dev, a_elems);
  ensure_buf(scratch.d_sum_sq, dev, 1);
  gpu::check_cuda(
      cudaMemsetAsync(scratch.f32_lora_a.data(), 0, a_elems * sizeof(float),
                      stream),
      "Zero GPU LoRA A fused buffer");

  for (std::size_t t = 0; t < N; ++t) {
    if (entry_lists[t] == nullptr || entry_lists[t]->empty()) {
      grp.active[t] = false;
      continue;
    }
    grp.active[t] = true;
    const int out_f = out_features[t];
    const std::size_t b_elems =
        static_cast<std::size_t>(out_f) * static_cast<std::size_t>(padded_rank);
    ensure_buf(scratch.f32_w, dev, b_elems);
    gpu::check_cuda(
        cudaMemsetAsync(scratch.f32_w.data(), 0, b_elems * sizeof(float),
                        stream),
        "Zero GPU LoRA B buffer");

    // Batch-upload all LoRA raw A/B tensors for target t in one pinned H2D DMA!
    std::size_t total_raw_bytes = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      const TensorMeta &am = e.file->meta(e.a_key);
      const TensorMeta &bm = e.file->meta(e.b_key);
      if (am.shape[1] != in_features || bm.shape[0] != out_f) {
        throw std::runtime_error("LoRA shape mismatch for " + base_keys[t]);
      }
      const std::size_t ab = e.file->data(e.a_key).size();
      const std::size_t bb = e.file->data(e.b_key).size();
      total_raw_bytes += ((ab + 15U) & ~15U) + ((bb + 15U) & ~15U);
    }
    ensure_buf(scratch.lora_buf, dev, total_raw_bytes);
    wait_pinned_dma(scratch);
    ensure_pinned(scratch.pinned_h2d, total_raw_bytes);

    struct SliceRef {
      std::size_t a_off;
      std::size_t b_off;
      WeightDType dtype;
      int rank;
      float scale;
    };
    std::vector<SliceRef> refs;
    refs.reserve(entry_lists[t]->size());
    std::size_t off = 0;
    for (const LoraEntry &e : *entry_lists[t]) {
      const auto a_span = e.file->data(e.a_key);
      const auto b_span = e.file->data(e.b_key);
      const std::size_t a_off = off;
      std::memcpy(scratch.pinned_h2d.data() + a_off, a_span.data(),
                  a_span.size());
      off += (a_span.size() + 15U) & ~15U;
      const std::size_t b_off = off;
      std::memcpy(scratch.pinned_h2d.data() + b_off, b_span.data(),
                  b_span.size());
      off += (b_span.size() + 15U) & ~15U;
      refs.push_back(SliceRef{a_off, b_off, e.dtype, e.rank, e.scale});
    }
    gpu::check_cuda(cudaMemcpyAsync(scratch.lora_buf.data(),
                                    scratch.pinned_h2d.data(), total_raw_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "Batched pinned H2D raw LoRA tensors");
    mark_pinned_dma(dev, stream, scratch);

    int r_off = 0;
    for (const SliceRef &ref : refs) {
      gpu::scatter_balanced_lora_gpu(
          stream, ref.dtype, scratch.lora_buf.data() + ref.a_off,
          scratch.lora_buf.data() + ref.b_off, scratch.f32_lora_a.data(),
          scratch.f32_w.data(), scratch.d_sum_sq.data(), ref.rank, in_features,
          out_f, static_cast<int>(t) * padded_rank + r_off, r_off, padded_rank,
          ref.scale);
      r_off += ((ref.rank + 15) / 16) * 16;
    }

    grp.b[t] = quantize_dev_f32_to_nvfp4(dev, stream, scratch.f32_w.data(),
                                         out_f, padded_rank, b_modes[t],
                                         scratch);
  }

  grp.a_fused = quantize_dev_f32_to_nvfp4(
      dev, stream, scratch.f32_lora_a.data(),
      static_cast<int>(N) * padded_rank, in_features, gpu::Nvfp4ActMode::W4A8,
      scratch);
  return grp;
}

} // namespace

Nvfp4LoraLayer load_nvfp4_lora_layer(DeviceId dev, cudaStream_t stream,
                                     const std::string &base_key,
                                     int in_features, int out_features,
                                     gpu::Nvfp4ActMode b_mode,
                                     const LoraIndex *loras,
                                     WeightLoadScratch &scratch) {
  auto grp = load_nvfp4_lora_group_impl<1>(dev, stream, {base_key}, in_features,
                                           {out_features}, {b_mode}, loras,
                                           scratch);
  Nvfp4LoraLayer out;
  out.padded_rank = grp.padded_rank;
  out.a = std::move(grp.a_fused);
  out.b = std::move(grp.b[0]);
  return out;
}

Nvfp4LoraGroup<2>
load_nvfp4_lora_group2(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 2> &base_keys,
                       int in_features, const std::array<int, 2> &out_features,
                       const std::array<gpu::Nvfp4ActMode, 2> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch) {
  return load_nvfp4_lora_group_impl<2>(dev, stream, base_keys, in_features,
                                       out_features, b_modes, loras, scratch);
}

Nvfp4LoraGroup<4>
load_nvfp4_lora_group4(DeviceId dev, cudaStream_t stream,
                       const std::array<std::string, 4> &base_keys,
                       int in_features, const std::array<int, 4> &out_features,
                       const std::array<gpu::Nvfp4ActMode, 4> &b_modes,
                       const LoraIndex *loras, WeightLoadScratch &scratch) {
  return load_nvfp4_lora_group_impl<4>(dev, stream, base_keys, in_features,
                                       out_features, b_modes, loras, scratch);
}

Fp8LinearWeight load_fp8_linear(DeviceId dev, cudaStream_t stream,
                                const SafeTensorsFile &st,
                                const std::string &base_key,
                                WeightLoadScratch &scratch) {
  const std::string wkey = base_key + ".weight";
  const std::string skey = base_key + ".weight_scale";
  const TensorMeta &tm = st.meta(wkey);
  if (tm.dtype != TensorDType::F8_E4M3 || tm.shape.size() != 2) {
    throw std::runtime_error("Expected 2D F8_E4M3 weight for " + wkey);
  }
  const auto span = st.data(wkey);
  Fp8LinearWeight out;
  out.weight = gpu::DeviceBuffer<std::uint8_t>(dev, span.size());
  upload_via_pinned(dev, stream, out.weight.data(), span.data(), span.size(),
                    scratch);
  out.scale = st.has(skey) ? st.read_scalar_f32(skey) : 1.0F;
  return out;
}

} // namespace mdit::models
