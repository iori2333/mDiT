#include "cuda/attention.hpp"
#include "cuda/quant/int8_convrot.hpp"
#include "cuda/runtime.hpp"
#include "models/qwen21/session.hpp"
#include "models/weights_io.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <unordered_set>
namespace mdit::models::qwen21 {
using B = __nv_bfloat16;
using std::string;
using std::to_string;
using std::vector;
void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
void blas(cublasStatus_t e) {
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS " + to_string(int(e)));
}
void require(bool ok, string msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
struct Buffer {
  std::shared_ptr<void> owner;
  void *p = nullptr;
  Buffer() = default;
  explicit Buffer(size_t bytes) {
    check(cudaMallocAsync(&p, bytes, 0));
    owner = {p, [](void *q) { cudaFreeAsync(q, 0); }};
  }
  template <class T> T *as() const { return static_cast<T *>(p); }
};
struct Mat : Buffer {
  int n = 0, d = 0;
  Mat() = default;
  Mat(int r, int c) : Buffer(size_t(r) * c * 2), n(r), d(c) {}
  B *b() const { return as<B>(); }
  Mat view(int i, int rows, int cols) const {
    require(i >= 0 && rows >= 0 && cols > 0 &&
                size_t(i) + size_t(rows) * cols <= size_t(n) * d,
            "bad matrix view");
    Mat a = *this;
    a.p = b() + i;
    a.n = rows;
    a.d = cols;
    return a;
  }
  Mat rows(int i, int r) const { return view(i * d, r, d); }
};
void copy(Mat dst, Mat src) {
  require(dst.n == src.n && dst.d == src.d, "copy shape");
  check(cudaMemcpyAsync(dst.p, src.p, size_t(src.n) * src.d * 2,
                        cudaMemcpyDeviceToDevice));
}
Mat cat(Mat a, Mat b) {
  if (!a.n)
    return b;
  if (!b.n)
    return a;
  Mat z(a.n + b.n, a.d);
  copy(z.rows(0, a.n), a);
  copy(z.rows(a.n, b.n), b);
  return z;
}
Mat cols(Mat a, int j, int d) {
  require(j >= 0 && j + d <= a.d, "column range");
  Mat z(a.n, d);
  check(cudaMemcpy2DAsync(z.p, 2 * d, a.b() + j, 2 * a.d, 2 * d, a.n,
                          cudaMemcpyDeviceToDevice));
  return z;
}
Mat upload(const vector<float> &f, int d) {
  vector<B> h(f.size());
  for (size_t i = 0; i < f.size(); i++)
    h[i] = B(f[i]);
  Mat z(int(f.size() / d), d);
  check(cudaMemcpy(z.p, h.data(), 2 * h.size(), cudaMemcpyHostToDevice));
  return z;
}
__device__ float sum(float v) {
  __shared__ float s[8];
  int t = threadIdx.x;
  for (int k = 16; k; k /= 2)
    v += __shfl_down_sync(0xffffffff, v, k);
  if (!(t % 32))
    s[t / 32] = v;
  __syncthreads();
  v = t < 8 ? s[t] : 0;
  for (int k = 16; k; k /= 2)
    v += __shfl_down_sync(0xffffffff, v, k);
  if (!t)
    s[0] = v;
  __syncthreads();
  v = s[0];
  __syncthreads();
  return v;
}
__global__ void normK(const B *x, B *y, int d, const B *w, const B *b, bool ln,
                      float eps, float plus, bool silu) {
  int i = blockIdx.x * d;
  float a = 0, v = 0;
  for (int j = threadIdx.x; j < d; j += 256) {
    float f = x[i + j];
    a += f;
    v += f * f;
  }
  float m = ln ? sum(a) / d : 0;
  float r = rsqrtf(fmaxf(0.f, sum(v) / d - m * m) + eps);
  for (int j = threadIdx.x; j < d; j += 256) {
    float z = (float(x[i + j]) - m) * r * (w ? float(w[j]) + plus : 1.f) +
              (b ? float(b[j]) : 0.f);
    y[i + j] = B(silu ? z / (1.f + expf(-z)) : z);
  }
}
Mat norm(Mat x, Mat w = {}, Mat b = {}, bool ln = false, float eps = 1e-6f,
         float plus = 0, bool silu = false) {
  require((!w.p || w.n * w.d >= x.d) && (!b.p || b.n * b.d >= x.d),
          "normalization weights");
  Mat y(x.n, x.d);
  normK<<<x.n, 256>>>(x.b(), y.b(), x.d, w.b(), b.b(), ln, eps, plus, silu);
  return y;
}
__global__ void eltK(B *y, const B *x, const B *z, const B *g, int n, int d,
                     int op, int stride) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  int j = i / d * stride + i % d;
  float a = x[j];
  if (op == 0)
    a += float(z[i]) * (g ? float(g[i % d]) : 1.f);
  if (op == 1)
    a += float(z[i % d]);
  if (op == 2)
    a = a / (1 + expf(-a)) * (z ? float(z[j]) : 1.f);
  if (op == 3)
    a = .5f * a * (1 + tanhf(.7978845608f * a * (1 + .044715f * a * a)));
  if (op == 4)
    a = tanhf(a);
  if (op == 5)
    a = .5f * a * (1 + erff(.70710678f * a));
  y[i] = B(a);
}
Mat elt(Mat a, int op, Mat b = {}, Mat g = {}, int d = 0) {
  require(!g.p || g.n * g.d >= a.d, "gate size");
  require(op != 1 || b.n * b.d >= a.d, "bias size");
  Mat y(a.n, d ? d : a.d);
  int n = y.n * y.d;
  eltK<<<(n + 255) / 256, 256>>>(y.b(), a.b(), b.b(), g.b(), n, y.d, op, a.d);
  return y;
}
Mat add(Mat a, Mat b, Mat g = {}) {
  require(a.n == b.n && a.d == b.d, "add shape");
  return elt(a, 0, b, g);
}
void gemm(cublasHandle_t h, const B *x, const B *w, B *y, int m, int n, int k) {
  float one = 1, zero = 0;
  blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, w, CUDA_R_16BF,
                    k, x, CUDA_R_16BF, k, &zero, y, CUDA_R_16BF, n,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// Apply residuals to the BF16 projection output so the ConvRot basis and
// quantization scales of the checkpoint never need to be modified.
struct Adapter {
  Mat down, up;
  int offset;
  float scale;
};
__global__ void applyAdapter(B *y, const B *delta, int rows, int d, int cols,
                             int offset, float scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * cols)
    return;
  int j = (i / cols) * d + offset + i % cols;
  y[j] = B(float(y[j]) + scale * float(delta[i]));
}
Mat readAdapter(const models::SafeTensorsFile &f, const string &key) {
  auto &m = f.meta(key);
  auto bytes = f.data(key);
  require(m.shape.size() == 2 && m.shape[0] >= 1 && m.shape[1] >= 1 &&
              m.shape[0] <= 24576 && m.shape[1] <= 24576,
          "Invalid LoRA matrix " + key);
  int n = int(m.shape[0]), k = int(m.shape[1]);
  require(m.dtype == TensorDType::BF16 || m.dtype == TensorDType::F16 ||
              m.dtype == TensorDType::F32,
          "Expected FP16/BF16/FP32 LoRA");
  require(bytes.size() == size_t(n) * k * (m.dtype == TensorDType::F32 ? 4 : 2),
          "Invalid adapter storage");
  Mat a(n, k);
  if (m.dtype == TensorDType::BF16)
    check(cudaMemcpy(a.p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
  else {
    vector<B> data(n * k);
    for (int i = 0; i < n * k; i++) {
      float x;
      if (m.dtype == TensorDType::F32)
        memcpy(&x, bytes.data() + i * 4, 4);
      else {
        uint16_t h;
        memcpy(&h, bytes.data() + i * 2, 2);
        x = f16_bits_to_float(h);
      }
      data[i] = B(x);
    }
    check(
        cudaMemcpy(a.p, data.data(), data.size() * 2, cudaMemcpyHostToDevice));
  }
  return a;
}
struct Weights {
  Buffer heads;
  std::unordered_map<string, vector<Adapter>> adapters;
  void load_adapters(const Job &j, const Progress &progress) {
    for (size_t i = 0; i < j.loras.size(); i++) {
      models::SafeTensorsFile f(j.loras[i]);
      int count = 0, matches = 0;
      std::unordered_set<string> expected;
      const auto format = f.metadata().find("format");
      const bool pdd = (format != f.metadata().end() &&
                        format->second == "qwenimage21_extracted_prefused_v1") ||
                       f.has("proj_out.weight") ||
                       f.has("transformer_blocks.0.attn.norm_k.weight");
      if (pdd) {
        require(j.steps == 4 && j.loras.size() == 1 && j.strengths[i] == 1.f,
                "Fun-Acc PDD requires 4 steps and a single LoRA at strength 1");
        expected = {"img_in", "modulation.1", "norm_out.linear",
                    "time_text_embed.timestep_embedder.linear_1",
                    "time_text_embed.timestep_embedder.linear_2",
                    "txt_in.in_layer", "txt_in.out_layer"};
        auto upload_fixed = [&](const string &key, vector<int64_t> shape) {
          require(f.has(key), "Missing Fun-Acc weight " + key);
          auto &m = f.meta(key);
          size_t bytes = 2;
          for (auto n : shape)
            bytes *= n;
          require(m.dtype == TensorDType::BF16 && m.shape == shape &&
                      f.data(key).size() == bytes,
                  "Invalid Fun-Acc weight " + key);
          Buffer buf(bytes);
          check(cudaMemcpy(buf.p, f.data(key).data(), bytes, cudaMemcpyHostToDevice));
          return buf;
        };
        // Full BF16 replacements are scoped to this job's weights cache.
        auto replace_norm = [&](string key, int size) {
          cache.emplace(key, upload_fixed(key, {size}));
        };
        replace_norm("txt_in.text_norm.weight", 4096);
        for (int layer = 0; layer < 32; ++layer) {
          progress(-1);
          string block = "transformer_blocks." + to_string(layer) + ".";
          for (auto suffix : {"attn.to_q", "attn.to_k", "attn.to_v",
                              "attn.to_out.0", "img_mlp.gate_layer",
                              "img_mlp.proj", "img_mlp.out"})
            expected.insert(block + suffix);
          string name = block + "attn.";
          replace_norm(name + "norm_k.weight", 128);
          replace_norm(name + "norm_q.weight", 128);
        }
        require(f.keys().size() == 2 * expected.size() + 2 * 32 + 2,
                "Unexpected Fun-Acc tensors");
        heads = upload_fixed("proj_out.weight", {4, 64, 4096});
      }
      for (auto &key : f.keys()) {
        if (++count % 32 == 0)
          progress(-1);
        string down, up;
        for (auto &pair : vector<std::pair<string, string>>{
                 {".lora_A.weight", ".lora_B.weight"},
                 {".lora_down.weight", ".lora_up.weight"},
                 {".lora_down", ".lora_up"},
                 {".lora_A", ".lora_B"}})
          if (key.ends_with(pair.first)) {
            down = pair.first;
            up = pair.second;
            break;
          }
        if (down.empty())
          continue;
        string raw = key.substr(0, key.size() - down.size()), name = raw,
               bkey = raw + up;
        for (string prefix : {"base_model.model.", "model.diffusion_model.",
                              "diffusion_model.", "transformer."})
          if (name.starts_with(prefix))
            name.erase(0, prefix.size());
        int offset = 0;
        bool half = false;
        if (name.ends_with(".img_mlp.proj") ||
            name.ends_with(".img_mlp.gate_layer")) {
          half = true;
          offset = name.ends_with(".proj") ? 12288 : 0;
          name = name.substr(0, name.rfind('.') + 1) + "gate_up";
        }
        require(file.has(name + ".weight") && f.has(bkey),
                "Incompatible Qwen 2.1 LoRA projection: " + raw);
        auto &dims = file.meta(name + ".weight").shape;
        auto &a = f.meta(key).shape;
        auto &b = f.meta(bkey).shape;
        require(dims.size() == 2 && a.size() == 2 && b.size() == 2 &&
                    a[0] > 0 && a[0] <= 4096 && a[0] == b[1] &&
                    a[1] == dims[1] && b[0] * (half ? 2 : 1) == dims[0],
                "Incompatible Qwen 2.1 LoRA shape: " + raw);
        if (pdd)
          require(down == ".lora_down" && a[0] == 64 &&
                      expected.erase(raw) == 1,
                  "Invalid Fun-Acc LoRA pair " + raw);
        float scale = j.strengths[i];
        if (f.has(raw + ".alpha"))
          scale *= f.read_scalar_f32(raw + ".alpha") / float(a[0]);
        require(std::isfinite(scale), "Nonfinite LoRA scale");
        adapters[name].push_back(
            {readAdapter(f, key), readAdapter(f, bkey), offset, scale});
        matches++;
      }
      if (pdd) {
        require(expected.empty(), "Incomplete Fun-Acc LoRA");
        fprintf(stderr, "[qwen21] Fun-Acc PDD: 65 norms, 4 output heads, fixed Euler schedule\n");
      }
      require(matches > 0, "No standard Qwen-Image 2.1 LoRA pairs found");
      fprintf(stderr, "[qwen21] LoRA %zu: %d projections, strength %.3f\n",
              i + 1, matches, j.strengths[i]);
    }
  }
  Mat adapt(Mat x, Mat y, const string &s) {
    auto it = adapters.find(s);
    if (it == adapters.end())
      return y;
    for (auto &a : it->second) {
      require(x.d == a.down.d && a.offset + a.up.n <= y.d,
              "LoRA runtime shape mismatch");
      for (int i = 0; i < x.n; i += 4096) {
        int rows = std::min(4096, x.n - i);
        Mat mid(rows, a.down.n), delta(rows, a.up.n);
        gemm(h, x.b() + i * x.d, a.down.b(), mid.b(), rows, mid.d, x.d);
        gemm(h, mid.b(), a.up.b(), delta.b(), rows, delta.d, mid.d);
        applyAdapter<<<(rows * delta.d + 255) / 256, 256>>>(
            y.b() + i * y.d, delta.b(), rows, y.d, delta.d, a.offset, a.scale);
      }
    }
    return y;
  }

  models::SafeTensorsFile file;
  cublasHandle_t h;
  std::unordered_map<string, Buffer> cache;
  Weights(const string &path, cublasHandle_t handle) : file(path), h(handle) {}
  Buffer raw(const string &key, size_t bytes) {
    auto it = cache.find(key);
    if (it != cache.end())
      return it->second;
    auto s = file.data(key);
    require(s.size() == bytes, "invalid size " + key);
    Buffer a(bytes);
    check(cudaMemcpyAsync(a.p, s.data(), bytes, cudaMemcpyHostToDevice));
    cache.emplace(key, a);
    return a;
  }
  Mat get(const string &key) {
    auto &m = file.meta(key);
    int rows = int(m.shape.at(0));
    require(m.dtype == TensorDType::BF16 && rows > 0 &&
                m.nbytes % (rows * 2) == 0,
            "invalid tensor " + key);
    Mat a;
    static_cast<Buffer &>(a) = raw(key, m.nbytes);
    a.n = rows;
    a.d = int(m.nbytes / 2 / rows);
    return a;
  }
  gpu::Int8Projection projection(const string &s, int k, Mat y) {
    const auto &m = file.meta(s + ".weight");
    require(m.dtype == TensorDType::I8 && m.shape.at(1) == k &&
                m.shape.at(0) == y.d &&
                file.meta(s + ".weight_scale").dtype == TensorDType::F32,
            "bad INT8 weights " + s);
    auto w = raw(s + ".weight", size_t(k) * y.d);
    auto sc = raw(s + ".weight_scale", y.d * 4);
    return {w.as<int8_t>(), sc.as<float>(), y.b()};
  }

  Mat linear(Mat x, const string &s) {
    auto &m = file.meta(s + ".weight");
    int d = int(m.shape.at(0));
    int k = x.d;
    require(m.shape.at(1) == k && d > 0, "bad linear " + s);
    if (file.has(s + ".weight_scale")) {
      int pad = (x.n + 127) / 128 * 128;
      Mat y(pad, d);
      auto proj = projection(s, k, y);
      Buffer tmp(size_t(pad) * k), scale(pad * 4);
      gpu::convrot256_quant_rows(0, x.b(), tmp.as<int8_t>(), scale.as<float>(),
                                 x.n, k, pad);
      gpu::int8_gemm(0, tmp.as<int8_t>(), scale.as<float>(), proj.weight,
                     proj.scales, nullptr, nullptr, nullptr, y.b(), pad, d, k);
      return adapt(x, y.rows(0, x.n), s);
    }
    auto w = get(s + ".weight");
    require(w.d == k, "invalid BF16 matrix " + s);
    Mat y(x.n, d);
    gemm(h, x.b(), w.b(), y.b(), x.n, d, k);
    return adapt(x, file.has(s + ".bias") ? elt(y, 1, get(s + ".bias")) : y, s);
  }
  void qkv(Mat x, const string &p, Mat &q, Mat &k, Mat &v) {
    const string names[] = {p + "to_q", p + "to_k", p + "to_v"};
    // Keep the small prefix and mixed-precision paths on the normal dispatcher.
    if (x.n < 512 || !file.has(names[0] + ".weight_scale") ||
        !file.has(names[1] + ".weight_scale") ||
        !file.has(names[2] + ".weight_scale")) {
      q = linear(x, names[0]);
      k = linear(x, names[1]);
      v = linear(x, names[2]);
      return;
    }
    Mat *outputs[] = {&q, &k, &v};
    gpu::Int8Projection proj[3];
    for (int i = 0; i < 3; ++i) {
      *outputs[i] = Mat(x.n, x.d);
      proj[i] = projection(names[i], x.d, *outputs[i]);
    }
    // The large tile masks partial rows. Quantize once, without padding.
    {
      Buffer tmp(size_t(x.n) * x.d), scale(x.n * 4);
      gpu::convrot256_quant_rows(0, x.b(), tmp.as<int8_t>(), scale.as<float>(),
                                 x.n, x.d, x.n);
      gpu::int8_qkv(0, tmp.as<int8_t>(), scale.as<float>(), proj, x.n, x.d, x.d);
    }
    for (int i = 0; i < 3; ++i)
      adapt(x, *outputs[i], names[i]);
  }

  Mat down(Mat f, const string &s) {
    require(f.d == 24576, "SwiGLU shape");
    // Adapters need the unquantized BF16 activation.
    if (adapters.count(s) || !file.has(s + ".weight_scale"))
      return linear(elt(f, 2, f.view(12288, 1, 12288), {}, 12288), s);
    int pad = (f.n + 127) / 128 * 128;
    Mat y(pad, 4096);
    auto proj = projection(s, 12288, y);
    Buffer tmp(size_t(pad) * 12288), scale(pad * 4);
    gpu::quant_swiglu_bf16_12288(0, f.b(), tmp.as<int8_t>(), scale.as<float>(),
                                 f.n, pad);
    gpu::int8_gemm(0, tmp.as<int8_t>(), scale.as<float>(), proj.weight,
                   proj.scales, nullptr, nullptr, nullptr, y.b(), pad, y.d, 12288);
    return y.rows(0, f.n);
  }

  Mat ln(Mat x, string s) {
    return norm(x, get(s + ".weight"), get(s + ".bias"), true);
  }
};
__global__ void ropeK(B *x, const float *theta, int heads, int d, bool split) {
  int r = blockIdx.x;
  int j = threadIdx.x;
  int a = r * d + (split ? j : 2 * j), b = a + (split ? d / 2 : 1);
  float u = x[a], v = x[b], s, c;
  sincosf(theta[r / heads * (d / 2) + j], &s, &c);
  x[a] = B(u * c - v * s);
  x[b] = B(v * c + u * s);
}
Buffer angles(const vector<float> &a) {
  Buffer z(a.size() * 4);
  check(cudaMemcpy(z.p, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
  return z;
}
Mat rotate(Mat x, Mat w, Buffer a, bool split, int d = 128) {
  require(x.d % d == 0, "head dimension");
  int n = x.n * (x.d / d);
  if (w.p)
    x = norm(x.view(0, n, d), w).view(0, x.n, x.d);
  ropeK<<<n, d / 2>>>(x.b(), a.as<float>(), x.d / d, d, split);
  return x;
}
Mat flash(Mat q, Mat k, Mat v, bool causal) {
  require(q.d == 4096 && (k.d == 1024 || k.d == 4096) && k.d == v.d &&
              k.n == v.n,
          "attention shape");
  int n = k.n, h = k.d / 128;
  using W = gpu::AttentionWorkspace;
  Buffer a(W::k_fp8_bytes(1, n, h)), b(W::k_sc_bytes(1, n, h)),
      c(W::v_fp8_t_bytes(1, n, h)),
      d(W::v_sc_bytes(1, n, h, gpu::current_device_arch()));
  W ws{a.as<uint8_t>(), b.as<float>(), c.as<uint8_t>(), d.as<float>()};
  Mat out(q.n, q.d);
  gpu::flash_attention_d128(q.b(), k.b(), v.b(), nullptr, out.b(), ws, 1, q.n,
                            n, q.d / 128, h, gpu::GateMode::NONE, causal, false,
                            0);
  return out;
}

__global__ void softK(float *x, B *y, int n, int rows, int offset) {
  int r = blockIdx.x, i = r * n;
  float mx = -INFINITY;
  __shared__ float sm[256];
  int limit = offset < 0 ? n : r % rows + offset + 1, t = threadIdx.x;
  for (int j = t; j < limit; j += 256)
    mx = fmaxf(mx, x[i + j]);
  sm[t] = mx;
  __syncthreads();
  for (int u = 128; u; u /= 2) {
    if (t < u)
      sm[t] = fmaxf(sm[t], sm[t + u]);
    __syncthreads();
  }
  float s = 0;
  for (int j = t; j < limit; j += 256) {
    float a = expf(x[i + j] - sm[0]);
    x[i + j] = a;
    s += a;
  }
  float inv = 1.f / sum(s);
  for (int j = t; j < n; j += 256)
    y[i + j] = B(j < limit ? x[i + j] * inv : 0.f);
}
// BF16 attention for the vision tower, VAE, and masked prefix segments.
Mat dense(cublasHandle_t h, Mat q, Mat k, Mat v, int heads, bool mask = false) {
  int m = q.n, n = k.n, d = q.d / heads;
  Mat out(m, q.d);
  float a = 1.f / sqrtf(float(d)), z = 0, one = 1;
  int chunk = std::min(m, std::max(1, 16777216 / (heads * n)));
  Buffer score(size_t(chunk) * n * heads * 4),
      prob(size_t(chunk) * n * heads * 2);
  for (int i = 0; i < m; i += chunk) {
    int r = std::min(chunk, m - i);
    blas(cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N, n, r, d, &a, k.p, CUDA_R_16BF, k.d, d,
        q.b() + i * q.d, CUDA_R_16BF, q.d, d, &z, score.p, CUDA_R_32F, n, n * r,
        heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    softK<<<r * heads, 256>>>(score.as<float>(), prob.as<B>(), n, r,
                              mask ? n - m + i : -1);
    blas(cublasGemmStridedBatchedEx(
        h, CUBLAS_OP_N, CUBLAS_OP_N, d, r, n, &one, v.p, CUDA_R_16BF, v.d, d,
        prob.p, CUDA_R_16BF, n, n * r, &z, out.b() + i * q.d, CUDA_R_16BF,
        out.d, d, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  return out;
}
__global__ void posK(B *y, const B *p, int w, int h) {
  int r = blockIdx.x;
  float x = (r / 4 % (w / 2) * 2 + r % 2) * 47.f / (w - 1),
        v = (r / 4 / (w / 2) * 2 + r / 2 % 2) * 47.f / (h - 1);
  int l = int(x), t = int(v);
  x -= l;
  v -= t;
  for (int j = threadIdx.x; j < 1152; j += 256) {
    int i = r * 1152 + j;
    float a = y[i];
    for (int k = 0; k < 4; k++)
      a += (k & 1 ? x : 1 - x) * (k & 2 ? v : 1 - v) *
           float(p[(min(t + k / 2, 47) * 48 + min(l + k % 2, 47)) * 1152 + j]);
    y[i] = B(a);
  }
}
struct Vision {
  Mat tokens;
  vector<Mat> deep;
};
Vision vision(Weights &w, const uint8_t *rgb, int width, int height,
              const Progress &progress) {
  int W = width / 16, H = height / 16, N = W * H;
  string s = "model.visual.";
  vector<float> pixels(N * 1536), ang(N * 36);
  for (int i = 0; i < N; i++) {
    int x = i / 4 % (W / 2) * 2 + i % 2, y = i / 4 / (W / 2) * 2 + i / 2 % 2;
    for (int j = 0; j < 1536; j++)
      pixels[i * 1536 + j] =
          rgb[((y * 16 + j / 16 % 16) * width + x * 16 + j % 16) * 3 +
              j / 512] /
              127.5f -
          1;
    for (int j = 0; j < 36; j++)
      ang[i * 36 + j] = (j < 18 ? y : x) * powf(10000.f, -(j % 18) / 18.f);
  }
  auto a = angles(ang);
  Mat patch = upload(pixels, 1536), x(N, 1152);
  auto proj = w.get(s + "patch_embed.proj.weight");
  require(proj.d == 1536 && proj.n == 1152, "patch embedding");
  gemm(w.h, patch.b(), proj.b(), x.b(), N, 1152, 1536);
  x = elt(x, 1, w.get(s + "patch_embed.proj.bias"));
  auto pe = w.get(s + "pos_embed.weight");
  require(pe.n == 2304 && pe.d == 1152, "position table");
  posK<<<N, 256>>>(x.b(), pe.b(), W, H);
  Vision result;
  auto merge = [&](string p, bool deep) {
    Mat u = deep ? w.ln(x.view(0, N / 4, 4608), p + "norm")
                 : w.ln(x, p + "norm").view(0, N / 4, 4608);
    return w.linear(elt(w.linear(u, p + "linear_fc1"), 5), p + "linear_fc2");
  };
  for (int i = 0; i < 27; i++) {
    progress(-1);
    string b = s + "blocks." + to_string(i) + ".";
    Mat qkv = w.linear(w.ln(x, b + "norm1"), b + "attn.qkv");
    auto q = rotate(cols(qkv, 0, 1152), {}, a, true, 72),
         k = rotate(cols(qkv, 1152, 1152), {}, a, true, 72);
    x = add(x, w.linear(dense(w.h, q, k, cols(qkv, 2304, 1152), 16),
                        b + "attn.proj"));
    x = add(x, w.linear(
                   elt(w.linear(w.ln(x, b + "norm2"), b + "mlp.linear_fc1"), 3),
                   b + "mlp.linear_fc2"));
    if (i == 8 || i == 16 || i == 24)
      result.deep.push_back(merge(
          s + "deepstack_merger_list." + to_string(i / 8 - 1) + ".", true));
  }
  result.tokens = merge(s + "merger.", false);
  return result;
}
Mat text(Weights &w, const Job &job, const Progress &progress) {
  const auto &ids = job.ids;
  int cut = job.cut;
  vector<Vision> vis;
  int n = int(ids.size());
  for (auto &r : job.refs) {
    vis.push_back(vision(w, r.rgb, r.width, r.height, progress));
    n += vis.back().tokens.n;
  }
  // The vision and language layers are used once. Drop their device copies
  // in stream order so encoding a changed prompt can coexist with the DiT.
  w.cache.clear();
  auto table = w.file.data("model.embed_tokens.weight"),
       sc = w.file.data("model.embed_tokens.weight_scale");
  require(table.size() == 151936ull * 4096 && sc.size() == 151936 * 4,
          "embedding sizes");
  vector<float> e(ids.size() * 4096), a(n * 64);
  for (size_t i = 0; i < ids.size(); i++) {
    int id = ids[i];
    require(id >= 0 && id < 151936, "token range");
    float scale;
    memcpy(&scale, sc.data() + id * 4, 4);
    auto p = reinterpret_cast<const int8_t *>(table.data() + id * 4096);
    for (int j = 0; j < 4096; j++)
      e[i * 4096 + j] = scale * p[j];
  }
  gpu::convrot256_host_inplace(e.data(), int(ids.size()), 4096);
  Mat words = upload(e, 4096), x(n, 4096);
  vector<int> starts;
  int cursor = 0, offset = 0, pos = 0;
  auto angle = [&](int t, int y, int z) {
    for (int k = 0; k < 64; k++) {
      int coord = k < 60 && k % 3 == 1 ? y : k < 60 && k % 3 == 2 ? z : t;
      a[offset * 64 + k] = coord * powf(5000000.f, -k / 64.f);
    }
    offset++;
  };
  auto words_until = [&](int end) {
    if (end > cursor)
      copy(x.rows(offset, end - cursor), words.rows(cursor, end - cursor));
    for (; cursor < end; cursor++, pos++)
      angle(pos, pos, pos);
  };
  for (size_t r = 0; r < vis.size(); r++) {
    auto &ref = job.refs[r];
    words_until(ref.slot);
    starts.push_back(offset);
    auto tokens = vis[r].tokens;
    copy(x.rows(offset, tokens.n), tokens);
    int W = ref.width / 32, H = ref.height / 32;
    for (int i = 0; i < tokens.n; i++)
      angle(pos, pos + i / W, pos + i % W);
    pos += std::max(W, H);
  }
  words_until(int(ids.size()));
  auto rot = angles(a);
  for (int i = 0; i < 36; i++) {
    progress(-1);
    w.cache.clear();
    string s = "model.layers." + to_string(i) + ".", t = s + "self_attn.";
    auto y = norm(x, w.get(s + "input_layernorm.weight"));
    auto q = rotate(w.linear(y, t + "q_proj"), w.get(t + "q_norm.weight"), rot,
                    true);
    auto k = rotate(w.linear(y, t + "k_proj"), w.get(t + "k_norm.weight"), rot,
                    true);
    x = add(x, w.linear(flash(q, k, w.linear(y, t + "v_proj"), true),
                        t + "o_proj"));
    y = norm(x, w.get(s + "post_attention_layernorm.weight"));
    s += "mlp.";
    x = add(x, w.linear(elt(w.linear(y, s + "gate_proj"), 2,
                            w.linear(y, s + "up_proj")),
                        s + "down_proj"));
    if (i < 3)
      for (size_t r = 0; r < vis.size(); r++) {
        auto part = x.rows(starts[r], vis[r].tokens.n);
        copy(part, add(part, vis[r].deep[i]));
      }
  }
  Mat result(int(ids.size()) - cut, 4096);
  cursor = cut;
  offset = cut;
  for (size_t r = 0; r < vis.size(); r++) {
    int count = job.refs[r].slot - cursor;
    if (count)
      copy(result.rows(cursor - cut, count), x.rows(offset, count));
    cursor += count;
    offset += count + vis[r].tokens.n;
  }
  copy(result.rows(cursor - cut, n - offset), x.rows(offset, n - offset));
  return result;
}
__device__ __constant__ float latent_mean[64] = {
    0.5126f,  0.7721f,  -0.0631f, 1.3506f,  -0.7855f, -2.1025f, -0.3458f,
    1.3722f,  1.8873f,  -1.7177f, -0.6510f, 0.2732f,  0.7562f,  -0.6163f,
    -1.0277f, 3.8363f,  2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f,
    -0.1391f, -1.4249f, 1.8464f,  -0.5236f, 1.2826f,  3.7046f,  -1.3035f,
    2.7286f,  -1.4518f, -1.9036f, -1.9955f, -0.0342f, -1.0265f, -0.7636f,
    3.0555f,  0.0746f,  -3.0751f, -0.1076f, 1.7376f,  -1.0914f, -1.9435f,
    -0.2784f, -1.3680f, 0.4809f,  -0.4433f, 0.3764f,  0.5729f,  -2.0595f,
    1.0960f,  -1.3260f, -2.0211f, -5.0179f, 0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f,  -1.7121f, -0.1562f,
    0.0304f,
};
__device__ __constant__ float latent_std[64] = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

__global__ void scaleK(B *y, const B *x, int n, bool dec) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  int c = i % 64;
  y[i] = B(dec ? float(x[i]) * latent_std[c] + latent_mean[c]
               : (float(x[i]) - latent_mean[c]) / latent_std[c]);
}
// Build OIHW-compatible columns from NHWC activations, with optional
// resampling.
__global__ void unfoldK(const B *x, B *y, int W, int H, int C, int start,
                        int count, int mode) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count * 9 * C)
    return;
  int r = start + i / (C * 9), ch = i / 9 % C;
  int ow = mode == 1 ? 2 * W : mode == -1 ? W / 2 : W;
  int X = r % ow, Y = r / ow;
  X = (mode == -1 ? 2 * X : X - 1) + i % 3;
  Y = (mode == -1 ? 2 * Y : Y - 1) + i / 3 % 3;
  if (mode == 1) {
    X >>= 1;
    Y >>= 1;
  }
  y[i] =
      (X < 0 || Y < 0 || X >= W || Y >= H) ? B(0.f) : x[(Y * W + X) * C + ch];
}
__global__ void shortcutK(B *y, const B *x, int n, int W, int c, int d,
                          int factor, bool up) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  int r = i / d, j = i % d;
  float v = 0;
  if (up) {
    int xx = r % (2 * W), yy = r / (2 * W), rep = d * 4 * factor / c;
    int ch = ((j * factor + factor - 1) * 4 + yy % 2 * 2 + xx % 2) / rep;
    v = float(x[((yy / 2) * W + xx / 2) * c + ch]);
  } else {
    int group = c * factor * 4 / d;
    for (int k = j * group; k < (j + 1) * group; k++)
      if ((k / 4) % factor == factor - 1) {
        int xx = r % (W / 2) * 2 + k % 2, yy = r / (W / 2) * 2 + k / 2 % 2;
        v += float(x[(yy * W + xx) * c + k / (4 * factor)]) / group;
      }
  }
  y[i] = B(float(y[i]) + v);
}
struct Autoencoder {
  Weights &w;
  int W, H;
  Mat conv(Mat x, string s, int mode = 0) {
    auto a = w.get(s + ".weight");
    int d = a.n;
    require(W * H == x.n && ((a.d == x.d && mode == 0) || a.d == x.d * 9),
            "conv " + s);
    int n = mode == 1 ? x.n * 4 : mode == -1 ? x.n / 4 : x.n;
    Mat y(n, d);
    if (a.d == x.d)
      gemm(w.h, x.b(), a.b(), y.b(), n, d, x.d);
    else {
      int chunk = std::min(n, 16777216 / a.d);
      Mat col(chunk, a.d);
      for (int i = 0; i < n; i += chunk) {
        int r = std::min(chunk, n - i);
        unfoldK<<<(r * a.d + 255) / 256, 256>>>(x.b(), col.b(), W, H, x.d, i, r,
                                                mode);
        gemm(w.h, col.b(), a.b(), y.b() + i * d, r, d, a.d);
      }
    }
    return elt(y, 1, w.get(s + ".bias"));
  }
  Mat act(Mat x, string s) {
    return norm(x, w.get(s + ".gamma"), {}, false, 1e-12f, 0, true);
  }
  Mat res(Mat x, string s) {
    auto t = s + ".residual.";
    auto y = conv(act(x, t + "0"), t + "2");
    y = conv(act(y, t + "3"), t + "6");
    return add(y, x.d == y.d ? x : conv(x, s + ".shortcut"));
  }
  Mat middle(Mat x, string s) {
    x = res(x, s + "0");
    auto z = conv(norm(x, w.get(s + "1.norm.gamma"), {}, false, 1e-12f),
                  s + "1.to_qkv");
    auto y = dense(w.h, cols(z, 0, x.d), cols(z, x.d, x.d),
                   cols(z, 2 * x.d, x.d), 1);
    return res(add(x, conv(y, s + "1.proj")), s + "2");
  }
  Mat stages(Mat x, bool up, const Progress &progress) {
    string name = up ? "upsamples." : "downsamples.";
    for (int i = 0; i < 5; i++) {
      progress(-1);
      string s =
          (up ? "decoder." : "encoder.") + name + to_string(i) + "." + name;
      Mat orig = x;
      for (int j = 0; j < (up ? 3 : 2); j++)
        x = res(x, s + to_string(j));
      if (i == 4) {
        if (!up)
          x = add(x, orig);
        continue;
      }
      x = conv(x, s + (up ? "3" : "2") + ".resample.1", up ? 1 : -1);
      int factor = up ? (i < 3 ? 2 : 1) : (i > 0 ? 2 : 1);
      shortcutK<<<(x.n * x.d + 255) / 256, 256>>>(x.b(), orig.b(), x.n * x.d, W,
                                                  orig.d, x.d, factor, up);
      if (up) {
        W *= 2;
        H *= 2;
      } else {
        W /= 2;
        H /= 2;
      }
    }
    return x;
  }
  Mat encode(const uint8_t *rgb, const Progress &progress) {
    vector<float> buf(W * H * 4, 1.f);
    for (int i = 0; i < W * H; i++)
      for (int j = 0; j < 3; j++)
        buf[4 * i + j] = rgb[i * 3 + j] / 127.5f - 1;
    auto x = stages(conv(upload(buf, 4), "encoder.conv1"), false, progress);
    x = middle(x, "encoder.middle.");
    x = cols(conv(conv(act(x, "encoder.head.0"), "encoder.head.2"), "conv1"), 0,
             64);
    scaleK<<<(x.n * 64 + 255) / 256, 256>>>(x.b(), x.b(), x.n * 64, false);
    return x;
  }
  void decode(Mat x, uint8_t *rgb, const Progress &progress) {
    scaleK<<<(x.n * 64 + 255) / 256, 256>>>(x.b(), x.b(), x.n * 64, true);
    x = middle(conv(conv(x, "conv2"), "decoder.conv1"), "decoder.middle.");
    decode_features(x, rgb, progress);
  }
  void decode_features(Mat x, uint8_t *rgb, const Progress &progress) {
    x = stages(x, true, progress);
    x = conv(act(x, "decoder.head.0"), "decoder.head.2");
    require(x.d == 4, "VAE output");
    vector<B> host(x.n * 4);
    check(
        cudaMemcpy(host.data(), x.p, host.size() * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < x.n; i++)
      for (int j = 0; j < 3; j++) {
        float v = float(host[i * 4 + j]);
        require(std::isfinite(v), "nonfinite VAE output");
        rgb[i * 3 + j] = uint8_t(std::clamp((v + 1) * 127.5f, 0.f, 255.f));
      }
  }
};

// 16x compression. Keep the global VAE attention and tile only the spatial
// residual stacks. The 12-latent halo is discarded, never upscaled.
struct Tile {
  int x, y, w, h, l, t, r, b;
};
template <class F> void tiles(int W, int H, F fn) {
  constexpr int step = 56, halo = 12;
  for (int y = 0; y < H; y += step)
    for (int x = 0; x < W; x += step) {
      int w = std::min(step, W - x), h = std::min(step, H - y);
      fn(Tile{x, y, w, h, std::max(0, x - halo), std::max(0, y - halo),
              std::min(W, x + w + halo), std::min(H, y + h + halo)});
    }
}
Mat encode_tiled(Weights &w, const Job &j, const Progress &progress) {
  int W = j.width / 16, H = j.height / 16;
  if (W * H <= 4096)
    return Autoencoder{w, j.width, j.height}.encode(j.base, progress);
  Mat out(W * H, 64);
  tiles(W, H, [&](Tile a) {
    int tw = a.r - a.l, th = a.b - a.t;
    vector<uint8_t> buf(tw * th * 256 * 3);
    for (int i = 0; i < th * 16; i++)
      memcpy(buf.data() + i * tw * 48, j.base + ((a.t * 16 + i) * W + a.l) * 48,
             tw * 48);
    Mat x = Autoencoder{w, tw * 16, th * 16}.encode(buf.data(), progress);
    check(cudaMemcpy2DAsync(out.b() + (a.y * W + a.x) * 64, W * 128,
                            x.b() + ((a.y - a.t) * tw + a.x - a.l) * 64,
                            tw * 128, a.w * 128, a.h,
                            cudaMemcpyDeviceToDevice));
    // Tile buffers are freed in stream order after the copy.
  });
  return out;
}
void decode_tiled(Weights &w, const Job &j, Mat x, const Progress &progress) {
  int W = j.width / 16, H = j.height / 16;
  if (W * H <= 4096) {
    Autoencoder{w, W, H}.decode(x, j.out, progress);
    return;
  }
  fprintf(stderr, "[qwen21] full latent grid %d x %d; tiled VAE decode\n", W,
          H);
  scaleK<<<(x.n * 64 + 255) / 256, 256>>>(x.b(), x.b(), x.n * 64, true);
  Autoencoder global{w, W, H};
  x = global.middle(global.conv(global.conv(x, "conv2"), "decoder.conv1"),
                    "decoder.middle.");
  tiles(W, H, [&](Tile a) {
    int tw = a.r - a.l, th = a.b - a.t;
    Mat tile(tw * th, x.d);
    check(cudaMemcpy2DAsync(tile.p, tw * x.d * 2, x.b() + (a.t * W + a.l) * x.d,
                            W * x.d * 2, tw * x.d * 2, th,
                            cudaMemcpyDeviceToDevice));
    vector<uint8_t> buf(tw * th * 256 * 3);
    Autoencoder{w, tw, th}.decode_features(tile, buf.data(), progress);
    for (int i = 0; i < a.h * 16; i++)
      memcpy(j.out + ((a.y * 16 + i) * W + a.x) * 48,
             buf.data() + (((a.y - a.t) * 16 + i) * tw + a.x - a.l) * 48,
             a.w * 48);
  });
}
__global__ void masked_step(float *state, B *x, const B *original,
                            const float *noise, const float *mask, int n,
                            float sigma) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  float m = mask[i / 64],
        base = sigma * noise[i] + (1 - sigma) * float(original[i]);
  state[i] = m * state[i] + (1 - m) * base;
  x[i] = B(state[i]);
}
__global__ void updateK(float *state, B *x, const B *vel, int n, float dt) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n)
    return;
  if (vel)
    state[i] += dt * float(vel[i]);
  x[i] = B(state[i]);
}
struct Segment {
  int start, len;
  bool causal;
};
struct KV {
  Mat k, v;
};
struct Diffusion {
  Weights &w;
  const Job &j;
  const Progress &progress;
  KV cache[32];
  Mat blocks(Mat x, Buffer rot, Mat t, const vector<Segment> &segments,
             bool prefix) {
    auto mod = w.linear(t, "modulation.1");
    auto s1 = cols(mod, 0, 4096), g1 = elt(cols(mod, 4096, 4096), 4);
    auto s2 = cols(mod, 8192, 4096), g2 = elt(cols(mod, 12288, 4096), 4);
    for (int i = 0; i < 32; i++) {
      progress(-1);
      string s = "transformer_blocks." + to_string(i) + ".", p = s + "attn.";
      auto a = norm(x, s1, {}, true, 1e-6f, 1);
      Mat q, k, v;
      w.qkv(a, p, q, k, v);
      a = {};
      q = rotate(q, w.get(p + "norm_q.weight"), rot, false);
      k = rotate(k, w.get(p + "norm_k.weight"), rot, false);
      Mat att;
      if (prefix) {
        cache[i] = {k, v};
        att = Mat(x.n, x.d);
        for (auto seg : segments) {
          auto qq = q.rows(seg.start, seg.len),
               kk = k.rows(0, seg.start + seg.len), vv = v.rows(0, kk.n);
          auto y = seg.causal ? dense(w.h, qq, kk, vv, 32, true)
                              : flash(qq, kk, vv, false);
          copy(att.rows(seg.start, seg.len), y);
        }
      } else {
        auto keys = cat(cache[i].k, k);
        k = {};
        auto values = cat(cache[i].v, v);
        v = {};
        att = flash(q, keys, values, false);
      }
      q = {};
      k = {};
      v = {};
      // All rows attend to the full image. Bound temporary projection/MLP
      // storage.
      for (int start = 0; start < x.n; start += 4096) {
        progress(-1);
        int rows = std::min(4096, x.n - start);
        Mat part = x.rows(start, rows);
        auto hidden =
            add(part, w.linear(att.rows(start, rows), p + "to_out.0"), g1);
        auto f = w.linear(norm(hidden, s2, {}, true, 1e-6f, 1),
                          s + "img_mlp.gate_up");
        auto down = w.down(f, s + "img_mlp.out");
        // Both inputs are independent of the old chunk.
        require(down.n == rows && down.d == part.d && g2.d == part.d,
                "MLP residual shape");
        int count = rows * part.d;
        eltK<<<(count + 255) / 256, 256>>>(part.b(), hidden.b(), down.b(),
                                         g2.b(), count, part.d, 0, part.d);
      }
    }
    return x;
  }
  Mat sample(Mat context, const vector<Mat> &refs, Mat original) {
    int W = j.width / 16, H = j.height / 16, N = W * H;
    auto txt =
        w.linear(elt(w.linear(norm(context, w.get("txt_in.text_norm.weight"),
                                   {}, false, 1e-6f, 1),
                              "txt_in.in_layer"),
                     3),
                 "txt_in.out_layer");
    vector<Segment> seg;
    vector<float> theta;
    int pos = 0;
    auto append = [&](int count, bool text, int w, int h) {
      if (!count)
        return;
      seg.push_back({int(theta.size() / 64), count, text});
      for (int i = 0; i < count; i++)
        for (int l = 0; l < 64; l++) {
          int offset = l < 8 ? l : (l - 8) % 28;
          float coord = text     ? float(pos + i)
                        : l < 8  ? float(pos)
                        : l < 36 ? i / w - (h - h / 2) + 0.5f * (h % 2 - H % 2)
                                 : i % w - (w - w / 2) + 0.5f * (w % 2 - W % 2);
          theta.push_back(coord *
                          powf(10000.f, -float(offset) / (l < 8 ? 8.f : 28.f)));
        }
      pos += text ? count : std::max(w, h);
    };
    int cursor = 0;
    Mat context_rows;
    for (size_t r = 0; r < refs.size(); r++) {
      auto &ref = j.refs[r];
      int slot = ref.slot - j.cut;
      append(slot - cursor, true, 0, 0);
      if (slot > cursor)
        context_rows = cat(context_rows, txt.rows(cursor, slot - cursor));
      append(refs[r].n, false, ref.width / 16, ref.height / 16);
      context_rows = cat(context_rows, w.linear(refs[r], "img_in"));
      cursor = slot;
    }
    append(txt.n - cursor, true, 0, 0);
    txt = cat(context_rows, txt.rows(cursor, txt.n - cursor));
    auto pa = angles(theta);
    theta.clear();
    auto prefix = seg;
    append(N, false, W, H);
    auto ta = angles(theta);
    vector<float> sigma(j.steps + 1), emb((j.steps + 1) * 256);
    for (int i = 0; i <= j.steps; i++) {
      float u = (10000 - (10000 * i) / j.steps) / 10000.f;
      constexpr float pdd[] = {1.f, .9169867038726807f, .7861579060554504f,
                               .5494909882545471f, 0.f};
      float t = sigma[i] = w.heads.p ? pdd[i] :
          (u > 0 ? expf(.69f) / (expf(.69f) + (1 / u - 1)) : 0);
      float time = float(B(float(B(t * 1000)) / 1000)) * 1000;
      for (int l = 0; l < 128; l++) {
        float a = time * powf(10000.f, -l / 128.f);
        emb[i * 256 + l] = cosf(a);
        emb[i * 256 + l + 128] = sinf(a);
      }
    }
    string p = "time_text_embed.timestep_embedder.";
    auto t = elt(w.linear(elt(w.linear(upload(emb, 256), p + "linear_1"), 2),
                          p + "linear_2"),
                 2);
    blocks(txt, pa, t.rows(j.steps, 1), prefix, true);
    // Match CPU torch.randn's contiguous float32 16-element Box-Muller layout.
    // Preserve 32-bit seeds without folding distinct high words into them.
    std::mt19937 rng{uint32_t(j.seed)};
    if (j.seed >> 32) {
      std::seed_seq words{uint32_t(j.seed), uint32_t(j.seed >> 32)};
      rng.seed(words);
    }
    vector<float> noise(N * 64), nhwc(N * 64);
    for (auto &z : noise)
      z = (rng() & 0xffffff) * (1.f / 16777216.f);
    for (int i = 0; i < N * 64; i += 16)
      for (int l = 0; l < 8; l++) {
        float rad = sqrtf(-2 * logf(1 - noise[i + l])),
              phi = 6.28318530718f * noise[i + l + 8];
        noise[i + l] = rad * cosf(phi);
        noise[i + l + 8] = rad * sinf(phi);
      }
    for (int i = 0; i < N; i++)
      for (int c = 0; c < 64; c++)
        nhwc[i * 64 + c] = noise[c * N + i];
    Buffer state(N * 64 * 4);
    check(cudaMemcpy(state.p, nhwc.data(), N * 64 * 4, cudaMemcpyHostToDevice));
    Buffer fixed, mask;
    if (j.mask) {
      vector<float> weights(N);
      for (int i = 0; i < N; i++) {
        int sum = 0;
        for (int y = 0; y < 16; y++)
          for (int x = 0; x < 16; x++)
            sum += j.mask[((i / W) * 16 + y) * j.width + i % W * 16 + x];
        weights[i] = sum / (256.f * 255.f);
      }
      fixed = Buffer(N * 64 * 4);
      mask = Buffer(N * 4);
      check(
          cudaMemcpy(fixed.p, nhwc.data(), N * 64 * 4, cudaMemcpyHostToDevice));
      check(cudaMemcpy(mask.p, weights.data(), N * 4, cudaMemcpyHostToDevice));
    }
    Mat x(N, 64);
    updateK<<<(N + 3) / 4, 256>>>(state.as<float>(), x.b(), nullptr, N * 64, 0);
    check(cudaStreamSynchronize(nullptr));
    progress(0);
    for (int i = 0; i < j.steps; i++) {
      auto ti = t.rows(i, 1);
      auto y = blocks(w.linear(x, "img_in"), ta, ti, {}, false);
      auto out = norm(y, w.linear(ti, "norm_out.linear"), {}, true, 1e-6f, 1);
      Mat v;
      if (w.heads.p) {
        v = Mat(out.n, 64);
        gemm(w.h, out.b(), w.heads.as<B>() + i * 64 * 4096, v.b(), out.n, 64, 4096);
      } else {
        v = w.linear(out, "proj_out");
      }
      require(v.d == 64, "output channels");
      updateK<<<(N + 3) / 4, 256>>>(state.as<float>(), x.b(), v.b(), N * 64,
                                    sigma[i + 1] - sigma[i]);
      if (j.mask)
        masked_step<<<(N + 3) / 4, 256>>>(
            state.as<float>(), x.b(), original.b(), fixed.as<float>(),
            mask.as<float>(), N * 64, sigma[i + 1]);
      check(cudaStreamSynchronize(nullptr));
      progress(i + 1);
    }
    return x;
  }
};
struct Session::Impl {
  int device;
  bool resident;
  cublasHandle_t h = nullptr;
  std::unique_ptr<Weights> dit, vae;
  Mat context;
  vector<int> tokens;
  int cut = -1;

  Impl(int device, bool resident) : device(device), resident(resident) {}
  void reset() {
    dit.reset();
    vae.reset();
    context = {};
    tokens.clear();
    cut = -1;
  }
  ~Impl() {
    if (!h) return;
    cudaSetDevice(device);
    reset();
    cudaDeviceSynchronize();
    cublasDestroy(h);
  }
};

Session::Session(int device, bool resident)
    : state_(std::make_unique<Impl>(device, resident)) {}
Session::~Session() = default;

std::unique_ptr<Session> make_session(int32_t device, bool resident) {
  return std::make_unique<Session>(device, resident);
}

void Session::run(const Job &j, const Progress &progress) {
  auto &s = *state_;
  require(j.device == s.device, "Qwen session device mismatch");
  check(cudaSetDevice(j.device));
  require(j.width >= 256 && j.height >= 256 && j.width % 16 == 0 &&
              j.height % 16 == 0 && j.width <= 4096 && j.height <= 4096,
          "unsupported size");
  require(j.cut >= 0 && j.cut < int(j.ids.size()) && j.ids.size() <= 1024 &&
              j.steps >= 1 && j.steps <= 100 && j.refs.size() <= 16,
          "invalid job");
  int prev = j.cut;
  for (auto &r : j.refs) {
    require(r.slot >= prev && r.slot < int(j.ids.size()) && r.width > 0 &&
                r.height > 0 && r.width % 32 == 0 && r.height % 32 == 0,
            "bad reference layout");
    prev = r.slot;
  }
  if (!s.h) blas(cublasCreate(&s.h));
  auto h = s.h;
  const bool reuse = s.resident && s.dit != nullptr;
  // The adapter set belongs to the loaded recipe, but steps can change.
  if (reuse && s.dit->heads.p)
    require(j.steps == 4, "Fun-Acc PDD requires four steps");
  cudaMemPool_t pool;
  check(cudaDeviceGetDefaultMemPool(&pool, j.device));
  uint64_t threshold = 0;
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                &threshold));
  struct Restore {
    cudaMemPool_t p;
    uint64_t t;
    ~Restore() {
      cudaMemPoolSetAttribute(p, cudaMemPoolAttrReleaseThreshold, &t);
      cudaDeviceSynchronize();
      cudaMemPoolTrimTo(p, 0);
    }
  } restore{pool, threshold};
  uint64_t keep = UINT64_MAX;
  check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
  auto last = std::chrono::steady_clock::now();
  auto mark = [&](const char *stage, bool wait = true) {
    if (wait)
      check(cudaStreamSynchronize(nullptr));
    auto now = std::chrono::steady_clock::now();
    fprintf(stderr, "[qwen21] %s %.3fs\n", stage,
            std::chrono::duration<double>(now - last).count());
    last = now;
  };
  // Destroy partially loaded tensors before Restore synchronizes and trims.
  struct Guard {
    Impl &s;
    bool success = false;
    ~Guard() {
      if (!success || !s.resident) s.reset();
    }
  } guard{s};
  auto vae = [&]() -> Weights & {
    if (!s.vae) s.vae = std::make_unique<Weights>(j.vae, h);
    return *s.vae;
  };
  Mat original, ctx, x;
  vector<Mat> refs;
  if (!j.refs.empty()) {
    auto &w = vae();
    for (auto &r : j.refs)
      refs.push_back(Autoencoder{w, r.width, r.height}.encode(r.rgb, progress));
    if (j.mask) {
      if (j.refs[0].width == j.width && j.refs[0].height == j.height)
        original = refs[0];
      else
        original = encode_tiled(w, j, progress);
    }
    if (!s.resident) s.vae.reset();
    mark("encode");
    progress(-2);
  }
  // One entry only. Reference images change the multimodal representation
  // even with identical token ids, so never reuse text-only context for edits.
  const bool hit = s.resident && j.refs.empty() && s.context.p &&
                   s.cut == j.cut && s.tokens == j.ids;
  if (hit) {
    ctx = s.context;
  } else {
    Weights w(j.te, h);
    ctx = text(w, j, progress);
    if (s.resident && j.refs.empty()) {
      s.context = ctx;
      s.cut = j.cut;
      s.tokens = j.ids;
    }
  }
  mark("text");
  progress(-3);
  fprintf(stderr, "[qwen21] resident=%d weights_hit=%d context_hit=%d\n",
          int(s.resident), int(reuse), int(hit));
  {
    if (!s.dit) {
      s.dit = std::make_unique<Weights>(j.dit, h);
      s.dit->load_adapters(j, progress);
    }
    Diffusion model{*s.dit, j, progress};
    x = model.sample(ctx, refs, original);
    mark("diffusion", false); // Final step already synchronized.
    progress(-4);
  }
  if (!s.resident) s.dit.reset();
  decode_tiled(vae(), j, x, progress);
  mark("decode", false); // Blocking RGB readback completed.
  progress(-5);
  guard.success = true;
}
} // namespace mdit::models::qwen21
