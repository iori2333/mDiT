#include "cuda/arch_dispatch.hpp"
#include "cuda/attention.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/nvfp4.hpp"
#include "cuda/nvfp4_linear.hpp"
#include "cuda/runtime.hpp"
#include "mdit-recipes/krea2/t2i_4k.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace {

nb::dict nvfp4_result_to_dict(const mdit::gpu::Nvfp4QuantResult &res) {
  nb::dict out;
  out["packed"] = nb::bytes(reinterpret_cast<const char *>(res.packed.data()),
                            res.packed.size());
  out["scales_e4m3"] =
      nb::bytes(reinterpret_cast<const char *>(res.scales_e4m3.data()),
                res.scales_e4m3.size());
  out["scale_2"] = res.scale_2;
  out["snr_db"] = res.snr_db;
  out["rel_l2_err"] = res.rel_l2_err;
  out["max_abs_err"] = res.max_abs_err;
  return out;
}

nb::dict quantize_fp8_to_nvfp4_py(int device_id, nb::bytes fp8_bytes,
                                  float weight_scale, int rows, int cols,
                                  bool comfy_blocked_scales) {
  const auto *ptr = reinterpret_cast<const std::byte *>(fp8_bytes.c_str());
  const std::span<const std::byte> span(ptr, fp8_bytes.size());
  mdit::gpu::Nvfp4QuantResult res;
  {
    nb::gil_scoped_release release;
    res = mdit::gpu::quantize_fp8_to_nvfp4_host(
        mdit::gpu::device_from_ordinal(device_id), span, weight_scale, rows,
        cols, comfy_blocked_scales);
  }
  return nvfp4_result_to_dict(res);
}

nb::dict quantize_bf16_to_nvfp4_py(int device_id, nb::bytes bf16_bytes,
                                   int rows, int cols,
                                   bool comfy_blocked_scales) {
  const auto *ptr = reinterpret_cast<const std::byte *>(bf16_bytes.c_str());
  const std::span<const std::byte> span(ptr, bf16_bytes.size());
  mdit::gpu::Nvfp4QuantResult res;
  {
    nb::gil_scoped_release release;
    res = mdit::gpu::quantize_bf16_to_nvfp4_host(
        mdit::gpu::device_from_ordinal(device_id), span, rows, cols,
        comfy_blocked_scales);
  }
  return nvfp4_result_to_dict(res);
}

nb::dict bench_nvfp4_gemm_py(int device_id, int rows, int in_features,
                             int out_features, std::string mode_str,
                             int warmup, int iters) {
  const mdit::DeviceId dev = mdit::gpu::device_from_ordinal(device_id);
  const mdit::gpu::Nvfp4ActMode mode =
      (mode_str == "w4a4") ? mdit::gpu::Nvfp4ActMode::W4A4
                           : mdit::gpu::Nvfp4ActMode::W4A8;
  float avg_ms = 0.0F;
  double tflops = 0.0;
  {
    nb::gil_scoped_release release;
    mdit::gpu::DeviceGuard guard(dev);
    mdit::gpu::Stream stream(dev);
    const mdit::gpu::GpuArch arch = mdit::gpu::query_device_arch(dev);
    const mdit::gpu::ActFormat fmt = mdit::gpu::nvfp4_act_format(arch, mode);

    mdit::gpu::DeviceBuffer<__nv_bfloat16> x_bf16(
        dev, static_cast<std::size_t>(rows) * in_features);
    mdit::gpu::DeviceBuffer<__nv_bfloat16> y_bf16(
        dev, static_cast<std::size_t>(rows) * out_features);
    mdit::gpu::DeviceBuffer<std::uint8_t> w_packed(
        dev, static_cast<std::size_t>(out_features) * (in_features / 2));
    mdit::gpu::DeviceBuffer<std::uint8_t> w_scales(
        dev, static_cast<std::size_t>(out_features) * (in_features / 16));
    mdit::gpu::check_cuda(
        cudaMemsetAsync(x_bf16.data(), 0x3F, x_bf16.bytes(), stream.get()),
        "Init x");
    mdit::gpu::check_cuda(
        cudaMemsetAsync(w_packed.data(), 0x11, w_packed.bytes(), stream.get()),
        "Init w_packed");
    mdit::gpu::check_cuda(
        cudaMemsetAsync(w_scales.data(), 0x38, w_scales.bytes(), stream.get()),
        "Init w_scales");

    auto prepared = mdit::gpu::prepare_nvfp4_weight(
        dev, stream.get(), mode, w_packed, w_scales, 0.01F, in_features,
        out_features);
    auto act = mdit::gpu::allocate_act_scratch(dev, fmt, rows, in_features);
    mdit::gpu::quantize_rows_bf16(stream.get(), fmt, x_bf16.data(), act.view(),
                                  rows, in_features);
    stream.synchronize();

    auto run_once = [&]() {
      mdit::gpu::dispatch_gpu_arch(arch, [&]<mdit::gpu::GpuArch ARCH>() {
        mdit::gpu::Nvfp4ArchOps<ARCH>::linear_prequantized(
            stream.get(), mode, act.view(), prepared, nullptr, y_bf16.data(),
            rows, in_features, out_features);
      });
    };
    for (int i = 0; i < warmup; ++i) {
      run_once();
    }
    mdit::gpu::Event ev_start(dev, 0);
    mdit::gpu::Event ev_end(dev, 0);
    ev_start.record(stream.get());
    for (int i = 0; i < iters; ++i) {
      run_once();
    }
    ev_end.record(stream.get());
    ev_end.synchronize();
    avg_ms = ev_end.elapsed_ms_since(ev_start) / static_cast<float>(iters);
    const double flops = 2.0 * static_cast<double>(rows) *
                         static_cast<double>(in_features) *
                         static_cast<double>(out_features);
    tflops = flops / (static_cast<double>(avg_ms) * 1.0e9);
  }
  nb::dict out;
  out["avg_ms"] = avg_ms;
  out["tflops"] = tflops;
  return out;
}

nb::dict bench_attention_py(int device_id, int batch, int seq_len,
                            int num_heads, int num_kv_heads, bool gated,
                            bool causal, bool fused_nvfp4_out, int warmup,
                            int iters) {
  const mdit::DeviceId dev = mdit::gpu::device_from_ordinal(device_id);
  float prequant_ms = 0.0F;
  float attn_ms = 0.0F;
  double tflops = 0.0;
  {
    nb::gil_scoped_release release;
    mdit::gpu::DeviceGuard guard(dev);
    mdit::gpu::Stream stream(dev);

    const std::size_t q_elems =
        static_cast<std::size_t>(batch) * seq_len * num_heads * 128U;
    const std::size_t kv_elems =
        static_cast<std::size_t>(batch) * seq_len * num_kv_heads * 128U;
    mdit::gpu::DeviceBuffer<__nv_bfloat16> q_buf(dev, q_elems);
    mdit::gpu::DeviceBuffer<__nv_bfloat16> k_buf(dev, kv_elems);
    mdit::gpu::DeviceBuffer<__nv_bfloat16> v_buf(dev, kv_elems);
    mdit::gpu::DeviceBuffer<__nv_bfloat16> gate_buf(dev, gated ? q_elems : 1U);
    mdit::gpu::DeviceBuffer<__nv_bfloat16> out_bf16(
        dev, fused_nvfp4_out ? 1U : q_elems);

    const int total_rows = batch * seq_len;
    const int hidden = num_heads * 128;
    const std::size_t rows_even =
        (static_cast<std::size_t>(total_rows) + 1U) &
        ~static_cast<std::size_t>(1U);
    mdit::gpu::DeviceBuffer<std::uint8_t> out_packed(
        dev, fused_nvfp4_out ? static_cast<std::size_t>(total_rows) * (hidden / 2)
                             : 1U);
    mdit::gpu::DeviceBuffer<std::uint8_t> out_scales(
        dev, fused_nvfp4_out
                 ? static_cast<std::size_t>(num_heads) * rows_even * 8U
                 : 1U);
    mdit::gpu::DeviceBuffer<float> out_row_scales(
        dev, fused_nvfp4_out ? static_cast<std::size_t>(total_rows) : 1U);

    mdit::gpu::DeviceBuffer<std::uint8_t> k_fp8(
        dev, mdit::gpu::AttentionWorkspace::k_fp8_bytes(batch, seq_len,
                                                        num_kv_heads));
    mdit::gpu::DeviceBuffer<float> k_sc(
        dev, mdit::gpu::AttentionWorkspace::k_sc_bytes(batch, seq_len,
                                                       num_kv_heads) /
                 sizeof(float));
    mdit::gpu::DeviceBuffer<std::uint8_t> v_fp8_t(
        dev, mdit::gpu::AttentionWorkspace::v_fp8_t_bytes(batch, seq_len,
                                                          num_kv_heads));
    mdit::gpu::DeviceBuffer<float> v_sc(
        dev, mdit::gpu::AttentionWorkspace::v_sc_bytes(batch, seq_len,
                                                       num_kv_heads) /
                 sizeof(float));
    mdit::gpu::AttentionWorkspace ws{k_fp8.data(), k_sc.data(), v_fp8_t.data(),
                                     v_sc.data()};

    mdit::gpu::check_cuda(
        cudaMemsetAsync(q_buf.data(), 0x3F, q_buf.bytes(), stream.get()),
        "Init Q");
    mdit::gpu::check_cuda(
        cudaMemsetAsync(k_buf.data(), 0x3F, k_buf.bytes(), stream.get()),
        "Init K");
    mdit::gpu::check_cuda(
        cudaMemsetAsync(v_buf.data(), 0x3F, v_buf.bytes(), stream.get()),
        "Init V");
    if (gated) {
      mdit::gpu::check_cuda(cudaMemsetAsync(gate_buf.data(), 0x3F,
                                            gate_buf.bytes(), stream.get()),
                            "Init gate");
    }

    const mdit::gpu::GateMode gmode =
        gated ? mdit::gpu::GateMode::PER_ELEMENT : mdit::gpu::GateMode::NONE;

    auto run_prequant = [&]() {
      mdit::gpu::prequant_kv_fp8(k_buf.data(), v_buf.data(), ws, batch, seq_len,
                                 num_kv_heads, stream.get());
    };
    auto run_attn = [&]() {
      if (fused_nvfp4_out) {
        mdit::gpu::flash_attention_d128_nvfp4(
            q_buf.data(), nullptr, nullptr,
            gated ? gate_buf.data() : nullptr, out_packed.data(),
            out_scales.data(), out_row_scales.data(), ws, batch, seq_len,
            seq_len, num_heads, num_kv_heads, gmode, causal,
            /*prequantized_kv=*/true, stream.get());
      } else {
        mdit::gpu::flash_attention_d128_bf16(
            q_buf.data(), nullptr, nullptr,
            gated ? gate_buf.data() : nullptr, out_bf16.data(), ws, batch,
            seq_len, seq_len, num_heads, num_kv_heads, gmode, causal,
            /*prequantized_kv=*/true, stream.get());
      }
    };

    for (int i = 0; i < warmup; ++i) {
      run_prequant();
      run_attn();
    }
    stream.synchronize();

    mdit::gpu::Event e0(dev, 0), e1(dev, 0), e2(dev, 0);
    e0.record(stream.get());
    for (int i = 0; i < iters; ++i) {
      run_prequant();
    }
    e1.record(stream.get());
    for (int i = 0; i < iters; ++i) {
      run_attn();
    }
    e2.record(stream.get());
    e2.synchronize();

    prequant_ms = e1.elapsed_ms_since(e0) / static_cast<float>(iters);
    attn_ms = e2.elapsed_ms_since(e1) / static_cast<float>(iters);
    double flops = 4.0 * static_cast<double>(batch) *
                   static_cast<double>(num_heads) *
                   static_cast<double>(seq_len) * static_cast<double>(seq_len) *
                   128.0;
    if (causal) {
      flops *= 0.5;
    }
    tflops = flops / (static_cast<double>(attn_ms) * 1.0e9);
  }
  nb::dict out;
  out["prequant_ms"] = prequant_ms;
  out["attn_ms"] = attn_ms;
  out["tflops"] = tflops;
  return out;
}

mdit::recipes::krea2::ResidencyMode parse_residency(const std::string &mode) {
  if (mode == "stage_partitioned") {
    return mdit::recipes::krea2::ResidencyMode::STAGE_PARTITIONED;
  }
  if (mode == "dit_resident") {
    return mdit::recipes::krea2::ResidencyMode::DIT_RESIDENT;
  }
  if (mode == "all_resident") {
    return mdit::recipes::krea2::ResidencyMode::ALL_RESIDENT;
  }
  throw std::invalid_argument(
      "Invalid residency mode (expected 'stage_partitioned', 'dit_resident', "
      "or 'all_resident'): " +
      mode);
}

nb::dict t2i4k_result_to_dict(const mdit::recipes::krea2::T2I4KResult &res) {
  nb::dict timings;
  timings["load_text_ms"] = res.timings.load_text_ms;
  timings["encode_text_ms"] = res.timings.encode_text_ms;
  timings["load_dit_ms"] = res.timings.load_dit_ms;
  timings["prepare_cond_ms"] = res.timings.prepare_cond_ms;
  timings["graph_capture_ms"] = res.timings.graph_capture_ms;
  timings["denoise_ms"] = res.timings.denoise_ms;
  timings["load_vae_ms"] = res.timings.load_vae_ms;
  timings["vae_decode_ms"] = res.timings.vae_decode_ms;
  timings["total_ms"] = res.timings.total_ms;

  nb::dict out;
  out["width"] = res.width;
  out["height"] = res.height;
  out["rgb_u8"] = nb::bytes(reinterpret_cast<const char *>(res.rgb_u8.data()),
                            res.rgb_u8.size());
  out["timings"] = timings;
  return out;
}

class PyKrea2T2I4KRecipe {
public:
  PyKrea2T2I4KRecipe(int device_id, std::string qwen3vl_path,
                     std::string dit_path, std::string vae_path,
                     std::vector<std::pair<std::string, float>> loras,
                     std::string residency) {
    mdit::recipes::krea2::T2I4KRecipeConfig cfg;
    cfg.qwen3vl_path = std::move(qwen3vl_path);
    cfg.dit_path = std::move(dit_path);
    cfg.vae_path = std::move(vae_path);
    cfg.residency = parse_residency(residency);
    for (const auto &[lp, strength] : loras) {
      cfg.loras.push_back(mdit::models::LoraSpec{lp, strength});
    }
    nb::gil_scoped_release release;
    recipe_ = std::make_unique<mdit::recipes::krea2::T2I4KRecipe>(
        mdit::gpu::device_from_ordinal(device_id), std::move(cfg));
  }

  double startup_load_ms() const { return recipe_->startup_load_ms(); }

  nb::dict generate(const mdit::recipes::krea2::T2I4KRequest &req,
                    nb::object on_progress) {
    mdit::recipes::krea2::ProgressCallback cb;
    if (!on_progress.is_none()) {
      cb = [&on_progress](const mdit::recipes::krea2::ProgressEvent &ev) {
        nb::gil_scoped_acquire gil;
        nb::dict d;
        d["stage"] = ev.stage;
        d["step"] = ev.step;
        d["total_steps"] = ev.total_steps;
        d["step_ms"] = ev.step_ms;
        d["elapsed_ms"] = ev.elapsed_ms;
        d["progress"] = ev.progress;
        on_progress(d);
      };
    }

    mdit::recipes::krea2::T2I4KResult res;
    {
      nb::gil_scoped_release release;
      res = recipe_->generate(req, cb);
    }
    return t2i4k_result_to_dict(res);
  }

private:
  std::unique_ptr<mdit::recipes::krea2::T2I4KRecipe> recipe_;
};

} // namespace

NB_MODULE(_native, m) {
  m.doc() = "mdit native C++/CUDA inference engine";
  m.def("cuda_device_count", &mdit::gpu::cuda_device_count);
  m.def("query_device_arch", [](int device_id) {
    return static_cast<int>(
        mdit::gpu::query_device_arch(mdit::gpu::device_from_ordinal(device_id)));
  });
  m.def("quantize_fp8_to_nvfp4", &quantize_fp8_to_nvfp4_py,
        nb::arg("device_id") = 0, nb::arg("fp8_bytes"),
        nb::arg("weight_scale"), nb::arg("rows"), nb::arg("cols"),
        nb::arg("comfy_blocked_scales") = true);
  m.def("quantize_bf16_to_nvfp4", &quantize_bf16_to_nvfp4_py,
        nb::arg("device_id") = 0, nb::arg("bf16_bytes"), nb::arg("rows"),
        nb::arg("cols"), nb::arg("comfy_blocked_scales") = true);
  m.def("bench_nvfp4_gemm", &bench_nvfp4_gemm_py, nb::arg("device_id") = 0,
        nb::arg("rows"), nb::arg("in_features"), nb::arg("out_features"),
        nb::arg("mode") = "w4a4", nb::arg("warmup") = 3, nb::arg("iters") = 10);
  m.def("bench_attention", &bench_attention_py, nb::arg("device_id") = 0,
        nb::arg("batch") = 1, nb::arg("seq_len"), nb::arg("num_heads"),
        nb::arg("num_kv_heads"), nb::arg("gated") = true,
        nb::arg("causal") = false, nb::arg("fused_nvfp4_out") = true,
        nb::arg("warmup") = 2, nb::arg("iters") = 5);

  nb::class_<mdit::recipes::krea2::T2I4KRequest>(m, "Krea2T2I4KRequest")
      .def(nb::init<>())
      .def_rw("positive_token_ids",
              &mdit::recipes::krea2::T2I4KRequest::positive_token_ids)
      .def_rw("positive_strip_prefix",
              &mdit::recipes::krea2::T2I4KRequest::positive_strip_prefix)
      .def_rw("negative_token_ids",
              &mdit::recipes::krea2::T2I4KRequest::negative_token_ids)
      .def_rw("negative_strip_prefix",
              &mdit::recipes::krea2::T2I4KRequest::negative_strip_prefix)
      .def_rw("width", &mdit::recipes::krea2::T2I4KRequest::width)
      .def_rw("height", &mdit::recipes::krea2::T2I4KRequest::height)
      .def_rw("steps", &mdit::recipes::krea2::T2I4KRequest::steps)
      .def_rw("cfg_scale", &mdit::recipes::krea2::T2I4KRequest::cfg_scale)
      .def_rw("shift", &mdit::recipes::krea2::T2I4KRequest::shift)
      .def_rw("seed", &mdit::recipes::krea2::T2I4KRequest::seed)
      .def_rw("vae_tile_size",
              &mdit::recipes::krea2::T2I4KRequest::vae_tile_size)
      .def_rw("vae_tile_overlap",
              &mdit::recipes::krea2::T2I4KRequest::vae_tile_overlap)
      .def_rw("use_cuda_graph",
              &mdit::recipes::krea2::T2I4KRequest::use_cuda_graph);

  nb::class_<PyKrea2T2I4KRecipe>(m, "Krea2T2I4KRecipe")
      .def(nb::init<int, std::string, std::string, std::string,
                    std::vector<std::pair<std::string, float>>, std::string>(),
           nb::arg("device_id") = 0, nb::arg("qwen3vl_path"),
           nb::arg("dit_path"), nb::arg("vae_path"),
           nb::arg("loras") = std::vector<std::pair<std::string, float>>{},
           nb::arg("residency") = "dit_resident")
      .def_prop_ro("startup_load_ms", &PyKrea2T2I4KRecipe::startup_load_ms)
      .def("generate", &PyKrea2T2I4KRecipe::generate, nb::arg("request"),
           nb::arg("on_progress") = nb::none());
}
