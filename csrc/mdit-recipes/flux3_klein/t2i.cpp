#include "mdit-recipes/flux3_klein/t2i.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/runtime.hpp"

#include <nvtx3/nvToolsExt.h>

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mdit::recipes::flux3_klein {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct NvtxScope {
  explicit NvtxScope(const char *name) { nvtxRangePushA(name); }
  ~NvtxScope() { nvtxRangePop(); }
};

void emit_progress(const ProgressCallback &cb, const std::string &stage,
                   int step, int total_steps, double step_ms,
                   Clock::time_point t_start, double progress) {
  if (!cb) {
    return;
  }
  cb(ProgressEvent{stage, step, total_steps, step_ms,
                   elapsed_ms(t_start, Clock::now()), progress});
}

void check_cancel(gpu::Stream &stream, const CancelCheck &is_cancelled,
                  const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

models::Qwen3VLConfig flux3_qwen3vl_config() {
  models::Qwen3VLConfig cfg;
  cfg.num_layers_to_run = 32;
  cfg.tap_layers = {4, 8, 12, 16, 20, 24, 28, 32};
  return cfg;
}

} // namespace

std::vector<float> compute_flux3_sigmas(int steps, float alpha) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  if (alpha <= 0.0F) {
    throw std::invalid_argument("alpha must be > 0");
  }
  constexpr int TIMESTEPS = 10000;
  const double exp_mu = static_cast<double>(alpha); // mu = ln(alpha)
  auto flux_sigma = [&](int idx) -> float {
    const double t =
        static_cast<double>(idx + 1) / static_cast<double>(TIMESTEPS);
    const double s = exp_mu / (exp_mu + (1.0 / t - 1.0));
    return static_cast<float>(s);
  };

  std::vector<float> sigmas;
  sigmas.reserve(static_cast<std::size_t>(steps) + 1U);
  const double ss = static_cast<double>(TIMESTEPS) / static_cast<double>(steps);
  for (int x = 0; x < steps; ++x) {
    const int idx =
        TIMESTEPS - 1 - static_cast<int>(static_cast<double>(x) * ss);
    sigmas.push_back(flux_sigma(idx));
  }
  sigmas.push_back(0.0F);
  return sigmas;
}

T2IRecipe::T2IRecipe(DeviceId dev, T2IRecipeConfig config)
    : dev_(dev), cfg_(std::move(config)), stream_(dev), blas_(dev) {
  NvtxScope nvtx("mdit::flux3_klein::T2IRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::ALL_RESIDENT) {
    qwen_ = std::make_unique<models::Qwen3VLEncoder>(
        dev_, blas_.get(), stream_.get(), cfg_.qwen3vl_path,
        flux3_qwen3vl_config());
    dit_ = std::make_unique<models::Flux3DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path);
    vae_ = std::make_unique<models::Flux2VAE>(dev_, stream_.get(),
                                              cfg_.vae_path);
  } else if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::Flux3DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path);
    vae_ = std::make_unique<models::Flux2VAE>(dev_, stream_.get(),
                                              cfg_.vae_path);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

T2IResult T2IRecipe::generate(const T2IRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled) {
  NvtxScope total_nvtx("mdit::flux3_klein::T2IRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 ||
      (req.height % 16) != 0) {
    throw std::invalid_argument(
        "FLUX.3 Klein T2I requires positive width and height divisible by 16");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("FLUX.3 Klein T2I requires steps > 0");
  }
  const int txt_len = static_cast<int>(req.token_ids.size());
  if (txt_len <= 0) {
    throw std::invalid_argument("FLUX.3 Klein T2I requires non-empty token_ids");
  }
  const int valid_len =
      (req.valid_len > 0 && req.valid_len <= txt_len) ? req.valid_len : txt_len;

  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const int img_tokens = lat_h * lat_w;
  const std::size_t latent_elems =
      128ULL * static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);

  gpu::DeviceGuard guard(dev_);
  T2ITimings timings;

  // ==========================================================================
  // Stage 1: Qwen3-VL-4B text encoding (8 layer taps -> [txt_len, 20480] BF16)
  // ==========================================================================
  emit_progress(on_progress, "text_encode", 0, req.steps, 0.0, t_total0, 0.02);
  gpu::DeviceBuffer<__nv_bfloat16> qwen_taps;
  {
    NvtxScope nvtx("stage1_qwen3vl");
    std::unique_ptr<models::Qwen3VLEncoder> local_qwen;
    models::Qwen3VLEncoder *qwen_ptr = qwen_.get();
    if (qwen_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_qwen = std::make_unique<models::Qwen3VLEncoder>(
          dev_, blas_.get(), stream_.get(), cfg_.qwen3vl_path,
          flux3_qwen3vl_config());
      timings.load_text_ms = elapsed_ms(t0, Clock::now());
      qwen_ptr = local_qwen.get();
    }
    check_cancel(stream_, is_cancelled, "after Qwen3-VL load");
    const auto t_enc0 = Clock::now();
    qwen_taps = qwen_ptr->encode(stream_.get(), req.token_ids,
                                 /*strip_prefix=*/0, valid_len);
    timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after text encode");
  emit_progress(on_progress, "prepare_cond", 0, req.steps,
                timings.encode_text_ms, t_total0, 0.08);

  // ==========================================================================
  // Stage 2: Flux3DiT conditioning + distilled 16-step Euler denoising
  // ==========================================================================
  gpu::DeviceBuffer<float> latent(dev_, latent_elems);
  {
    NvtxScope nvtx("stage2_flux3_dit");
    std::unique_ptr<models::Flux3DiT> local_dit;
    models::Flux3DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_dit = std::make_unique<models::Flux3DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path);
      timings.load_dit_ms = elapsed_ms(t0, Clock::now());
      dit_ptr = local_dit.get();
    }
    check_cancel(stream_, is_cancelled, "after Flux3DiT load");

    const auto t_prep0 = Clock::now();
    auto cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_taps.data(), txt_len, lat_h, lat_w);
    qwen_taps.reset();
    auto ws = dit_ptr->allocate_workspace(txt_len, lat_h, lat_w);
    gpu::DeviceBuffer<float> velocity(dev_, latent_elems);
    gpu::DeviceBuffer<float> d_step_params(dev_, 4);
    gpu::PinnedBuffer<float> h_step_params(4);

    // Initial Gaussian noise N(0, 1)
    gpu::fill_seeded_normal_f32(stream_.get(), latent.data(), latent_elems,
                                req.seed);
    stream_.synchronize();
    timings.prepare_cond_ms = elapsed_ms(t_prep0, Clock::now());

    const std::vector<float> sigmas = compute_flux3_sigmas(req.steps, req.alpha);

    // Bypass monolithic CUDA Graph for large resolutions on Windows so single
    // graph replays stay well below Windows WDDM 2s TDR timeout.
#ifdef _WIN32
    const int graph_max_tokens =
        (gpu::query_device_arch(dev_) == gpu::GpuArch::SM86) ? 6144 : 12288;
    const bool use_graph = req.use_cuda_graph && (req.steps >= 2) &&
                           (img_tokens <= graph_max_tokens);
#else
    const bool use_graph = req.use_cuda_graph && (req.steps >= 2);
#endif

    auto upload_step_params = [&](int step_idx) {
      const float sigma = sigmas[static_cast<std::size_t>(step_idx)];
      const float target = sigmas[static_cast<std::size_t>(step_idx + 1)];
      h_step_params.data()[0] = sigma * 1000.0F;
      h_step_params.data()[1] = target * 1000.0F;
      h_step_params.data()[2] = 0.0F;
      h_step_params.data()[3] = target - sigma;
      gpu::check_cuda(
          cudaMemcpyAsync(d_step_params.data(), h_step_params.data(),
                          4U * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload FLUX.3 step params");
    };

    auto run_step_ops = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent.data(),
                                d_step_params.data(), cond, ws,
                                velocity.data());
      gpu::flow_euler_step_ptr_f32(stream_.get(), latent.data(),
                                   velocity.data(), latent_elems,
                                   d_step_params.data() + 3);
    };

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    struct GraphGuard {
      cudaGraph_t &g;
      cudaGraphExec_t &ge;
      ~GraphGuard() {
        if (ge != nullptr) {
          cudaGraphExecDestroy(ge);
        }
        if (g != nullptr) {
          cudaGraphDestroy(g);
        }
      }
    } graph_guard{graph, graph_exec};

    const auto t_den0 = Clock::now();
    for (int s = 0; s < req.steps; ++s) {
      check_cancel(stream_, is_cancelled, "during denoise");
      const auto ts0 = Clock::now();
      upload_step_params(s);

      if (s == 0 || !use_graph) {
        // Step 0 warms up cuBLAS/workspace eagerly; also used when graph is disabled.
        run_step_ops();
        stream_.synchronize();
      } else {
        if (graph_exec == nullptr) {
          const auto tc0 = Clock::now();
          gpu::check_cuda(
              cudaStreamBeginCapture(stream_.get(),
                                     cudaStreamCaptureModeThreadLocal),
              "Begin FLUX.3 CUDA Graph capture");
          run_step_ops();
          gpu::check_cuda(cudaStreamEndCapture(stream_.get(), &graph),
                          "End FLUX.3 CUDA Graph capture");
          gpu::check_cuda(
              cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
              "Instantiate FLUX.3 CUDA Graph");
          timings.graph_capture_ms = elapsed_ms(tc0, Clock::now());
        }
        gpu::check_cuda(cudaGraphLaunch(graph_exec, stream_.get()),
                        "Launch FLUX.3 CUDA Graph");
        stream_.synchronize();
      }

      const double step_ms = elapsed_ms(ts0, Clock::now());
      const double prog =
          0.10 + 0.80 * (static_cast<double>(s + 1) / static_cast<double>(req.steps));
      emit_progress(on_progress, "denoise", s + 1, req.steps, step_ms, t_total0,
                    prog);
    }
    timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }

  check_cancel(stream_, is_cancelled, "after denoise");
  emit_progress(on_progress, "vae_decode", req.steps, req.steps, 0.0, t_total0,
                0.92);

  // ==========================================================================
  // Stage 3: FLUX.2 VAE tiled decode -> [H, W, 3] RGB8
  // ==========================================================================
  std::vector<std::uint8_t> rgb;
  {
    NvtxScope nvtx("stage3_flux2_vae");
    std::unique_ptr<models::Flux2VAE> local_vae;
    models::Flux2VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Flux2VAE>(dev_, stream_.get(),
                                                     cfg_.vae_path);
      timings.load_vae_ms = elapsed_ms(t0, Clock::now());
      vae_ptr = local_vae.get();
    }
    check_cancel(stream_, is_cancelled, "after Flux2VAE load");
    const auto t_dec0 = Clock::now();
    rgb = vae_ptr->decode_tiled_to_rgb_u8(
        blas_.get(), stream_.get(), latent.data(), lat_h, lat_w,
        req.vae_tile_size, req.vae_tile_overlap, is_cancelled);
    timings.vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }

  timings.total_ms = elapsed_ms(t_total0, Clock::now());
  emit_progress(on_progress, "vae_decode", req.steps, req.steps,
                timings.vae_decode_ms, t_total0, 1.0);

  T2IResult result;
  result.width = req.width;
  result.height = req.height;
  result.rgb_u8 = std::move(rgb);
  result.timings = timings;
  return result;
}

} // namespace mdit::recipes::flux3_klein
