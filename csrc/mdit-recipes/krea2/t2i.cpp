#include "mdit-recipes/krea2/t2i.hpp"

#include "cuda/attention.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/runtime.hpp"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mdit::recipes::krea2 {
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

} // namespace

std::vector<float> compute_flux_simple_sigmas(int steps, float shift) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  constexpr int TIMESTEPS = 10000;
  const double exp_mu = std::exp(static_cast<double>(shift));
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
  NvtxScope nvtx("mdit::krea2::T2IRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::ALL_RESIDENT) {
    qwen_ = std::make_unique<models::Qwen3VLEncoder>(dev_, stream_.get(),
                                                     cfg_.qwen3vl_path);
    dit_ = std::make_unique<models::Krea2DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
    vae_ = std::make_unique<models::Wan21VAE>(dev_, stream_.get(), cfg_.vae_path);
  } else if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::Krea2DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
    vae_ = std::make_unique<models::Wan21VAE>(dev_, stream_.get(), cfg_.vae_path);
  }
  // STAGE_PARTITIONED defers all model loads to generate().
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

T2IResult T2IRecipe::generate(const T2IRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled) {
  NvtxScope total_nvtx("mdit::krea2::T2IRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 ||
      (req.height % 16) != 0) {
    throw std::invalid_argument(
        "Krea2 T2I requires positive width and height divisible by 16");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("Krea2 T2I requires steps > 0");
  }
  const int pos_txt_len =
      static_cast<int>(req.positive_token_ids.size()) - req.positive_strip_prefix;
  if (pos_txt_len <= 0) {
    throw std::invalid_argument("Invalid positive_token_ids / strip_prefix");
  }
  const bool use_cfg = (std::fabs(req.cfg_scale - 1.0F) > 1.0e-5F) &&
                       !req.negative_token_ids.empty();
  const int neg_txt_len =
      use_cfg ? (static_cast<int>(req.negative_token_ids.size()) -
                 req.negative_strip_prefix)
              : 0;
  if (use_cfg && neg_txt_len <= 0) {
    throw std::invalid_argument("Invalid negative_token_ids / strip_prefix");
  }

  const int lat_h = req.height / 8;
  const int lat_w = req.width / 8;
  const int max_txt_len = std::max(pos_txt_len, neg_txt_len);

  gpu::DeviceGuard guard(dev_);

  T2IResult result;
  result.width = req.width;
  result.height = req.height;

  // -------------------------------------------------------------------------
  // Stage 1: Qwen3-VL-4B FP8 text encoding (positive + optional negative)
  // -------------------------------------------------------------------------
  emit_progress(on_progress, "text_encode", 0, req.steps, 0.0, t_total0, 0.02);
  gpu::DeviceBuffer<__nv_bfloat16> pos_taps;
  gpu::DeviceBuffer<__nv_bfloat16> neg_taps;
  {
    std::unique_ptr<models::Qwen3VLEncoder> local_qwen;
    models::Qwen3VLEncoder *qwen_ptr = qwen_.get();
    if (qwen_ptr == nullptr) {
      NvtxScope s1_load("Stage1::LoadQwen3VL");
      const auto t0 = Clock::now();
      local_qwen = std::make_unique<models::Qwen3VLEncoder>(dev_, stream_.get(),
                                                            cfg_.qwen3vl_path);
      qwen_ptr = local_qwen.get();
      result.timings.load_text_ms = elapsed_ms(t0, Clock::now());
    }
    {
      NvtxScope s1_run("Stage1::EncodeQwen3VL");
      check_cancel(stream_, is_cancelled, "before text encode");
      const auto t0 = Clock::now();
      pos_taps = qwen_ptr->encode(stream_.get(), req.positive_token_ids,
                                  req.positive_strip_prefix);
      if (use_cfg) {
        check_cancel(stream_, is_cancelled, "before negative text encode");
        neg_taps = qwen_ptr->encode(stream_.get(), req.negative_token_ids,
                                    req.negative_strip_prefix);
      }
      result.timings.encode_text_ms = elapsed_ms(t0, Clock::now());
    }
    check_cancel(stream_, is_cancelled, "after text encode");
    // local_qwen destroyed here in STAGE_PARTITIONED / DIT_RESIDENT modes.
  }

  // -------------------------------------------------------------------------
  // Stage 2: Krea 2 DiT NVFP4 + Per-Step CUDA Graph Denoising (+ optional CFG)
  // -------------------------------------------------------------------------
  const std::size_t latent_elems =
      static_cast<std::size_t>(16) * lat_h * lat_w;
  gpu::DeviceBuffer<float> latent_f32(dev_, latent_elems);
  gpu::DeviceBuffer<float> velocity_pos_f32(dev_, latent_elems);
  gpu::DeviceBuffer<float> velocity_neg_f32;
  if (use_cfg) {
    velocity_neg_f32 = gpu::DeviceBuffer<float>(dev_, latent_elems);
  }

  {
    std::unique_ptr<models::Krea2DiT> local_dit;
    models::Krea2DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      NvtxScope s2_load("Stage2::LoadKrea2DiT_AndMergeLoRAs");
      const auto t0 = Clock::now();
      local_dit = std::make_unique<models::Krea2DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
      dit_ptr = local_dit.get();
      result.timings.load_dit_ms = elapsed_ms(t0, Clock::now());
    }

    models::Krea2Conditioning cond_pos;
    models::Krea2Conditioning cond_neg;
    {
      NvtxScope s2_cond("Stage2::PrepareConditioning");
      const auto t0 = Clock::now();
      cond_pos = dit_ptr->prepare_conditioning(
          blas_.get(), stream_.get(), pos_taps.data(), pos_txt_len, lat_h,
          lat_w);
      pos_taps = gpu::DeviceBuffer<__nv_bfloat16>{};
      if (use_cfg) {
        cond_neg = dit_ptr->prepare_conditioning(
            blas_.get(), stream_.get(), neg_taps.data(), neg_txt_len, lat_h,
            lat_w);
        neg_taps = gpu::DeviceBuffer<__nv_bfloat16>{};
      }
      result.timings.prepare_cond_ms = elapsed_ms(t0, Clock::now());
    }
    emit_progress(on_progress, "prepare_cond", 0, req.steps,
                  result.timings.prepare_cond_ms, t_total0, 0.06);

    auto ws = dit_ptr->allocate_workspace(max_txt_len, lat_h, lat_w);
    gpu::fill_seeded_normal_f32(stream_.get(), latent_f32.data(), latent_elems,
                                req.seed);
    stream_.synchronize();

    const std::vector<float> sigmas =
        compute_flux_simple_sigmas(req.steps, req.shift);

    auto emit_one_step = [&](cudaStream_t s, int step) {
      const float sigma = sigmas[static_cast<std::size_t>(step)];
      const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
      const float dt = sigma_next - sigma;
      dit_ptr->forward_step(blas_.get(), s, latent_f32.data(), sigma, cond_pos,
                            ws, velocity_pos_f32.data());
      if (use_cfg) {
        dit_ptr->forward_step(blas_.get(), s, latent_f32.data(), sigma,
                              cond_neg, ws, velocity_neg_f32.data());
        gpu::flow_euler_cfg_step_f32(s, latent_f32.data(),
                                     velocity_pos_f32.data(),
                                     velocity_neg_f32.data(), latent_elems,
                                     req.cfg_scale, dt);
      } else {
        gpu::flow_euler_step_f32(s, latent_f32.data(), velocity_pos_f32.data(),
                                 latent_elems, dt);
      }
    };

    if (req.use_cuda_graph) {
      // Capture one CUDA Graph per step so each step runs with zero host gaps
      // while allowing real-time per-step SSE progress reporting!
      std::vector<cudaGraph_t> graphs(static_cast<std::size_t>(req.steps),
                                      nullptr);
      std::vector<cudaGraphExec_t> execs(static_cast<std::size_t>(req.steps),
                                         nullptr);
      auto cleanup_graphs = [&]() noexcept {
        for (cudaGraphExec_t e : execs) {
          if (e != nullptr) cudaGraphExecDestroy(e);
        }
        for (cudaGraph_t g : graphs) {
          if (g != nullptr) cudaGraphDestroy(g);
        }
      };

      try {
        {
          NvtxScope s2_cap("Stage2::CapturePerStepCudaGraphs");
          const auto t0 = Clock::now();
          for (int step = 0; step < req.steps; ++step) {
            check_cancel(stream_, is_cancelled, "during graph capture");
            gpu::check_cuda(
                cudaStreamBeginCapture(stream_.get(),
                                       cudaStreamCaptureModeThreadLocal),
                "Begin per-step CUDA Graph capture");
            emit_one_step(stream_.get(), step);
            gpu::check_cuda(
                cudaStreamEndCapture(stream_.get(),
                                     &graphs[static_cast<std::size_t>(step)]),
                "End per-step CUDA Graph capture");
            gpu::check_cuda(
                cudaGraphInstantiate(&execs[static_cast<std::size_t>(step)],
                                     graphs[static_cast<std::size_t>(step)],
                                     nullptr, nullptr, 0),
                "Instantiate per-step CUDA Graph");
          }
          result.timings.graph_capture_ms = elapsed_ms(t0, Clock::now());
        }
        {
          NvtxScope s2_run("Stage2::DenoiseGraphLoop");
          const auto t_denoise0 = Clock::now();
          for (int step = 0; step < req.steps; ++step) {
            check_cancel(stream_, is_cancelled, "before denoise step");
            const auto t_step0 = Clock::now();
            gpu::check_cuda(
                cudaGraphLaunch(execs[static_cast<std::size_t>(step)],
                                stream_.get()),
                "Launch step CUDA Graph");
            stream_.synchronize();
            check_cancel(stream_, is_cancelled, "after denoise step");
            const double step_ms = elapsed_ms(t_step0, Clock::now());
            const double frac =
                0.06 + 0.88 * static_cast<double>(step + 1) /
                           static_cast<double>(req.steps);
            emit_progress(on_progress, "denoise", step + 1, req.steps, step_ms,
                          t_total0, frac);
          }
          result.timings.denoise_ms = elapsed_ms(t_denoise0, Clock::now());
        }
      } catch (...) {
        cleanup_graphs();
        throw;
      }
      cleanup_graphs();
    } else {
      NvtxScope s2_run("Stage2::DenoiseEager");
      const auto t_denoise0 = Clock::now();
      for (int step = 0; step < req.steps; ++step) {
        check_cancel(stream_, is_cancelled, "before eager denoise step");
        const auto t_step0 = Clock::now();
        emit_one_step(stream_.get(), step);
        stream_.synchronize();
        check_cancel(stream_, is_cancelled, "after eager denoise step");
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const double frac =
            0.06 +
            0.88 * static_cast<double>(step + 1) / static_cast<double>(req.steps);
        emit_progress(on_progress, "denoise", step + 1, req.steps, step_ms,
                      t_total0, frac);
      }
      result.timings.denoise_ms = elapsed_ms(t_denoise0, Clock::now());
    }
    // ws and local_dit destroyed here before Stage 3 VAE!
  }
  velocity_pos_f32 = gpu::DeviceBuffer<float>{};
  velocity_neg_f32 = gpu::DeviceBuffer<float>{};

  // -------------------------------------------------------------------------
  // Stage 3: Wan2.1 VAE Tiled 2D NHWC Decode -> [H, W, 3] RGB uint8
  // -------------------------------------------------------------------------
  check_cancel(stream_, is_cancelled, "before VAE decode");
  emit_progress(on_progress, "vae_decode", req.steps, req.steps, 0.0, t_total0,
                0.95);
  {
    std::unique_ptr<models::Wan21VAE> local_vae;
    models::Wan21VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      NvtxScope s3_load("Stage3::LoadWan21VAE");
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Wan21VAE>(dev_, stream_.get(),
                                                     cfg_.vae_path);
      vae_ptr = local_vae.get();
      result.timings.load_vae_ms = elapsed_ms(t0, Clock::now());
    }
    {
      NvtxScope s3_run("Stage3::DecodeWan21VAE");
      const auto t0 = Clock::now();
      result.rgb_u8 = vae_ptr->decode_tiled_to_rgb_u8(
          blas_.get(), stream_.get(), latent_f32.data(), lat_h, lat_w,
          req.vae_tile_size, req.vae_tile_overlap, is_cancelled);
      result.timings.vae_decode_ms = elapsed_ms(t0, Clock::now());
    }
  }

  result.timings.total_ms = elapsed_ms(t_total0, Clock::now());
  return result;
}

void check_cancel(gpu::Stream &stream, const CancelCheck &is_cancelled,
                  const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

} // namespace mdit::recipes::krea2
