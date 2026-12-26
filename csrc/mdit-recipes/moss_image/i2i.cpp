#include "mdit-recipes/moss_image/i2i.hpp"

#include "cuda/arch_dispatch.hpp"
#include "cuda/dit_ops.hpp"
#include "cuda/runtime.hpp"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace mdit::recipes::moss_image {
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

void check_cancel_i2i(gpu::Stream &stream, const CancelCheck &is_cancelled,
                      const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

double time_snr_shift(double shift, double t) {
  if (shift == 1.0) {
    return t;
  }
  return (shift * t) / (1.0 + (shift - 1.0) * t);
}

double percent_to_sigma_discrete_flow(double shift, double percent) {
  if (percent <= 0.0) {
    return 1.0;
  }
  if (percent >= 1.0) {
    return 0.0;
  }
  return time_snr_shift(shift, 1.0 - percent);
}

double er_sde_noise_scaler(double x) {
  return x * (std::exp(std::pow(x, 0.3)) + 10.0);
}

void validate_image(const ImageInput &img, const char *label) {
  if (img.width <= 0 || img.height <= 0 || (img.width % 16) != 0 ||
      (img.height % 16) != 0) {
    throw std::invalid_argument(
        std::string(label) +
        " requires positive width and height divisible by 16");
  }
  const std::size_t expected =
      static_cast<std::size_t>(img.width) * img.height * 3U;
  if (img.rgb_u8.size() != expected) {
    throw std::invalid_argument(std::string(label) +
                                " RGB buffer size mismatch");
  }
}

struct CapturedGraph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~CapturedGraph() {
    if (exec != nullptr) {
      cudaGraphExecDestroy(exec);
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
  }
  CapturedGraph() = default;
  CapturedGraph(const CapturedGraph &) = delete;
  CapturedGraph &operator=(const CapturedGraph &) = delete;

  template <typename Fn>
  double capture_and_launch(cudaStream_t stream, Fn &&fn) {
    double cap_ms = 0.0;
    if (exec == nullptr) {
      const auto tc0 = Clock::now();
      gpu::check_cuda(
          cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
          "Begin MOSS-Image I2I CUDA Graph capture");
      fn();
      gpu::check_cuda(cudaStreamEndCapture(stream, &graph),
                      "End MOSS-Image I2I CUDA Graph capture");
      gpu::check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                      "Instantiate MOSS-Image I2I CUDA Graph");
      cap_ms = elapsed_ms(tc0, Clock::now());
    }
    gpu::check_cuda(cudaGraphLaunch(exec, stream),
                    "Launch MOSS-Image I2I CUDA Graph");
    return cap_ms;
  }
};

} // namespace

I2IRecipe::I2IRecipe(DeviceId dev, T2IRecipeConfig config)
    : dev_(dev), cfg_(std::move(config)), stream_(dev), blas_(dev) {
  NvtxScope nvtx("mdit::moss_image::I2IRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::ALL_RESIDENT) {
    qwen_ = std::make_unique<models::Qwen35Encoder>(dev_, stream_.get(),
                                                    cfg_.qwen35_path);
    dit_ = std::make_unique<models::MossImageDiT>(
        dev_, stream_.get(), cfg_.dit_path, models::MossDiTConfig{},
        blas_.get(), cfg_.loras);
    vae_ = std::make_unique<models::Flux2VAE>(
        dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
        /*load_encoder=*/true);
  } else if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::MossImageDiT>(
        dev_, stream_.get(), cfg_.dit_path, models::MossDiTConfig{},
        blas_.get(), cfg_.loras);
    vae_ = std::make_unique<models::Flux2VAE>(
        dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
        /*load_encoder=*/true);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

I2IResult I2IRecipe::generate(const I2IRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled) {
  NvtxScope total_nvtx("mdit::moss_image::I2IRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel_i2i(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 ||
      (req.height % 16) != 0) {
    throw std::invalid_argument(
        "MOSS-Image I2I requires positive width and height divisible by 16");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("MOSS-Image I2I requires steps > 0");
  }
  if (!std::isfinite(req.denoise) || req.denoise <= 0.0F ||
      req.denoise > 1.0F) {
    throw std::invalid_argument("MOSS-Image I2I requires denoise in (0, 1]");
  }
  if (req.pos_token_ids.empty()) {
    throw std::invalid_argument(
        "MOSS-Image I2I requires non-empty pos_token_ids");
  }
  const bool use_cfg = std::fabs(req.cfg_scale - 1.0F) > 1.0e-5F;
  if (use_cfg && req.neg_token_ids.empty()) {
    throw std::invalid_argument(
        "MOSS-Image I2I with cfg_scale != 1.0 requires non-empty neg_token_ids");
  }

  const bool is_edit_mode = (req.mode == I2IMode::EDIT);
  const bool need_sdedit = (!is_edit_mode) || (req.denoise <= 0.9999F);
  if (is_edit_mode) {
    if (req.ref_images.empty()) {
      throw std::invalid_argument(
          "MOSS-Image I2I edit mode requires at least 1 reference image");
    }
    for (const auto &ri : req.ref_images) {
      validate_image(ri, "reference_image");
    }
  }
  if (need_sdedit && !(is_edit_mode && req.reuse_first_ref_as_init)) {
    validate_image(req.init_image, "init_image");
    if (req.init_image.width != req.width ||
        req.init_image.height != req.height) {
      throw std::invalid_argument(
          "MOSS-Image I2I init_image dimensions must match output size");
    }
  }

  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const int img_tokens = lat_h * lat_w;
  const std::size_t latent_elems =
      128ULL * static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
  const int pos_len = static_cast<int>(req.pos_token_ids.size());
  const int neg_len = static_cast<int>(req.neg_token_ids.size());

  gpu::DeviceGuard guard(dev_);
  I2ITimings timings;

  // ==========================================================================
  // Stage 0: FLUX.2 VAE Encode (reference images and/or SDEdit init image)
  // ==========================================================================
  emit_progress(on_progress, "vae_encode", 0, req.steps, 0.0, t_total0, 0.02);
  std::vector<gpu::DeviceBuffer<float>> ref_latents;
  std::vector<std::pair<int, int>> ref_lat_shapes;
  gpu::DeviceBuffer<float> init_latent;
  {
    NvtxScope nvtx("stage0_flux2_vae_encode");
    std::unique_ptr<models::Flux2VAE> local_vae;
    models::Flux2VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Flux2VAE>(
          dev_, stream_.get(), cfg_.vae_path, 1.0e-4F, std::nullopt,
          /*load_encoder=*/true);
      timings.load_vae_ms += elapsed_ms(t0, Clock::now());
      vae_ptr = local_vae.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Flux2VAE encode load");

    const auto t_enc0 = Clock::now();
    if (is_edit_mode) {
      ref_latents.reserve(req.ref_images.size());
      ref_lat_shapes.reserve(req.ref_images.size());
      for (const auto &img : req.ref_images) {
        check_cancel_i2i(stream_, is_cancelled, "during Flux2VAE ref encode");
        ref_latents.push_back(vae_ptr->encode_tiled_from_rgb_u8(
            blas_.get(), stream_.get(), img.rgb_u8.data(), img.height,
            img.width, req.vae_tile_size, req.vae_tile_overlap, is_cancelled));
        ref_lat_shapes.emplace_back(img.height / 16, img.width / 16);
      }
    }
    if (need_sdedit) {
      if (is_edit_mode && req.reuse_first_ref_as_init &&
          !ref_latents.empty() && ref_lat_shapes[0].first == lat_h &&
          ref_lat_shapes[0].second == lat_w) {
        init_latent = gpu::DeviceBuffer<float>(dev_, ref_latents[0].size());
        gpu::check_cuda(
            cudaMemcpyAsync(init_latent.data(), ref_latents[0].data(),
                            init_latent.bytes(), cudaMemcpyDeviceToDevice,
                            stream_.get()),
            "Clone ref_latent[0] to init_latent");
        stream_.synchronize();
      } else {
        init_latent = vae_ptr->encode_tiled_from_rgb_u8(
            blas_.get(), stream_.get(), req.init_image.rgb_u8.data(),
            req.init_image.height, req.init_image.width, req.vae_tile_size,
            req.vae_tile_overlap, is_cancelled);
      }
    }
    timings.vae_encode_ms = elapsed_ms(t_enc0, Clock::now());
  }
  check_cancel_i2i(stream_, is_cancelled, "after VAE encode");

  // ==========================================================================
  // Stage 1: Qwen3.5-9B text encoding (positive + negative when CFG enabled)
  // ==========================================================================
  emit_progress(on_progress, "text_encode", 0, req.steps,
                timings.vae_encode_ms, t_total0, 0.05);
  gpu::DeviceBuffer<__nv_bfloat16> qwen_pos;
  gpu::DeviceBuffer<__nv_bfloat16> qwen_neg;
  {
    NvtxScope nvtx("stage1_qwen35");
    std::unique_ptr<models::Qwen35Encoder> local_qwen;
    models::Qwen35Encoder *qwen_ptr = qwen_.get();
    if (qwen_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_qwen = std::make_unique<models::Qwen35Encoder>(dev_, stream_.get(),
                                                           cfg_.qwen35_path);
      timings.load_text_ms = elapsed_ms(t0, Clock::now());
      qwen_ptr = local_qwen.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Qwen3.5 load");
    const auto t_enc0 = Clock::now();
    qwen_pos = qwen_ptr->encode(blas_.get(), stream_.get(), req.pos_token_ids);
    if (use_cfg) {
      qwen_neg =
          qwen_ptr->encode(blas_.get(), stream_.get(), req.neg_token_ids);
    }
    timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
  }
  check_cancel_i2i(stream_, is_cancelled, "after text encode");
  emit_progress(on_progress, "prepare_cond", 0, req.steps,
                timings.encode_text_ms, t_total0, 0.09);

  // ==========================================================================
  // Stage 2: MOSS-Image DiT (LoRA-merged + optional t=0 ref_kv) + Denoise Loop
  // ==========================================================================
  gpu::DeviceBuffer<float> latent(dev_, latent_elems);
  {
    NvtxScope nvtx("stage2_moss_dit_i2i");
    std::unique_ptr<models::MossImageDiT> local_dit;
    models::MossImageDiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_dit = std::make_unique<models::MossImageDiT>(
          dev_, stream_.get(), cfg_.dit_path, models::MossDiTConfig{},
          blas_.get(), cfg_.loras);
      timings.load_dit_ms = elapsed_ms(t0, Clock::now());
      dit_ptr = local_dit.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after MossImageDiT load");

    const auto t_prep0 = Clock::now();
    auto cond_pos = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_pos.data(), pos_len, lat_h, lat_w);
    qwen_pos.reset();
    models::MossConditioning cond_neg;
    if (use_cfg) {
      cond_neg = dit_ptr->prepare_conditioning(
          blas_.get(), stream_.get(), qwen_neg.data(), neg_len, lat_h, lat_w);
      qwen_neg.reset();
    }
    timings.prepare_cond_ms = elapsed_ms(t_prep0, Clock::now());

    models::MossRefKV ref_kv;
    if (is_edit_mode && !ref_latents.empty()) {
      NvtxScope ref_nvtx("preprocess_refs");
      emit_progress(on_progress, "preprocess_refs", 0, req.steps,
                    timings.prepare_cond_ms, t_total0, 0.11);
      std::vector<models::MossRefLatentView> ref_views;
      ref_views.reserve(ref_latents.size());
      for (std::size_t i = 0; i < ref_latents.size(); ++i) {
        ref_views.push_back(models::MossRefLatentView{
            ref_latents[i].data(), ref_lat_shapes[i].first,
            ref_lat_shapes[i].second});
      }
      const auto t_ref0 = Clock::now();
      ref_kv = dit_ptr->preprocess_refs(blas_.get(), stream_.get(), ref_views);
      timings.preprocess_refs_ms = elapsed_ms(t_ref0, Clock::now());
      ref_latents.clear();
    }
    check_cancel_i2i(stream_, is_cancelled, "after preprocess_refs");

    const int max_txt = use_cfg ? std::max(pos_len, neg_len) : pos_len;
    auto ws = dit_ptr->allocate_workspace(max_txt, lat_h, lat_w,
                                          ref_kv.ref_tokens);

    gpu::DeviceBuffer<float> v_cond(dev_, latent_elems);
    gpu::DeviceBuffer<float> v_uncond;
    if (use_cfg) {
      v_uncond = gpu::DeviceBuffer<float>(dev_, latent_elems);
    }
    gpu::DeviceBuffer<float> old_denoised;
    gpu::DeviceBuffer<float> old_denoised_d;
    gpu::DeviceBuffer<float> step_noise;
    if (req.sampler == SamplerType::ER_SDE) {
      old_denoised = gpu::DeviceBuffer<float>(dev_, latent_elems);
      old_denoised_d = gpu::DeviceBuffer<float>(dev_, latent_elems);
      step_noise = gpu::DeviceBuffer<float>(dev_, latent_elems);
    }

    gpu::DeviceBuffer<float> d_timestep(dev_, 1);
    gpu::PinnedBuffer<float> h_timestep(1);

    std::vector<float> sigmas = compute_moss_sigmas_denoise(
        req.steps, req.shift, req.scheduler, req.denoise);
    if (req.sampler == SamplerType::ER_SDE && !sigmas.empty() &&
        sigmas[0] >= 1.0F) {
      sigmas[0] = static_cast<float>(
          percent_to_sigma_discrete_flow(req.shift, 1.0e-4));
    }

    gpu::fill_seeded_normal_f32(stream_.get(), latent.data(), latent_elems,
                                req.seed);
    if (need_sdedit && req.denoise <= 0.9999F) {
      gpu::flow_init_sdedit_f32(stream_.get(), init_latent.data(),
                                latent.data(), latent_elems, sigmas[0]);
      latent = std::move(init_latent);
    } else {
      init_latent.reset();
    }
    stream_.synchronize();

    std::vector<double> er_lambdas(sigmas.size(), 0.0);
    if (req.sampler == SamplerType::ER_SDE) {
      for (std::size_t i = 0; i < sigmas.size(); ++i) {
        const double s = static_cast<double>(sigmas[i]);
        er_lambdas[i] = (s > 0.0 && s < 1.0) ? (s / (1.0 - s)) : 0.0;
      }
    }

    const int slg_layer =
        (req.slg_layer >= 0 && req.slg_layer < dit_ptr->config().num_layers)
            ? req.slg_layer
            : -1;
    const double sigma_slg_start =
        percent_to_sigma_discrete_flow(req.shift, req.slg_start_percent);
    const double sigma_slg_end =
        percent_to_sigma_discrete_flow(req.shift, req.slg_end_percent);

#ifdef _WIN32
    const int graph_max_tokens =
        (gpu::query_device_arch(dev_) == gpu::GpuArch::SM86) ? 6144 : 12288;
    const bool use_graph = req.use_cuda_graph && (req.steps >= 2) &&
                           ((img_tokens + ref_kv.ref_tokens) <= graph_max_tokens);
#else
    const bool use_graph = req.use_cuda_graph && (req.steps >= 2);
#endif

    const models::MossRefKV *ref_kv_ptr =
        (ref_kv.ref_tokens > 0) ? &ref_kv : nullptr;

    CapturedGraph cond_graph;
    CapturedGraph uncond_norm_graph;
    CapturedGraph uncond_slg_graph;

    auto run_cond = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent.data(),
                                d_timestep.data(), cond_pos, ws, v_cond.data(),
                                /*skip_layer=*/-1, ref_kv_ptr);
    };
    auto run_uncond_norm = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent.data(),
                                d_timestep.data(), cond_neg, ws,
                                v_uncond.data(), /*skip_layer=*/-1, ref_kv_ptr);
    };
    auto run_uncond_slg = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent.data(),
                                d_timestep.data(), cond_neg, ws,
                                v_uncond.data(), /*skip_layer=*/slg_layer,
                                ref_kv_ptr);
    };

    const auto t_den0 = Clock::now();
    for (int s = 0; s < req.steps; ++s) {
      check_cancel_i2i(stream_, is_cancelled, "during denoise");
      const auto ts0 = Clock::now();

      const float sigma = sigmas[static_cast<std::size_t>(s)];
      const float sigma_next = sigmas[static_cast<std::size_t>(s + 1)];
      h_timestep.data()[0] = sigma * 1000.0F;
      gpu::check_cuda(cudaMemcpyAsync(d_timestep.data(), h_timestep.data(),
                                      sizeof(float), cudaMemcpyHostToDevice,
                                      stream_.get()),
                      "Upload MOSS I2I timestep");

      const bool use_slg = use_cfg && (slg_layer >= 0) &&
                           (static_cast<double>(sigma) <= sigma_slg_start) &&
                           (static_cast<double>(sigma) >= sigma_slg_end);

      if (s == 0 || !use_graph) {
        run_cond();
        if (use_cfg) {
          if (use_slg) {
            run_uncond_slg();
          } else {
            run_uncond_norm();
          }
        }
      } else {
        timings.graph_capture_ms +=
            cond_graph.capture_and_launch(stream_.get(), run_cond);
        if (use_cfg) {
          if (use_slg) {
            timings.graph_capture_ms += uncond_slg_graph.capture_and_launch(
                stream_.get(), run_uncond_slg);
          } else {
            timings.graph_capture_ms += uncond_norm_graph.capture_and_launch(
                stream_.get(), run_uncond_norm);
          }
        }
      }

      if (req.sampler == SamplerType::EULER) {
        const float dt = sigma_next - sigma;
        if (use_cfg) {
          gpu::flow_euler_cfg_step_f32(stream_.get(), latent.data(),
                                       v_cond.data(), v_uncond.data(),
                                       latent_elems, req.cfg_scale, dt);
        } else {
          gpu::flow_euler_step_f32(stream_.get(), latent.data(), v_cond.data(),
                                   latent_elems, dt);
        }
      } else {
        const bool is_final = (sigma_next <= 0.0F);
        const int stage_used = std::min(3, s + 1);
        float c_x = 0.0F, c_d0 = 0.0F, c_d1 = 0.0F, inv_dl1 = 0.0F;
        float c_d2 = 0.0F, inv_dl2_half = 0.0F, c_noise = 0.0F;

        if (!is_final) {
          const double lam_s = er_lambdas[static_cast<std::size_t>(s)];
          const double lam_t = er_lambdas[static_cast<std::size_t>(s + 1)];
          const double alpha_s = 1.0 - static_cast<double>(sigma);
          const double alpha_t = 1.0 - static_cast<double>(sigma_next);
          const double r_alpha = alpha_t / alpha_s;
          const double ns_s = er_sde_noise_scaler(lam_s);
          const double ns_t = er_sde_noise_scaler(lam_t);
          const double r = ns_t / ns_s;

          c_x = static_cast<float>(r_alpha * r);
          c_d0 = static_cast<float>(alpha_t * (1.0 - r));

          if (stage_used >= 2) {
            constexpr int N_INT = 200;
            const double dt = lam_t - lam_s;
            const double step_sz = -dt / static_cast<double>(N_INT);
            double sum_inv = 0.0;
            double sum_u = 0.0;
            for (int k = 0; k < N_INT; ++k) {
              const double pos = lam_t + static_cast<double>(k) * step_sz;
              const double inv_sc = 1.0 / er_sde_noise_scaler(pos);
              sum_inv += inv_sc;
              sum_u += (pos - lam_s) * inv_sc;
            }
            const double s_int = sum_inv * step_sz;
            inv_dl1 = static_cast<float>(
                1.0 / (lam_s - er_lambdas[static_cast<std::size_t>(s - 1)]));
            c_d1 = static_cast<float>(alpha_t * (dt + s_int * ns_t));

            if (stage_used >= 3) {
              const double s_u = sum_u * step_sz;
              inv_dl2_half = static_cast<float>(
                  2.0 / (lam_s - er_lambdas[static_cast<std::size_t>(s - 2)]));
              c_d2 = static_cast<float>(alpha_t *
                                        (0.5 * dt * dt + s_u * ns_t));
            }
          }

          const double var = lam_t * lam_t - lam_s * lam_s * r * r;
          if (var > 0.0) {
            c_noise = static_cast<float>(alpha_t * std::sqrt(var));
            const std::uint64_t step_seed =
                req.seed ^ (0x9E3779B97F4A7C15ULL *
                            static_cast<std::uint64_t>(s + 1));
            gpu::fill_seeded_normal_f32(stream_.get(), step_noise.data(),
                                        latent_elems, step_seed);
          }
        }

        gpu::er_sde_cfg_step_f32(
            stream_.get(), latent.data(), v_cond.data(),
            use_cfg ? v_uncond.data() : nullptr, old_denoised.data(),
            old_denoised_d.data(),
            (c_noise != 0.0F) ? step_noise.data() : nullptr, latent_elems,
            sigma, req.cfg_scale, is_final, stage_used, c_x, c_d0, c_d1,
            inv_dl1, c_d2, inv_dl2_half, c_noise);
      }

      stream_.synchronize();
      const double step_ms = elapsed_ms(ts0, Clock::now());
      const double prog =
          0.13 +
          0.79 * (static_cast<double>(s + 1) / static_cast<double>(req.steps));
      emit_progress(on_progress, "denoise", s + 1, req.steps, step_ms, t_total0,
                    prog);
    }
    timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }

  check_cancel_i2i(stream_, is_cancelled, "after denoise");
  emit_progress(on_progress, "vae_decode", req.steps, req.steps, 0.0, t_total0,
                0.93);

  // ==========================================================================
  // Stage 3: FLUX.2 VAE tiled decode -> [H, W, 3] RGB8
  // ==========================================================================
  std::vector<std::uint8_t> rgb;
  {
    NvtxScope nvtx("stage3_flux2_vae_decode");
    std::unique_ptr<models::Flux2VAE> local_vae;
    models::Flux2VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Flux2VAE>(dev_, stream_.get(),
                                                     cfg_.vae_path);
      timings.load_vae_ms += elapsed_ms(t0, Clock::now());
      vae_ptr = local_vae.get();
    }
    check_cancel_i2i(stream_, is_cancelled, "after Flux2VAE decode load");
    const auto t_dec0 = Clock::now();
    rgb = vae_ptr->decode_tiled_to_rgb_u8(
        blas_.get(), stream_.get(), latent.data(), lat_h, lat_w,
        req.vae_tile_size, req.vae_tile_overlap, is_cancelled);
    timings.vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }

  timings.total_ms = elapsed_ms(t_total0, Clock::now());
  emit_progress(on_progress, "vae_decode", req.steps, req.steps,
                timings.vae_decode_ms, t_total0, 1.0);

  I2IResult result;
  result.width = req.width;
  result.height = req.height;
  result.rgb_u8 = std::move(rgb);
  result.timings = timings;
  return result;
}

} // namespace mdit::recipes::moss_image
