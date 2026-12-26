#include "mdit-recipes/krea2/i2i.hpp"

#include "cuda/arch_dispatch.hpp"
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

void check_cancel_i2i(gpu::Stream &stream, const CancelCheck &is_cancelled,
                      const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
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

} // namespace

std::vector<float> compute_flux_simple_sigmas_denoise(int steps, float shift,
                                                      float denoise) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  if (!std::isfinite(denoise) || denoise <= 0.0F || denoise > 1.0F) {
    throw std::invalid_argument("denoise must be in (0.0, 1.0]");
  }
  if (denoise > 0.9999F) {
    return compute_flux_simple_sigmas(steps, shift);
  }
  const int new_steps = std::max(
      steps, static_cast<int>(static_cast<double>(steps) /
                              static_cast<double>(denoise)));
  auto full = compute_flux_simple_sigmas(new_steps, shift);
  return std::vector<float>(
      full.end() - static_cast<std::ptrdiff_t>(steps + 1), full.end());
}

I2IRecipe::I2IRecipe(DeviceId dev, T2IRecipeConfig config)
    : dev_(dev), cfg_(std::move(config)), stream_(dev), blas_(dev) {
  NvtxScope nvtx("mdit::krea2::I2IRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::ALL_RESIDENT) {
    qwen_ = std::make_unique<models::Qwen3VLEncoder>(dev_, stream_.get(),
                                                     cfg_.qwen3vl_path);
    dit_ = std::make_unique<models::Krea2DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
    vae_ = std::make_unique<models::Wan21VAE>(
        dev_, stream_.get(), cfg_.vae_path, std::nullopt,
        /*load_encoder=*/true);
  } else if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::Krea2DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
    vae_ = std::make_unique<models::Wan21VAE>(
        dev_, stream_.get(), cfg_.vae_path, std::nullopt,
        /*load_encoder=*/true);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

I2IResult I2IRecipe::generate(const I2IRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled) {
  NvtxScope total_nvtx("mdit::krea2::I2IRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel_i2i(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 16) != 0 ||
      (req.height % 16) != 0) {
    throw std::invalid_argument(
        "Krea2 I2I requires positive width and height divisible by 16");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("Krea2 I2I requires steps > 0");
  }
  if (!std::isfinite(req.denoise) || req.denoise <= 0.0F ||
      req.denoise > 1.0F) {
    throw std::invalid_argument("Krea2 I2I requires denoise in (0.0, 1.0]");
  }
  const bool need_sdedit = req.denoise <= 0.9999F;
  const bool use_refs = (req.mode == I2IMode::REFERENCE);
  if (use_refs && req.ref_images.empty()) {
    throw std::invalid_argument(
        "Krea2 I2I in reference mode requires at least one reference image");
  }
  if (need_sdedit && !req.reuse_first_ref_as_init) {
    validate_image(req.init_image, "init_image");
    if (req.init_image.width != req.width ||
        req.init_image.height != req.height) {
      throw std::invalid_argument(
          "Krea2 I2I init_image dimensions must match output width/height");
    }
  }
  if (use_refs) {
    for (std::size_t i = 0; i < req.ref_images.size(); ++i) {
      validate_image(req.ref_images[i], "ref_image");
    }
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

  I2IResult result;
  result.width = req.width;
  result.height = req.height;

  // -------------------------------------------------------------------------
  // Stage 0: Wan2.1 VAE Encode (source image for SDEdit and/or reference images)
  // -------------------------------------------------------------------------
  emit_progress(on_progress, "vae_encode", 0, req.steps, 0.0, t_total0, 0.02);
  gpu::DeviceBuffer<float> init_latent;
  std::vector<gpu::DeviceBuffer<float>> ref_latents;
  std::vector<std::pair<int, int>> ref_lat_shapes;
  {
    std::unique_ptr<models::Wan21VAE> local_vae;
    models::Wan21VAE *vae_ptr = vae_.get();
    if (vae_ptr == nullptr) {
      NvtxScope s0_load("Stage0::LoadWan21VAE");
      const auto t0 = Clock::now();
      local_vae = std::make_unique<models::Wan21VAE>(
          dev_, stream_.get(), cfg_.vae_path, std::nullopt,
          /*load_encoder=*/true);
      vae_ptr = local_vae.get();
      result.timings.load_vae_ms += elapsed_ms(t0, Clock::now());
    }
    check_cancel_i2i(stream_, is_cancelled, "before VAE encode");
    {
      NvtxScope s0_enc("Stage0::EncodeWan21VAE");
      const auto t0 = Clock::now();
      const int enc_tile = std::max(req.vae_tile_size, 128);
      if (use_refs) {
        ref_latents.reserve(req.ref_images.size());
        ref_lat_shapes.reserve(req.ref_images.size());
        for (const auto &img : req.ref_images) {
          check_cancel_i2i(stream_, is_cancelled, "during VAE ref encode");
          ref_latents.push_back(vae_ptr->encode_tiled_from_rgb_u8(
              blas_.get(), stream_.get(), img.rgb_u8.data(), img.height,
              img.width, enc_tile, req.vae_tile_overlap, is_cancelled));
          ref_lat_shapes.emplace_back(img.height / 8, img.width / 8);
        }
      }
      if (need_sdedit) {
        if (use_refs && req.reuse_first_ref_as_init &&
            ref_lat_shapes[0].first == lat_h &&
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
              req.init_image.height, req.init_image.width, enc_tile,
              req.vae_tile_overlap, is_cancelled);
        }
      }
      result.timings.vae_encode_ms = elapsed_ms(t0, Clock::now());
    }
  }
  check_cancel_i2i(stream_, is_cancelled, "after VAE encode");

  // -------------------------------------------------------------------------
  // Stage 1: Qwen3-VL-4B text encoding (positive + optional negative)
  // -------------------------------------------------------------------------
  emit_progress(on_progress, "text_encode", 0, req.steps,
                result.timings.vae_encode_ms, t_total0, 0.06);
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
      check_cancel_i2i(stream_, is_cancelled, "before text encode");
      const auto t0 = Clock::now();
      pos_taps = qwen_ptr->encode(stream_.get(), req.positive_token_ids,
                                  req.positive_strip_prefix);
      if (use_cfg) {
        check_cancel_i2i(stream_, is_cancelled, "before negative text encode");
        neg_taps = qwen_ptr->encode(stream_.get(), req.negative_token_ids,
                                    req.negative_strip_prefix);
      }
      result.timings.encode_text_ms = elapsed_ms(t0, Clock::now());
    }
    check_cancel_i2i(stream_, is_cancelled, "after text encode");
  }

  // -------------------------------------------------------------------------
  // Stage 2: Krea 2 DiT + Single Parameterized CUDA Graph Denoising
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

    std::vector<models::Krea2RefLatentView> ref_views;
    if (use_refs) {
      ref_views.reserve(ref_latents.size());
      for (std::size_t i = 0; i < ref_latents.size(); ++i) {
        ref_views.push_back(models::Krea2RefLatentView{
            ref_latents[i].data(), ref_lat_shapes[i].first,
            ref_lat_shapes[i].second});
      }
    }

    models::Krea2Conditioning cond_pos;
    models::Krea2Conditioning cond_neg;
    {
      NvtxScope s2_cond("Stage2::PrepareConditioning");
      const auto t0 = Clock::now();
      cond_pos = dit_ptr->prepare_conditioning(
          blas_.get(), stream_.get(), pos_taps.data(), pos_txt_len, lat_h,
          lat_w, ref_views);
      pos_taps = gpu::DeviceBuffer<__nv_bfloat16>{};
      if (use_cfg) {
        cond_neg = dit_ptr->prepare_conditioning(
            blas_.get(), stream_.get(), neg_taps.data(), neg_txt_len, lat_h,
            lat_w, ref_views);
        neg_taps = gpu::DeviceBuffer<__nv_bfloat16>{};
      }
      ref_latents.clear();
      result.timings.prepare_cond_ms = elapsed_ms(t0, Clock::now());
    }
    emit_progress(on_progress, "prepare_cond", 0, req.steps,
                  result.timings.prepare_cond_ms, t_total0, 0.10);

    auto ws = dit_ptr->allocate_workspace(max_txt_len, lat_h, lat_w,
                                          cond_pos.ref_tokens);

    const std::vector<float> sigmas =
        compute_flux_simple_sigmas_denoise(req.steps, req.shift, req.denoise);

    // Initialize latent: pure N(0, 1) noise or Rectified Flow SDEdit mix.
    gpu::fill_seeded_normal_f32(stream_.get(), latent_f32.data(), latent_elems,
                                req.seed);
    if (need_sdedit) {
      gpu::flow_init_sdedit_f32(stream_.get(), init_latent.data(),
                                latent_f32.data(), latent_elems, sigmas[0]);
      latent_f32 = std::move(init_latent);
    } else {
      init_latent.reset();
    }
    stream_.synchronize();

    // Device-parameterized step params: [sigma * 1000.0, 0.0, dt]
    gpu::DeviceBuffer<float> d_step_params(dev_, 3);
    gpu::PinnedBuffer<float> h_step_params(3);

    auto upload_step_params = [&](int step) {
      const float sigma = sigmas[static_cast<std::size_t>(step)];
      const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
      h_step_params.data()[0] = sigma * 1000.0F;
      h_step_params.data()[1] = 0.0F;
      h_step_params.data()[2] = sigma_next - sigma;
      gpu::check_cuda(
          cudaMemcpyAsync(d_step_params.data(), h_step_params.data(),
                          3U * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload Krea2 I2I step params");
    };

    auto run_step_ops = [&]() {
      dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent_f32.data(),
                                d_step_params.data(), cond_pos, ws,
                                velocity_pos_f32.data());
      if (use_cfg) {
        dit_ptr->forward_step_ptr(blas_.get(), stream_.get(), latent_f32.data(),
                                  d_step_params.data(), cond_neg, ws,
                                  velocity_neg_f32.data());
        gpu::flow_euler_cfg_step_ptr_f32(
            stream_.get(), latent_f32.data(), velocity_pos_f32.data(),
            velocity_neg_f32.data(), latent_elems, req.cfg_scale,
            d_step_params.data() + 2);
      } else {
        gpu::flow_euler_step_ptr_f32(stream_.get(), latent_f32.data(),
                                     velocity_pos_f32.data(), latent_elems,
                                     d_step_params.data() + 2);
      }
    };

    const bool use_graph = req.use_cuda_graph && (req.steps >= 2);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    struct GraphGuard {
      cudaGraph_t &g;
      cudaGraphExec_t &ge;
      ~GraphGuard() {
        if (ge != nullptr) cudaGraphExecDestroy(ge);
        if (g != nullptr) cudaGraphDestroy(g);
      }
    } graph_guard{graph, graph_exec};

    {
      NvtxScope s2_run("Stage2::DenoiseLoop");
      const auto t_denoise0 = Clock::now();
      for (int step = 0; step < req.steps; ++step) {
        check_cancel_i2i(stream_, is_cancelled, "before denoise step");
        const auto t_step0 = Clock::now();
        upload_step_params(step);

        if (step == 0 || !use_graph) {
          run_step_ops();
          stream_.synchronize();
        } else {
          if (graph_exec == nullptr) {
            const auto tc0 = Clock::now();
            gpu::check_cuda(
                cudaStreamBeginCapture(stream_.get(),
                                       cudaStreamCaptureModeThreadLocal),
                "Begin Krea2 I2I CUDA Graph capture");
            run_step_ops();
            gpu::check_cuda(cudaStreamEndCapture(stream_.get(), &graph),
                            "End Krea2 I2I CUDA Graph capture");
            gpu::check_cuda(
                cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                "Instantiate Krea2 I2I CUDA Graph");
            result.timings.graph_capture_ms = elapsed_ms(tc0, Clock::now());
          }
          gpu::check_cuda(cudaGraphLaunch(graph_exec, stream_.get()),
                          "Launch Krea2 I2I CUDA Graph");
          stream_.synchronize();
        }

        check_cancel_i2i(stream_, is_cancelled, "after denoise step");
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const double frac =
            0.10 + 0.84 * static_cast<double>(step + 1) /
                       static_cast<double>(req.steps);
        emit_progress(on_progress, "denoise", step + 1, req.steps, step_ms,
                      t_total0, frac);
      }
      result.timings.denoise_ms = elapsed_ms(t_denoise0, Clock::now());
    }
  }
  velocity_pos_f32 = gpu::DeviceBuffer<float>{};
  velocity_neg_f32 = gpu::DeviceBuffer<float>{};

  // -------------------------------------------------------------------------
  // Stage 3: Wan2.1 VAE Decode -> [H, W, 3] RGB uint8
  // -------------------------------------------------------------------------
  check_cancel_i2i(stream_, is_cancelled, "before VAE decode");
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
      result.timings.load_vae_ms += elapsed_ms(t0, Clock::now());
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

} // namespace mdit::recipes::krea2
