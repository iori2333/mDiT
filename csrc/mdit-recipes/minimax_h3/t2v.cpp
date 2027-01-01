#include "mdit-recipes/minimax_h3/t2v.hpp"

#include "cuda/peer_transfer.hpp"
#include "cuda/runtime.hpp"
#include "cuda/sampler.hpp"
#include "models/minimax_h3/ops/dit.hpp"

#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace mdit::recipes::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int VIDEO_FPS = 24;
constexpr int AUDIO_LATENT_FPS = 40;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

struct NvtxScope {
  explicit NvtxScope(const char *name) { nvtxRangePushA(name); }
  ~NvtxScope() { nvtxRangePop(); }
};

void emit_progress(const ProgressCallback &cb, const std::string &stage,
                   int step, int total_steps, double step_ms,
                   Clock::time_point t_start, double progress,
                   int video_index = 0, int batch_size = 1) {
  if (!cb) {
    return;
  }
  cb(ProgressEvent{stage, step, total_steps, step_ms,
                   elapsed_ms(t_start, Clock::now()), progress, video_index,
                   batch_size});
}

void check_cancel(gpu::Stream &stream, const CancelCheck &is_cancelled,
                  const char *where) {
  if (is_cancelled && is_cancelled()) {
    stream.synchronize();
    throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
  }
}

void step_stream(cudaStream_t stream, bool use_res_multistep, float *x,
                 const float *vel, float *old_denoised, std::size_t count,
                 float s, float s_next, float s_prev, bool has_old) {
  if (!use_res_multistep) {
    models::minimax_h3::ops::flow_axpy(stream, x, vel, s - s_next, count);
    return;
  }
  if (s_next <= 0.0F) {
    gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s, 0.0F,
                                 1.0F, 0.0F, false);
    return;
  }
  const double c_x = static_cast<double>(s_next) / static_cast<double>(s);
  if (!has_old) {
    gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s,
                                 static_cast<float>(c_x),
                                 static_cast<float>(1.0 - c_x), 0.0F, false);
    return;
  }
  const double t = -std::log(static_cast<double>(s));
  const double t_next = -std::log(static_cast<double>(s_next));
  const double t_prev = -std::log(static_cast<double>(s_prev));
  const double h = t_next - t;
  const double h_last = t - t_prev;
  const double a1 = 1.0 - c_x;
  const double c_diff = (h_last > 1.0e-8) ? ((h - a1) / h_last) : 0.0;
  const double c_d0 = a1 + c_diff;
  const double c_dold = -c_diff;
  gpu::res_multistep_flow_step(stream, x, vel, old_denoised, count, s,
                               static_cast<float>(c_x),
                               static_cast<float>(c_d0),
                               static_cast<float>(c_dold), true);
}

} // namespace

int align_frame_count(int n) {
  int f = std::max(5, n);
  while (f % 17 != 5) {
    ++f;
  }
  return f;
}

int video_latent_t_for_frames(int aligned_frames) {
  if (aligned_frames <= 5) {
    return 2;
  }
  return ((aligned_frames - 5) / 17) * 5 + 2;
}

int audio_latent_t_for_frames(int aligned_frames) {
  const double duration =
      static_cast<double>(aligned_frames) / static_cast<double>(VIDEO_FPS);
  return static_cast<int>(
      std::llround(duration * static_cast<double>(AUDIO_LATENT_FPS)));
}

std::vector<float> compute_shifted_sigmas(int steps, float shift) {
  if (steps <= 0) {
    throw std::invalid_argument("steps must be > 0");
  }
  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1U, 0.0F);
  const double s = static_cast<double>(shift);
  for (int k = 0; k < steps; ++k) {
    const double b =
        1.0 - static_cast<double>(k) / static_cast<double>(steps);
    const double denom = 1.0 + (s - 1.0) * b;
    sigmas[static_cast<std::size_t>(k)] =
        static_cast<float>((denom > 0.0) ? (s * b / denom) : b);
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0F;
  return sigmas;
}

// ============================================================================
// Lossless P-Stage Continuous Step-Level Pipeline Parallelism Engine
// ============================================================================

struct T2VRecipe::PpEngine {
  struct StageContext {
    DeviceId dev = 0;
    gpu::Stream stream;
    gpu::CublasHandle blas;
    std::unique_ptr<models::minimax_h3::DiT> dit;
    models::minimax_h3::DiTWorkspace ws;

    explicit StageContext(DeviceId d) : dev(d), stream(d), blas(d) {}
  };

  struct PpMicroBatch {
    int start_step = 0;
    int end_step = 0;
    int current_step = 0;
    bool use_res_multistep = true;
    std::vector<float> sigmas_v;
    std::vector<float> sigmas_a;
    std::size_t video_elems = 0;
    std::size_t audio_elems = 0;

    std::shared_ptr<const std::vector<models::minimax_h3::Conditioning>>
        stage_conds;
    // Per-stage incoming activation buffer & ready event (indexed by stage p, p >= 1).
    std::vector<gpu::DeviceBuffer<__nv_bfloat16>> stage_h_in;
    std::vector<gpu::Event> stage_h_ready;

    // Stage-0 latents (patchify input) & Last-stage latents (FinalLayer + sampler update).
    gpu::DeviceBuffer<float> video_lat_0;
    gpu::DeviceBuffer<float> audio_lat_0;
    gpu::Event lat0_ready;
    bool has_lat0_ready = false;

    gpu::DeviceBuffer<float> video_lat_last;
    gpu::DeviceBuffer<float> audio_lat_last;
    gpu::DeviceBuffer<float> video_vel_last;
    gpu::DeviceBuffer<float> audio_vel_last;
    gpu::DeviceBuffer<float> video_old_d_last;
    gpu::DeviceBuffer<float> audio_old_d_last;

    CancelCheck is_cancelled;
    std::function<void(int step_idx, double step_ms)> on_step_done;
    Clock::time_point last_step_tp;

    std::mutex done_mu;
    std::condition_variable done_cv;
    bool finished = false;
    bool cancelled = false;
    std::exception_ptr error;
  };

  struct StageQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::shared_ptr<PpMicroBatch>> q;
  };

  std::vector<DeviceId> devices;
  int num_stages = 0;
  int total_resident_blocks = 0;
  std::vector<std::unique_ptr<StageContext>> stages;
  std::vector<std::unique_ptr<gpu::PeerTransfer>> fwd_xfers;
  std::unique_ptr<gpu::PeerTransfer> loop_xfer;
  std::vector<std::unique_ptr<StageQueue>> stage_queues;
  std::vector<std::thread> stage_threads;
  std::atomic<bool> stop{false};

  // Auxiliary streams & mutexes for Stage-1/1.5 (GPU 0) and Upscaler/VAE (Last GPU)
  // so multiple concurrent requests overlap pre/post stages cleanly with DiT PP!
  std::mutex pre_gpu_mu;
  gpu::Stream aux_stream_0;
  gpu::CublasHandle aux_blas_0;
  models::HostPromptCache prompt_cache;

  std::mutex post_gpu_mu;
  gpu::Stream aux_stream_last;
  gpu::CublasHandle aux_blas_last;

  PpEngine(const std::vector<DeviceId> &devs, const T2VRecipeConfig &cfg)
      : devices(devs), num_stages(static_cast<int>(devs.size())),
        aux_stream_0(devs.front()), aux_blas_0(devs.front()),
        aux_stream_last(devs.back()), aux_blas_last(devs.back()) {
    if (num_stages < 2) {
      throw std::invalid_argument("PpEngine requires at least 2 CUDA devices");
    }
    const int n_layers = models::minimax_h3::DiTConfig{}.num_layers;
    const int base = n_layers / num_stages;
    const int rem = n_layers % num_stages;

    stages.reserve(static_cast<std::size_t>(num_stages));
    stage_queues.reserve(static_cast<std::size_t>(num_stages));

    int cursor = 0;
    for (int p = 0; p < num_stages; ++p) {
      const int count = base + ((p < rem) ? 1 : 0);
      models::minimax_h3::StageSlice slice;
      slice.block_start = cursor;
      slice.block_end = cursor + count;
      slice.load_input_head = (p == 0);
      slice.load_output_head = (p == num_stages - 1);
      cursor += count;

      auto sc = std::make_unique<StageContext>(devices[static_cast<std::size_t>(p)]);
      {
        gpu::DeviceGuard dg(sc->dev);
        sc->dit = std::make_unique<models::minimax_h3::DiT>(
            sc->dev, sc->blas.get(), sc->stream.get(), cfg.dit_path, cfg.loras,
            models::minimax_h3::DiTConfig{}, slice);
        // Reserve ~3.5 GiB per GPU for 720p DiT workspace + concurrent Qwen/VAE headroom.
        sc->dit->preload_resident_blocks(
            sc->blas.get(), sc->stream.get(),
            3584ULL * 1024ULL * 1024ULL);
        total_resident_blocks += sc->dit->resident_blocks();
      }
      stages.push_back(std::move(sc));
      stage_queues.push_back(std::make_unique<StageQueue>());
    }

    fwd_xfers.reserve(static_cast<std::size_t>(num_stages - 1));
    for (int p = 0; p < num_stages - 1; ++p) {
      fwd_xfers.push_back(std::make_unique<gpu::PeerTransfer>(
          devices[static_cast<std::size_t>(p)],
          devices[static_cast<std::size_t>(p + 1)]));
    }
    loop_xfer = std::make_unique<gpu::PeerTransfer>(devices.back(),
                                                    devices.front());

    stage_threads.reserve(static_cast<std::size_t>(num_stages));
    for (int p = 0; p < num_stages; ++p) {
      stage_threads.emplace_back([this, p]() { stage_worker_loop(p); });
    }
  }

  ~PpEngine() {
    stop.store(true, std::memory_order_release);
    for (auto &sq : stage_queues) {
      sq->cv.notify_all();
    }
    for (auto &th : stage_threads) {
      if (th.joinable()) {
        th.join();
      }
    }
    for (auto &sc : stages) {
      gpu::DeviceGuard dg(sc->dev);
      (void)cudaStreamSynchronize(sc->stream.get());
    }
  }

  void stage_worker_loop(int p) {
    auto &st = *stages[static_cast<std::size_t>(p)];
    gpu::DeviceGuard dev_guard(st.dev);

    while (true) {
      std::shared_ptr<PpMicroBatch> job;
      {
        std::unique_lock<std::mutex> lock(
            stage_queues[static_cast<std::size_t>(p)]->mu);
        stage_queues[static_cast<std::size_t>(p)]->cv.wait(lock, [&]() {
          return stop.load(std::memory_order_acquire) ||
                 !stage_queues[static_cast<std::size_t>(p)]->q.empty();
        });
        if (stage_queues[static_cast<std::size_t>(p)]->q.empty()) {
          if (stop.load(std::memory_order_acquire)) {
            break;
          }
          continue;
        }
        job = std::move(stage_queues[static_cast<std::size_t>(p)]->q.front());
        stage_queues[static_cast<std::size_t>(p)]->q.pop_front();
      }

      auto sync_incoming_dma_before_release = [&]() {
        // Ensure any in-flight PeerTransfer DMA into `job`'s buffers completes
        // before signalling the caller thread (which will free `job`'s GPU buffers).
        if (p > 0) {
          if (job->stage_h_ready[static_cast<std::size_t>(p)]) {
            job->stage_h_ready[static_cast<std::size_t>(p)].synchronize();
          }
        } else if (job->has_lat0_ready && job->lat0_ready) {
          job->lat0_ready.synchronize();
        }
      };

      auto finish_cancel = [&]() {
        sync_incoming_dma_before_release();
        std::lock_guard<std::mutex> lk(job->done_mu);
        job->cancelled = true;
        job->finished = true;
        job->done_cv.notify_all();
      };

      auto finish_error = [&](std::exception_ptr ep) {
        sync_incoming_dma_before_release();
        std::lock_guard<std::mutex> lk(job->done_mu);
        if (!job->error) {
          job->error = ep;
        }
        job->finished = true;
        job->done_cv.notify_all();
      };

      if (stop.load(std::memory_order_acquire) ||
          (job->is_cancelled && job->is_cancelled())) {
        finish_cancel();
        continue;
      }

      try {
        NvtxScope stage_nvtx(p == 0 ? "PP::Stage0" : "PP::StageN");
        const auto &cond = (*job->stage_conds)[static_cast<std::size_t>(p)];
        const int s = job->current_step;
        const float sv = job->sigmas_v[static_cast<std::size_t>(s)];
        const float sa = job->sigmas_a[static_cast<std::size_t>(s)];

        if (!st.dit->workspace_fits(st.ws, cond)) {
          st.stream.synchronize();
          st.ws = st.dit->allocate_workspace(
              st.blas.get(), st.stream.get(), cond.txt_len, cond.latent_t,
              cond.lat_h, cond.lat_w, cond.audio_t, cond.cond_tokens);
        }

        const std::size_t h_bytes =
            static_cast<std::size_t>(cond.total_tokens) *
            static_cast<std::size_t>(st.dit->config().hidden_size) *
            sizeof(__nv_bfloat16);

        if (p == 0) {
          if (job->has_lat0_ready) {
            gpu::check_cuda(
                cudaStreamWaitEvent(st.stream.get(), job->lat0_ready.get(), 0),
                "PP stage0 wait lat0_ready");
          }
          st.dit->embed_inputs(st.blas.get(), st.stream.get(),
                               job->video_lat_0.data(), job->audio_lat_0.data(),
                               sv, sa, cond, st.ws);
        } else {
          gpu::check_cuda(
              cudaStreamWaitEvent(
                  st.stream.get(),
                  job->stage_h_ready[static_cast<std::size_t>(p)].get(), 0),
              "PP stage wait stage_h_ready");
          gpu::check_cuda(
              cudaMemcpyAsync(
                  st.ws.h_buf.data(),
                  job->stage_h_in[static_cast<std::size_t>(p)].data(), h_bytes,
                  cudaMemcpyDeviceToDevice, st.stream.get()),
              "PP stage copy h_in -> ws.h_buf");
        }

        st.dit->run_assigned_blocks(st.blas.get(), st.stream.get(), sv, sa,
                                    cond, st.ws);

        if (p + 1 < num_stages) {
          fwd_xfers[static_cast<std::size_t>(p)]->copy_async(
              st.ws.h_buf.data(), st.stream.get(),
              job->stage_h_in[static_cast<std::size_t>(p + 1)].data(), nullptr,
              job->stage_h_ready[static_cast<std::size_t>(p + 1)].get(),
              h_bytes, /*order_src_after_read=*/true);
          {
            std::lock_guard<std::mutex> lk(
                stage_queues[static_cast<std::size_t>(p + 1)]->mu);
            stage_queues[static_cast<std::size_t>(p + 1)]->q.push_back(
                std::move(job));
          }
          stage_queues[static_cast<std::size_t>(p + 1)]->cv.notify_one();
        } else {
          st.dit->run_final_head(st.blas.get(), st.stream.get(), cond, st.ws,
                                 job->video_vel_last.data(),
                                 job->audio_vel_last.data());

          const float sv_next = job->sigmas_v[static_cast<std::size_t>(s + 1)];
          const float sv_prev =
              (s > job->start_step)
                  ? job->sigmas_v[static_cast<std::size_t>(s - 1)]
                  : sv;
          const float sa_next = job->sigmas_a[static_cast<std::size_t>(s + 1)];
          const float sa_prev =
              (s > job->start_step)
                  ? job->sigmas_a[static_cast<std::size_t>(s - 1)]
                  : sa;

          step_stream(st.stream.get(), job->use_res_multistep,
                      job->video_lat_last.data(), job->video_vel_last.data(),
                      job->video_old_d_last.data(), job->video_elems, sv,
                      sv_next, sv_prev, s > job->start_step);
          step_stream(st.stream.get(), job->use_res_multistep,
                      job->audio_lat_last.data(), job->audio_vel_last.data(),
                      job->audio_old_d_last.data(), job->audio_elems, sa,
                      sa_next, sa_prev, s > job->start_step);

          st.stream.synchronize();
          const auto now_tp = Clock::now();
          const double step_ms = elapsed_ms(job->last_step_tp, now_tp);
          job->last_step_tp = now_tp;
          if (job->on_step_done) {
            job->on_step_done(s, step_ms);
          }

          if (job->current_step + 1 < job->end_step) {
            if (stop.load(std::memory_order_acquire) ||
                (job->is_cancelled && job->is_cancelled())) {
              finish_cancel();
              continue;
            }
            loop_xfer->copy_async(
                job->video_lat_last.data(), st.stream.get(),
                job->video_lat_0.data(), nullptr, nullptr,
                job->video_elems * sizeof(float), false);
            loop_xfer->copy_async(
                job->audio_lat_last.data(), st.stream.get(),
                job->audio_lat_0.data(), nullptr, job->lat0_ready.get(),
                job->audio_elems * sizeof(float), false);
            job->has_lat0_ready = true;
            job->current_step += 1;

            {
              std::lock_guard<std::mutex> lk(stage_queues[0]->mu);
              stage_queues[0]->q.push_back(std::move(job));
            }
            stage_queues[0]->cv.notify_one();
          } else {
            std::lock_guard<std::mutex> lk(job->done_mu);
            job->finished = true;
            job->done_cv.notify_all();
          }
        }
      } catch (...) {
        finish_error(std::current_exception());
      }
    }
  }

  void run_denoise_pass(
      const std::shared_ptr<const std::vector<models::minimax_h3::Conditioning>>
          &stage_conds,
      int start_step, int end_step, bool use_res_multistep,
      const std::vector<float> &sigmas_v, const std::vector<float> &sigmas_a,
      std::size_t video_elems, std::size_t audio_elems,
      const std::vector<std::uint64_t> &seeds, bool is_sdedit_pass2,
      std::vector<std::vector<float>> &video_hosts,
      std::vector<std::vector<float>> &audio_hosts,
      const CancelCheck &is_cancelled,
      const std::function<void(int bi, int step_idx, double step_ms)>
          &on_step) {
    const int batch_size = static_cast<int>(seeds.size());
    const int total_tokens = (*stage_conds)[0].total_tokens;
    const int hidden = stages[0]->dit->config().hidden_size;
    const std::size_t h_elems =
        static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(hidden);

    const DeviceId dev0 = devices.front();
    const DeviceId dev_last = devices.back();

    std::vector<std::shared_ptr<PpMicroBatch>> jobs;
    jobs.reserve(static_cast<std::size_t>(batch_size));

    // Create & initialize all micro-batches, then submit them together into
    // Stage-0's queue so batch_size >= 2 automatically pipelines with 0% bubble!
    {
      gpu::Stream init_stream_0(dev0);
      gpu::Stream init_stream_last(dev_last);

      for (int bi = 0; bi < batch_size; ++bi) {
        if (is_cancelled && is_cancelled()) {
          throw CancelledError("MDIT_CANCELLED: before PP denoise submit");
        }
        auto job = std::make_shared<PpMicroBatch>();
        job->start_step = start_step;
        job->end_step = end_step;
        job->current_step = start_step;
        job->use_res_multistep = use_res_multistep;
        job->sigmas_v = sigmas_v;
        job->sigmas_a = sigmas_a;
        job->video_elems = video_elems;
        job->audio_elems = audio_elems;
        job->stage_conds = stage_conds;
        job->is_cancelled = is_cancelled;
        if (on_step) {
          job->on_step_done = [on_step, bi](int step_idx, double step_ms) {
            on_step(bi, step_idx, step_ms);
          };
        }

        job->stage_h_in.resize(static_cast<std::size_t>(num_stages));
        job->stage_h_ready.resize(static_cast<std::size_t>(num_stages));
        for (int p = 1; p < num_stages; ++p) {
          const DeviceId dp = devices[static_cast<std::size_t>(p)];
          job->stage_h_in[static_cast<std::size_t>(p)] =
              gpu::DeviceBuffer<__nv_bfloat16>(dp, h_elems);
          job->stage_h_ready[static_cast<std::size_t>(p)] = gpu::Event(dp);
        }

        job->video_lat_0 = gpu::DeviceBuffer<float>(dev0, video_elems);
        job->audio_lat_0 = gpu::DeviceBuffer<float>(dev0, audio_elems);
        job->lat0_ready = gpu::Event(dev0);

        job->video_lat_last = gpu::DeviceBuffer<float>(dev_last, video_elems);
        job->audio_lat_last = gpu::DeviceBuffer<float>(dev_last, audio_elems);
        job->video_vel_last = gpu::DeviceBuffer<float>(dev_last, video_elems);
        job->audio_vel_last = gpu::DeviceBuffer<float>(dev_last, audio_elems);
        if (use_res_multistep) {
          job->video_old_d_last =
              gpu::DeviceBuffer<float>(dev_last, video_elems);
          job->audio_old_d_last =
              gpu::DeviceBuffer<float>(dev_last, audio_elems);
        }

        const std::uint64_t seed = seeds[static_cast<std::size_t>(bi)];
        if (!is_sdedit_pass2) {
          // Deterministic Philox normal init produces bit-identical latents on both GPUs.
          {
            gpu::DeviceGuard g0(dev0);
            gpu::fill_seeded_normal(init_stream_0.get(), job->video_lat_0.data(),
                                    video_elems, seed);
            gpu::fill_seeded_normal(init_stream_0.get(), job->audio_lat_0.data(),
                                    audio_elems, seed ^ 0x9E3779B97F4A7C15ULL);
          }
          {
            gpu::DeviceGuard gl(dev_last);
            gpu::fill_seeded_normal(init_stream_last.get(),
                                    job->video_lat_last.data(), video_elems,
                                    seed);
            gpu::fill_seeded_normal(init_stream_last.get(),
                                    job->audio_lat_last.data(), audio_elems,
                                    seed ^ 0x9E3779B97F4A7C15ULL);
          }
        } else {
          // Pass-2 SDEdit re-noising: identical math on both dev0 and dev_last.
          const auto &vh = video_hosts[static_cast<std::size_t>(bi)];
          const auto &ah = audio_hosts[static_cast<std::size_t>(bi)];
          const float sv0 = sigmas_v[static_cast<std::size_t>(start_step)];
          const float sa0 = sigmas_a[static_cast<std::size_t>(start_step)];
          {
            gpu::DeviceGuard gl(dev_last);
            gpu::check_cuda(
                cudaMemcpyAsync(job->video_lat_last.data(), vh.data(),
                                video_elems * sizeof(float),
                                cudaMemcpyHostToDevice, init_stream_last.get()),
                "PP Pass-2 upload video_lat_last");
            gpu::check_cuda(
                cudaMemcpyAsync(job->audio_lat_last.data(), ah.data(),
                                audio_elems * sizeof(float),
                                cudaMemcpyHostToDevice, init_stream_last.get()),
                "PP Pass-2 upload audio_lat_last");
            gpu::fill_seeded_normal(init_stream_last.get(),
                                    job->video_vel_last.data(), video_elems,
                                    seed ^ 0x517CC1B727220A95ULL);
            gpu::flow_init_sdedit(init_stream_last.get(),
                                  job->video_lat_last.data(),
                                  job->video_vel_last.data(), video_elems, sv0);
            gpu::fill_seeded_normal(init_stream_last.get(),
                                    job->audio_vel_last.data(), audio_elems,
                                    seed ^ 0xA5A5A5A55A5A5A5AULL);
            gpu::flow_init_sdedit(init_stream_last.get(),
                                  job->audio_lat_last.data(),
                                  job->audio_vel_last.data(), audio_elems, sa0);
          }
          {
            gpu::DeviceGuard g0(dev0);
            gpu::DeviceBuffer<float> tmp_nv(dev0, video_elems);
            gpu::DeviceBuffer<float> tmp_na(dev0, audio_elems);
            gpu::check_cuda(
                cudaMemcpyAsync(job->video_lat_0.data(), vh.data(),
                                video_elems * sizeof(float),
                                cudaMemcpyHostToDevice, init_stream_0.get()),
                "PP Pass-2 upload video_lat_0");
            gpu::check_cuda(
                cudaMemcpyAsync(job->audio_lat_0.data(), ah.data(),
                                audio_elems * sizeof(float),
                                cudaMemcpyHostToDevice, init_stream_0.get()),
                "PP Pass-2 upload audio_lat_0");
            gpu::fill_seeded_normal(init_stream_0.get(), tmp_nv.data(),
                                    video_elems, seed ^ 0x517CC1B727220A95ULL);
            gpu::flow_init_sdedit(init_stream_0.get(), job->video_lat_0.data(),
                                  tmp_nv.data(), video_elems, sv0);
            gpu::fill_seeded_normal(init_stream_0.get(), tmp_na.data(),
                                    audio_elems, seed ^ 0xA5A5A5A55A5A5A5AULL);
            gpu::flow_init_sdedit(init_stream_0.get(), job->audio_lat_0.data(),
                                  tmp_na.data(), audio_elems, sa0);
            init_stream_0.synchronize();
          }
        }
        job->last_step_tp = Clock::now();
        jobs.push_back(std::move(job));
      }
      {
        gpu::DeviceGuard g0(dev0);
        init_stream_0.synchronize();
      }
      {
        gpu::DeviceGuard gl(dev_last);
        init_stream_last.synchronize();
      }
    }

    // Submit all micro-batches to Stage 0!
    {
      std::lock_guard<std::mutex> lk(stage_queues[0]->mu);
      for (const auto &job : jobs) {
        stage_queues[0]->q.push_back(job);
      }
    }
    stage_queues[0]->cv.notify_all();

    // Wait for every micro-batch to complete/cancel/error before inspecting outputs.
    bool any_cancelled = false;
    std::exception_ptr first_error;
    for (const auto &job : jobs) {
      std::unique_lock<std::mutex> lk(job->done_mu);
      job->done_cv.wait(lk, [&]() { return job->finished; });
      if (job->error && !first_error) {
        first_error = job->error;
      }
      if (job->cancelled) {
        any_cancelled = true;
      }
    }

    if (first_error) {
      std::rethrow_exception(first_error);
    }
    if (any_cancelled) {
      throw CancelledError("MDIT_CANCELLED: cancelled during PP denoise");
    }

    // Download final denoised latents from `dev_last`.
    gpu::DeviceGuard gl(dev_last);
    gpu::Stream dl_stream(dev_last);
    for (int bi = 0; bi < batch_size; ++bi) {
      auto &vh = video_hosts[static_cast<std::size_t>(bi)];
      auto &ah = audio_hosts[static_cast<std::size_t>(bi)];
      vh.resize(video_elems);
      ah.resize(audio_elems);
      gpu::check_cuda(
          cudaMemcpyAsync(vh.data(),
                          jobs[static_cast<std::size_t>(bi)]->video_lat_last.data(),
                          video_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          dl_stream.get()),
          "PP download denoised video latent");
      gpu::check_cuda(
          cudaMemcpyAsync(ah.data(),
                          jobs[static_cast<std::size_t>(bi)]->audio_lat_last.data(),
                          audio_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          dl_stream.get()),
          "PP download denoised audio latent");
    }
    dl_stream.synchronize();
  }
};

T2VRecipe::T2VRecipe(DeviceId dev, T2VRecipeConfig config)
    : dev_(dev), devices_{dev}, cfg_(std::move(config)), stream_(dev),
      blas_(dev) {
  NvtxScope nvtx("mdit::minimax_h3::T2VRecipe::init");
  const auto t0 = Clock::now();
  gpu::DeviceGuard guard(dev_);

  if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
    dit_ = std::make_unique<models::minimax_h3::DiT>(
        dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

T2VRecipe::T2VRecipe(std::vector<DeviceId> devices, T2VRecipeConfig config)
    : dev_(devices.empty() ? static_cast<DeviceId>(0) : devices.front()),
      devices_(std::move(devices)), cfg_(std::move(config)), stream_(dev_),
      blas_(dev_) {
  if (devices_.empty()) {
    throw std::invalid_argument("T2VRecipe requires at least one CUDA device");
  }
  NvtxScope nvtx("mdit::minimax_h3::T2VRecipe::init_pp");
  const auto t0 = Clock::now();
  if (devices_.size() == 1U) {
    gpu::DeviceGuard guard(dev_);
    if (cfg_.residency == ResidencyMode::DIT_RESIDENT) {
      dit_ = std::make_unique<models::minimax_h3::DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
    }
  } else {
    pp_ = std::make_unique<PpEngine>(devices_, cfg_);
  }
  startup_load_ms_ = elapsed_ms(t0, Clock::now());
}

T2VRecipe::~T2VRecipe() = default;

T2VResult T2VRecipe::generate_pp(const T2VRequest &req,
                                 const ProgressCallback &on_progress,
                                 const CancelCheck &is_cancelled,
                                 const VideoCallback &on_video) const {
  if (!pp_) {
    throw std::logic_error(
        "T2VRecipe::generate_pp called on non-PP single-GPU recipe");
  }
  NvtxScope total_nvtx("mdit::minimax_h3::T2VRecipe::generate_pp");
  const auto t_total0 = Clock::now();
  auto check_pp_cancel = [&](const char *where) {
    if (is_cancelled && is_cancelled()) {
      throw CancelledError(std::string("MDIT_CANCELLED: ") + where);
    }
  };
  check_pp_cancel("before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 32) != 0 ||
      (req.height % 32) != 0) {
    throw std::invalid_argument(
        "MiniMax H3 T2V requires positive width and height divisible by 32");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("MiniMax H3 T2V requires steps > 0");
  }
  if (req.token_ids.empty()) {
    throw std::invalid_argument("MiniMax H3 T2V requires non-empty token_ids");
  }

  const bool use_res_multistep = (req.sampler != "euler");
  const float uf = std::clamp(req.upscale_factor, 1.0F, 2.0F);
  int final_w = req.width;
  int final_h = req.height;
  bool do_upscale = false;
  if (uf > 1.01F) {
    final_w =
        std::max(32, static_cast<int>(std::ceil(req.width * uf / 32.0F)) * 32);
    final_h =
        std::max(32, static_cast<int>(std::ceil(req.height * uf / 32.0F)) * 32);
    if (final_w != req.width || final_h != req.height) {
      if (cfg_.latent_upscaler_path.empty()) {
        throw std::invalid_argument(
            "upscale_factor > 1.0 requires a loaded MiniMax H3 3D Latent Upscaler model "
            "(minimax_h3_latent_upscaler_3d_v1_bf16.safetensors)");
      }
      do_upscale = true;
    }
  }
  const bool do_pass2 = do_upscale && req.upscale_refine && req.steps >= 2;

  const std::vector<std::uint64_t> active_seeds =
      req.seeds.empty() ? std::vector<std::uint64_t>{req.seed} : req.seeds;
  const int batch_size = static_cast<int>(active_seeds.size());

  const int aligned_frames = align_frame_count(req.frames);
  const int lat_t = video_latent_t_for_frames(aligned_frames);
  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const int final_lat_h = final_h / 16;
  const int final_lat_w = final_w / 16;
  const int audio_t = audio_latent_t_for_frames(aligned_frames);

  const bool has_first_frame = !req.first_frame_rgb8.empty();
  const bool has_last_frame = !req.last_frame_rgb8.empty();
  const bool has_keyframes = has_first_frame || has_last_frame;
  const bool has_refs = !req.ref_blocks.empty();
  const bool has_guides = !req.guides.empty();
  const std::size_t expected_base_rgb =
      static_cast<std::size_t>(req.height) * req.width * 3U;
  if (has_first_frame && req.first_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("first_frame_rgb8 size mismatch");
  }
  if (has_last_frame && req.last_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("last_frame_rgb8 size mismatch");
  }
  const std::size_t expected_p2_rgb =
      static_cast<std::size_t>(final_h) * final_w * 3U;
  if (do_pass2 && has_first_frame && !req.first_frame_p2_rgb8.empty() &&
      req.first_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("first_frame_p2_rgb8 size mismatch");
  }
  if (do_pass2 && has_last_frame && !req.last_frame_p2_rgb8.empty() &&
      req.last_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("last_frame_p2_rgb8 size mismatch");
  }

  std::vector<models::qwen3vl::VisualItem> visuals;
  if (has_refs) {
    for (const auto &blk : req.ref_blocks) {
      if (blk.kind == 0) {
        visuals.push_back(
            models::qwen3vl::VisualItem{blk.rgb8, 1, blk.width, blk.height});
      } else if (blk.kind == 2 || blk.kind == 3) {
        if (blk.frames < 1 || blk.width <= 0 || blk.height <= 0) {
          throw std::invalid_argument("Invalid ref_video dimensions/frames");
        }
        const std::size_t f_bytes =
            static_cast<std::size_t>(blk.height) * blk.width * 3U;
        if (blk.rgb8.size() != static_cast<std::size_t>(blk.frames) * f_bytes) {
          throw std::invalid_argument("ref_video rgb8 size mismatch");
        }
        std::vector<int> sample_idx;
        for (int fi = 0; fi < blk.frames; fi += (VIDEO_FPS / 2)) {
          sample_idx.push_back(fi);
        }
        if ((sample_idx.size() & 1U) != 0U) {
          sample_idx.push_back(sample_idx.back());
        }
        for (std::size_t p = 0; p < sample_idx.size(); p += 2) {
          std::vector<std::uint8_t> pair_rgb(2U * f_bytes);
          std::memcpy(pair_rgb.data(),
                      blk.rgb8.data() +
                          static_cast<std::size_t>(sample_idx[p]) * f_bytes,
                      f_bytes);
          std::memcpy(pair_rgb.data() + f_bytes,
                      blk.rgb8.data() +
                          static_cast<std::size_t>(sample_idx[p + 1]) * f_bytes,
                      f_bytes);
          visuals.push_back(models::qwen3vl::VisualItem{
              std::move(pair_rgb), 2, blk.width, blk.height});
        }
      }
    }
  } else {
    if (has_first_frame) {
      visuals.push_back(models::qwen3vl::VisualItem{req.first_frame_rgb8, 1,
                                                    req.width, req.height});
    }
    if (has_last_frame) {
      visuals.push_back(models::qwen3vl::VisualItem{req.last_frame_rgb8, 1,
                                                    req.width, req.height});
    }
  }
  const bool has_visual_qwen = !visuals.empty();

  const std::size_t video_elems =
      static_cast<std::size_t>(24) * lat_t * lat_h * lat_w;
  const std::size_t final_video_elems =
      static_cast<std::size_t>(24) * lat_t * final_lat_h * final_lat_w;
  const std::size_t audio_elems =
      static_cast<std::size_t>(32) * 2U * static_cast<std::size_t>(audio_t);

  const std::vector<float> sigmas_v =
      compute_shifted_sigmas(req.steps, req.shift_video);
  const std::vector<float> sigmas_a =
      compute_shifted_sigmas(req.steps, req.shift_audio);

  T2VResult result;
  result.width = final_w;
  result.height = final_h;
  result.frames = aligned_frames;
  result.fps = VIDEO_FPS;
  result.audio_sample_rate = 32000;
  result.audio_channels = 2;
  result.timings.dit_resident_blocks = pp_->total_resident_blocks;

  const DeviceId dev0 = pp_->devices.front();
  const DeviceId dev_last = pp_->devices.back();
  const models::PromptCacheKey prompt_key{req.token_ids, 0, 0};

  // ---------------------------------------------------------------------------
  // Stage 1 + 1.5 + Pass-1 Conditioning on GPU 0 (guarded by pre_gpu_mu so
  // concurrent requests serialize text encoding while DiT PP runs full-speed!)
  // ---------------------------------------------------------------------------
  std::vector<__nv_bfloat16> qwen_hidden_p2_host;
  std::vector<std::uint8_t> token_tags;
  int eff_txt_len = static_cast<int>(req.token_ids.size());
  std::vector<models::minimax_h3::KeyframeInput> p1_keyframes;
  std::vector<models::minimax_h3::KeyframeInput> p2_keyframes;
  std::vector<models::minimax_h3::RefBlockInput> dit_refs;
  auto p1_stage_conds =
      std::make_shared<std::vector<models::minimax_h3::Conditioning>>();

  {
    std::lock_guard<std::mutex> pre_lock(pp_->pre_gpu_mu);
    gpu::DeviceGuard g0(dev0);
    cudaStream_t st0 = pp_->aux_stream_0.get();
    cublasHandle_t bl0 = pp_->aux_blas_0.get();

    emit_progress(on_progress, "text_encode", 0, req.steps, 0.0, t_total0, 0.02,
                  0, batch_size);
    gpu::DeviceBuffer<__nv_bfloat16> qwen_hidden;
    if (!has_visual_qwen) {
      if (!pp_->prompt_cache.try_fetch(prompt_key, dev0, st0, qwen_hidden)) {
        check_pp_cancel("before text encoder load");
        const auto t_load0 = Clock::now();
        models::qwen3vl::Encoder qwen(
            dev0, st0, cfg_.qwen3vl_path,
            models::qwen3vl::Config::qwen3vl_32b_minimax_h3());
        result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

        check_pp_cancel("before text encode");
        const auto t_enc0 = Clock::now();
        qwen_hidden = qwen.encode(st0, req.token_ids, 0);
        pp_->aux_stream_0.synchronize();
        result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
        pp_->prompt_cache.store(prompt_key, st0, qwen_hidden);
      }
    } else {
      check_pp_cancel("before multimodal encoder load");
      const auto t_load0 = Clock::now();
      models::qwen3vl::Encoder qwen(
          dev0, st0, cfg_.qwen3vl_path,
          models::qwen3vl::Config::qwen3vl_32b_minimax_h3());
      result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

      check_pp_cancel("before multimodal encode");
      const auto t_enc0 = Clock::now();
      models::qwen3vl::MultimodalOutput mm =
          qwen.encode_multimodal(st0, req.token_ids, visuals);
      pp_->aux_stream_0.synchronize();
      result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());

      qwen_hidden = std::move(mm.hidden);
      token_tags = std::move(mm.token_tags);
      eff_txt_len = mm.seq_len;
      if (do_pass2) {
        qwen_hidden_p2_host.resize(qwen_hidden.size());
        gpu::check_cuda(
            cudaMemcpyAsync(qwen_hidden_p2_host.data(), qwen_hidden.data(),
                            qwen_hidden.bytes(), cudaMemcpyDeviceToHost, st0),
            "PP backup multimodal Qwen3-VL hidden states for Pass-2");
        pp_->aux_stream_0.synchronize();
      }
    }
    visuals.clear();
    check_pp_cancel("after text encode");

    // Stage 1.5 optional keyframes/refs on GPU 0
    bool need_video_enc = has_keyframes;
    bool need_audio_enc = false;
    for (const auto &blk : req.ref_blocks) {
      if (blk.kind == 0 || blk.kind == 2 || blk.kind == 3) {
        need_video_enc = true;
      }
      if (!blk.audio_pcm_f32.empty() && (blk.kind == 1 || blk.kind == 3)) {
        need_audio_enc = true;
      }
    }
    for (const auto &g : req.guides) {
      if (!g.rgb8.empty() && g.frames > 0) {
        need_video_enc = true;
      }
      if (!g.audio_pcm_f32.empty()) {
        need_audio_enc = true;
      }
    }
    if (need_video_enc || need_audio_enc) {
      const auto t_kf0 = Clock::now();
      if (need_video_enc) {
        check_pp_cancel("before video cond encode");
        models::minimax_h3::VideoVAEEncoder vae_enc(dev0, st0,
                                                    cfg_.video_vae_path);
        auto encode_kf = [&](const std::vector<std::uint8_t> &rgb, int frames,
                             int w, int h,
                             int frame_idx) -> models::minimax_h3::KeyframeInput {
          models::minimax_h3::KeyframeInput kf;
          kf.resolved_frame_index = frame_idx;
          kf.video_latent = vae_enc.encode_rgb8(bl0, st0, rgb.data(), frames, h,
                                                w, kf.latent_t);
          return kf;
        };
        if (has_first_frame) {
          p1_keyframes.push_back(
              encode_kf(req.first_frame_rgb8, 1, req.width, req.height, 0));
          if (do_pass2 && !req.first_frame_p2_rgb8.empty()) {
            p2_keyframes.push_back(
                encode_kf(req.first_frame_p2_rgb8, 1, final_w, final_h, 0));
          }
        }
        if (has_last_frame) {
          p1_keyframes.push_back(encode_kf(req.last_frame_rgb8, 1, req.width,
                                           req.height, aligned_frames - 1));
          if (do_pass2 && !req.last_frame_p2_rgb8.empty()) {
            p2_keyframes.push_back(encode_kf(req.last_frame_p2_rgb8, 1, final_w,
                                             final_h, aligned_frames - 1));
          }
        }
        for (const auto &g : req.guides) {
          const int ridx =
              (g.frame_idx >= 0) ? g.frame_idx : (aligned_frames + g.frame_idx);
          if (ridx < 0 || ridx >= aligned_frames) {
            throw std::invalid_argument(
                "MiniMaxH3 guide frame_idx out of range");
          }
          models::minimax_h3::KeyframeInput kf1;
          kf1.resolved_frame_index = ridx;
          if (!g.rgb8.empty() && g.frames > 0) {
            kf1.video_latent = vae_enc.encode_rgb8(
                bl0, st0, g.rgb8.data(), g.frames, req.height, req.width,
                kf1.latent_t);
          }
          p1_keyframes.push_back(std::move(kf1));
          if (do_pass2) {
            models::minimax_h3::KeyframeInput kf2;
            kf2.resolved_frame_index = ridx;
            if (!g.p2_rgb8.empty() && g.frames > 0) {
              kf2.video_latent = vae_enc.encode_rgb8(
                  bl0, st0, g.p2_rgb8.data(), g.frames, final_h, final_w,
                  kf2.latent_t);
            }
            p2_keyframes.push_back(std::move(kf2));
          }
        }
        dit_refs.resize(req.ref_blocks.size());
        for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
          const auto &src = req.ref_blocks[ri];
          auto &dst = dit_refs[ri];
          if (src.kind == 0) {
            dst.kind = models::minimax_h3::RefBlockInput::Kind::IMAGE;
            dst.latent_h = src.height / 16;
            dst.latent_w = src.width / 16;
            dst.video_latent = vae_enc.encode_rgb8(
                bl0, st0, src.rgb8.data(), 1, src.height, src.width,
                dst.latent_t);
          } else if (src.kind == 1) {
            dst.kind = models::minimax_h3::RefBlockInput::Kind::AUDIO;
          } else {
            dst.kind = (src.kind == 3 && !src.audio_pcm_f32.empty())
                           ? models::minimax_h3::RefBlockInput::Kind::VIDEO_AUDIO
                           : models::minimax_h3::RefBlockInput::Kind::VIDEO;
            dst.latent_h = src.height / 16;
            dst.latent_w = src.width / 16;
            dst.video_latent = vae_enc.encode_rgb8(
                bl0, st0, src.rgb8.data(), src.frames, src.height, src.width,
                dst.latent_t);
          }
        }
      } else if (has_refs || has_guides) {
        dit_refs.resize(req.ref_blocks.size());
        for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
          dit_refs[ri].kind = models::minimax_h3::RefBlockInput::Kind::AUDIO;
        }
        for (const auto &g : req.guides) {
          const int ridx =
              (g.frame_idx >= 0) ? g.frame_idx : (aligned_frames + g.frame_idx);
          models::minimax_h3::KeyframeInput kf;
          kf.resolved_frame_index = ridx;
          p1_keyframes.push_back(kf);
          if (do_pass2) {
            p2_keyframes.push_back(kf);
          }
        }
      }
      if (need_audio_enc) {
        check_pp_cancel("before audio cond encode");
        models::minimax_h3::AudioVAEEncoder audio_enc(dev0, st0,
                                                      cfg_.audio_vae_path);
        for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
          const auto &src = req.ref_blocks[ri];
          if (!src.audio_pcm_f32.empty() && (src.kind == 1 || src.kind == 3)) {
            auto &dst = dit_refs[ri];
            const int num_samples =
                static_cast<int>(src.audio_pcm_f32.size() / 2U);
            dst.audio_latent = audio_enc.encode_stereo_pcm(
                bl0, st0, src.audio_pcm_f32.data(), num_samples,
                dst.ref_audio_t);
          }
        }
        const std::size_t guide_base =
            (has_first_frame ? 1U : 0U) + (has_last_frame ? 1U : 0U);
        for (std::size_t gi = 0; gi < req.guides.size(); ++gi) {
          const auto &g = req.guides[gi];
          if (!g.audio_pcm_f32.empty()) {
            auto &kf1 = p1_keyframes[guide_base + gi];
            const int max_rt = static_cast<int>(std::floor(
                static_cast<double>(audio_t) -
                (5.0 / 3.0) * static_cast<double>(kf1.resolved_frame_index)));
            if (max_rt < 1) {
              throw std::invalid_argument(
                  "Guide frame_idx is past the end of the audio track");
            }
            int rt = 0;
            const int num_samples =
                static_cast<int>(g.audio_pcm_f32.size() / 2U);
            std::vector<float> a_lat = audio_enc.encode_stereo_pcm(
                bl0, st0, g.audio_pcm_f32.data(), num_samples, rt);
            if (rt > max_rt) {
              std::vector<float> cropped(static_cast<std::size_t>(32) * 2U *
                                         max_rt);
              for (int c = 0; c < 32; ++c) {
                for (int ch = 0; ch < 2; ++ch) {
                  std::memcpy(
                      cropped.data() +
                          (static_cast<std::size_t>(c) * 2U + ch) * max_rt,
                      a_lat.data() +
                          (static_cast<std::size_t>(c) * 2U + ch) * rt,
                      static_cast<std::size_t>(max_rt) * sizeof(float));
                }
              }
              a_lat = std::move(cropped);
              rt = max_rt;
            }
            kf1.audio_t = rt;
            kf1.audio_latent = a_lat;
            if (do_pass2) {
              p2_keyframes[guide_base + gi].audio_t = rt;
              p2_keyframes[guide_base + gi].audio_latent = std::move(a_lat);
            }
          }
        }
      }
      result.timings.encode_keyframe_ms = elapsed_ms(t_kf0, Clock::now());
    }

    // Prepare Pass-1 conditioning on GPU 0 and mirror metadata to stages 1..P-1.
    emit_progress(on_progress, "prepare_cond", 0, req.steps, 0.0, t_total0, 0.06,
                  0, batch_size);
    const auto t_cond0 = Clock::now();
    models::minimax_h3::Conditioning cond0 =
        pp_->stages[0]->dit->prepare_conditioning(
            bl0, st0, qwen_hidden.data(), eff_txt_len, lat_t, lat_h, lat_w,
            audio_t, token_tags, p1_keyframes, dit_refs, active_seeds[0]);
    qwen_hidden.reset();
    p1_stage_conds->reserve(static_cast<std::size_t>(pp_->num_stages));
    for (int p = 1; p < pp_->num_stages; ++p) {
      // Build mirrors while cond0 is still in local variable, then place cond0 at index 0.
      p1_stage_conds->push_back(models::minimax_h3::mirror_conditioning_to_device(
          pp_->devices[static_cast<std::size_t>(p)], st0, cond0));
    }
    p1_stage_conds->insert(p1_stage_conds->begin(), std::move(cond0));
    result.timings.prepare_cond_ms = elapsed_ms(t_cond0, Clock::now());
  }
  check_pp_cancel("after pass1 conditioning");

  // ---------------------------------------------------------------------------
  // Stage 2: Pass-1 Lossless Multi-GPU PP Denoise
  // ---------------------------------------------------------------------------
  std::vector<std::vector<float>> video_hosts(
      static_cast<std::size_t>(batch_size));
  std::vector<std::vector<float>> audio_hosts(
      static_cast<std::size_t>(batch_size));
  const double p1_end_frac = do_pass2 ? 0.50 : (do_upscale ? 0.76 : 0.80);

  {
    const auto t_den0 = Clock::now();
    std::atomic<int> completed_steps{0};
    const int total_denoise_steps = batch_size * req.steps;
    pp_->run_denoise_pass(
        p1_stage_conds, /*start_step=*/0, /*end_step=*/req.steps,
        use_res_multistep, sigmas_v, sigmas_a, video_elems, audio_elems,
        active_seeds, /*is_sdedit_pass2=*/false, video_hosts, audio_hosts,
        is_cancelled, [&](int bi, int step_idx, double step_ms) {
          const int done_n = completed_steps.fetch_add(1) + 1;
          const double frac =
              0.08 + (p1_end_frac - 0.08) *
                         (static_cast<double>(done_n) /
                          static_cast<double>(total_denoise_steps));
          emit_progress(on_progress, "denoise", step_idx + 1, req.steps,
                        step_ms, t_total0, frac, bi, batch_size);
        });
    result.timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }
  p1_stage_conds.reset();
  check_pp_cancel("after pass1 denoise");

  // ---------------------------------------------------------------------------
  // Stage 2.5 (Optional): 3D Latent Upscaler on Last GPU (DiT stays resident!)
  // ---------------------------------------------------------------------------
  if (do_upscale) {
    std::lock_guard<std::mutex> post_lock(pp_->post_gpu_mu);
    gpu::DeviceGuard gl(dev_last);
    cudaStream_t stl = pp_->aux_stream_last.get();
    cublasHandle_t bll = pp_->aux_blas_last.get();

    emit_progress(on_progress, "latent_upscale", 0, batch_size, 0.0, t_total0,
                  p1_end_frac + 0.01, 0, batch_size);
    const auto t_load0 = Clock::now();
    models::minimax_h3::LatentUpscaler upscaler(dev_last, stl,
                                                cfg_.latent_upscaler_path);
    result.timings.load_upscaler_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_lo(dev_last, video_elems);
    const auto t_up0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_pp_cancel("during latent upscale");
      auto &vh = video_hosts[static_cast<std::size_t>(bi)];
      gpu::check_cuda(
          cudaMemcpyAsync(z_lo.data(), vh.data(), video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stl),
          "PP upload video latent for 3D upscale");
      gpu::DeviceBuffer<float> z_hi = upscaler.upscale(
          bll, stl, z_lo.data(), lat_t, lat_h, lat_w, final_lat_h, final_lat_w);
      vh.resize(final_video_elems);
      gpu::check_cuda(cudaMemcpyAsync(vh.data(), z_hi.data(),
                                      final_video_elems * sizeof(float),
                                      cudaMemcpyDeviceToHost, stl),
                      "PP download upscaled video latent");
      pp_->aux_stream_last.synchronize();
      emit_progress(on_progress, "latent_upscale", bi + 1, batch_size, 0.0,
                    t_total0,
                    p1_end_frac + 0.04 * (static_cast<double>(bi + 1) /
                                          static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.upscale_ms = elapsed_ms(t_up0, Clock::now());
  }
  check_pp_cancel("after latent upscale");

  // ---------------------------------------------------------------------------
  // Stage 2.6 (Optional): Pass-2 SplitSigmas High-Res Refine via PP Engine
  // ---------------------------------------------------------------------------
  if (do_pass2) {
    const float ratio = std::clamp(req.upscale_refine_ratio, 0.1F, 0.9F);
    const int k0 = std::clamp(
        static_cast<int>(std::lround(req.steps * (1.0F - ratio))), 0,
        req.steps - 1);
    const int pass2_steps = req.steps - k0;
    emit_progress(on_progress, "refine", 0, pass2_steps, 0.0, t_total0, 0.55,
                  0, batch_size);

    auto p2_stage_conds =
        std::make_shared<std::vector<models::minimax_h3::Conditioning>>();
    {
      std::lock_guard<std::mutex> pre_lock(pp_->pre_gpu_mu);
      gpu::DeviceGuard g0(dev0);
      cudaStream_t st0 = pp_->aux_stream_0.get();
      cublasHandle_t bl0 = pp_->aux_blas_0.get();
      const auto t_cond2 = Clock::now();

      gpu::DeviceBuffer<__nv_bfloat16> qwen_p2;
      if (!has_visual_qwen) {
        if (!pp_->prompt_cache.try_fetch(prompt_key, dev0, st0, qwen_p2)) {
          // Re-encode cleanly if evicted from LRU under heavy concurrency.
          models::qwen3vl::Encoder qwen(
              dev0, st0, cfg_.qwen3vl_path,
              models::qwen3vl::Config::qwen3vl_32b_minimax_h3());
          qwen_p2 = qwen.encode(st0, req.token_ids, 0);
          pp_->aux_stream_0.synchronize();
          pp_->prompt_cache.store(prompt_key, st0, qwen_p2);
        }
      } else {
        qwen_p2 =
            gpu::DeviceBuffer<__nv_bfloat16>(dev0, qwen_hidden_p2_host.size());
        gpu::check_cuda(
            cudaMemcpyAsync(qwen_p2.data(), qwen_hidden_p2_host.data(),
                            qwen_hidden_p2_host.size() * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, st0),
            "PP re-upload multimodal Qwen3-VL hidden states for Pass-2");
        qwen_hidden_p2_host.clear();
        qwen_hidden_p2_host.shrink_to_fit();
      }
      models::minimax_h3::Conditioning cond0 =
          pp_->stages[0]->dit->prepare_conditioning(
              bl0, st0, qwen_p2.data(), eff_txt_len, lat_t, final_lat_h,
              final_lat_w, audio_t, token_tags, p2_keyframes, dit_refs,
              active_seeds[0]);
      qwen_p2.reset();
      p2_stage_conds->reserve(static_cast<std::size_t>(pp_->num_stages));
      for (int p = 1; p < pp_->num_stages; ++p) {
        p2_stage_conds->push_back(
            models::minimax_h3::mirror_conditioning_to_device(
                pp_->devices[static_cast<std::size_t>(p)], st0, cond0));
      }
      p2_stage_conds->insert(p2_stage_conds->begin(), std::move(cond0));
      result.timings.prepare_cond_ms += elapsed_ms(t_cond2, Clock::now());
    }

    const auto t_p20 = Clock::now();
    std::atomic<int> completed_p2{0};
    const int total_p2_steps = batch_size * pass2_steps;
    pp_->run_denoise_pass(
        p2_stage_conds, /*start_step=*/k0, /*end_step=*/req.steps,
        use_res_multistep, sigmas_v, sigmas_a, final_video_elems, audio_elems,
        active_seeds, /*is_sdedit_pass2=*/true, video_hosts, audio_hosts,
        is_cancelled, [&](int bi, int step_idx, double step_ms) {
          const int done_n = completed_p2.fetch_add(1) + 1;
          const int local_s = step_idx - k0 + 1;
          const double frac =
              0.55 + 0.25 * (static_cast<double>(done_n) /
                             static_cast<double>(total_p2_steps));
          emit_progress(on_progress, "refine", local_s, pass2_steps, step_ms,
                        t_total0, frac, bi, batch_size);
        });
    result.timings.pass2_denoise_ms = elapsed_ms(t_p20, Clock::now());
  }
  check_pp_cancel("after pass2 refine");

  // ---------------------------------------------------------------------------
  // Stage 3 & 4: Video VAE + BigVGAN Audio VAE on Last GPU (DiT stays resident!)
  // ---------------------------------------------------------------------------
  std::vector<models::minimax_h3::DecodedVideoFrames> decoded_videos(
      static_cast<std::size_t>(batch_size));
  {
    std::lock_guard<std::mutex> post_lock(pp_->post_gpu_mu);
    gpu::DeviceGuard gl(dev_last);
    cudaStream_t stl = pp_->aux_stream_last.get();
    cublasHandle_t bll = pp_->aux_blas_last.get();

    emit_progress(on_progress, "vae_decode", 0, batch_size, 0.0, t_total0, 0.82,
                  0, batch_size);
    const auto t_load0 = Clock::now();
    models::minimax_h3::VideoVAE vae(dev_last, stl, cfg_.video_vae_path);
    result.timings.load_video_vae_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_vid_dev(dev_last, final_video_elems);
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_pp_cancel("before video vae decode");
      auto &vh = video_hosts[static_cast<std::size_t>(bi)];
      gpu::check_cuda(
          cudaMemcpyAsync(z_vid_dev.data(), vh.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stl),
          "PP upload video latent for VAE decode");
      decoded_videos[static_cast<std::size_t>(bi)] = vae.decode(
          bll, stl, z_vid_dev.data(), lat_t, final_lat_h, final_lat_w,
          is_cancelled, [&](int chunk_i, int num_chunks) {
            const double sub =
                (static_cast<double>(bi) +
                 static_cast<double>(chunk_i) /
                     static_cast<double>(std::max(1, num_chunks))) /
                static_cast<double>(batch_size);
            emit_progress(on_progress, "vae_decode", chunk_i, num_chunks, 0.0,
                          t_total0, 0.82 + 0.13 * sub, bi, batch_size);
          });
      vh.clear();
      vh.shrink_to_fit();
    }
    result.timings.video_vae_decode_ms = elapsed_ms(t_dec0, Clock::now());

    emit_progress(on_progress, "audio_decode", 0, batch_size, 0.0, t_total0,
                  0.96, 0, batch_size);
    const auto t_aload0 = Clock::now();
    models::minimax_h3::AudioVAE audio_vae(dev_last, stl, cfg_.audio_vae_path);
    result.timings.load_audio_vae_ms = elapsed_ms(t_aload0, Clock::now());

    gpu::DeviceBuffer<float> z_aud_dev(dev_last, audio_elems);
    const auto t_adec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_pp_cancel("before audio vae decode");
      auto &ah = audio_hosts[static_cast<std::size_t>(bi)];
      gpu::check_cuda(cudaMemcpyAsync(z_aud_dev.data(), ah.data(),
                                      audio_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stl),
                      "PP upload audio latent for BigVGAN decode");
      models::minimax_h3::DecodedAudioWaveform wav =
          audio_vae.decode(bll, stl, z_aud_dev.data(), audio_t);
      ah.clear();
      ah.shrink_to_fit();

      auto &vid = decoded_videos[static_cast<std::size_t>(bi)];
      result.frames = vid.frames;
      if (on_video) {
        on_video(bi, active_seeds[static_cast<std::size_t>(bi)], vid.width,
                 vid.height, vid.frames, VIDEO_FPS, wav.sample_rate,
                 wav.channels, std::move(vid.rgb8),
                 std::move(wav.pcm_interleaved));
      }
      emit_progress(on_progress, "audio_decode", bi + 1, batch_size, 0.0,
                    t_total0,
                    0.96 + 0.04 * (static_cast<double>(bi + 1) /
                                   static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.audio_vae_decode_ms = elapsed_ms(t_adec0, Clock::now());
  }

  result.timings.total_ms = elapsed_ms(t_total0, Clock::now());
  return result;
}

T2VResult T2VRecipe::generate(const T2VRequest &req,
                              const ProgressCallback &on_progress,
                              const CancelCheck &is_cancelled,
                              const VideoCallback &on_video) {
  if (pp_) {
    return generate_pp(req, on_progress, is_cancelled, on_video);
  }
  NvtxScope total_nvtx("mdit::minimax_h3::T2VRecipe::generate");
  const auto t_total0 = Clock::now();
  check_cancel(stream_, is_cancelled, "before start");

  if (req.width <= 0 || req.height <= 0 || (req.width % 32) != 0 ||
      (req.height % 32) != 0) {
    throw std::invalid_argument(
        "MiniMax H3 T2V requires positive width and height divisible by 32");
  }
  if (req.steps <= 0) {
    throw std::invalid_argument("MiniMax H3 T2V requires steps > 0");
  }
  if (req.token_ids.empty()) {
    throw std::invalid_argument("MiniMax H3 T2V requires non-empty token_ids");
  }

  const bool use_res_multistep = (req.sampler != "euler");
  const float uf = std::clamp(req.upscale_factor, 1.0F, 2.0F);
  int final_w = req.width;
  int final_h = req.height;
  bool do_upscale = false;
  if (uf > 1.01F) {
    final_w =
        std::max(32, static_cast<int>(std::ceil(req.width * uf / 32.0F)) * 32);
    final_h =
        std::max(32, static_cast<int>(std::ceil(req.height * uf / 32.0F)) * 32);
    if (final_w != req.width || final_h != req.height) {
      if (cfg_.latent_upscaler_path.empty()) {
        throw std::invalid_argument(
            "upscale_factor > 1.0 requires a loaded MiniMax H3 3D Latent Upscaler model "
            "(minimax_h3_latent_upscaler_3d_v1_bf16.safetensors)");
      }
      do_upscale = true;
    }
  }
  const bool do_pass2 = do_upscale && req.upscale_refine && req.steps >= 2;

  const std::vector<std::uint64_t> active_seeds =
      req.seeds.empty() ? std::vector<std::uint64_t>{req.seed} : req.seeds;
  const int batch_size = static_cast<int>(active_seeds.size());

  const int aligned_frames = align_frame_count(req.frames);
  const int lat_t = video_latent_t_for_frames(aligned_frames);
  const int lat_h = req.height / 16;
  const int lat_w = req.width / 16;
  const int final_lat_h = final_h / 16;
  const int final_lat_w = final_w / 16;
  const int audio_t = audio_latent_t_for_frames(aligned_frames);

  const bool has_first_frame = !req.first_frame_rgb8.empty();
  const bool has_last_frame = !req.last_frame_rgb8.empty();
  const bool has_keyframes = has_first_frame || has_last_frame;
  const bool has_refs = !req.ref_blocks.empty();
  const bool has_guides = !req.guides.empty();
  const std::size_t expected_base_rgb =
      static_cast<std::size_t>(req.height) * req.width * 3U;
  if (has_first_frame && req.first_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("first_frame_rgb8 size mismatch");
  }
  if (has_last_frame && req.last_frame_rgb8.size() != expected_base_rgb) {
    throw std::invalid_argument("last_frame_rgb8 size mismatch");
  }
  const std::size_t expected_p2_rgb =
      static_cast<std::size_t>(final_h) * final_w * 3U;
  if (do_pass2 && has_first_frame && !req.first_frame_p2_rgb8.empty() &&
      req.first_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("first_frame_p2_rgb8 size mismatch");
  }
  if (do_pass2 && has_last_frame && !req.last_frame_p2_rgb8.empty() &&
      req.last_frame_p2_rgb8.size() != expected_p2_rgb) {
    throw std::invalid_argument("last_frame_p2_rgb8 size mismatch");
  }

  // Build Qwen3-VL visual items in exact ComfyUI order (fl2va images or ref2va refs).
  std::vector<models::qwen3vl::VisualItem> visuals;
  if (has_refs) {
    for (const auto &blk : req.ref_blocks) {
      if (blk.kind == 0) { // IMAGE
        visuals.push_back(
            models::qwen3vl::VisualItem{blk.rgb8, 1, blk.width, blk.height});
      } else if (blk.kind == 2 || blk.kind == 3) { // VIDEO / VIDEO_AUDIO
        if (blk.frames < 1 || blk.width <= 0 || blk.height <= 0) {
          throw std::invalid_argument("Invalid ref_video dimensions/frames");
        }
        const std::size_t f_bytes =
            static_cast<std::size_t>(blk.height) * blk.width * 3U;
        if (blk.rgb8.size() != static_cast<std::size_t>(blk.frames) * f_bytes) {
          throw std::invalid_argument("ref_video rgb8 size mismatch");
        }
        // Sample at 2 fps (every 12 frames at 24 fps), repeat-pad odd tail,
        // emit 2-frame temporal patch blocks.
        std::vector<int> sample_idx;
        for (int fi = 0; fi < blk.frames; fi += (VIDEO_FPS / 2)) {
          sample_idx.push_back(fi);
        }
        if ((sample_idx.size() & 1U) != 0U) {
          sample_idx.push_back(sample_idx.back());
        }
        for (std::size_t p = 0; p < sample_idx.size(); p += 2) {
          std::vector<std::uint8_t> pair_rgb(2U * f_bytes);
          std::memcpy(pair_rgb.data(),
                      blk.rgb8.data() +
                          static_cast<std::size_t>(sample_idx[p]) * f_bytes,
                      f_bytes);
          std::memcpy(pair_rgb.data() + f_bytes,
                      blk.rgb8.data() +
                          static_cast<std::size_t>(sample_idx[p + 1]) * f_bytes,
                      f_bytes);
          visuals.push_back(models::qwen3vl::VisualItem{std::move(pair_rgb), 2,
                                                      blk.width, blk.height});
        }
      }
    }
  } else {
    if (has_first_frame) {
      visuals.push_back(models::qwen3vl::VisualItem{req.first_frame_rgb8, 1,
                                                  req.width, req.height});
    }
    if (has_last_frame) {
      visuals.push_back(models::qwen3vl::VisualItem{req.last_frame_rgb8, 1,
                                                  req.width, req.height});
    }
  }
  const bool has_visual_qwen = !visuals.empty();

  const std::size_t video_elems =
      static_cast<std::size_t>(24) * lat_t * lat_h * lat_w;
  const std::size_t final_video_elems =
      static_cast<std::size_t>(24) * lat_t * final_lat_h * final_lat_w;
  const std::size_t audio_elems =
      static_cast<std::size_t>(32) * 2U * static_cast<std::size_t>(audio_t);

  const std::vector<float> sigmas_v =
      compute_shifted_sigmas(req.steps, req.shift_video);
  const std::vector<float> sigmas_a =
      compute_shifted_sigmas(req.steps, req.shift_audio);

  gpu::DeviceGuard guard(dev_);

  T2VResult result;
  result.width = final_w;
  result.height = final_h;
  result.frames = aligned_frames;
  result.fps = VIDEO_FPS;
  result.audio_sample_rate = 32000;
  result.audio_channels = 2;

  // ---------------------------------------------------------------------------
  // Stage 1: Qwen3-VL-32B NVFP4-AWQ streaming encoder (text-only or multimodal)
  // ---------------------------------------------------------------------------
  const models::PromptCacheKey prompt_key{req.token_ids, 0, 0};
  emit_progress(on_progress, "text_encode", 0, req.steps, 0.0, t_total0, 0.02,
                0, batch_size);
  gpu::DeviceBuffer<__nv_bfloat16> qwen_hidden;
  std::vector<__nv_bfloat16> qwen_hidden_p2_host;
  std::vector<std::uint8_t> token_tags;
  int eff_txt_len = static_cast<int>(req.token_ids.size());
  {
    if (!has_visual_qwen) {
      if (!prompt_cache_.try_fetch(prompt_key, dev_, stream_.get(),
                                   qwen_hidden)) {
        check_cancel(stream_, is_cancelled, "before text encoder load");
        const auto t_load0 = Clock::now();
        models::qwen3vl::Encoder qwen(
            dev_, stream_.get(), cfg_.qwen3vl_path,
            models::qwen3vl::Config::qwen3vl_32b_minimax_h3());
        result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

        check_cancel(stream_, is_cancelled, "before text encode");
        const auto t_enc0 = Clock::now();
        qwen_hidden = qwen.encode(stream_.get(), req.token_ids, 0);
        stream_.synchronize();
        result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());
        prompt_cache_.store(prompt_key, stream_.get(), qwen_hidden);
      }
    } else {
      check_cancel(stream_, is_cancelled, "before multimodal encoder load");
      const auto t_load0 = Clock::now();
      models::qwen3vl::Encoder qwen(
          dev_, stream_.get(), cfg_.qwen3vl_path,
          models::qwen3vl::Config::qwen3vl_32b_minimax_h3());
      result.timings.load_text_ms = elapsed_ms(t_load0, Clock::now());

      check_cancel(stream_, is_cancelled, "before multimodal encode");
      const auto t_enc0 = Clock::now();
      models::qwen3vl::MultimodalOutput mm =
          qwen.encode_multimodal(stream_.get(), req.token_ids, visuals);
      stream_.synchronize();
      result.timings.encode_text_ms = elapsed_ms(t_enc0, Clock::now());

      qwen_hidden = std::move(mm.hidden);
      token_tags = std::move(mm.token_tags);
      eff_txt_len = mm.seq_len;

      if (do_pass2) {
        qwen_hidden_p2_host.resize(qwen_hidden.size());
        gpu::check_cuda(
            cudaMemcpyAsync(qwen_hidden_p2_host.data(), qwen_hidden.data(),
                            qwen_hidden.bytes(), cudaMemcpyDeviceToHost,
                            stream_.get()),
            "Backup multimodal Qwen3-VL hidden states for Pass-2 refine");
        stream_.synchronize();
      }
    }
  }
  visuals.clear();
  check_cancel(stream_, is_cancelled, "after text encode");

  // ---------------------------------------------------------------------------
  // Stage 1.5 (Optional FL2VA / Ref2VA / AddGuide): Encode visual/audio
  //            keyframes & references (~140-170 MB VRAM each, freed before DiT)
  // ---------------------------------------------------------------------------
  std::vector<models::minimax_h3::KeyframeInput> p1_keyframes;
  std::vector<models::minimax_h3::KeyframeInput> p2_keyframes;
  std::vector<models::minimax_h3::RefBlockInput> dit_refs;

  bool need_video_enc = has_keyframes;
  bool need_audio_enc = false;
  for (const auto &blk : req.ref_blocks) {
    if (blk.kind == 0 || blk.kind == 2 || blk.kind == 3) {
      need_video_enc = true;
    }
    if (!blk.audio_pcm_f32.empty() && (blk.kind == 1 || blk.kind == 3)) {
      need_audio_enc = true;
    }
  }
  for (const auto &g : req.guides) {
    if (!g.rgb8.empty() && g.frames > 0) {
      need_video_enc = true;
    }
    if (!g.audio_pcm_f32.empty()) {
      need_audio_enc = true;
    }
  }

  if (need_video_enc || need_audio_enc) {
    NvtxScope s15_nvtx("Stage1_5::MiniMaxH3CondEncoders");
    const auto t_kf0 = Clock::now();

    if (need_video_enc) {
      check_cancel(stream_, is_cancelled, "before video cond encode");
      models::minimax_h3::VideoVAEEncoder vae_enc(dev_, stream_.get(),
                                               cfg_.video_vae_path);
      auto encode_kf = [&](const std::vector<std::uint8_t> &rgb, int frames,
                           int w, int h,
                           int frame_idx) -> models::minimax_h3::KeyframeInput {
        models::minimax_h3::KeyframeInput kf;
        kf.resolved_frame_index = frame_idx;
        kf.video_latent = vae_enc.encode_rgb8(blas_.get(), stream_.get(),
                                              rgb.data(), frames, h, w,
                                              kf.latent_t);
        return kf;
      };
      if (has_first_frame) {
        p1_keyframes.push_back(
            encode_kf(req.first_frame_rgb8, 1, req.width, req.height, 0));
        if (do_pass2 && !req.first_frame_p2_rgb8.empty()) {
          p2_keyframes.push_back(
              encode_kf(req.first_frame_p2_rgb8, 1, final_w, final_h, 0));
        }
      }
      if (has_last_frame) {
        p1_keyframes.push_back(encode_kf(req.last_frame_rgb8, 1, req.width,
                                         req.height, aligned_frames - 1));
        if (do_pass2 && !req.last_frame_p2_rgb8.empty()) {
          p2_keyframes.push_back(encode_kf(req.last_frame_p2_rgb8, 1, final_w,
                                           final_h, aligned_frames - 1));
        }
      }
      for (const auto &g : req.guides) {
        const int ridx =
            (g.frame_idx >= 0) ? g.frame_idx : (aligned_frames + g.frame_idx);
        if (ridx < 0 || ridx >= aligned_frames) {
          throw std::invalid_argument(
              "MiniMaxH3 guide frame_idx out of range");
        }
        models::minimax_h3::KeyframeInput kf1;
        kf1.resolved_frame_index = ridx;
        if (!g.rgb8.empty() && g.frames > 0) {
          kf1.video_latent = vae_enc.encode_rgb8(
              blas_.get(), stream_.get(), g.rgb8.data(), g.frames, req.height,
              req.width, kf1.latent_t);
        }
        p1_keyframes.push_back(std::move(kf1));
        if (do_pass2) {
          models::minimax_h3::KeyframeInput kf2;
          kf2.resolved_frame_index = ridx;
          if (!g.p2_rgb8.empty() && g.frames > 0) {
            kf2.video_latent = vae_enc.encode_rgb8(
                blas_.get(), stream_.get(), g.p2_rgb8.data(), g.frames, final_h,
                final_w, kf2.latent_t);
          }
          p2_keyframes.push_back(std::move(kf2));
        }
      }

      dit_refs.resize(req.ref_blocks.size());
      for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
        const auto &src = req.ref_blocks[ri];
        auto &dst = dit_refs[ri];
        if (src.kind == 0) {
          dst.kind = models::minimax_h3::RefBlockInput::Kind::IMAGE;
          dst.latent_h = src.height / 16;
          dst.latent_w = src.width / 16;
          dst.video_latent = vae_enc.encode_rgb8(
              blas_.get(), stream_.get(), src.rgb8.data(), 1, src.height,
              src.width, dst.latent_t);
        } else if (src.kind == 1) {
          dst.kind = models::minimax_h3::RefBlockInput::Kind::AUDIO;
        } else {
          dst.kind = (src.kind == 3 && !src.audio_pcm_f32.empty())
                         ? models::minimax_h3::RefBlockInput::Kind::VIDEO_AUDIO
                         : models::minimax_h3::RefBlockInput::Kind::VIDEO;
          dst.latent_h = src.height / 16;
          dst.latent_w = src.width / 16;
          dst.video_latent = vae_enc.encode_rgb8(
              blas_.get(), stream_.get(), src.rgb8.data(), src.frames,
              src.height, src.width, dst.latent_t);
        }
      }
    } else if (has_refs || has_guides) {
      dit_refs.resize(req.ref_blocks.size());
      for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
        dit_refs[ri].kind = models::minimax_h3::RefBlockInput::Kind::AUDIO;
      }
      for (const auto &g : req.guides) {
        const int ridx =
            (g.frame_idx >= 0) ? g.frame_idx : (aligned_frames + g.frame_idx);
        models::minimax_h3::KeyframeInput kf;
        kf.resolved_frame_index = ridx;
        p1_keyframes.push_back(kf);
        if (do_pass2) {
          p2_keyframes.push_back(kf);
        }
      }
    }

    if (need_audio_enc) {
      check_cancel(stream_, is_cancelled, "before audio cond encode");
      models::minimax_h3::AudioVAEEncoder audio_enc(dev_, stream_.get(),
                                                 cfg_.audio_vae_path);
      for (std::size_t ri = 0; ri < req.ref_blocks.size(); ++ri) {
        const auto &src = req.ref_blocks[ri];
        if (!src.audio_pcm_f32.empty() && (src.kind == 1 || src.kind == 3)) {
          auto &dst = dit_refs[ri];
          const int num_samples = static_cast<int>(src.audio_pcm_f32.size() / 2U);
          dst.audio_latent = audio_enc.encode_stereo_pcm(
              blas_.get(), stream_.get(), src.audio_pcm_f32.data(), num_samples,
              dst.ref_audio_t);
        }
      }
      const std::size_t guide_base =
          (has_first_frame ? 1U : 0U) + (has_last_frame ? 1U : 0U);
      for (std::size_t gi = 0; gi < req.guides.size(); ++gi) {
        const auto &g = req.guides[gi];
        if (!g.audio_pcm_f32.empty()) {
          auto &kf1 = p1_keyframes[guide_base + gi];
          const int max_rt = static_cast<int>(std::floor(
              static_cast<double>(audio_t) -
              (5.0 / 3.0) * static_cast<double>(kf1.resolved_frame_index)));
          if (max_rt < 1) {
            throw std::invalid_argument(
                "Guide frame_idx is past the end of the audio track");
          }
          int rt = 0;
          const int num_samples = static_cast<int>(g.audio_pcm_f32.size() / 2U);
          std::vector<float> a_lat = audio_enc.encode_stereo_pcm(
              blas_.get(), stream_.get(), g.audio_pcm_f32.data(), num_samples,
              rt);
          if (rt > max_rt) {
            std::vector<float> cropped(static_cast<std::size_t>(32) * 2U *
                                       max_rt);
            for (int c = 0; c < 32; ++c) {
              for (int ch = 0; ch < 2; ++ch) {
                std::memcpy(
                    cropped.data() +
                        (static_cast<std::size_t>(c) * 2U + ch) * max_rt,
                    a_lat.data() + (static_cast<std::size_t>(c) * 2U + ch) * rt,
                    static_cast<std::size_t>(max_rt) * sizeof(float));
              }
            }
            a_lat = std::move(cropped);
            rt = max_rt;
          }
          kf1.audio_t = rt;
          kf1.audio_latent = a_lat;
          if (do_pass2) {
            p2_keyframes[guide_base + gi].audio_t = rt;
            p2_keyframes[guide_base + gi].audio_latent = std::move(a_lat);
          }
        }
      }
    }
    result.timings.encode_keyframe_ms = elapsed_ms(t_kf0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after keyframe/ref encode");

  // ---------------------------------------------------------------------------
  // Stage 2: Pass-1 MiniMax H3 50-layer INT8 ConvRot DiT joint video+audio denoise
  // ---------------------------------------------------------------------------
  struct SampledLatents {
    std::uint64_t seed = 0;
    std::vector<float> video_host;
    std::vector<float> audio_host;
  };
  std::vector<SampledLatents> sampled(static_cast<std::size_t>(batch_size));

  const double p1_end_frac = do_pass2 ? 0.50 : (do_upscale ? 0.76 : 0.80);

  // Keep `local_dit` alive across the lightweight 3D Latent Upscaler (~1.1 GB)
  // when Pass-2 refine is enabled so stage_partitioned does not unload and
  // re-read ~16 GB of resident DiT blocks from disk between Pass-1 and Pass-2.
  std::unique_ptr<models::minimax_h3::DiT> local_dit;
  {
    NvtxScope s2_nvtx("Stage2::DiT::Pass1");
    models::minimax_h3::DiT *dit_ptr = dit_.get();
    if (dit_ptr == nullptr) {
      const auto t_load0 = Clock::now();
      local_dit = std::make_unique<models::minimax_h3::DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
      dit_ptr = local_dit.get();
      result.timings.load_dit_ms = elapsed_ms(t_load0, Clock::now());
    }

    emit_progress(on_progress, "prepare_cond", 0, req.steps, 0.0, t_total0,
                  0.06, 0, batch_size);
    const auto t_cond0 = Clock::now();
    models::minimax_h3::Conditioning cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_hidden.data(), eff_txt_len, lat_t,
        lat_h, lat_w, audio_t, token_tags, p1_keyframes, dit_refs,
        active_seeds[0]);
    qwen_hidden.reset();
    models::minimax_h3::DiTWorkspace ws = dit_ptr->allocate_workspace(
        blas_.get(), stream_.get(), eff_txt_len, lat_t, lat_h, lat_w, audio_t,
        cond.cond_tokens);
    stream_.synchronize();
    result.timings.prepare_cond_ms = elapsed_ms(t_cond0, Clock::now());
    result.timings.dit_resident_blocks = dit_ptr->resident_blocks();

    gpu::DeviceBuffer<float> video_lat(dev_, video_elems);
    gpu::DeviceBuffer<float> audio_lat(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_vel(dev_, video_elems);
    gpu::DeviceBuffer<float> audio_vel(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_old_d;
    gpu::DeviceBuffer<float> audio_old_d;
    if (use_res_multistep) {
      video_old_d = gpu::DeviceBuffer<float>(dev_, video_elems);
      audio_old_d = gpu::DeviceBuffer<float>(dev_, audio_elems);
    }

    const auto t_den0 = Clock::now();
    const int total_denoise_steps = batch_size * req.steps;
    for (int bi = 0; bi < batch_size; ++bi) {
      const std::uint64_t seed = active_seeds[static_cast<std::size_t>(bi)];
      gpu::fill_seeded_normal(stream_.get(), video_lat.data(), video_elems,
                              seed);
      gpu::fill_seeded_normal(stream_.get(), audio_lat.data(), audio_elems,
                              seed ^ 0x9E3779B97F4A7C15ULL);

      for (int s = 0; s < req.steps; ++s) {
        check_cancel(stream_, is_cancelled, "during denoise");
        const auto t_step0 = Clock::now();

        const float sv = sigmas_v[static_cast<std::size_t>(s)];
        const float sv_next = sigmas_v[static_cast<std::size_t>(s + 1)];
        const float sv_prev =
            (s > 0) ? sigmas_v[static_cast<std::size_t>(s - 1)] : sv;
        const float sa = sigmas_a[static_cast<std::size_t>(s)];
        const float sa_next = sigmas_a[static_cast<std::size_t>(s + 1)];
        const float sa_prev =
            (s > 0) ? sigmas_a[static_cast<std::size_t>(s - 1)] : sa;

        dit_ptr->forward_step(blas_.get(), stream_.get(), video_lat.data(),
                              audio_lat.data(), sv, sa, cond, ws,
                              video_vel.data(), audio_vel.data());

        step_stream(stream_.get(), use_res_multistep, video_lat.data(),
                    video_vel.data(), video_old_d.data(), video_elems, sv,
                    sv_next, sv_prev, s > 0);
        step_stream(stream_.get(), use_res_multistep, audio_lat.data(),
                    audio_vel.data(), audio_old_d.data(), audio_elems, sa,
                    sa_next, sa_prev, s > 0);

        stream_.synchronize();
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const int global_step = bi * req.steps + s + 1;
        const double frac =
            0.08 + (p1_end_frac - 0.08) *
                       (static_cast<double>(global_step) /
                        static_cast<double>(total_denoise_steps));
        emit_progress(on_progress, "denoise", s + 1, req.steps, step_ms,
                      t_total0, frac, bi, batch_size);
      }

      auto &item = sampled[static_cast<std::size_t>(bi)];
      item.seed = seed;
      item.video_host.resize(video_elems);
      item.audio_host.resize(audio_elems);
      gpu::check_cuda(
          cudaMemcpyAsync(item.video_host.data(), video_lat.data(),
                          video_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download denoised H3 video latent");
      gpu::check_cuda(
          cudaMemcpyAsync(item.audio_host.data(), audio_lat.data(),
                          audio_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download denoised H3 audio latent");
      stream_.synchronize();
    }
    result.timings.denoise_ms = elapsed_ms(t_den0, Clock::now());
  }
  // Pass-1 cond, ws, and latents are freed here. Release `local_dit` now unless
  // Pass-2 refine will immediately reuse it after the ~1.1 GB 3D upscaler.
  if (!do_pass2) {
    local_dit.reset();
  }
  check_cancel(stream_, is_cancelled, "after pass1 denoise");

  // ---------------------------------------------------------------------------
  // Stage 2.5 (Optional): Official 3D Latent Upscaler (~1.1 GB peak VRAM)
  // ---------------------------------------------------------------------------
  if (do_upscale) {
    NvtxScope s25_nvtx("Stage2_5::LatentUpscaler");
    if (auto *dit_alive = dit_ ? dit_.get() : local_dit.get()) {
      dit_alive->ensure_free_vram(1536ULL * 1024ULL * 1024ULL);
    }
    emit_progress(on_progress, "latent_upscale", 0, batch_size, 0.0, t_total0,
                  p1_end_frac + 0.01, 0, batch_size);
    const auto t_load0 = Clock::now();
    models::minimax_h3::LatentUpscaler upscaler(dev_, stream_.get(),
                                             cfg_.latent_upscaler_path);
    result.timings.load_upscaler_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_lo(dev_, video_elems);
    const auto t_up0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "during latent upscale");
      auto &item = sampled[static_cast<std::size_t>(bi)];
      gpu::check_cuda(cudaMemcpyAsync(z_lo.data(), item.video_host.data(),
                                      video_elems * sizeof(float),
                                      cudaMemcpyHostToDevice, stream_.get()),
                      "Upload H3 video latent for 3D upscale");
      gpu::DeviceBuffer<float> z_hi =
          upscaler.upscale(blas_.get(), stream_.get(), z_lo.data(), lat_t,
                           lat_h, lat_w, final_lat_h, final_lat_w);
      item.video_host.resize(final_video_elems);
      gpu::check_cuda(cudaMemcpyAsync(item.video_host.data(), z_hi.data(),
                                      final_video_elems * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream_.get()),
                      "Download upscaled H3 video latent");
      stream_.synchronize();
      emit_progress(on_progress, "latent_upscale", bi + 1, batch_size, 0.0,
                    t_total0,
                    p1_end_frac + 0.04 * (static_cast<double>(bi + 1) /
                                          static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.upscale_ms = elapsed_ms(t_up0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after latent upscale");

  // ---------------------------------------------------------------------------
  // Stage 2.6 (Optional): Pass-2 SplitSigmas High-Res Refine at (final_w, final_h)
  // ---------------------------------------------------------------------------
  if (do_pass2) {
    NvtxScope s26_nvtx("Stage2_6::DiT::Pass2Refine");
    const float ratio = std::clamp(req.upscale_refine_ratio, 0.1F, 0.9F);
    const int k0 = std::clamp(
        static_cast<int>(std::lround(req.steps * (1.0F - ratio))), 0,
        req.steps - 1);
    const int pass2_steps = req.steps - k0;
    emit_progress(on_progress, "refine", 0, pass2_steps, 0.0, t_total0, 0.55,
                  0, batch_size);

    models::minimax_h3::DiT *dit_ptr = dit_ ? dit_.get() : local_dit.get();
    if (dit_ptr == nullptr) {
      const auto t_load0 = Clock::now();
      local_dit = std::make_unique<models::minimax_h3::DiT>(
          dev_, blas_.get(), stream_.get(), cfg_.dit_path, cfg_.loras);
      dit_ptr = local_dit.get();
      result.timings.load_dit_ms += elapsed_ms(t_load0, Clock::now());
    }

    const auto t_cond2 = Clock::now();
    gpu::DeviceBuffer<__nv_bfloat16> qwen_p2;
    if (!has_visual_qwen) {
      if (!prompt_cache_.try_fetch(prompt_key, dev_, stream_.get(), qwen_p2)) {
        throw std::runtime_error(
            "MiniMax H3 Pass-2 refine missing cached prompt hidden states");
      }
    } else {
      qwen_p2 =
          gpu::DeviceBuffer<__nv_bfloat16>(dev_, qwen_hidden_p2_host.size());
      gpu::check_cuda(
          cudaMemcpyAsync(qwen_p2.data(), qwen_hidden_p2_host.data(),
                          qwen_hidden_p2_host.size() * sizeof(__nv_bfloat16),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Re-upload multimodal Qwen3-VL hidden states for Pass-2 refine");
      qwen_hidden_p2_host.clear();
      qwen_hidden_p2_host.shrink_to_fit();
    }
    models::minimax_h3::Conditioning cond = dit_ptr->prepare_conditioning(
        blas_.get(), stream_.get(), qwen_p2.data(), eff_txt_len, lat_t,
        final_lat_h, final_lat_w, audio_t, token_tags, p2_keyframes, dit_refs,
        active_seeds[0]);
    qwen_p2.reset();
    models::minimax_h3::DiTWorkspace ws = dit_ptr->allocate_workspace(
        blas_.get(), stream_.get(), eff_txt_len, lat_t, final_lat_h,
        final_lat_w, audio_t, cond.cond_tokens);
    stream_.synchronize();
    result.timings.prepare_cond_ms += elapsed_ms(t_cond2, Clock::now());
    result.timings.dit_resident_blocks = dit_ptr->resident_blocks();

    gpu::DeviceBuffer<float> video_lat(dev_, final_video_elems);
    gpu::DeviceBuffer<float> audio_lat(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_vel(dev_, final_video_elems);
    gpu::DeviceBuffer<float> audio_vel(dev_, audio_elems);
    gpu::DeviceBuffer<float> video_old_d;
    gpu::DeviceBuffer<float> audio_old_d;
    if (use_res_multistep) {
      video_old_d = gpu::DeviceBuffer<float>(dev_, final_video_elems);
      audio_old_d = gpu::DeviceBuffer<float>(dev_, audio_elems);
    }

    const auto t_p20 = Clock::now();
    const int total_p2_steps = batch_size * pass2_steps;
    for (int bi = 0; bi < batch_size; ++bi) {
      auto &item = sampled[static_cast<std::size_t>(bi)];
      gpu::check_cuda(
          cudaMemcpyAsync(video_lat.data(), item.video_host.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Upload upscaled video latent for Pass-2 refine");
      gpu::check_cuda(
          cudaMemcpyAsync(audio_lat.data(), item.audio_host.data(),
                          audio_elems * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload Pass-1 audio latent for Pass-2 refine");

      // Re-noise both streams to sigmas[k0] (reuse vel buffers as noise scratch).
      gpu::fill_seeded_normal(stream_.get(), video_vel.data(),
                              final_video_elems,
                              item.seed ^ 0x517CC1B727220A95ULL);
      gpu::flow_init_sdedit(stream_.get(), video_lat.data(), video_vel.data(),
                            final_video_elems,
                            sigmas_v[static_cast<std::size_t>(k0)]);

      gpu::fill_seeded_normal(stream_.get(), audio_vel.data(), audio_elems,
                              item.seed ^ 0xA5A5A5A55A5A5A5AULL);
      gpu::flow_init_sdedit(stream_.get(), audio_lat.data(), audio_vel.data(),
                            audio_elems,
                            sigmas_a[static_cast<std::size_t>(k0)]);

      for (int s = k0; s < req.steps; ++s) {
        check_cancel(stream_, is_cancelled, "during pass2 refine");
        const auto t_step0 = Clock::now();

        const float sv = sigmas_v[static_cast<std::size_t>(s)];
        const float sv_next = sigmas_v[static_cast<std::size_t>(s + 1)];
        const float sv_prev =
            (s > k0) ? sigmas_v[static_cast<std::size_t>(s - 1)] : sv;
        const float sa = sigmas_a[static_cast<std::size_t>(s)];
        const float sa_next = sigmas_a[static_cast<std::size_t>(s + 1)];
        const float sa_prev =
            (s > k0) ? sigmas_a[static_cast<std::size_t>(s - 1)] : sa;

        dit_ptr->forward_step(blas_.get(), stream_.get(), video_lat.data(),
                              audio_lat.data(), sv, sa, cond, ws,
                              video_vel.data(), audio_vel.data());

        step_stream(stream_.get(), use_res_multistep, video_lat.data(),
                    video_vel.data(), video_old_d.data(), final_video_elems, sv,
                    sv_next, sv_prev, s > k0);
        step_stream(stream_.get(), use_res_multistep, audio_lat.data(),
                    audio_vel.data(), audio_old_d.data(), audio_elems, sa,
                    sa_next, sa_prev, s > k0);

        stream_.synchronize();
        const double step_ms = elapsed_ms(t_step0, Clock::now());
        const int local_s = s - k0 + 1;
        const int global_s = bi * pass2_steps + local_s;
        const double frac =
            0.55 + 0.25 * (static_cast<double>(global_s) /
                           static_cast<double>(total_p2_steps));
        emit_progress(on_progress, "refine", local_s, pass2_steps, step_ms,
                      t_total0, frac, bi, batch_size);
      }

      gpu::check_cuda(
          cudaMemcpyAsync(item.video_host.data(), video_lat.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyDeviceToHost, stream_.get()),
          "Download Pass-2 refined H3 video latent");
      gpu::check_cuda(
          cudaMemcpyAsync(item.audio_host.data(), audio_lat.data(),
                          audio_elems * sizeof(float), cudaMemcpyDeviceToHost,
                          stream_.get()),
          "Download Pass-2 refined H3 audio latent");
      stream_.synchronize();
    }
    result.timings.pass2_denoise_ms = elapsed_ms(t_p20, Clock::now());
  }
  // Free transient DiT weights before Stage 3 (Video VAE) in stage_partitioned mode.
  local_dit.reset();
  check_cancel(stream_, is_cancelled, "after pass2 refine");

  // ---------------------------------------------------------------------------
  // Stage 3: MiniMax H3 Video VAE (Sol-H3-VAE 24L INT8 or stock 36L ViT3D)
  // ---------------------------------------------------------------------------
  std::vector<models::minimax_h3::DecodedVideoFrames> decoded_videos(
      static_cast<std::size_t>(batch_size));
  {
    NvtxScope s3_nvtx("Stage3::VideoVAE");
    emit_progress(on_progress, "vae_decode", 0, batch_size, 0.0, t_total0, 0.82,
                  0, batch_size);
    const auto t_load0 = Clock::now();
    models::minimax_h3::VideoVAE vae(dev_, stream_.get(), cfg_.video_vae_path);
    result.timings.load_video_vae_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_vid_dev(dev_, final_video_elems);
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "before video vae decode");
      gpu::check_cuda(
          cudaMemcpyAsync(z_vid_dev.data(),
                          sampled[static_cast<std::size_t>(bi)].video_host.data(),
                          final_video_elems * sizeof(float),
                          cudaMemcpyHostToDevice, stream_.get()),
          "Upload H3 video latent for VAE decode");
      decoded_videos[static_cast<std::size_t>(bi)] = vae.decode(
          blas_.get(), stream_.get(), z_vid_dev.data(), lat_t, final_lat_h,
          final_lat_w, is_cancelled, [&](int chunk_i, int num_chunks) {
            const double sub =
                (static_cast<double>(bi) +
                 static_cast<double>(chunk_i) /
                     static_cast<double>(std::max(1, num_chunks))) /
                static_cast<double>(batch_size);
            emit_progress(on_progress, "vae_decode", chunk_i, num_chunks, 0.0,
                          t_total0, 0.82 + 0.13 * sub, bi, batch_size);
          });
      sampled[static_cast<std::size_t>(bi)].video_host.clear();
      sampled[static_cast<std::size_t>(bi)].video_host.shrink_to_fit();
    }
    result.timings.video_vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }
  check_cancel(stream_, is_cancelled, "after video vae decode");

  // ---------------------------------------------------------------------------
  // Stage 4: MiniMax H3 Audio VAE (BigVGAN 32 kHz Stereo, ~0.7 GB peak VRAM)
  // ---------------------------------------------------------------------------
  {
    NvtxScope s4_nvtx("Stage4::AudioVAE");
    emit_progress(on_progress, "audio_decode", 0, batch_size, 0.0, t_total0,
                  0.96, 0, batch_size);
    const auto t_load0 = Clock::now();
    models::minimax_h3::AudioVAE audio_vae(dev_, stream_.get(),
                                        cfg_.audio_vae_path);
    result.timings.load_audio_vae_ms = elapsed_ms(t_load0, Clock::now());

    gpu::DeviceBuffer<float> z_aud_dev(dev_, audio_elems);
    const auto t_dec0 = Clock::now();
    for (int bi = 0; bi < batch_size; ++bi) {
      check_cancel(stream_, is_cancelled, "before audio vae decode");
      gpu::check_cuda(
          cudaMemcpyAsync(z_aud_dev.data(),
                          sampled[static_cast<std::size_t>(bi)].audio_host.data(),
                          audio_elems * sizeof(float), cudaMemcpyHostToDevice,
                          stream_.get()),
          "Upload H3 audio latent for BigVGAN decode");
      models::minimax_h3::DecodedAudioWaveform wav =
          audio_vae.decode(blas_.get(), stream_.get(), z_aud_dev.data(), audio_t);
      sampled[static_cast<std::size_t>(bi)].audio_host.clear();
      sampled[static_cast<std::size_t>(bi)].audio_host.shrink_to_fit();

      auto &vid = decoded_videos[static_cast<std::size_t>(bi)];
      result.frames = vid.frames;
      if (on_video) {
        on_video(bi, sampled[static_cast<std::size_t>(bi)].seed, vid.width,
                 vid.height, vid.frames, VIDEO_FPS, wav.sample_rate,
                 wav.channels, std::move(vid.rgb8),
                 std::move(wav.pcm_interleaved));
      }
      emit_progress(on_progress, "audio_decode", bi + 1, batch_size, 0.0,
                    t_total0,
                    0.96 + 0.04 * (static_cast<double>(bi + 1) /
                                   static_cast<double>(batch_size)),
                    bi, batch_size);
    }
    result.timings.audio_vae_decode_ms = elapsed_ms(t_dec0, Clock::now());
  }

  result.timings.total_ms = elapsed_ms(t_total0, Clock::now());
  return result;
}

} // namespace mdit::recipes::minimax_h3
