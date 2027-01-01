use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct ProgressEvent {
    pub stage: String,
    pub step: i32,
    pub total_steps: i32,
    pub step_ms: f64,
    pub elapsed_ms: f64,
    pub progress: f64,
    pub video_index: i32,
    pub batch_size: i32,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RawVideoOutput {
    pub video_index: i32,
    pub seed: u64,
    pub width: i32,
    pub height: i32,
    pub frames: i32,
    pub fps: i32,
    pub audio_sample_rate: i32,
    pub audio_channels: i32,
    pub rgb_u8: Vec<u8>,
    pub audio_pcm_f32: Vec<f32>,
}

pub struct ProgressSink {
    cb: Box<dyn FnMut(ProgressEvent) + Send>,
    cancel: Arc<AtomicBool>,
    videos: Vec<RawVideoOutput>,
}

impl ProgressSink {
    pub fn new<F>(cancel: Arc<AtomicBool>, f: F) -> Self
    where
        F: FnMut(ProgressEvent) + Send + 'static,
    {
        Self {
            cb: Box::new(f),
            cancel,
            videos: Vec::new(),
        }
    }

    pub fn take_videos(&mut self) -> Vec<RawVideoOutput> {
        std::mem::take(&mut self.videos)
    }
}

fn emit_progress(
    sink: &mut ProgressSink,
    stage: &str,
    step: i32,
    total_steps: i32,
    step_ms: f64,
    elapsed_ms: f64,
    progress: f64,
    video_index: i32,
    batch_size: i32,
) {
    (sink.cb)(ProgressEvent {
        stage: stage.to_string(),
        step,
        total_steps,
        step_ms,
        elapsed_ms,
        progress,
        video_index,
        batch_size,
    });
}

#[allow(clippy::too_many_arguments)]
fn emit_video(
    sink: &mut ProgressSink,
    video_index: i32,
    seed: u64,
    width: i32,
    height: i32,
    frames: i32,
    fps: i32,
    audio_sample_rate: i32,
    audio_channels: i32,
    rgb_u8: &[u8],
    audio_pcm_f32: &[f32],
) {
    sink.videos.push(RawVideoOutput {
        video_index,
        seed,
        width,
        height,
        frames,
        fps,
        audio_sample_rate,
        audio_channels,
        rgb_u8: rgb_u8.to_vec(),
        audio_pcm_f32: audio_pcm_f32.to_vec(),
    });
}

fn is_cancelled(sink: &ProgressSink) -> bool {
    sink.cancel.load(Ordering::SeqCst)
}

#[cxx::bridge(namespace = "mdit::ffi::minimax_h3")]
pub mod ffi {
    pub struct LoraSpecFfi {
        pub path: String,
        pub strength: f32,
    }

    pub struct RefBlockFfi {
        pub kind: i32,
        pub width: i32,
        pub height: i32,
        pub frames: i32,
        pub rgb8: Vec<u8>,
        pub audio_pcm_f32: Vec<f32>,
    }

    pub struct GuideFfi {
        pub frame_idx: i32,
        pub frames: i32,
        pub rgb8: Vec<u8>,
        pub p2_rgb8: Vec<u8>,
        pub audio_pcm_f32: Vec<f32>,
    }

    pub struct T2VRequestFfi {
        pub token_ids: Vec<i32>,
        pub width: i32,
        pub height: i32,
        pub frames: i32,
        pub steps: i32,
        pub shift_video: f32,
        pub shift_audio: f32,
        pub sampler: String,
        pub upscale_factor: f32,
        pub upscale_refine: bool,
        pub upscale_refine_ratio: f32,
        pub seed: u64,
        pub seeds: Vec<u64>,
        pub first_frame_rgb8: Vec<u8>,
        pub first_frame_p2_rgb8: Vec<u8>,
        pub last_frame_rgb8: Vec<u8>,
        pub last_frame_p2_rgb8: Vec<u8>,
        pub ref_blocks: Vec<RefBlockFfi>,
        pub guides: Vec<GuideFfi>,
    }

    #[derive(Clone, Debug, Default)]
    pub struct T2VTimingsFfi {
        pub load_text_ms: f64,
        pub encode_text_ms: f64,
        pub encode_keyframe_ms: f64,
        pub load_dit_ms: f64,
        pub prepare_cond_ms: f64,
        pub denoise_ms: f64,
        pub load_upscaler_ms: f64,
        pub upscale_ms: f64,
        pub pass2_denoise_ms: f64,
        pub load_video_vae_ms: f64,
        pub video_vae_decode_ms: f64,
        pub load_audio_vae_ms: f64,
        pub audio_vae_decode_ms: f64,
        pub total_ms: f64,
        pub dit_resident_blocks: i32,
    }

    pub struct T2VResultFfi {
        pub width: i32,
        pub height: i32,
        pub frames: i32,
        pub fps: i32,
        pub audio_sample_rate: i32,
        pub audio_channels: i32,
        pub timings: T2VTimingsFfi,
    }

    extern "Rust" {
        type ProgressSink;

        fn emit_progress(
            sink: &mut ProgressSink,
            stage: &str,
            step: i32,
            total_steps: i32,
            step_ms: f64,
            elapsed_ms: f64,
            progress: f64,
            video_index: i32,
            batch_size: i32,
        );

        fn emit_video(
            sink: &mut ProgressSink,
            video_index: i32,
            seed: u64,
            width: i32,
            height: i32,
            frames: i32,
            fps: i32,
            audio_sample_rate: i32,
            audio_channels: i32,
            rgb_u8: &[u8],
            audio_pcm_f32: &[f32],
        );

        fn is_cancelled(sink: &ProgressSink) -> bool;
    }

    unsafe extern "C++" {
        include!("mdit-recipes/minimax_h3/bridge.hpp");

        type MiniMaxH3T2VHandle;

        #[allow(clippy::too_many_arguments)]
        fn create_minimax_h3_t2v(
            device_id: i32,
            qwen3vl_path: &str,
            dit_path: &str,
            video_vae_path: &str,
            audio_vae_path: &str,
            latent_upscaler_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<MiniMaxH3T2VHandle>>;

        #[allow(clippy::too_many_arguments)]
        fn create_minimax_h3_t2v_pp(
            device_ids: &[i32],
            qwen3vl_path: &str,
            dit_path: &str,
            video_vae_path: &str,
            audio_vae_path: &str,
            latent_upscaler_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<MiniMaxH3T2VHandle>>;

        fn startup_load_ms(self: &MiniMaxH3T2VHandle) -> f64;

        fn generate(
            self: Pin<&mut MiniMaxH3T2VHandle>,
            req: &T2VRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<T2VResultFfi>;

        fn generate_pp(
            self: &MiniMaxH3T2VHandle,
            req: &T2VRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<T2VResultFfi>;
    }
}

pub struct SendMiniMaxH3Handle(pub cxx::UniquePtr<ffi::MiniMaxH3T2VHandle>);
unsafe impl Send for SendMiniMaxH3Handle {}

pub struct SyncMiniMaxH3Handle(pub cxx::UniquePtr<ffi::MiniMaxH3T2VHandle>);
unsafe impl Send for SyncMiniMaxH3Handle {}
unsafe impl Sync for SyncMiniMaxH3Handle {}

pub enum H3Handle {
    Single(std::sync::Mutex<SendMiniMaxH3Handle>),
    Pp(SyncMiniMaxH3Handle),
}
