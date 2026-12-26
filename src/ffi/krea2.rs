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
}

pub struct ProgressSink {
    cb: Box<dyn FnMut(ProgressEvent) + Send>,
    cancel: Arc<AtomicBool>,
}

impl ProgressSink {
    pub fn new<F>(cancel: Arc<AtomicBool>, f: F) -> Self
    where
        F: FnMut(ProgressEvent) + Send + 'static,
    {
        Self {
            cb: Box::new(f),
            cancel,
        }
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
) {
    (sink.cb)(ProgressEvent {
        stage: stage.to_string(),
        step,
        total_steps,
        step_ms,
        elapsed_ms,
        progress,
    });
}

fn is_cancelled(sink: &ProgressSink) -> bool {
    sink.cancel.load(Ordering::SeqCst)
}

fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]) {
    dst.extend_from_slice(src);
}

#[cxx::bridge(namespace = "mdit::ffi::krea2")]
pub mod ffi {
    pub struct LoraSpecFfi {
        pub path: String,
        pub strength: f32,
    }

    #[derive(Clone, Debug, Default)]
    pub struct ImageInputFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
    }

    pub struct T2IRequestFfi {
        pub positive_token_ids: Vec<i32>,
        pub positive_strip_prefix: i32,
        pub negative_token_ids: Vec<i32>,
        pub negative_strip_prefix: i32,
        pub width: i32,
        pub height: i32,
        pub steps: i32,
        pub cfg_scale: f32,
        pub shift: f32,
        pub seed: u64,
        pub vae_tile_size: i32,
        pub vae_tile_overlap: i32,
        pub use_cuda_graph: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub struct T2ITimingsFfi {
        pub load_text_ms: f64,
        pub encode_text_ms: f64,
        pub load_dit_ms: f64,
        pub prepare_cond_ms: f64,
        pub graph_capture_ms: f64,
        pub denoise_ms: f64,
        pub load_vae_ms: f64,
        pub vae_decode_ms: f64,
        pub total_ms: f64,
    }

    pub struct T2IResultFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
        pub timings: T2ITimingsFfi,
    }

    pub struct I2IRequestFfi {
        pub positive_token_ids: Vec<i32>,
        pub positive_strip_prefix: i32,
        pub negative_token_ids: Vec<i32>,
        pub negative_strip_prefix: i32,
        pub mode: i32,
        pub init_image: ImageInputFfi,
        pub ref_images: Vec<ImageInputFfi>,
        pub reuse_first_ref_as_init: bool,
        pub width: i32,
        pub height: i32,
        pub steps: i32,
        pub denoise: f32,
        pub cfg_scale: f32,
        pub shift: f32,
        pub seed: u64,
        pub vae_tile_size: i32,
        pub vae_tile_overlap: i32,
        pub use_cuda_graph: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub struct I2ITimingsFfi {
        pub load_vae_ms: f64,
        pub vae_encode_ms: f64,
        pub load_text_ms: f64,
        pub encode_text_ms: f64,
        pub load_dit_ms: f64,
        pub prepare_cond_ms: f64,
        pub graph_capture_ms: f64,
        pub denoise_ms: f64,
        pub vae_decode_ms: f64,
        pub total_ms: f64,
    }

    pub struct I2IResultFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
        pub timings: I2ITimingsFfi,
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
        );

        fn is_cancelled(sink: &ProgressSink) -> bool;

        fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]);
    }

    unsafe extern "C++" {
        include!("mdit-recipes/krea2/bridge.hpp");

        type Krea2T2IHandle;
        type Krea2I2IHandle;

        fn create_krea2_t2i(
            device_id: i32,
            qwen3vl_path: &str,
            dit_path: &str,
            vae_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<Krea2T2IHandle>>;

        fn startup_load_ms(self: &Krea2T2IHandle) -> f64;

        fn generate(
            self: Pin<&mut Krea2T2IHandle>,
            req: &T2IRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<T2IResultFfi>;

        fn create_krea2_i2i(
            device_id: i32,
            qwen3vl_path: &str,
            dit_path: &str,
            vae_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<Krea2I2IHandle>>;

        fn startup_load_ms(self: &Krea2I2IHandle) -> f64;

        fn generate(
            self: Pin<&mut Krea2I2IHandle>,
            req: &I2IRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<I2IResultFfi>;
    }
}

/// Safe Send wrapper around the opaque C++ Krea2T2IHandle.
pub struct SendKrea2Handle(pub cxx::UniquePtr<ffi::Krea2T2IHandle>);
unsafe impl Send for SendKrea2Handle {}

/// Safe Send wrapper around the opaque C++ Krea2I2IHandle.
pub struct SendKrea2I2IHandle(pub cxx::UniquePtr<ffi::Krea2I2IHandle>);
unsafe impl Send for SendKrea2I2IHandle {}
