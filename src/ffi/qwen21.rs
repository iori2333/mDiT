use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
pub struct Sink {
    pub cancel: Arc<AtomicBool>,
    pub emit: Box<dyn FnMut(i32) + Send>,
}
fn tick(s: &mut Sink, step: i32) -> bool {
    if s.cancel.load(Ordering::Relaxed) {
        return false;
    }
    if step != -1 {
        (s.emit)(step)
    }
    true
}
// SAFETY: the recipe mutex serializes access. Native operations select the
// device on entry and synchronize before returning to a different worker.
unsafe impl Send for ffi::Session {}

#[cxx::bridge(namespace = "mdit::models::qwen21")]
pub mod ffi {
    struct Params {
        te: String,
        dit: String,
        vae: String,
        ids: Vec<i32>,
        cut: i32,
        slots: Vec<i32>,
        widths: Vec<i32>,
        heights: Vec<i32>,
        lora_paths: Vec<String>,
        strengths: Vec<f32>,
        mask: Vec<u8>,
        base: Vec<u8>,
        width: i32,
        height: i32,
        steps: i32,
        device: i32,
        seed: u64,
    }
    extern "Rust" {
        type Sink;
        fn tick(s: &mut Sink, step: i32) -> bool;
    }
    unsafe extern "C++" {
        include!("mdit-recipes/qwen_image21/bridge.hpp");
        type Session;
        fn make_session(device: i32, resident: bool) -> Result<UniquePtr<Session>>;
        fn infer(
            session: Pin<&mut Session>,
            j: &Params,
            rgb: &[u8],
            out: &mut [u8],
            sink: &mut Sink,
        ) -> Result<()>;
    }
}
