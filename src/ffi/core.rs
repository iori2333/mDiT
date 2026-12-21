#[cxx::bridge(namespace = "mdit::ffi")]
pub mod ffi {
    pub struct Nvfp4QuantOut {
        pub packed: Vec<u8>,
        pub scales_e4m3: Vec<u8>,
        pub scale_2: f32,
        pub snr_db: f32,
        pub rel_l2_err: f32,
        pub max_abs_err: f32,
    }

    pub struct GemmBenchOut {
        pub avg_ms: f32,
        pub tflops: f64,
    }

    extern "Rust" {
        fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]);
    }

    unsafe extern "C++" {
        include!("mdit/bridge_core.hpp");

        fn cuda_device_count() -> Result<i32>;
        fn query_device_arch(device_id: i32) -> Result<i32>;

        fn quantize_fp8_to_nvfp4(
            device_id: i32,
            fp8_bytes: &[u8],
            weight_scale: f32,
            rows: i32,
            cols: i32,
            comfy_blocked_scales: bool,
        ) -> Result<Nvfp4QuantOut>;

        fn quantize_bf16_to_nvfp4(
            device_id: i32,
            bf16_bytes: &[u8],
            rows: i32,
            cols: i32,
            comfy_blocked_scales: bool,
        ) -> Result<Nvfp4QuantOut>;

        fn bench_nvfp4_gemm(
            device_id: i32,
            rows: i32,
            in_features: i32,
            out_features: i32,
            mode: &str,
            warmup: i32,
            iters: i32,
        ) -> Result<GemmBenchOut>;
    }
}

fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]) {
    dst.extend_from_slice(src);
}
