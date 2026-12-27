mod export;
mod ffi;
mod image_input;
mod image_meta;
mod recipes;
mod request;
mod server;
mod tokenizer;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use recipes::{arch_precision_labels, is_cancelled_err, GenerateContext, RecipeRegistry};
use request::{default_models_dir, LoadRecipeRequest, MditRequestFile};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "mdit",
    version,
    about = "Single-binary static C++/CUDA + Rust inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List statically registered recipes and GPU info
    Info {
        #[arg(long, default_value_t = 0)]
        device: i32,
    },
    /// Convert BF16/FP8 SafeTensors to ComfyUI NVFP4
    Export {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long)]
        keep_vision: bool,
    },
    /// Run a one-shot inference request from a mdit Request JSON
    Generate {
        /// Path to mdit Request JSON (binds recipe, models, and recipe-specific params)
        #[arg(short = 'r', long)]
        request: PathBuf,
        /// Root models directory (default: ./models)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Override residency policy (stage_partitioned / dit_resident / all_resident)
        #[arg(long)]
        residency: Option<String>,
        /// Override any parameter inside `params` as key=value (JSON value or string, repeatable)
        #[arg(long = "set")]
        set_params: Vec<String>,
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(short = 'o', long, default_value = "output/out.png")]
        output: PathBuf,
    },
    /// Start HTTP/SSE server + embedded Web UI (select & load recipes dynamically in UI)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Root models directory scanned by the UI for recipe loading
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Directory for saved images & gallery
        #[arg(long, default_value = "output")]
        output_dir: PathBuf,
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Optional: pre-load recipe & models from a mdit Request JSON at startup
        #[arg(long)]
        preload_request: Option<PathBuf>,
        /// Override residency policy for --preload-request (stage_partitioned / dit_resident / all_resident)
        #[arg(long)]
        residency: Option<String>,
        /// Open the embedded Web UI in the default browser once listening
        #[arg(long)]
        open: bool,
    },
    /// Benchmark NVFP4 GEMM on reference shapes
    BenchGemm {
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// GEMM mode: w4a4 (SM120) or w4a8 (SM75/SM86/SM89/SM120); defaults to best supported by device
        #[arg(long)]
        mode: Option<String>,
    },
}

fn cmd_info(device: i32) -> Result<()> {
    let reg = RecipeRegistry::with_compiled_recipes();
    let count = ffi::core::ffi::cuda_device_count()?;
    let arch = ffi::core::ffi::query_device_arch(device)?;
    let prec = arch_precision_labels(arch);
    println!("mdit single-binary runtime (Rust + cxx + static C++/CUDA)");
    println!("  CUDA devices:       {count} (cuda:{device} -> SM{arch})");
    println!(
        "  Precision policy:   NVFP4={} / {} | FP8 TE={} | Attn={}",
        prec.nvfp4_smooth, prec.nvfp4_sensitive, prec.fp8_te, prec.attention
    );
    println!("  Registered recipes: {:?}", reg.ids());
    println!("  Embedded Web UI:    {}", server::has_embedded_ui());
    Ok(())
}

fn cmd_export(src: PathBuf, dst: PathBuf, device: i32, keep_vision: bool) -> Result<()> {
    let stats = export::export_comfy_nvfp4(&src, &dst, device, keep_vision)?;
    println!(
        "Exported {} in {:.2}s: {:.2} GB -> {:.2} GB ({} NVFP4 layers, {} copied, SNR min={:.2} dB mean={:.2} dB, max_rel_l2={:.4})",
        stats.output.display(),
        stats.wall_seconds,
        stats.source_bytes as f64 / 1e9,
        stats.output_bytes as f64 / 1e9,
        stats.quantized_layers,
        stats.copied_tensors,
        stats.min_snr_db,
        stats.mean_snr_db,
        stats.max_rel_l2_err,
    );
    Ok(())
}

fn cmd_bench_gemm(device: i32, mode_opt: Option<&str>) -> Result<()> {
    let arch = ffi::core::ffi::query_device_arch(device)?;
    let mode = mode_opt.unwrap_or(if arch >= 120 { "w4a4" } else { "w4a8" });
    let shapes = [
        ("wq / gate / wo", 32700, 6144, 6144),
        ("wk / wv (4:1 GQA)", 32700, 6144, 1536),
        ("mlp gate_up (2-chunk)", 16350, 6144, 32768),
        ("mlp down (2-chunk)", 16350, 16384, 6144),
    ];
    println!("GPU SM{arch} NVFP4 GEMM benchmark (mode={mode}):");
    for (label, m, k, n) in shapes {
        let res = ffi::core::ffi::bench_nvfp4_gemm(device, m, k, n, mode, 3, 10)?;
        println!(
            "  {label:24} [{m:5} x {k:5} -> {n:5}]: {:7.3} ms  ({:6.1} TFLOPS)",
            res.avg_ms, res.tflops
        );
    }
    Ok(())
}

fn apply_param_overrides(params: &mut Value, overrides: &[String]) -> Result<()> {
    let Some(obj) = params.as_object_mut() else {
        bail!("Request 'params' must be a JSON object");
    };
    for spec in overrides {
        let Some((k, raw_v)) = spec.split_once('=') else {
            bail!("Invalid --set override '{spec}' (expected key=value)");
        };
        let parsed: Value = serde_json::from_str(raw_v).unwrap_or_else(|_| json!(raw_v));
        obj.insert(k.trim().to_string(), parsed);
    }
    Ok(())
}

async fn cmd_generate(
    request_path: PathBuf,
    models_dir_opt: Option<PathBuf>,
    residency_opt: Option<String>,
    set_params: Vec<String>,
    device: i32,
    output: PathBuf,
) -> Result<()> {
    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let mut req_file = MditRequestFile::from_file(&request_path)?;

    if let Some(r) = residency_opt {
        req_file.residency = r;
    } else if req_file.residency == "dit_resident" {
        // One-shot CLI defaults to stage_partitioned unless explicitly overridden via --residency.
        req_file.residency = "stage_partitioned".to_string();
    }
    apply_param_overrides(&mut req_file.params, &set_params)?;

    println!(
        "[mdit] recipe={} residency={} request={}",
        req_file.recipe,
        req_file.residency,
        request_path.display()
    );

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_sig = Arc::clone(&cancel);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[mdit] SIGINT received — cancelling generation...");
            cancel_sig.store(true, Ordering::SeqCst);
        }
    });

    let load_req: LoadRecipeRequest = req_file.to_load_request();
    let params = req_file.params.clone();
    let emit: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(|ev, payload| {
        if ev == "progress" && payload["stage"] == "denoise" {
            println!(
                "  step {}/{} ({:.2}s, progress={:.0}%)",
                payload["step"].as_i64().unwrap_or(0),
                payload["total_steps"].as_i64().unwrap_or(0),
                payload["step_ms"].as_f64().unwrap_or(0.0) / 1000.0,
                payload["progress"].as_f64().unwrap_or(0.0) * 100.0,
            );
        }
    });

    let gen_res = tokio::task::spawn_blocking(move || {
        let reg_entry = registry.get(&load_req.recipe)?;
        let loaded = reg_entry.load(device, &models_dir, load_req, true)?;
        let models_json = loaded.models_json();
        let residency = loaded.residency().to_string();
        let recipe_id = loaded.id().to_string();
        let out = loaded.generate(
            "cli",
            &params,
            &GenerateContext {
                output_dir: None,
                allow_local_image_paths: true,
            },
            cancel,
            emit,
        )?;
        Ok::<_, anyhow::Error>((out, recipe_id, residency, models_json))
    })
    .await?;

    let (out, recipe_id, residency, models_json) = match gen_res {
        Ok(o) => o,
        Err(e) if is_cancelled_err(&e) => {
            println!("[mdit] generation cancelled cleanly.");
            return Ok(());
        }
        Err(e) => return Err(e),
    };

    let created_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let mut embed_meta = serde_json::to_value(MditRequestFile {
        recipe: recipe_id,
        residency,
        models: models_json,
        params: out.resolved_params.clone(),
    })?;
    if let Some(obj) = embed_meta.as_object_mut() {
        obj.insert("timings".into(), out.timings.clone());
        obj.insert("created_at_ms".into(), json!(created_ms));
    }

    let t_save0 = Instant::now();
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or(&out.image_format)
        .to_ascii_lowercase();
    let fmt = match ext.as_str() {
        "jpg" | "jpeg" => "jpeg",
        "webp" => "webp",
        _ => "png",
    };
    let (img_bytes, _) = server::encode_image_bytes(
        &out.rgb_u8,
        out.width as u32,
        out.height as u32,
        fmt,
        out.png_compress,
        out.jpeg_quality,
        Some(&embed_meta),
    )?;
    std::fs::write(&output, &img_bytes)?;
    let save_ms = t_save0.elapsed().as_secs_f64() * 1000.0;

    let tm = &out.timings;
    let total_ms = tm["total_ms"].as_f64().unwrap_or(0.0);
    let vae_enc_ms = tm["vae_encode_ms"].as_f64().unwrap_or(0.0);
    let ref_kv_ms = tm["preprocess_refs_ms"].as_f64().unwrap_or(0.0);
    if vae_enc_ms > 0.0 {
        let ref_kv_part = if ref_kv_ms > 0.0 {
            format!(", ref_kv={ref_kv_ms:.1}ms")
        } else {
            String::new()
        };
        println!(
            "[mdit] saved {} ({:.2} MB, {}x{}, seed={})\n  \
             Stage 0 (VAE Enc): encode={:.1}ms\n  \
             Stage 1 (Text):    load={:.2}s, encode={:.1}ms\n  \
             Stage 2 (DiT):     load+lora={:.2}s, cond={:.1}ms{}, graph_cap={:.1}ms, denoise={:.2}s\n  \
             Stage 3 (VAE Dec): load={:.2}s, decode={:.2}s\n  \
             Image save:        {:.2}s\n  \
             TOTAL (engine):    {:.2}s  (with save: {:.2}s)",
            output.display(),
            img_bytes.len() as f64 / 1e6,
            out.width,
            out.height,
            out.seed,
            vae_enc_ms,
            tm["load_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["encode_text_ms"].as_f64().unwrap_or(0.0),
            tm["load_dit_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["prepare_cond_ms"].as_f64().unwrap_or(0.0),
            ref_kv_part,
            tm["graph_capture_ms"].as_f64().unwrap_or(0.0),
            tm["denoise_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["load_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
            save_ms / 1e3,
            total_ms / 1e3,
            (total_ms + save_ms) / 1e3,
        );
    } else {
        println!(
            "[mdit] saved {} ({:.2} MB, {}x{}, seed={})\n  \
             Stage 1 (Text):   load={:.2}s, encode={:.1}ms\n  \
             Stage 2 (DiT):    load+lora={:.2}s, cond={:.1}ms, graph_cap={:.1}ms, denoise={:.2}s\n  \
             Stage 3 (VAE):    load={:.2}s, decode={:.2}s\n  \
             Image save:       {:.2}s\n  \
             TOTAL (engine):   {:.2}s  (with save: {:.2}s)",
            output.display(),
            img_bytes.len() as f64 / 1e6,
            out.width,
            out.height,
            out.seed,
            tm["load_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["encode_text_ms"].as_f64().unwrap_or(0.0),
            tm["load_dit_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["prepare_cond_ms"].as_f64().unwrap_or(0.0),
            tm["graph_capture_ms"].as_f64().unwrap_or(0.0),
            tm["denoise_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["load_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
            tm["vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
            save_ms / 1e3,
            total_ms / 1e3,
            (total_ms + save_ms) / 1e3,
        );
    }
    Ok(())
}

async fn cmd_serve(
    host: String,
    port: u16,
    models_dir_opt: Option<PathBuf>,
    output_dir: PathBuf,
    device: i32,
    preload_request: Option<PathBuf>,
    residency_opt: Option<String>,
    open_browser: bool,
) -> Result<()> {
    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let state = Arc::new(server::ServerState::new(
        registry,
        device,
        models_dir,
        Some(output_dir),
    )?);

    if let Some(req_path) = preload_request {
        let mut req_file = MditRequestFile::from_file(&req_path)?;
        if let Some(r) = residency_opt {
            req_file.residency = r;
        }
        state.load_recipe(req_file.to_load_request(), true).await?;
    }

    server::run_server(state, &host, port, open_browser).await
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { device } => cmd_info(device),
        Commands::Export {
            src,
            dst,
            device,
            keep_vision,
        } => cmd_export(src, dst, device, keep_vision),
        Commands::BenchGemm { device, mode } => cmd_bench_gemm(device, mode.as_deref()),
        Commands::Generate {
            request,
            models_dir,
            residency,
            set_params,
            device,
            output,
        } => {
            cmd_generate(
                request,
                models_dir,
                residency,
                set_params,
                device,
                output,
            )
            .await
        }
        Commands::Serve {
            host,
            port,
            models_dir,
            output_dir,
            device,
            preload_request,
            residency,
            open,
        } => {
            cmd_serve(
                host,
                port,
                models_dir,
                output_dir,
                device,
                preload_request,
                residency,
                open,
            )
            .await
        }
    }
}
