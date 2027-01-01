mod autotune;
mod export;
mod ffi;
mod image_input;
mod image_meta;
mod media_input;
mod prompt_assist;
mod ratings;
mod recipes;
mod request;
mod scheduler;
mod server;
mod tokenizer;
mod video_encode;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use rand::RngCore;
use recipes::{arch_precision_labels, is_cancelled_err, GenerateContext, RecipeRegistry};
use request::{default_models_dir, LoadRecipeRequest, MditRequestFile};
use scheduler::{parse_devices, validate_devices_against_count, LoadedPool, ParallelMode};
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
        /// Comma-separated CUDA device ordinals for multi-GPU DP/PP (e.g. "0,1"; overrides --device)
        #[arg(long)]
        devices: Option<String>,
        /// Multi-GPU parallelism strategy: auto | dp | pp
        #[arg(long, default_value = "auto")]
        parallel: String,
        /// Number of batches to generate (1..=64)
        #[arg(long, default_value_t = 1)]
        batches: u32,
        /// Number of images generated in parallel per batch on GPU (1..=16)
        #[arg(long, default_value_t = 1)]
        batch_size: u32,
        /// Enable online autotuning for uncached shapes and save results to disk
        #[arg(long)]
        autotune: bool,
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
        /// Comma-separated CUDA device ordinals for multi-GPU DP/PP (e.g. "0,1"; overrides --device)
        #[arg(long)]
        devices: Option<String>,
        /// Multi-GPU parallelism strategy: auto | dp | pp
        #[arg(long, default_value = "auto")]
        parallel: String,
        /// Optional: pre-load recipe & models from a mdit Request JSON at startup
        #[arg(long)]
        preload_request: Option<PathBuf>,
        /// Override residency policy for --preload-request (stage_partitioned / dit_resident / all_resident)
        #[arg(long)]
        residency: Option<String>,
        /// Enable online autotuning for uncached shapes
        #[arg(long)]
        autotune: bool,
        /// Open the embedded Web UI in the default browser once listening
        #[arg(long)]
        open: bool,
    },
    /// Autotune CUDA kernel configs for this GPU and persist a local cache
    Tune {
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Recipe scope: all | minimax_h3 | krea2 | flux3_klein | moss_image
        #[arg(long, default_value = "all")]
        recipe: String,
        /// Fast mode (fewer sequence-length buckets)
        #[arg(long)]
        quick: bool,
        /// Warmup iterations per candidate
        #[arg(long, default_value_t = 2)]
        warmup: i32,
        /// Timed iterations per candidate (median taken)
        #[arg(long, default_value_t = 7)]
        iters: i32,
        /// Optional explicit cache output JSON path
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Benchmark NVFP4 GEMM on reference shapes
    BenchGemm {
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// GEMM mode: w4a4 (SM120) or w4a8 (SM80/SM86/SM89/SM120); defaults to best supported by device
        #[arg(long)]
        mode: Option<String>,
    },
}

fn cmd_info(device: i32) -> Result<()> {
    let reg = RecipeRegistry::with_compiled_recipes();
    let count = ffi::core::ffi::cuda_device_count()?;
    let prof = ffi::core::ffi::query_device_profile(device)?;
    let tune_init = autotune::init_for_device(device, false, None)?;
    let prec = arch_precision_labels(prof.arch);
    println!("mdit single-binary runtime (Rust + cxx + static C++/CUDA)");
    println!(
        "  CUDA devices:       {count} (cuda:{device} -> {}, SM{}, {} SMs, {} MB L2, {} KiB SMEM/block)",
        prof.name,
        prof.arch,
        prof.sm_count,
        prof.l2_cache_bytes / (1024 * 1024),
        prof.max_smem_per_block_optin / 1024
    );
    if count > 1 {
        for idx in 0..count {
            if let Ok(p) = ffi::core::ffi::query_device_profile(idx) {
                println!(
                    "    cuda:{idx}: {} (SM{}, {} SMs, {} MB L2)",
                    p.name,
                    p.arch,
                    p.sm_count,
                    p.l2_cache_bytes / (1024 * 1024),
                );
            }
        }
    }
    println!(
        "  CUDA Graph:         {} (kernel_exec_timeout={})",
        if prof.has_kernel_timeout {
            "disabled"
        } else {
            "enabled"
        },
        prof.has_kernel_timeout
    );
    println!(
        "  Autotune cache:     {} entries ({})",
        tune_init.loaded_entries,
        tune_init.cache_path.display()
    );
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

fn cli_output_folder(base: &PathBuf) -> PathBuf {
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("output");
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(stem),
        _ => PathBuf::from(stem),
    }
}

fn cli_image_output_path(base: &PathBuf, batch_idx: u32, img_idx: usize) -> PathBuf {
    let filename = match base.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => {
            format!("img_{:02}_{:02}.{ext}", batch_idx + 1, img_idx + 1)
        }
        _ => format!("img_{:02}_{:02}.png", batch_idx + 1, img_idx + 1),
    };
    cli_output_folder(base).join(filename)
}

fn cli_video_output_path(base: &PathBuf, shot_idx: usize, ext: &str) -> PathBuf {
    cli_output_folder(base).join(format!("shot_{:02}.{ext}", shot_idx + 1))
}

fn cli_batch_video_output_path(base: &PathBuf, global_idx: usize, ext: &str) -> PathBuf {
    cli_output_folder(base).join(format!("shot_{:02}.{ext}", global_idx + 1))
}

fn explicit_seed_override(overrides: &[String]) -> Option<u64> {
    let mut found = None;
    for spec in overrides {
        if let Some((k, raw_v)) = spec.split_once('=') {
            if k.trim() == "seed" {
                if let Ok(v) = raw_v.trim().parse::<i64>() {
                    found = if v >= 0 { Some(v as u64) } else { None };
                }
            }
        }
    }
    found
}

fn make_cli_progress_printer(batch_size: u32) -> Arc<dyn Fn(&str, Value) + Send + Sync> {
    let last_printed = std::sync::Mutex::new((String::new(), -1i64));
    Arc::new(move |ev, payload| {
        if ev != "progress" {
            return;
        }
        let stage = payload["stage"].as_str().unwrap_or("");
        if stage.is_empty() {
            return;
        }
        let step = payload["step"].as_i64().unwrap_or(0);
        let total_steps = payload["total_steps"].as_i64().unwrap_or(0);
        let step_ms = payload["step_ms"].as_f64().unwrap_or(0.0);
        let pct = (payload["progress"].as_f64().unwrap_or(0.0).clamp(0.0, 1.0)) * 100.0;

        let mut stage_changed = true;
        if let Ok(mut guard) = last_printed.lock() {
            if guard.0 == stage && guard.1 == step {
                return;
            }
            stage_changed = guard.0 != stage;
            guard.0.clear();
            guard.0.push_str(stage);
            guard.1 = step;
        }

        let bs_tag = if batch_size > 1 {
            format!(" [bs={batch_size}]")
        } else {
            String::new()
        };

        match stage {
            "denoise" | "refine" => {
                if step > 0 && total_steps > 0 {
                    println!(
                        "  [{pct:3.0}%] {stage} {step}/{total_steps}{bs_tag} ({:.2}s)",
                        step_ms / 1000.0,
                    );
                } else if stage_changed {
                    println!("  [{pct:3.0}%] {stage}...");
                }
            }
            _ => {
                if step > 0 && total_steps > 1 && total_steps <= 8 {
                    println!("  [{pct:3.0}%] {stage} {step}/{total_steps}");
                } else if stage_changed {
                    println!("  [{pct:3.0}%] {stage}...");
                }
            }
        }
    })
}

async fn cmd_generate(
    request_path: PathBuf,
    models_dir_opt: Option<PathBuf>,
    residency_opt: Option<String>,
    set_params: Vec<String>,
    devices: Vec<i32>,
    parallel_mode: ParallelMode,
    batches: u32,
    batch_size: u32,
    output: PathBuf,
) -> Result<()> {
    if batches == 0 || batches > 64 {
        bail!("--batches must be between 1 and 64 (got {batches})");
    }
    if batch_size == 0 || batch_size > 16 {
        bail!("--batch-size must be between 1 and 16 (got {batch_size})");
    }

    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let mut req_file = MditRequestFile::from_file(&request_path)?;

    if let Some(r) = residency_opt {
        req_file.residency = r;
    } else if req_file.residency == "dit_resident" && batches == 1 {
        // Single-batch one-shot CLI defaults to stage_partitioned unless overridden via --residency.
        req_file.residency = "stage_partitioned".to_string();
    }
    let explicit_seed = explicit_seed_override(&set_params);
    apply_param_overrides(&mut req_file.params, &set_params)?;

    let total_images = (batches as usize) * (batch_size as usize);
    let is_multi_image = total_images > 1;
    let shared_batch_id: Option<String> = if is_multi_image {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Some(format!("cli_{now_ms}_{:08x}", rand::rng().next_u32()))
    } else {
        None
    };

    if is_multi_image {
        println!(
            "[mdit] recipe={} residency={} devices={:?} parallel={} batches={} batch_size={} (total={} outputs) request={}",
            req_file.recipe,
            req_file.residency,
            devices,
            parallel_mode.as_str(),
            batches,
            batch_size,
            total_images,
            request_path.display()
        );
    } else {
        println!(
            "[mdit] recipe={} residency={} devices={:?} parallel={} request={}",
            req_file.recipe,
            req_file.residency,
            devices,
            parallel_mode.as_str(),
            request_path.display()
        );
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_sig = Arc::clone(&cancel);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[mdit] SIGINT received — cancelling generation...");
            cancel_sig.store(true, Ordering::SeqCst);
        }
    });

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let load_req: LoadRecipeRequest = req_file.to_load_request();
    let params = req_file.params.clone();

    let t_wall0 = Instant::now();
    let devices_load = devices.clone();
    let models_dir_load = models_dir.clone();
    let pool = Arc::new(
        tokio::task::spawn_blocking(move || {
            LoadedPool::load(
                &registry,
                &devices_load,
                parallel_mode,
                &models_dir_load,
                load_req,
                true,
            )
        })
        .await??,
    );

    if pool.devices().len() > 1 {
        println!(
            "[mdit] pool ready: devices={:?} mode={} concurrency={}",
            pool.devices(),
            pool.mode_label(),
            pool.concurrency(),
        );
    }

    let primary = Arc::clone(pool.primary_recipe());
    let models_json = primary.models_json();
    let residency = primary.residency().to_string();
    let recipe_id = primary.id().to_string();

    // Native multi-shot storyboard packaging (dedicated folder + shots + scripts + final.mp4)
    if let Some(plan) = primary.storyboard_plan(&params)? {
        let stem = output
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("storyboard");
        let sb_dir = match output.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(stem),
            _ => PathBuf::from(stem),
        };
        std::fs::create_dir_all(&sb_dir)?;
        let folder_name = sb_dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| stem.to_string());
        let sb_batch_id = format!(
            "cli_sb_{}_{:08x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
            rand::rng().next_u32()
        );
        let shot_count = plan.shots.len();
        let total_items = shot_count + 1;
        let vid_ext = plan.video_encode.normalized_container();
        println!(
            "[mdit] storyboard mode: {} shots -> folder '{}' (continue_shots={}, concurrency={})",
            shot_count,
            sb_dir.display(),
            plan.continue_shots,
            if plan.continue_shots { 1 } else { pool.concurrency() },
        );

        struct CliShotOut {
            idx: usize,
            width: i32,
            height: i32,
            fps: i32,
            seed: u64,
            spec: video_encode::StitchShotSpec,
            poster: Option<Vec<u8>>,
            thumb: Option<Vec<u8>>,
        }

        let mut shot_outs: Vec<CliShotOut> = Vec::with_capacity(shot_count);

        if !plan.continue_shots && shot_count > 1 && pool.concurrency() > 1 {
            let mut set: tokio::task::JoinSet<Result<CliShotOut>> = tokio::task::JoinSet::new();
            for (i, shot) in plan.shots.iter().cloned().enumerate() {
                let pool_c = Arc::clone(&pool);
                let cancel_c = Arc::clone(&cancel);
                let sb_dir_c = sb_dir.clone();
                let folder_c = folder_name.clone();
                let sb_batch_c = sb_batch_id.clone();
                let recipe_c = recipe_id.clone();
                let residency_c = residency.clone();
                let models_c = models_json.clone();
                let vid_ext_c = vid_ext.to_string();
                set.spawn(async move {
                    if cancel_c.load(Ordering::SeqCst) {
                        bail!("MDIT_CANCELLED: cancelled before shot {}", shot.shot_index);
                    }
                    let Some(lease) = pool_c.acquire_lease().await else {
                        bail!("Failed to acquire worker lease for shot {}", shot.shot_index);
                    };
                    println!(
                        "[mdit] [{}] shot {}/{} ({}f): {}",
                        lease.label,
                        shot.shot_index,
                        shot_count,
                        shot.frames,
                        shot.prompt.chars().take(80).collect::<String>()
                    );
                    let loaded_c = Arc::clone(&lease.recipe);
                    let shot_params = shot.params.clone();
                    let cancel_gpu = Arc::clone(&cancel_c);
                    let emit = make_cli_progress_printer(1);
                    let out = tokio::task::spawn_blocking(move || {
                        loaded_c.generate(
                            &format!("cli_s{}", shot.shot_index),
                            &shot_params,
                            &GenerateContext {
                                output_dir: None,
                                allow_local_image_paths: true,
                                batch_seeds: Vec::new(),
                            },
                            cancel_gpu,
                            emit,
                        )
                    })
                    .await??;
                    drop(lease);

                    tokio::task::spawn_blocking(move || -> Result<CliShotOut> {
                        let Some(vid) = out.videos.into_iter().next() else {
                            bail!("Shot #{} produced no video output", shot.shot_index);
                        };
                        let source_fps = vid.fps.max(1);
                        let out_fps = if vid.output_fps > 0 {
                            vid.output_fps
                        } else {
                            source_fps
                        };
                        let shot_dur = (vid.frames as f64) / (source_fps as f64);
                        let out_frames = (shot_dur * (out_fps as f64)).round() as i32;
                        let shot_file = format!("shot_{:02}.{vid_ext_c}", shot.shot_index);
                        let shot_path = sb_dir_c.join(&shot_file);
                        let created_ms = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0);
                        let mut per_params = out.resolved_params.clone();
                        if let Some(obj) = per_params.as_object_mut() {
                            obj.insert("seed".into(), json!(vid.seed));
                        }
                        let mut shot_meta = serde_json::to_value(MditRequestFile {
                            recipe: recipe_c,
                            residency: residency_c,
                            models: models_c,
                            params: per_params,
                        })?;
                        if let Some(obj) = shot_meta.as_object_mut() {
                            obj.insert("width".into(), json!(out.width));
                            obj.insert("height".into(), json!(out.height));
                            obj.insert("frames".into(), json!(out_frames));
                            obj.insert("fps".into(), json!(out_fps));
                            obj.insert("duration_sec".into(), json!(shot_dur));
                            obj.insert("timings".into(), out.timings.clone());
                            obj.insert("created_at_ms".into(), json!(created_ms));
                            obj.insert(
                                "batch".into(),
                                json!({
                                    "id": sb_batch_c,
                                    "index": i + 1,
                                    "size": total_items,
                                    "batch_index": i,
                                    "batch_count": shot_count,
                                }),
                            );
                            obj.insert(
                                "storyboard".into(),
                                json!({
                                    "role": "shot",
                                    "shot_index": shot.shot_index,
                                    "shot_count": shot_count,
                                    "folder": folder_c,
                                }),
                            );
                        }
                        let video_bytes = video_encode::encode_video_bytes(
                            &vid.rgb_u8,
                            out.width as u32,
                            out.height as u32,
                            vid.frames as u32,
                            source_fps as u32,
                            out_fps as u32,
                            &vid.audio_pcm_f32,
                            vid.audio_sample_rate as u32,
                            vid.audio_channels as u32,
                            &vid.video_encode,
                            Some(&shot_meta),
                        )?;
                        std::fs::write(&shot_path, &video_bytes)?;
                        let (poster, thumb) = server::write_video_preview_sidecars(
                            &shot_path,
                            &vid.rgb_u8,
                            out.width as u32,
                            out.height as u32,
                        );
                        let shot_sec = out
                            .timings
                            .get("total_ms")
                            .and_then(|v| v.as_f64())
                            .map(|ms| format!(", {:.1}s", ms / 1000.0))
                            .unwrap_or_default();
                        println!(
                            "  saved {} ({:.2} MB, {}f @ {}fps, seed={}{})",
                            shot_path.display(),
                            video_bytes.len() as f64 / 1e6,
                            vid.frames,
                            out_fps,
                            vid.seed,
                            shot_sec,
                        );
                        Ok(CliShotOut {
                            idx: i,
                            width: out.width,
                            height: out.height,
                            fps: out_fps,
                            seed: vid.seed,
                            spec: video_encode::StitchShotSpec {
                                filename: shot_file,
                                duration_sec: shot_dur,
                                has_audio: !vid.audio_pcm_f32.is_empty(),
                            },
                            poster,
                            thumb,
                        })
                    })
                    .await?
                });
            }
            while let Some(res) = set.join_next().await {
                match res {
                    Ok(Ok(so)) => shot_outs.push(so),
                    Ok(Err(e)) => {
                        cancel.store(true, Ordering::SeqCst);
                        while set.join_next().await.is_some() {}
                        if is_cancelled_err(&e) {
                            println!("[mdit] generation cancelled cleanly.");
                            return Ok(());
                        }
                        return Err(e);
                    }
                    Err(e) => bail!("Storyboard worker failed: {e}"),
                }
            }
        } else {
            let mut prev_last_frame_url: Option<String> = None;
            for (i, shot) in plan.shots.iter().enumerate() {
                if cancel.load(Ordering::SeqCst) {
                    println!("[mdit] generation cancelled cleanly.");
                    return Ok(());
                }
                println!(
                    "[mdit] shot {}/{} ({}f): {}",
                    shot.shot_index,
                    shot_count,
                    shot.frames,
                    shot.prompt.chars().take(80).collect::<String>()
                );
                let mut shot_params = shot.params.clone();
                if plan.continue_shots {
                    if let Some(ref prev_url) = prev_last_frame_url {
                        if let Some(obj) = shot_params.as_object_mut() {
                            let has_explicit = obj
                                .get("first_frame")
                                .and_then(|v| v.as_str())
                                .map(|s| !s.trim().is_empty())
                                .unwrap_or(false);
                            if !has_explicit {
                                obj.insert("first_frame".into(), json!(prev_url));
                            }
                        }
                    }
                }
                let loaded_c = Arc::clone(&primary);
                let cancel_c = Arc::clone(&cancel);
                let shot_index = shot.shot_index;
                let out = match tokio::task::spawn_blocking(move || {
                    loaded_c.generate(
                        &format!("cli_s{shot_index}"),
                        &shot_params,
                        &GenerateContext {
                            output_dir: None,
                            allow_local_image_paths: true,
                            batch_seeds: Vec::new(),
                        },
                        cancel_c,
                        make_cli_progress_printer(1),
                    )
                })
                .await?
                {
                    Ok(o) => o,
                    Err(e) if is_cancelled_err(&e) => {
                        println!("[mdit] generation cancelled cleanly.");
                        return Ok(());
                    }
                    Err(e) => return Err(e),
                };

                let Some(vid) = out.videos.into_iter().next() else {
                    bail!("Shot #{} produced no video output", shot.shot_index);
                };
                if plan.continue_shots && vid.frames > 0 {
                    let frame_bytes = (out.width as usize) * (out.height as usize) * 3;
                    let last_off = ((vid.frames - 1) as usize) * frame_bytes;
                    if last_off + frame_bytes <= vid.rgb_u8.len() {
                        prev_last_frame_url = Some(image_input::encode_rgb8_to_data_url(
                            &vid.rgb_u8[last_off..last_off + frame_bytes],
                            out.width as u32,
                            out.height as u32,
                        )?);
                    }
                }
                let source_fps = vid.fps.max(1);
                let out_fps = if vid.output_fps > 0 {
                    vid.output_fps
                } else {
                    source_fps
                };
                let shot_dur = (vid.frames as f64) / (source_fps as f64);
                let out_frames = (shot_dur * (out_fps as f64)).round() as i32;
                let shot_file = format!("shot_{:02}.{vid_ext}", shot.shot_index);
                let shot_path = sb_dir.join(&shot_file);
                let created_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);
                let mut per_params = out.resolved_params.clone();
                if let Some(obj) = per_params.as_object_mut() {
                    obj.insert("seed".into(), json!(vid.seed));
                }
                let mut shot_meta = serde_json::to_value(MditRequestFile {
                    recipe: recipe_id.clone(),
                    residency: residency.clone(),
                    models: models_json.clone(),
                    params: per_params,
                })?;
                if let Some(obj) = shot_meta.as_object_mut() {
                    obj.insert("width".into(), json!(out.width));
                    obj.insert("height".into(), json!(out.height));
                    obj.insert("frames".into(), json!(out_frames));
                    obj.insert("fps".into(), json!(out_fps));
                    obj.insert("duration_sec".into(), json!(shot_dur));
                    obj.insert("timings".into(), out.timings.clone());
                    obj.insert("created_at_ms".into(), json!(created_ms));
                    obj.insert(
                        "batch".into(),
                        json!({
                            "id": sb_batch_id,
                            "index": i + 1,
                            "size": total_items,
                            "batch_index": i,
                            "batch_count": shot_count,
                        }),
                    );
                    obj.insert(
                        "storyboard".into(),
                        json!({
                            "role": "shot",
                            "shot_index": shot.shot_index,
                            "shot_count": shot_count,
                            "folder": folder_name,
                        }),
                    );
                }
                let video_bytes = video_encode::encode_video_bytes(
                    &vid.rgb_u8,
                    out.width as u32,
                    out.height as u32,
                    vid.frames as u32,
                    source_fps as u32,
                    out_fps as u32,
                    &vid.audio_pcm_f32,
                    vid.audio_sample_rate as u32,
                    vid.audio_channels as u32,
                    &vid.video_encode,
                    Some(&shot_meta),
                )?;
                std::fs::write(&shot_path, &video_bytes)?;
                let (poster, thumb) = server::write_video_preview_sidecars(
                    &shot_path,
                    &vid.rgb_u8,
                    out.width as u32,
                    out.height as u32,
                );
                let shot_sec = out
                    .timings
                    .get("total_ms")
                    .and_then(|v| v.as_f64())
                    .map(|ms| format!(", {:.1}s", ms / 1000.0))
                    .unwrap_or_default();
                println!(
                    "  saved {} ({:.2} MB, {}f @ {}fps, seed={}{})",
                    shot_path.display(),
                    video_bytes.len() as f64 / 1e6,
                    vid.frames,
                    out_fps,
                    vid.seed,
                    shot_sec,
                );
                shot_outs.push(CliShotOut {
                    idx: i,
                    width: out.width,
                    height: out.height,
                    fps: out_fps,
                    seed: vid.seed,
                    spec: video_encode::StitchShotSpec {
                        filename: shot_file,
                        duration_sec: shot_dur,
                        has_audio: !vid.audio_pcm_f32.is_empty(),
                    },
                    poster,
                    thumb,
                });
            }
        }

        shot_outs.sort_by_key(|s| s.idx);
        let mut stitch_specs = Vec::with_capacity(shot_count);
        let mut shot_seeds = Vec::with_capacity(shot_count);
        let mut width_common = 0i32;
        let mut height_common = 0i32;
        let mut fps_common = 24i32;
        let mut first_poster_bytes = None;
        let mut first_thumb_bytes = None;
        for (idx, so) in shot_outs.into_iter().enumerate() {
            width_common = so.width;
            height_common = so.height;
            fps_common = so.fps;
            if idx == 0 {
                first_poster_bytes = so.poster;
                first_thumb_bytes = so.thumb;
            }
            stitch_specs.push(so.spec);
            shot_seeds.push(so.seed);
        }

        let mut final_req_params = plan.resolved_params.clone();
        if let Some(sb_arr) = final_req_params
            .get_mut("shots")
            .and_then(|v| v.as_array_mut())
        {
            for (idx, &seed_val) in shot_seeds.iter().enumerate() {
                if let Some(dst_shot) = sb_arr.get_mut(idx).and_then(|v| v.as_object_mut()) {
                    dst_shot.insert("seed".into(), json!(seed_val));
                }
            }
        }
        MditRequestFile {
            recipe: recipe_id.clone(),
            residency: residency.clone(),
            models: models_json.clone(),
            params: final_req_params.clone(),
        }
        .write_to_dir(&sb_dir)?;

        let stitch_opts = video_encode::StitchOptions {
            transition: plan.transition.clone(),
            transition_sec: plan.transition_sec,
            audio_loudnorm: plan.audio_loudnorm,
            fps: plan.fps.max(1) as u32,
            video_encode: plan.video_encode.clone(),
        };
        let est_final_dur = video_encode::estimate_stitched_duration(&stitch_specs, &stitch_opts);
        let final_frames = (est_final_dur * (fps_common as f64)).round() as i32;
        let created_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut final_meta = serde_json::to_value(MditRequestFile {
            recipe: recipe_id.clone(),
            residency: residency.clone(),
            models: models_json.clone(),
            params: final_req_params,
        })?;
        if let Some(obj) = final_meta.as_object_mut() {
            obj.insert("width".into(), json!(width_common));
            obj.insert("height".into(), json!(height_common));
            obj.insert("frames".into(), json!(final_frames));
            obj.insert("fps".into(), json!(fps_common));
            obj.insert("duration_sec".into(), json!(est_final_dur));
            obj.insert("created_at_ms".into(), json!(created_ms));
            obj.insert(
                "batch".into(),
                json!({
                    "id": sb_batch_id,
                    "index": 0,
                    "size": total_items,
                    "batch_index": 0,
                    "batch_count": shot_count,
                }),
            );
            obj.insert(
                "storyboard".into(),
                json!({
                    "role": "final",
                    "shot_count": shot_count,
                    "folder": folder_name,
                    "transition": plan.transition,
                    "transition_sec": plan.transition_sec,
                    "audio_loudnorm": plan.audio_loudnorm,
                    "scripts": ["stitch.sh", "stitch.ps1"],
                }),
            );
        }

        let final_name = format!("final.{vid_ext}");
        println!(
            "[mdit] stitching {} shots -> {}...",
            shot_count,
            sb_dir.join(&final_name).display()
        );
        let (final_path, final_dur) = tokio::task::spawn_blocking(move || {
            video_encode::stitch_storyboard_folder(
                &sb_dir,
                &stitch_specs,
                &final_name,
                &stitch_opts,
                Some(&final_meta),
            )
        })
        .await??;
        if let Some(ref pbytes) = first_poster_bytes {
            let _ = std::fs::write(server::poster_path_for(&final_path), pbytes);
        }
        if let Some(ref tbytes) = first_thumb_bytes {
            let _ = std::fs::write(server::thumb_path_for(&final_path), tbytes);
        }
        println!(
            "[mdit] storyboard complete: {} ({:.2}s, {} shots, wall={:.2}s)",
            final_path.display(),
            final_dur,
            shot_count,
            t_wall0.elapsed().as_secs_f64(),
        );
        return Ok(());
    }

    // Pre-generate deterministic per-batch seeds before dispatching across workers.
    let all_batch_seeds: Vec<Vec<u64>> = (0..batches)
        .map(|batch_idx| {
            if is_multi_image {
                if let Some(base_seed) = explicit_seed {
                    let base_off = (batch_idx as u64) * (batch_size as u64);
                    (0..(batch_size as u64))
                        .map(|i| base_seed.wrapping_add(base_off + i))
                        .collect()
                } else {
                    let mut rng = rand::rng();
                    (0..batch_size)
                        .map(|_| rng.next_u64() & 0x7FFF_FFFF_FFFF_FFFF)
                        .collect()
                }
            } else {
                Vec::new()
            }
        })
        .collect();

    let request_json_written = Arc::new(AtomicBool::new(false));
    let mut join_set: tokio::task::JoinSet<Result<usize>> = tokio::task::JoinSet::new();

    for batch_idx in 0..batches {
        let pool_c = Arc::clone(&pool);
        let cancel_c = Arc::clone(&cancel);
        let params_c = params.clone();
        let output_c = output.clone();
        let shared_batch_id_c = shared_batch_id.clone();
        let recipe_id_c = recipe_id.clone();
        let residency_c = residency.clone();
        let models_json_c = models_json.clone();
        let req_json_written = Arc::clone(&request_json_written);
        let batch_seeds = all_batch_seeds[batch_idx as usize].clone();

        join_set.spawn(async move {
            if cancel_c.load(Ordering::SeqCst) {
                bail!("MDIT_CANCELLED: cancelled before batch {batch_idx}");
            }
            let Some(lease) = pool_c.acquire_lease().await else {
                bail!("Failed to acquire worker lease for batch {batch_idx}");
            };
            if is_multi_image {
                println!(
                    "[mdit] [{}] batch {}/{} (batch_size={})",
                    lease.label,
                    batch_idx + 1,
                    batches,
                    batch_size
                );
            }
            let loaded_c = Arc::clone(&lease.recipe);
            let cancel_gpu = Arc::clone(&cancel_c);
            let emit = make_cli_progress_printer(batch_size);
            let req_id = format!("cli_b{batch_idx}");
            let out = tokio::task::spawn_blocking(move || {
                loaded_c.generate(
                    &req_id,
                    &params_c,
                    &GenerateContext {
                        output_dir: None,
                        allow_local_image_paths: true,
                        batch_seeds,
                    },
                    cancel_gpu,
                    emit,
                )
            })
            .await??;

            // Release worker lease immediately after GPU finishes, overlapping CPU save with next batch.
            drop(lease);

            tokio::task::spawn_blocking(move || -> Result<usize> {
                let mut saved_count = 0usize;
                let created_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_millis() as u64)
                    .unwrap_or(0);

                if !out.videos.is_empty() {
                    let base_out = if output_c
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("png"))
                        .unwrap_or(false)
                    {
                        output_c.with_extension("mp4")
                    } else {
                        output_c.clone()
                    };

                    let t_save0 = Instant::now();
                    let mut saved_paths: Vec<(PathBuf, usize, u64, i32, i32)> =
                        Vec::with_capacity(out.videos.len());
                    for (vid_idx, vid) in out.videos.iter().enumerate() {
                        let global_idx = (batch_idx as usize) * (batch_size as usize) + vid_idx;
                        let vid_ext = vid.video_encode.normalized_container();
                        let dst_path = if batches > 1 {
                            cli_batch_video_output_path(&base_out, global_idx, vid_ext)
                        } else {
                            cli_video_output_path(&base_out, vid_idx, vid_ext)
                        };
                        if let Some(parent) = dst_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                std::fs::create_dir_all(parent)?;
                            }
                        }
                        let mut per_params = out.resolved_params.clone();
                        if let Some(obj) = per_params.as_object_mut() {
                            obj.insert("seed".into(), json!(vid.seed));
                        }
                        if !req_json_written.swap(true, Ordering::SeqCst) {
                            if let Some(parent) = dst_path.parent() {
                                MditRequestFile {
                                    recipe: recipe_id_c.clone(),
                                    residency: residency_c.clone(),
                                    models: models_json_c.clone(),
                                    params: per_params.clone(),
                                }
                                .write_to_dir(parent)?;
                            }
                        }
                        let duration_sec = (vid.frames as f64) / (vid.fps.max(1) as f64);
                        let mut embed_meta = serde_json::to_value(MditRequestFile {
                            recipe: recipe_id_c.clone(),
                            residency: residency_c.clone(),
                            models: models_json_c.clone(),
                            params: per_params,
                        })?;
                        if let Some(obj) = embed_meta.as_object_mut() {
                            obj.insert("width".into(), json!(out.width));
                            obj.insert("height".into(), json!(out.height));
                            obj.insert("frames".into(), json!(vid.frames));
                            obj.insert("fps".into(), json!(vid.fps));
                            obj.insert("duration_sec".into(), json!(duration_sec));
                            obj.insert("audio_sample_rate".into(), json!(vid.audio_sample_rate));
                            obj.insert("audio_channels".into(), json!(vid.audio_channels));
                            obj.insert("timings".into(), out.timings.clone());
                            obj.insert("created_at_ms".into(), json!(created_ms));
                            if let Some(ref bid) = shared_batch_id_c {
                                obj.insert(
                                    "batch".into(),
                                    json!({
                                        "id": bid,
                                        "index": global_idx,
                                        "size": total_images,
                                        "batch_index": batch_idx,
                                        "batch_count": batches,
                                    }),
                                );
                            }
                        }

                        let src_fps = vid.fps.max(1);
                        let out_fps = if vid.output_fps > 0 {
                            vid.output_fps
                        } else {
                            src_fps
                        };
                        let video_bytes = video_encode::encode_video_bytes(
                            &vid.rgb_u8,
                            out.width as u32,
                            out.height as u32,
                            vid.frames as u32,
                            src_fps as u32,
                            out_fps as u32,
                            &vid.audio_pcm_f32,
                            vid.audio_sample_rate as u32,
                            vid.audio_channels as u32,
                            &vid.video_encode,
                            Some(&embed_meta),
                        )?;
                        std::fs::write(&dst_path, &video_bytes)?;
                        let _ = server::write_video_preview_sidecars(
                            &dst_path,
                            &vid.rgb_u8,
                            out.width as u32,
                            out.height as u32,
                        );
                        saved_paths.push((
                            dst_path,
                            video_bytes.len(),
                            vid.seed,
                            vid.frames,
                            out_fps,
                        ));
                        saved_count += 1;
                    }
                    let save_ms = t_save0.elapsed().as_secs_f64() * 1000.0;
                    let tm = &out.timings;
                    let total_ms = tm["total_ms"].as_f64().unwrap_or(0.0);
                    for (path, nbytes, seed, frames, fps) in &saved_paths {
                        println!(
                            "[mdit] saved {} ({:.2} MB, {}x{}, {}f @ {}fps, seed={})",
                            path.display(),
                            *nbytes as f64 / 1e6,
                            out.width,
                            out.height,
                            frames,
                            fps,
                            seed,
                        );
                    }
                    let up_ms = tm["upscale_ms"].as_f64().unwrap_or(0.0);
                    let p2_ms = tm["pass2_denoise_ms"].as_f64().unwrap_or(0.0);
                    let up_line = if up_ms > 0.0 || p2_ms > 0.0 {
                        format!(
                            "  Stage 2.5 (Upscale):  load={:.2}s, upscale={:.2}s, pass2_refine={:.2}s\n",
                            tm["load_upscaler_ms"].as_f64().unwrap_or(0.0) / 1e3,
                            up_ms / 1e3,
                            p2_ms / 1e3,
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "  Stage 1 (Text):       load={:.2}s, encode={:.2}s\n  \
                         Stage 2 (DiT):        load={:.2}s (resident_blocks={}), cond={:.2}s, denoise={:.2}s\n\
                         {up_line}  \
                         Stage 3 (Video VAE):  load={:.2}s, decode={:.2}s\n  \
                         Stage 4 (Audio VAE):  load={:.2}s, decode={:.2}s\n  \
                         MP4 mux+save:         {:.2}s\n  \
                         TOTAL (batch):        {:.2}s  (with save: {:.2}s)",
                        tm["load_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["encode_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["load_dit_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["dit_resident_blocks"].as_i64().unwrap_or(0),
                        tm["prepare_cond_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["denoise_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["load_video_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["video_vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["load_audio_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        tm["audio_vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
                        save_ms / 1e3,
                        total_ms / 1e3,
                        (total_ms + save_ms) / 1e3,
                    );
                    return Ok(saved_count);
                }

                let ext = output_c
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or(&out.image_format)
                    .to_ascii_lowercase();
                let fmt = match ext.as_str() {
                    "jpg" | "jpeg" => "jpeg",
                    "webp" => "webp",
                    _ => "png",
                };

                if out.images.is_empty() {
                    bail!("Recipe produced no output image");
                }

                let t_save0 = Instant::now();
                let mut saved_paths: Vec<(PathBuf, usize, u64)> =
                    Vec::with_capacity(out.images.len());
                for (img_idx, img) in out.images.iter().enumerate() {
                    let global_idx = (batch_idx as usize) * (batch_size as usize) + img_idx;
                    let dst_path = cli_image_output_path(&output_c, batch_idx, img_idx);
                    if let Some(parent) = dst_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            std::fs::create_dir_all(parent)?;
                        }
                    }
                    let mut per_params = out.resolved_params.clone();
                    if let Some(obj) = per_params.as_object_mut() {
                        obj.insert("seed".into(), json!(img.seed));
                    }
                    if !req_json_written.swap(true, Ordering::SeqCst) {
                        if let Some(parent) = dst_path.parent() {
                            let req_params = if total_images <= 1 {
                                per_params.clone()
                            } else {
                                out.resolved_params.clone()
                            };
                            MditRequestFile {
                                recipe: recipe_id_c.clone(),
                                residency: residency_c.clone(),
                                models: models_json_c.clone(),
                                params: req_params,
                            }
                            .write_to_dir(parent)?;
                        }
                    }
                    let mut embed_meta = serde_json::to_value(MditRequestFile {
                        recipe: recipe_id_c.clone(),
                        residency: residency_c.clone(),
                        models: models_json_c.clone(),
                        params: per_params,
                    })?;
                    if let Some(obj) = embed_meta.as_object_mut() {
                        obj.insert("timings".into(), out.timings.clone());
                        obj.insert("created_at_ms".into(), json!(created_ms));
                        if let Some(ref bid) = shared_batch_id_c {
                            obj.insert(
                                "batch".into(),
                                json!({
                                    "id": bid,
                                    "index": global_idx,
                                    "size": total_images,
                                    "batch_index": batch_idx,
                                    "batch_count": batches,
                                }),
                            );
                        }
                    }
                    let (img_bytes, _) = server::encode_image_bytes(
                        &img.rgb_u8,
                        out.width as u32,
                        out.height as u32,
                        fmt,
                        out.png_compress,
                        out.jpeg_quality,
                        Some(&embed_meta),
                    )?;
                    std::fs::write(&dst_path, &img_bytes)?;
                    saved_paths.push((dst_path, img_bytes.len(), img.seed));
                    saved_count += 1;
                }
                let save_ms = t_save0.elapsed().as_secs_f64() * 1000.0;

                let tm = &out.timings;
                let total_ms = tm["total_ms"].as_f64().unwrap_or(0.0);
                let vae_enc_ms = tm["vae_encode_ms"].as_f64().unwrap_or(0.0);
                let ref_kv_ms = tm["preprocess_refs_ms"].as_f64().unwrap_or(0.0);
                for (path, nbytes, seed) in &saved_paths {
                    println!(
                        "[mdit] saved {} ({:.2} MB, {}x{}, seed={})",
                        path.display(),
                        *nbytes as f64 / 1e6,
                        out.width,
                        out.height,
                        seed,
                    );
                }
                if vae_enc_ms > 0.0 {
                    let ref_kv_part = if ref_kv_ms > 0.0 {
                        format!(", ref_kv={ref_kv_ms:.1}ms")
                    } else {
                        String::new()
                    };
                    println!(
                        "  Stage 0 (VAE Enc): encode={:.1}ms\n  \
                         Stage 1 (Text):    load={:.2}s, encode={:.1}ms\n  \
                         Stage 2 (DiT):     load+lora={:.2}s, cond={:.1}ms{}, graph_cap={:.1}ms, denoise={:.2}s\n  \
                         Stage 3 (VAE Dec): load={:.2}s, decode={:.2}s\n  \
                         Image save:        {:.2}s\n  \
                         TOTAL (batch):     {:.2}s  (with save: {:.2}s)",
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
                        "  Stage 1 (Text):   load={:.2}s, encode={:.1}ms\n  \
                         Stage 2 (DiT):    load+lora={:.2}s, cond={:.1}ms, graph_cap={:.1}ms, denoise={:.2}s\n  \
                         Stage 3 (VAE):    load={:.2}s, decode={:.2}s\n  \
                         Image save:       {:.2}s\n  \
                         TOTAL (batch):    {:.2}s  (with save: {:.2}s)",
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
                Ok(saved_count)
            })
            .await?
        });
    }

    let mut total_saved = 0usize;
    let mut first_err: Option<anyhow::Error> = None;
    while let Some(res) = join_set.join_next().await {
        match res {
            Ok(Ok(n)) => total_saved += n,
            Ok(Err(e)) => {
                cancel.store(true, Ordering::SeqCst);
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(e) => {
                cancel.store(true, Ordering::SeqCst);
                if first_err.is_none() {
                    first_err = Some(anyhow::anyhow!("Batch worker failed: {e}"));
                }
            }
        }
    }

    match first_err {
        None => {
            if is_multi_image {
                let wall_s = t_wall0.elapsed().as_secs_f64();
                println!(
                    "[mdit] finished {total_saved} outputs ({batches}x{batch_size}) in {:.2}s ({:.2}s/output)",
                    wall_s,
                    wall_s / (total_saved.max(1) as f64),
                );
            }
            Ok(())
        }
        Some(e) if is_cancelled_err(&e) => {
            println!("[mdit] generation cancelled cleanly.");
            Ok(())
        }
        Some(e) => Err(e),
    }
}

async fn cmd_serve(
    host: String,
    port: u16,
    models_dir_opt: Option<PathBuf>,
    output_dir: PathBuf,
    devices: Vec<i32>,
    parallel_mode: ParallelMode,
    preload_request: Option<PathBuf>,
    residency_opt: Option<String>,
    autotune_online: bool,
    open_browser: bool,
) -> Result<()> {
    for &dev in &devices {
        let tune_init = autotune::init_for_device(dev, autotune_online, None)?;
        if tune_init.loaded_entries > 0 || tune_init.online {
            println!(
                "[autotune] cuda:{dev}: loaded {} cached entries (online={}) from {}",
                tune_init.loaded_entries,
                tune_init.online,
                tune_init.cache_path.display()
            );
        }
    }
    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let state = Arc::new(server::ServerState::with_devices(
        registry,
        devices.clone(),
        parallel_mode,
        models_dir,
        Some(output_dir),
    )?);
    state.ensure_dispatcher_started();

    println!(
        "[mdit-server] configured devices={:?} default_parallel={}",
        devices,
        parallel_mode.as_str()
    );

    if let Some(req_path) = preload_request {
        let mut req_file = MditRequestFile::from_file(&req_path)?;
        if let Some(r) = residency_opt {
            req_file.residency = r;
        }
        state.load_recipe(req_file.to_load_request(), true).await?;
    }

    let res = server::run_server(state, &host, port, open_browser).await;
    for &dev in &devices {
        let _ = autotune::flush_if_dirty(dev, None);
    }
    res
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
        Commands::BenchGemm { device, mode } => {
            let _ = autotune::init_for_device(device, false, None);
            cmd_bench_gemm(device, mode.as_deref())
        }
        Commands::Tune {
            device,
            recipe,
            quick,
            warmup,
            iters,
            output,
        } => autotune::run_tune_cli(device, &recipe, quick, warmup, iters, output),
        Commands::Generate {
            request,
            models_dir,
            residency,
            set_params,
            device,
            devices: devices_arg,
            parallel,
            batches,
            batch_size,
            autotune: autotune_online,
            output,
        } => {
            let devices = parse_devices(devices_arg.as_deref(), device)?;
            let count = ffi::core::ffi::cuda_device_count()?;
            validate_devices_against_count(&devices, count)?;
            let parallel_mode = ParallelMode::parse(&parallel)?;
            for &dev in &devices {
                let tune_init = autotune::init_for_device(dev, autotune_online, None)?;
                if tune_init.loaded_entries > 0 || tune_init.online {
                    println!(
                        "[autotune] cuda:{dev}: loaded {} cached entries (online={}) from {}",
                        tune_init.loaded_entries,
                        tune_init.online,
                        tune_init.cache_path.display()
                    );
                }
            }
            let res = cmd_generate(
                request,
                models_dir,
                residency,
                set_params,
                devices.clone(),
                parallel_mode,
                batches,
                batch_size,
                output,
            )
            .await;
            for &dev in &devices {
                let _ = autotune::flush_if_dirty(dev, None);
            }
            res
        }
        Commands::Serve {
            host,
            port,
            models_dir,
            output_dir,
            device,
            devices: devices_arg,
            parallel,
            preload_request,
            residency,
            autotune: autotune_online,
            open,
        } => {
            let devices = parse_devices(devices_arg.as_deref(), device)?;
            let count = ffi::core::ffi::cuda_device_count()?;
            validate_devices_against_count(&devices, count)?;
            let parallel_mode = ParallelMode::parse(&parallel)?;
            cmd_serve(
                host,
                port,
                models_dir,
                output_dir,
                devices,
                parallel_mode,
                preload_request,
                residency,
                autotune_online,
                open,
            )
            .await
        }
    }
}
