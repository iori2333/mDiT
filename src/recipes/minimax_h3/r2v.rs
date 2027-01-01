use super::t2v::{
    align_frame_count, ceil_multiple_of_32, center_crop_rgb_frames, compute_final_target_dims,
    deserialize_fps, duration_to_native_frames, serialize_fps_str,
};
use crate::ffi::minimax_h3::{
    ffi as h3_ffi, H3Handle, ProgressEvent, ProgressSink, SendMiniMaxH3Handle, SyncMiniMaxH3Handle,
};
use crate::image_input::{decode_image_spec, resize_cover_to_rgb8, resize_to_rgb8};
use crate::media_input::{decode_audio_spec, decode_video_spec};
use crate::recipes::{
    arch_precision_labels, FieldSpec, GenerateContext, GeneratedOutput, GeneratedVideo,
    LoadedRecipe, ModelFieldSpec, RecipeDescriptorJson, RegisteredRecipe, ResolutionPreset,
    SelectOption,
};
use crate::request::{resolve_model_path, scan_models_dir, LoadRecipeRequest};
use crate::tokenizer::{MiniMaxH3RefTokItem, MiniMaxH3Tokenizer};

use anyhow::{anyhow, bail, Result};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const REF_IMAGE_MAX_SHORT_EDGE: f64 = 2048.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LoraEntry {
    path: String,
    #[serde(default = "default_one_f32")]
    strength: f32,
}

fn default_one_f32() -> f32 {
    1.0
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct MiniMaxH3R2VModels {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    video_vae: String,
    #[serde(default)]
    audio_vae: String,
    #[serde(default)]
    latent_upscaler: String,
    #[serde(default)]
    loras: Vec<LoraEntry>,
}

/// Optional arbitrary-frame keyframe/clip/audio anchor (ComfyUI `MiniMaxH3AddGuide`).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct GuideEntryParam {
    #[serde(default)]
    frame_idx: i32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    image: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    audio: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MiniMaxH3R2VParams {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    ref_images: Vec<String>,
    #[serde(default)]
    ref_videos: Vec<String>,
    #[serde(default)]
    ref_audios: Vec<String>,
    #[serde(default = "default_true")]
    use_ref_video_audio: bool,
    #[serde(default = "default_ref_image_size")]
    ref_image_size: String, // "match" | "max"
    #[serde(default, skip_serializing_if = "String::is_empty")]
    first_frame: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    last_frame: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    guides: Vec<GuideEntryParam>,
    #[serde(default = "default_width")]
    width: i32,
    #[serde(default = "default_height")]
    height: i32,
    #[serde(default)]
    duration_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frames: Option<i32>,
    #[serde(
        default = "default_fps",
        deserialize_with = "deserialize_fps",
        serialize_with = "serialize_fps_str"
    )]
    fps: i32,
    #[serde(default = "default_steps")]
    steps: i32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default = "default_shift_video")]
    shift_video: f32,
    #[serde(default = "default_shift_audio")]
    shift_audio: f32,
    #[serde(default = "default_sampler")]
    sampler: String,
    #[serde(default = "default_upscale_factor")]
    upscale_factor: f32,
    #[serde(default = "default_true")]
    upscale_refine: bool,
    #[serde(default = "default_upscale_refine_ratio")]
    upscale_refine_ratio: f32,
    #[serde(default = "default_video_container")]
    video_container: String,
    #[serde(default = "default_video_encoder")]
    video_encoder: String,
    #[serde(default)]
    ffmpeg_args: String,
}

fn default_ref_image_size() -> String {
    "match".to_string()
}
fn default_width() -> i32 {
    854
}
fn default_height() -> i32 {
    480
}
fn default_duration_sec() -> f32 {
    3.0
}
fn default_fps() -> i32 {
    24
}
fn default_steps() -> i32 {
    4
}
fn default_shift_video() -> f32 {
    12.0
}
fn default_shift_audio() -> f32 {
    3.0
}
fn default_sampler() -> String {
    "res_multistep".to_string()
}
fn default_upscale_factor() -> f32 {
    1.0
}
fn default_upscale_refine_ratio() -> f32 {
    0.5
}
fn default_video_container() -> String {
    "mp4".to_string()
}
fn default_video_encoder() -> String {
    "auto".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for MiniMaxH3R2VParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            ref_images: Vec::new(),
            ref_videos: Vec::new(),
            ref_audios: Vec::new(),
            use_ref_video_audio: true,
            ref_image_size: default_ref_image_size(),
            first_frame: String::new(),
            last_frame: String::new(),
            guides: Vec::new(),
            width: default_width(),
            height: default_height(),
            duration_sec: Some(default_duration_sec()),
            frames: None,
            fps: default_fps(),
            steps: default_steps(),
            seed: None,
            shift_video: default_shift_video(),
            shift_audio: default_shift_audio(),
            sampler: default_sampler(),
            upscale_factor: default_upscale_factor(),
            upscale_refine: true,
            upscale_refine_ratio: default_upscale_refine_ratio(),
            video_container: default_video_container(),
            video_encoder: default_video_encoder(),
            ffmpeg_args: String::new(),
        }
    }
}

impl MiniMaxH3R2VParams {
    fn resolved_native_frames(&self) -> i32 {
        if let Some(f) = self.frames {
            return align_frame_count(f);
        }
        duration_to_native_frames(self.duration_sec.unwrap_or_else(default_duration_sec))
    }

    fn video_encode_options(&self) -> crate::video_encode::VideoEncodeOptions {
        crate::video_encode::VideoEncodeOptions {
            container: self.video_container.clone(),
            encoder: self.video_encoder.clone(),
            extra_args: self.ffmpeg_args.clone(),
        }
    }

    fn parse_and_validate(v: &Value) -> Result<Self> {
        let mut p: Self = serde_json::from_value(v.clone())
            .map_err(|e| anyhow!("Invalid minimax_h3/r2v request params: {e}"))?;
        p.ref_images.retain(|s| !s.trim().is_empty());
        p.ref_videos.retain(|s| !s.trim().is_empty());
        p.ref_audios.retain(|s| !s.trim().is_empty());

        if p.ref_images.len() > 9 {
            bail!("'ref_images' supports at most 9 reference images.");
        }
        if p.ref_videos.len() > 3 {
            bail!("'ref_videos' supports at most 3 reference videos.");
        }
        if p.ref_audios.len() > 3 {
            bail!("'ref_audios' supports at most 3 reference audio clips.");
        }
        if p.guides.len() > 12 {
            bail!("'guides' supports at most 12 keyframe guides.");
        }
        if p.prompt.trim().is_empty() {
            bail!("'prompt' must be a non-empty string.");
        }
        p.ref_image_size = p.ref_image_size.trim().to_ascii_lowercase();
        if !matches!(p.ref_image_size.as_str(), "match" | "max") {
            bail!(
                "'ref_image_size' must be 'match' or 'max' (got '{}').",
                p.ref_image_size
            );
        }
        if p.width < 256
            || p.height < 256
            || p.width > 1920
            || p.height > 1920
            || (p.width % 2) != 0
            || (p.height % 2) != 0
        {
            bail!("'width' and 'height' must be even integers between 256 and 1920.");
        }
        if !matches!(p.fps, 24 | 30 | 60) {
            bail!("'fps' must be one of: 24, 30, 60 (got {}).", p.fps);
        }
        if let Some(dur) = p.duration_sec {
            if !(0.2..=15.1).contains(&dur) || !dur.is_finite() {
                bail!("'duration_sec' must be between 0.2 and 15.1 seconds.");
            }
            if p.frames.is_none() {
                p.frames = Some(duration_to_native_frames(dur));
            }
        }
        if let Some(f) = p.frames {
            if !(5..=362).contains(&f) {
                bail!("'frames' must be between 5 and 362.");
            }
            let aligned = align_frame_count(f);
            p.frames = Some(aligned);
            if p.duration_sec.is_none() {
                p.duration_sec = Some(((aligned as f32) / 24.0 * 100.0).round() / 100.0);
            }
        }
        if p.steps <= 0 || p.steps > 100 {
            bail!("'steps' must be between 1 and 100.");
        }
        if !p.shift_video.is_finite() || p.shift_video <= 0.0 {
            bail!("'shift_video' must be a positive finite number.");
        }
        if !p.shift_audio.is_finite() || p.shift_audio <= 0.0 {
            bail!("'shift_audio' must be a positive finite number.");
        }
        p.sampler = p.sampler.trim().to_ascii_lowercase();
        if !matches!(p.sampler.as_str(), "res_multistep" | "euler") {
            bail!("'sampler' must be 'res_multistep' or 'euler'.");
        }
        if !p.upscale_factor.is_finite() || !(0.0..=2.0).contains(&p.upscale_factor) {
            bail!("'upscale_factor' must be between 0.0 and 2.0.");
        }
        if p.upscale_factor <= 1.01 {
            p.upscale_factor = 1.0;
        }
        if !p.upscale_refine_ratio.is_finite() || !(0.1..=0.9).contains(&p.upscale_refine_ratio) {
            bail!("'upscale_refine_ratio' must be between 0.1 and 0.9.");
        }
        p.video_container = p.video_container.trim().to_ascii_lowercase();
        if !matches!(p.video_container.as_str(), "mp4" | "mkv") {
            bail!("'video_container' must be 'mp4' or 'mkv'.");
        }
        p.video_encoder = p.video_encoder.trim().to_ascii_lowercase();
        if !matches!(
            p.video_encoder.as_str(),
            "auto" | "hevc_nvenc" | "h264_nvenc" | "libx265" | "libx264"
        ) {
            bail!(
                "'video_encoder' must be one of: auto, hevc_nvenc, h264_nvenc, libx265, libx264."
            );
        }
        Ok(p)
    }
}

fn file_basename(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string())
}

fn parse_h3_residency_i32(residency: &str) -> Result<i32> {
    match residency.trim().to_ascii_lowercase().as_str() {
        "stage_partitioned" | "stage-partitioned" | "low_vram" | "auto" => Ok(0),
        "dit_resident" | "dit-resident" | "high_vram" => Ok(1),
        other => bail!(
            "Unsupported residency '{other}' for minimax_h3/r2v. Use: stage_partitioned | dit_resident."
        ),
    }
}

/// ComfyUI `MiniMaxH3ReferenceToVideo` image sizing (`match` or `max`, downscale only, multiple of 32).
fn compute_ref_image_dims(
    orig_w: u32,
    orig_h: u32,
    gen_w: i32,
    gen_h: i32,
    mode: &str,
) -> (i32, i32) {
    let w = (orig_w.max(1)) as f64;
    let h = (orig_h.max(1)) as f64;
    let scale = if mode == "max" {
        (REF_IMAGE_MAX_SHORT_EDGE / w.min(h)).min(1.0)
    } else {
        (((gen_w as f64) * (gen_h as f64)) / (w * h)).sqrt().min(1.0)
    };
    let round32 = |v: f64| -> i32 { ((v / 32.0).round() as i32 * 32).max(32) };
    (round32(w * scale), round32(h * scale))
}

pub struct MiniMaxH3R2VRegistered;

impl MiniMaxH3R2VRegistered {
    fn detect_default_models(models_dir: &Path) -> MiniMaxH3R2VModels {
        let scanned = scan_models_dir(models_dir);
        let pick = |category: &str, preferred: &[&str]| -> String {
            let Some(files) = scanned.categories.get(category).and_then(|v| v.as_array()) else {
                return String::new();
            };
            for pref in preferred {
                let target = format!("{category}/{pref}");
                if let Some(found) = files
                    .iter()
                    .filter_map(|v| v.as_str())
                    .find(|f| f.eq_ignore_ascii_case(&target))
                {
                    return found.to_string();
                }
            }
            String::new()
        };

        let mut loras = Vec::new();
        let turbo = pick(
            "loras",
            &["minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"],
        );
        if !turbo.is_empty() {
            loras.push(LoraEntry {
                path: turbo,
                strength: 1.0,
            });
        }

        MiniMaxH3R2VModels {
            text_encoder: pick(
                "text_encoders",
                &["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
            ),
            dit: pick(
                "diffusion_models",
                &["minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
            ),
            video_vae: pick(
                "vae",
                &[
                    "minimax_h3_sol_vae_int8_convrot.safetensors",
                    "minimax_h3_sol_vae_fp16.safetensors",
                    "minimax_h3_video_vae_int8_convrot.safetensors",
                    "minimax_h3_video_vae_fp16.safetensors",
                ],
            ),
            audio_vae: pick("vae", &["minimax_h3_audio_vae_fp32.safetensors"]),
            latent_upscaler: pick(
                "latent_upscale_models",
                &["minimax_h3_latent_upscaler_3d_v1_bf16.safetensors"],
            ),
            loras,
        }
    }

    fn request_schema() -> Vec<FieldSpec> {
        vec![
            FieldSpec {
                key: "prompt",
                label: "Prompt",
                group: "primary",
                widget: "textarea",
                default: json!(""),
                required: true,
                placeholder: Some(
                    "Refer to assets as <Picture 1>, <Video 1>, <Audio 1> and describe action, camera, and sound...",
                ),
                description: Some(
                    "Multimodal Reference-to-Video + Stereo Audio (supports <Picture i>, <Video k>, <Audio j>, plus Character Swap LoRA)",
                ),
                rows: Some(5),
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "ref_images",
                label: "Reference Images",
                group: "primary",
                widget: "image_list",
                default: json!([]),
                required: false,
                placeholder: Some("Drop reference images (<Picture 1..9>)"),
                description: Some("Subject / character / style reference images referenced as <Picture 1>, <Picture 2>, ..."),
                rows: None,
                min: Some(0.0),
                max: Some(9.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "ref_videos",
                label: "Reference Videos",
                group: "primary",
                widget: "video_list",
                default: json!([]),
                required: false,
                placeholder: Some("Drop reference videos (<Video 1..3>)"),
                description: Some("Motion / scene / source videos (24 fps, 2–15s) referenced as <Video 1>, ...; pair with Character Swap LoRA to swap subjects"),
                rows: None,
                min: Some(0.0),
                max: Some(3.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "ref_audios",
                label: "Reference Audios",
                group: "primary",
                widget: "audio_list",
                default: json!([]),
                required: false,
                placeholder: Some("Drop reference audios (<Audio 1..3>)"),
                description: Some("Voice / music / SFX reference audio clips referenced as <Audio 1>, ..."),
                rows: None,
                min: Some(0.0),
                max: Some(3.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "first_frame",
                label: "First Frame Guide",
                group: "primary",
                widget: "image",
                default: json!(""),
                required: false,
                placeholder: Some("Optional opening frame guide (frame 0)"),
                description: Some("Anchor frame 0 via AddGuide (can be combined with reference assets and Last Frame Guide)"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "last_frame",
                label: "Last Frame Guide",
                group: "primary",
                widget: "image",
                default: json!(""),
                required: false,
                placeholder: Some("Optional closing frame guide (last frame)"),
                description: Some("Anchor the final frame via AddGuide"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "resolution",
                label: "Resolution",
                group: "primary",
                widget: "resolution",
                default: json!({ "width": 854, "height": 480 }),
                required: true,
                placeholder: None,
                description: Some("Any even dimensions (internally padded to 32× grid and losslessly center-cropped)"),
                rows: None,
                min: Some(256.0),
                max: Some(1920.0),
                step: Some(2.0),
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: Some(vec![
                    ResolutionPreset { label: "480p", tag: "16:9", width: 854, height: 480 },
                    ResolutionPreset { label: "480p", tag: "9:16", width: 480, height: 854 },
                    ResolutionPreset { label: "Square", tag: "1:1", width: 768, height: 768 },
                    ResolutionPreset { label: "720p", tag: "16:9", width: 1280, height: 720 },
                    ResolutionPreset { label: "768p", tag: "16:9", width: 1344, height: 768 },
                ]),
            },
            FieldSpec {
                key: "duration_sec",
                label: "Duration (s)",
                group: "sampling",
                widget: "number",
                default: json!(3.0),
                required: true,
                placeholder: None,
                description: Some("Clip duration in seconds (snapped to model's 17k+5 frame grid)"),
                rows: None,
                min: Some(0.5),
                max: Some(15.0),
                step: Some(0.5),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "fps",
                label: "FPS",
                group: "sampling",
                widget: "select",
                default: json!("24"),
                required: false,
                placeholder: None,
                description: Some("Output frame rate (24 native; 30/60 re-timed output)"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "24", label: "24 FPS" },
                    SelectOption { value: "30", label: "30 FPS" },
                    SelectOption { value: "60", label: "60 FPS" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "steps",
                label: "Steps",
                group: "sampling",
                widget: "integer",
                default: json!(4),
                required: true,
                placeholder: None,
                description: Some("4 steps with ref2v_turbo_4step LoRA; 20 steps without Turbo LoRA"),
                rows: None,
                min: Some(1.0),
                max: Some(60.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "seed",
                label: "Seed",
                group: "sampling",
                widget: "seed",
                default: Value::Null,
                required: false,
                placeholder: Some("Random"),
                description: None,
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "sampler",
                label: "Sampler",
                group: "sampling",
                widget: "select",
                default: json!("res_multistep"),
                required: false,
                placeholder: None,
                description: Some("2nd-order exponential res_multistep (official default) or Euler"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "res_multistep", label: "res_multistep" },
                    SelectOption { value: "euler", label: "Euler" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "upscale_factor",
                label: "Upscaler",
                group: "sampling",
                widget: "number",
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("<= 1.0 skips upscaler; 1.5–2.0 enables 3D Latent Upscaler + Pass-2 refine"),
                rows: None,
                min: Some(0.0),
                max: Some(2.0),
                step: Some(0.1),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "ref_image_size",
                label: "Ref Image Size",
                group: "advanced",
                widget: "select",
                default: json!("match"),
                required: false,
                placeholder: None,
                description: Some("'match' scales refs to target pixel area (fast); 'max' preserves up to 2048px short edge"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "match", label: "Match Canvas" },
                    SelectOption { value: "max", label: "Max (2048px)" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "use_ref_video_audio",
                label: "Use Ref Video Audio",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some("Extract and condition on the soundtrack of reference videos as <Audio j>"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "upscale_refine",
                label: "Refine",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some("Run second-stage SplitSigmas DiT denoising after 3D latent upscaling"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "upscale_refine_ratio",
                label: "Refine Ratio",
                group: "advanced",
                widget: "number",
                default: json!(0.5),
                required: false,
                placeholder: None,
                description: Some("Fraction of tail sigmas denoised in Pass 2"),
                rows: None,
                min: Some(0.1),
                max: Some(0.9),
                step: Some(0.1),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "shift_video",
                label: "Video Shift",
                group: "advanced",
                widget: "number",
                default: json!(12.0),
                required: false,
                placeholder: None,
                description: Some("Flow-matching sigma shift for video stream"),
                rows: None,
                min: Some(0.5),
                max: Some(50.0),
                step: Some(0.5),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "shift_audio",
                label: "Audio Shift",
                group: "advanced",
                widget: "number",
                default: json!(3.0),
                required: false,
                placeholder: None,
                description: Some("Flow-matching sigma shift for audio stream"),
                rows: None,
                min: Some(0.5),
                max: Some(50.0),
                step: Some(0.5),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "video_container",
                label: "Container",
                group: "advanced",
                widget: "select",
                default: json!("mp4"),
                required: false,
                placeholder: None,
                description: Some("Video output container format"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "mp4", label: "MP4" },
                    SelectOption { value: "mkv", label: "MKV" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "video_encoder",
                label: "Video Encoder",
                group: "advanced",
                widget: "select",
                default: json!("auto"),
                required: false,
                placeholder: None,
                description: Some("FFmpeg video encoder (auto picks hevc_nvenc when available)"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "auto", label: "Auto (HEVC NVENC -> x265)" },
                    SelectOption { value: "hevc_nvenc", label: "HEVC NVENC (GPU)" },
                    SelectOption { value: "h264_nvenc", label: "H.264 NVENC (GPU)" },
                    SelectOption { value: "libx265", label: "x265 (CPU)" },
                    SelectOption { value: "libx264", label: "x264 (CPU)" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "ffmpeg_args",
                label: "FFmpeg Args",
                group: "advanced",
                widget: "text",
                default: json!(""),
                required: false,
                placeholder: Some("-cq 14 -preset p7"),
                description: Some("Optional extra FFmpeg output arguments"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
        ]
    }
}

impl RegisteredRecipe for MiniMaxH3R2VRegistered {
    fn id(&self) -> &'static str {
        "minimax_h3/r2v"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::detect_default_models(models_dir);
        RecipeDescriptorJson {
            id: self.id(),
            family: "minimax_h3",
            label: "MiniMax H3 · Reference-to-Video + Audio",
            description: "Reference-to-Video + Stereo Audio (multi-image / video / audio reference, multiframe guides, and Character Swap LoRA).",
            residency_options: vec!["stage_partitioned", "dit_resident"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "Text / Vision Encoder (Qwen3-VL-32B)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "DiT Model (MiniMax H3 Ref2VA)",
                    kind: "model_file",
                    category: "diffusion_models",
                    required: true,
                },
                ModelFieldSpec {
                    key: "video_vae",
                    label: "Video VAE (Sol-H3-VAE / ViT3D)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "audio_vae",
                    label: "Audio VAE (DAC + BigVGAN 32 kHz)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "latent_upscaler",
                    label: "3D Latent Upscaler (Optional)",
                    kind: "model_file",
                    category: "latent_upscale_models",
                    required: false,
                },
                ModelFieldSpec {
                    key: "loras",
                    label: "LoRAs (Ref2V Turbo 4-step / Character Swap)",
                    kind: "lora_list",
                    category: "loras",
                    required: false,
                },
            ],
            request_schema: Self::request_schema(),
            default_load: LoadRecipeRequest {
                recipe: self.id().to_string(),
                residency: "stage_partitioned".to_string(),
                models: serde_json::to_value(&default_models).unwrap_or_else(|_| json!({})),
                dp: None,
                pp: None,
            },
            default_params: serde_json::to_value(MiniMaxH3R2VParams::default())
                .unwrap_or_else(|_| json!({})),
        }
    }

    fn load(
        &self,
        device_id: i32,
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Box<dyn LoadedRecipe>> {
        let mut models: MiniMaxH3R2VModels = if req.models.is_null() {
            MiniMaxH3R2VModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid minimax_h3/r2v models config: {e}"))?
        };
        let defaults = Self::detect_default_models(models_dir);
        if models.text_encoder.trim().is_empty() {
            models.text_encoder = defaults.text_encoder;
        }
        if models.dit.trim().is_empty() {
            models.dit = defaults.dit;
        }
        if models.video_vae.trim().is_empty() {
            models.video_vae = defaults.video_vae;
        }
        if models.audio_vae.trim().is_empty() {
            models.audio_vae = defaults.audio_vae;
        }
        if models.latent_upscaler.trim().is_empty() {
            models.latent_upscaler = defaults.latent_upscaler;
        }
        if models.text_encoder.is_empty()
            || models.dit.is_empty()
            || models.video_vae.is_empty()
            || models.audio_vae.is_empty()
        {
            bail!(
                "minimax_h3/r2v requires text_encoder, dit (ref2va), video_vae, and audio_vae paths."
            );
        }

        let te_path = resolve_model_path(
            models_dir,
            "text_encoders",
            &models.text_encoder,
            allow_absolute_paths,
        )?;
        let dit_path = resolve_model_path(
            models_dir,
            "diffusion_models",
            &models.dit,
            allow_absolute_paths,
        )?;
        let vvae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.video_vae,
            allow_absolute_paths,
        )?;
        let avae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.audio_vae,
            allow_absolute_paths,
        )?;
        let upscaler_path = if !models.latent_upscaler.trim().is_empty() {
            Some(resolve_model_path(
                models_dir,
                "latent_upscale_models",
                &models.latent_upscaler,
                allow_absolute_paths,
            )?)
        } else {
            None
        };

        let mut lora_specs = Vec::with_capacity(models.loras.len());
        let mut resolved_loras = Vec::with_capacity(models.loras.len());
        for entry in &models.loras {
            if entry.path.trim().is_empty() || entry.strength.abs() <= 1e-6 {
                continue;
            }
            let p = resolve_model_path(models_dir, "loras", &entry.path, allow_absolute_paths)?;
            lora_specs.push(h3_ffi::LoraSpecFfi {
                path: p.to_string_lossy().into_owned(),
                strength: entry.strength,
            });
            resolved_loras.push((p, entry.strength));
        }

        let res_code = parse_h3_residency_i32(&req.residency)?;
        let residency_norm = if res_code == 1 {
            "dit_resident".to_string()
        } else {
            "stage_partitioned".to_string()
        };

        let tokenizer = MiniMaxH3Tokenizer::from_embedded()?;
        let up_str = upscaler_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let ptr = h3_ffi::create_minimax_h3_t2v(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vvae_path.to_string_lossy(),
            &avae_path.to_string_lossy(),
            &up_str,
            &lora_specs,
            res_code,
        )
        .map_err(|e| anyhow!("{e}"))?;

        let startup_load_ms = ptr.startup_load_ms();
        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);

        Ok(Box::new(LoadedMiniMaxH3R2V {
            handle: H3Handle::Single(Mutex::new(SendMiniMaxH3Handle(ptr))),
            tokenizer,
            residency: residency_norm,
            models_cfg: serde_json::to_value(&models).unwrap_or_else(|_| json!({})),
            te_path,
            dit_path,
            video_vae_path: vvae_path,
            audio_vae_path: avae_path,
            upscaler_path,
            resolved_loras,
            device_arch,
            startup_load_ms,
        }))
    }

    fn supports_pp(&self) -> bool {
        true
    }

    fn pp_fallback_vram_mib(&self) -> u64 {
        28 * 1024
    }

    fn load_pp(
        &self,
        devices: &[i32],
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Box<dyn LoadedRecipe>> {
        if devices.len() < 2 {
            return self.load(devices[0], models_dir, req, allow_absolute_paths);
        }
        let mut models: MiniMaxH3R2VModels = if req.models.is_null() {
            MiniMaxH3R2VModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid minimax_h3/r2v models config: {e}"))?
        };
        let defaults = Self::detect_default_models(models_dir);
        if models.text_encoder.trim().is_empty() {
            models.text_encoder = defaults.text_encoder;
        }
        if models.dit.trim().is_empty() {
            models.dit = defaults.dit;
        }
        if models.video_vae.trim().is_empty() {
            models.video_vae = defaults.video_vae;
        }
        if models.audio_vae.trim().is_empty() {
            models.audio_vae = defaults.audio_vae;
        }
        if models.latent_upscaler.trim().is_empty() {
            models.latent_upscaler = defaults.latent_upscaler;
        }
        if models.text_encoder.is_empty()
            || models.dit.is_empty()
            || models.video_vae.is_empty()
            || models.audio_vae.is_empty()
        {
            bail!(
                "minimax_h3/r2v requires text_encoder, dit (ref2va), video_vae, and audio_vae paths."
            );
        }

        let te_path = resolve_model_path(
            models_dir,
            "text_encoders",
            &models.text_encoder,
            allow_absolute_paths,
        )?;
        let dit_path = resolve_model_path(
            models_dir,
            "diffusion_models",
            &models.dit,
            allow_absolute_paths,
        )?;
        let vvae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.video_vae,
            allow_absolute_paths,
        )?;
        let avae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.audio_vae,
            allow_absolute_paths,
        )?;
        let upscaler_path = if !models.latent_upscaler.trim().is_empty() {
            Some(resolve_model_path(
                models_dir,
                "latent_upscale_models",
                &models.latent_upscaler,
                allow_absolute_paths,
            )?)
        } else {
            None
        };

        let mut lora_specs = Vec::with_capacity(models.loras.len());
        let mut resolved_loras = Vec::with_capacity(models.loras.len());
        for entry in &models.loras {
            if entry.path.trim().is_empty() || entry.strength.abs() <= 1e-6 {
                continue;
            }
            let p = resolve_model_path(models_dir, "loras", &entry.path, allow_absolute_paths)?;
            lora_specs.push(h3_ffi::LoraSpecFfi {
                path: p.to_string_lossy().into_owned(),
                strength: entry.strength,
            });
            resolved_loras.push((p, entry.strength));
        }

        let res_code = parse_h3_residency_i32(&req.residency)?;
        let residency_norm = if res_code == 1 {
            "dit_resident".to_string()
        } else {
            "stage_partitioned".to_string()
        };

        let tokenizer = MiniMaxH3Tokenizer::from_embedded()?;
        let up_str = upscaler_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let ptr = h3_ffi::create_minimax_h3_t2v_pp(
            devices,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vvae_path.to_string_lossy(),
            &avae_path.to_string_lossy(),
            &up_str,
            &lora_specs,
            res_code,
        )
        .map_err(|e| anyhow!("{e}"))?;

        let startup_load_ms = ptr.startup_load_ms();
        let device_arch = crate::ffi::core::ffi::query_device_arch(devices[0]).unwrap_or(120);

        Ok(Box::new(LoadedMiniMaxH3R2V {
            handle: H3Handle::Pp(SyncMiniMaxH3Handle(ptr)),
            tokenizer,
            residency: residency_norm,
            models_cfg: serde_json::to_value(&models).unwrap_or_else(|_| json!({})),
            te_path,
            dit_path,
            video_vae_path: vvae_path,
            audio_vae_path: avae_path,
            upscaler_path,
            resolved_loras,
            device_arch,
            startup_load_ms,
        }))
    }
}

struct LoadedMiniMaxH3R2V {
    handle: H3Handle,
    tokenizer: MiniMaxH3Tokenizer,
    residency: String,
    models_cfg: Value,
    te_path: PathBuf,
    dit_path: PathBuf,
    video_vae_path: PathBuf,
    audio_vae_path: PathBuf,
    upscaler_path: Option<PathBuf>,
    resolved_loras: Vec<(PathBuf, f32)>,
    device_arch: i32,
    startup_load_ms: f64,
}

impl LoadedRecipe for LoadedMiniMaxH3R2V {
    fn id(&self) -> &'static str {
        "minimax_h3/r2v"
    }

    fn residency(&self) -> &str {
        &self.residency
    }

    fn startup_load_ms(&self) -> f64 {
        self.startup_load_ms
    }

    fn models_json(&self) -> Value {
        self.models_cfg.clone()
    }

    fn validate_params(&self, params: &Value) -> Result<()> {
        MiniMaxH3R2VParams::parse_and_validate(params)?;
        Ok(())
    }

    fn pipeline_spec(&self, output_dir: Option<&Path>) -> Value {
        let te_name = file_basename(&self.te_path.to_string_lossy());
        let dit_name = file_basename(&self.dit_path.to_string_lossy());
        let vvae_name = file_basename(&self.video_vae_path.to_string_lossy());
        let avae_name = file_basename(&self.audio_vae_path.to_string_lossy());
        let prec = arch_precision_labels(self.device_arch);
        let lora_items: Vec<Value> = self
            .resolved_loras
            .iter()
            .map(|(p, s)| json!({ "name": file_basename(&p.to_string_lossy()), "strength": s }))
            .collect();
        let out_sub = output_dir
            .and_then(|d| d.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Output".to_string());

        let mut nodes = vec![
            json!({
                "id": "prompt",
                "stage": "started",
                "title": "Refs + Prompt",
                "subtitle": "Ref2VA + AddGuide",
                "kind": "input",
                "precision": "Images / Videos / Audios",
                "details": {
                    "Tags": "<Picture i> / <Video k> / <Audio j>",
                    "Guides": "Optional AddGuide frame anchors"
                }
            }),
            json!({
                "id": "text_encoder",
                "stage": "text_encode",
                "title": "Qwen3-VL-32B VL",
                "subtitle": te_name,
                "kind": "encoder",
                "precision": "BF16 ViT + DeepStack + NVFP4 LM",
                "details": {
                    "Weights": te_name,
                    "Vision": "27L ViT + 3x DeepStack + 3D M-RoPE"
                }
            }),
            json!({
                "id": "dit",
                "stage": "denoise",
                "title": "MiniMax H3 Ref2VA (50L)",
                "subtitle": dit_name,
                "kind": "diffusion",
                "precision": "W8A8 INT8 ConvRot256",
                "items": lora_items,
                "details": {
                    "Weights": dit_name,
                    "Attention": prec.attention,
                    "Layout": "[text | guides | refs | audio | video]"
                }
            }),
        ];
        if let Some(ref up) = self.upscaler_path {
            nodes.push(json!({
                "id": "latent_upscaler",
                "stage": "latent_upscale",
                "title": "3D Latent Upscaler",
                "subtitle": file_basename(&up.to_string_lossy()),
                "kind": "processor",
                "precision": "BF16 3D Conv + Pass-2 Refine"
            }));
        }
        nodes.extend([
            json!({
                "id": "video_vae",
                "stage": "vae_decode",
                "title": "Video VAE (Enc+Dec)",
                "subtitle": vvae_name,
                "kind": "decoder",
                "precision": "FP16 3D Causal Enc + Sol/ViT3D Dec"
            }),
            json!({
                "id": "audio_vae",
                "stage": "audio_decode",
                "title": "Audio VAE (DAC+BigVGAN)",
                "subtitle": avae_name,
                "kind": "decoder",
                "precision": "FP32 32 kHz Stereo Enc + Dec"
            }),
            json!({
                "id": "output",
                "stage": "image_encode",
                "title": "Video Muxer",
                "subtitle": out_sub,
                "kind": "output",
                "precision": "HEVC / H.264 + AAC 192k"
            }),
        ]);

        let edges = vec![
            json!({ "from": "prompt", "to": "text_encoder", "label": "multimodal" }),
            json!({ "from": "text_encoder", "to": "dit", "label": "hidden [L, 5120]" }),
            json!({ "from": "dit", "to": "video_vae", "label": "video latent" }),
            json!({ "from": "dit", "to": "audio_vae", "label": "audio latent" }),
            json!({ "from": "video_vae", "to": "output", "label": "RGB8 24fps" }),
            json!({ "from": "audio_vae", "to": "output", "label": "PCM 32kHz" }),
        ];
        json!({ "nodes": nodes, "edges": edges })
    }

    fn generate(
        &self,
        request_id: &str,
        params_val: &Value,
        ctx: &GenerateContext,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<GeneratedOutput> {
        if cancel.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before execution");
        }
        let mut p = MiniMaxH3R2VParams::parse_and_validate(params_val)?;
        let native_frames = p.resolved_native_frames();
        let output_fps = p.fps;
        let encode_opts = p.video_encode_options();
        let seeds: Vec<u64> = if !ctx.batch_seeds.is_empty() {
            ctx.batch_seeds.clone()
        } else {
            vec![p
                .seed
                .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF)]
        };
        let seed = seeds[0];
        p.seed = Some(seed);

        let gen_base_w = ceil_multiple_of_32(p.width);
        let gen_base_h = ceil_multiple_of_32(p.height);
        let (target_w, target_h) = compute_final_target_dims(p.width, p.height, p.upscale_factor);

        let uf = p.upscale_factor.clamp(1.0, 2.0);
        let (gen_p2_w, gen_p2_h, need_p2_guides) = if uf > 1.01 {
            let fw = (((gen_base_w as f32) * uf / 32.0).ceil() as i32 * 32).max(32);
            let fh = (((gen_base_h as f32) * uf / 32.0).ceil() as i32 * 32).max(32);
            let do_p2 = (fw != gen_base_w || fh != gen_base_h) && p.upscale_refine && p.steps >= 2;
            (fw, fh, do_p2)
        } else {
            (gen_base_w, gen_base_h, false)
        };

        // Build Ref2VA tokenizer items & FFI ref blocks in exact ComfyUI fixed order:
        //   1) ref_images -> <Picture i>
        //   2) ref_videos -> optional <Audio j> (soundtrack) then <Video k>
        //   3) ref_audios -> <Audio j>
        let mut tok_items: Vec<MiniMaxH3RefTokItem> = Vec::new();
        let mut ref_blocks: Vec<h3_ffi::RefBlockFfi> = Vec::new();
        let mut resolved_meta = p.clone();
        resolved_meta.ref_images.clear();
        resolved_meta.ref_videos.clear();
        resolved_meta.ref_audios.clear();

        for img_spec in &p.ref_images {
            let loaded = decode_image_spec(
                img_spec,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            let (tw, th) = compute_ref_image_dims(
                loaded.orig_width,
                loaded.orig_height,
                gen_base_w,
                gen_base_h,
                &p.ref_image_size,
            );
            let rgb8 = resize_to_rgb8(&loaded.img, tw, th);
            tok_items.push(MiniMaxH3RefTokItem::Image);
            ref_blocks.push(h3_ffi::RefBlockFfi {
                kind: 0, // IMAGE
                width: tw,
                height: th,
                frames: 1,
                rgb8,
                audio_pcm_f32: Vec::new(),
            });
            resolved_meta.ref_images.push(loaded.summary);
        }

        for vid_spec in &p.ref_videos {
            let loaded = decode_video_spec(
                vid_spec,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
                native_frames,
                p.use_ref_video_audio,
            )?;
            let has_soundtrack = !loaded.audio_pcm_f32.is_empty();
            if has_soundtrack {
                // Exact ComfyUI ordering: soundtrack's <Audio j> label right before <Video k>.
                tok_items.push(MiniMaxH3RefTokItem::Audio);
            }
            tok_items.push(MiniMaxH3RefTokItem::Video {
                num_frames_24fps: loaded.frames as usize,
            });
            ref_blocks.push(h3_ffi::RefBlockFfi {
                kind: if has_soundtrack { 3 } else { 2 }, // VIDEO_AUDIO | VIDEO
                width: loaded.width,
                height: loaded.height,
                frames: loaded.frames,
                rgb8: loaded.rgb8,
                audio_pcm_f32: loaded.audio_pcm_f32,
            });
            resolved_meta.ref_videos.push(loaded.summary);
        }

        let max_audio_sec = (native_frames as f32) / 24.0 + 1.0;
        for aud_spec in &p.ref_audios {
            let loaded = decode_audio_spec(
                aud_spec,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
                max_audio_sec,
            )?;
            tok_items.push(MiniMaxH3RefTokItem::Audio);
            ref_blocks.push(h3_ffi::RefBlockFfi {
                kind: 1, // AUDIO
                width: 0,
                height: 0,
                frames: 0,
                rgb8: Vec::new(),
                audio_pcm_f32: loaded.pcm_interleaved,
            });
            resolved_meta.ref_audios.push(loaded.summary);
        }

        // Optional AddGuide anchors (first_frame, last_frame, plus explicit `guides[]`).
        // Notice AddGuide entries NEVER enter Qwen3-VL; they inject directly into DiT keyframes!
        let mut guides_ffi: Vec<h3_ffi::GuideFfi> = Vec::new();
        if !p.first_frame.trim().is_empty() {
            let loaded = decode_image_spec(
                &p.first_frame,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            let rgb8 = resize_cover_to_rgb8(&loaded.img, gen_base_w, gen_base_h);
            let p2_rgb8 = if need_p2_guides {
                resize_cover_to_rgb8(&loaded.img, gen_p2_w, gen_p2_h)
            } else {
                Vec::new()
            };
            guides_ffi.push(h3_ffi::GuideFfi {
                frame_idx: 0,
                frames: 1,
                rgb8,
                p2_rgb8,
                audio_pcm_f32: Vec::new(),
            });
            resolved_meta.first_frame = loaded.summary;
        }
        if !p.last_frame.trim().is_empty() {
            let loaded = decode_image_spec(
                &p.last_frame,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            let rgb8 = resize_cover_to_rgb8(&loaded.img, gen_base_w, gen_base_h);
            let p2_rgb8 = if need_p2_guides {
                resize_cover_to_rgb8(&loaded.img, gen_p2_w, gen_p2_h)
            } else {
                Vec::new()
            };
            guides_ffi.push(h3_ffi::GuideFfi {
                frame_idx: -1,
                frames: 1,
                rgb8,
                p2_rgb8,
                audio_pcm_f32: Vec::new(),
            });
            resolved_meta.last_frame = loaded.summary;
        }
        resolved_meta.guides.clear();
        for g in &p.guides {
            if g.image.trim().is_empty() && g.audio.trim().is_empty() {
                continue;
            }
            let mut rgb8 = Vec::new();
            let mut p2_rgb8 = Vec::new();
            let mut g_frames = 0i32;
            let mut img_summary = String::new();
            if !g.image.trim().is_empty() {
                let loaded = decode_image_spec(
                    &g.image,
                    ctx.output_dir.as_deref(),
                    ctx.allow_local_image_paths,
                )?;
                rgb8 = resize_cover_to_rgb8(&loaded.img, gen_base_w, gen_base_h);
                if need_p2_guides {
                    p2_rgb8 = resize_cover_to_rgb8(&loaded.img, gen_p2_w, gen_p2_h);
                }
                g_frames = 1;
                img_summary = loaded.summary;
            }
            let mut audio_pcm_f32 = Vec::new();
            let mut aud_summary = String::new();
            if !g.audio.trim().is_empty() {
                let loaded = decode_audio_spec(
                    &g.audio,
                    ctx.output_dir.as_deref(),
                    ctx.allow_local_image_paths,
                    max_audio_sec,
                )?;
                audio_pcm_f32 = loaded.pcm_interleaved;
                aud_summary = loaded.summary;
            }
            guides_ffi.push(h3_ffi::GuideFfi {
                frame_idx: g.frame_idx,
                frames: g_frames,
                rgb8,
                p2_rgb8,
                audio_pcm_f32,
            });
            resolved_meta.guides.push(GuideEntryParam {
                frame_idx: g.frame_idx,
                image: img_summary,
                audio: aud_summary,
            });
        }

        let token_ids = self.tokenizer.encode_ref2va(&p.prompt, &tok_items);
        let req = h3_ffi::T2VRequestFfi {
            token_ids,
            width: gen_base_w,
            height: gen_base_h,
            frames: native_frames,
            steps: p.steps,
            shift_video: p.shift_video,
            shift_audio: p.shift_audio,
            sampler: p.sampler.clone(),
            upscale_factor: p.upscale_factor,
            upscale_refine: p.upscale_refine,
            upscale_refine_ratio: p.upscale_refine_ratio,
            seed,
            seeds,
            first_frame_rgb8: Vec::new(),
            first_frame_p2_rgb8: Vec::new(),
            last_frame_rgb8: Vec::new(),
            last_frame_p2_rgb8: Vec::new(),
            ref_blocks,
            guides: guides_ffi,
        };

        let emit_cb = Arc::clone(&emit);
        let req_id_s = request_id.to_string();
        let mut sink = ProgressSink::new(Arc::clone(&cancel), move |ev: ProgressEvent| {
            emit_cb(
                "progress",
                json!({
                    "request_id": req_id_s,
                    "stage": ev.stage,
                    "step": ev.step,
                    "total_steps": ev.total_steps,
                    "step_ms": ev.step_ms,
                    "elapsed_ms": ev.elapsed_ms,
                    "progress": ev.progress,
                    "image_index": ev.video_index,
                    "batch_size": ev.batch_size,
                }),
            );
        });

        let out = match &self.handle {
            H3Handle::Single(mu) => {
                let mut guard = mu
                    .lock()
                    .map_err(|_| anyhow!("GPU handle mutex poisoned"))?;
                if cancel.load(Ordering::SeqCst) {
                    bail!("MDIT_CANCELLED: cancelled while acquiring GPU");
                }
                emit(
                    "started",
                    json!({
                        "request_id": request_id,
                        "recipe": self.id(),
                        "width": target_w,
                        "height": target_h,
                        "frames": native_frames,
                        "fps": output_fps,
                        "steps": p.steps,
                        "seed": seed,
                    }),
                );
                guard
                    .0
                    .pin_mut()
                    .generate(&req, &mut sink)
                    .map_err(|e| anyhow!("{e}"))?
            }
            H3Handle::Pp(pp_handle) => {
                if cancel.load(Ordering::SeqCst) {
                    bail!("MDIT_CANCELLED: cancelled before PP execution");
                }
                emit(
                    "started",
                    json!({
                        "request_id": request_id,
                        "recipe": self.id(),
                        "width": target_w,
                        "height": target_h,
                        "frames": native_frames,
                        "fps": output_fps,
                        "steps": p.steps,
                        "seed": seed,
                    }),
                );
                pp_handle
                    .0
                    .generate_pp(&req, &mut sink)
                    .map_err(|e| anyhow!("{e}"))?
            }
        };

        let raw_videos = sink.take_videos();
        let src_w = out.width.max(1) as usize;
        let src_h = out.height.max(1) as usize;
        let final_w = target_w.min(out.width);
        let final_h = target_h.min(out.height);
        let videos: Vec<GeneratedVideo> = raw_videos
            .into_iter()
            .map(|v| {
                let rgb_u8 = if (final_w as usize) < src_w || (final_h as usize) < src_h {
                    center_crop_rgb_frames(
                        &v.rgb_u8,
                        v.frames.max(0) as usize,
                        src_w,
                        src_h,
                        final_w as usize,
                        final_h as usize,
                    )
                } else {
                    v.rgb_u8
                };
                GeneratedVideo {
                    seed: v.seed,
                    frames: v.frames,
                    fps: v.fps,
                    output_fps,
                    audio_sample_rate: v.audio_sample_rate,
                    audio_channels: v.audio_channels,
                    rgb_u8,
                    audio_pcm_f32: v.audio_pcm_f32,
                    video_encode: encode_opts.clone(),
                }
            })
            .collect();

        let timings = json!({
            "load_text_ms": out.timings.load_text_ms,
            "encode_text_ms": out.timings.encode_text_ms,
            "encode_keyframe_ms": out.timings.encode_keyframe_ms,
            "load_dit_ms": out.timings.load_dit_ms,
            "prepare_cond_ms": out.timings.prepare_cond_ms,
            "denoise_ms": out.timings.denoise_ms,
            "load_upscaler_ms": out.timings.load_upscaler_ms,
            "upscale_ms": out.timings.upscale_ms,
            "pass2_denoise_ms": out.timings.pass2_denoise_ms,
            "load_video_vae_ms": out.timings.load_video_vae_ms,
            "video_vae_decode_ms": out.timings.video_vae_decode_ms,
            "load_audio_vae_ms": out.timings.load_audio_vae_ms,
            "audio_vae_decode_ms": out.timings.audio_vae_decode_ms,
            "total_ms": out.timings.total_ms,
            "dit_resident_blocks": out.timings.dit_resident_blocks,
        });

        Ok(GeneratedOutput {
            width: final_w,
            height: final_h,
            image_format: "mp4".to_string(),
            png_compress: 1,
            jpeg_quality: 95,
            images: Vec::new(),
            videos,
            timings,
            resolved_params: serde_json::to_value(&resolved_meta)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::RecipeRegistry;

    #[test]
    fn validates_minimax_h3_r2v_params_and_schema() {
        let valid = MiniMaxH3R2VParams::parse_and_validate(&json!({
            "prompt": "<Picture 1> walking in the rain with voice from <Audio 1>",
            "ref_images": ["output:ref.png"],
            "ref_audios": ["output:voice.wav"],
            "guides": [{ "frame_idx": 0, "image": "output:start.png" }, { "frame_idx": -1, "image": "output:end.png" }],
            "width": 854,
            "height": 480,
            "duration_sec": 3.0,
            "steps": 4,
            "ref_image_size": "match"
        }))
        .unwrap();
        assert_eq!(valid.resolved_native_frames(), 73);
        assert_eq!(valid.guides.len(), 2);

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.get("minimax_h3/r2v").is_ok());

        // Ref2VA tokenizer ordering matches ComfyUI minimax.py:
        let tok = MiniMaxH3Tokenizer::from_embedded().unwrap();
        let ids = tok.encode_ref2va(
            "Test prompt",
            &[
                MiniMaxH3RefTokItem::Image,
                MiniMaxH3RefTokItem::Audio,
                MiniMaxH3RefTokItem::Video { num_frames_24fps: 39 }, // 4 samples at 2fps -> 2 vision blocks
            ],
        );
        let pad_count = ids.iter().filter(|&&t| t == 151655).count();
        assert_eq!(pad_count, 1 + 2, "1 image + 2 video 2-frame blocks = 3 vision pads");
    }
}
