use crate::ffi::minimax_h3::{
    ffi as h3_ffi, H3Handle, ProgressEvent, ProgressSink, SendMiniMaxH3Handle, SyncMiniMaxH3Handle,
};
use crate::image_input::{decode_image_spec, resize_cover_to_rgb8, resize_to_rgb8};
use crate::recipes::{
    arch_precision_labels, FieldSpec, GenerateContext, GeneratedOutput, GeneratedVideo,
    LoadedRecipe, ModelFieldSpec, RecipeDescriptorJson, RegisteredRecipe, ResolutionPreset,
    SelectOption, StoryboardPlan, StoryboardShotPlan,
};
use crate::request::{resolve_model_path, scan_models_dir, LoadRecipeRequest};
use crate::tokenizer::MiniMaxH3Tokenizer;

use anyhow::{anyhow, bail, Result};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
struct MiniMaxH3T2VModels {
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoryboardShotParam {
    #[serde(default)]
    prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration_sec: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    frames: Option<i32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    first_frame: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    last_frame: String,
}

pub(super) fn deserialize_fps<'de, D>(deserializer: D) -> std::result::Result<i32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Value::deserialize(deserializer)?;
    match val {
        Value::Number(n) => n
            .as_i64()
            .map(|x| x as i32)
            .ok_or_else(|| serde::de::Error::custom("fps must be an integer")),
        Value::String(s) => s
            .trim()
            .parse::<i32>()
            .map_err(|_| serde::de::Error::custom(format!("invalid fps string '{s}'"))),
        Value::Null => Ok(default_fps()),
        _ => Err(serde::de::Error::custom("fps must be an integer or string")),
    }
}

pub(super) fn serialize_fps_str<S>(fps: &i32, serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&fps.to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MiniMaxH3T2VParams {
    #[serde(default)]
    prompt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    first_frame: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    last_frame: String,
    #[serde(default)]
    shots: Vec<StoryboardShotParam>,
    #[serde(default)]
    continue_shots: bool,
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
    #[serde(default = "default_transition")]
    transition: String,
    #[serde(default = "default_transition_sec")]
    transition_sec: f32,
    #[serde(default = "default_true")]
    audio_loudnorm: bool,
    #[serde(default = "default_video_container")]
    video_container: String,
    #[serde(default = "default_video_encoder")]
    video_encoder: String,
    #[serde(default)]
    ffmpeg_args: String,
}

fn default_width() -> i32 {
    832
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
    20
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
fn default_transition() -> String {
    "fade".to_string()
}
fn default_transition_sec() -> f32 {
    0.35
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

impl Default for MiniMaxH3T2VParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            first_frame: String::new(),
            last_frame: String::new(),
            shots: Vec::new(),
            continue_shots: false,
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
            transition: default_transition(),
            transition_sec: default_transition_sec(),
            audio_loudnorm: true,
            video_container: default_video_container(),
            video_encoder: default_video_encoder(),
            ffmpeg_args: String::new(),
        }
    }
}

pub(super) fn ceil_multiple_of_32(n: i32) -> i32 {
    ((n.max(32) + 31) / 32) * 32
}

fn round_even_dim(v: f32) -> i32 {
    let r = v.round() as i32;
    (r & !1).max(2)
}

pub(super) fn compute_final_target_dims(
    width: i32,
    height: i32,
    upscale_factor: f32,
) -> (i32, i32) {
    if upscale_factor > 1.01 {
        (
            round_even_dim((width as f32) * upscale_factor),
            round_even_dim((height as f32) * upscale_factor),
        )
    } else {
        (width, height)
    }
}

pub(super) fn center_crop_rgb_frames(
    rgb: &[u8],
    frames: usize,
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    let x0 = ((src_w - dst_w) / 2) & !1;
    let y0 = ((src_h - dst_h) / 2) & !1;
    let src_stride = src_w * 3;
    let dst_stride = dst_w * 3;
    let src_frame_bytes = src_h * src_stride;
    let mut out = vec![0u8; frames * dst_h * dst_stride];
    for f in 0..frames {
        let src_f = &rgb[f * src_frame_bytes..(f + 1) * src_frame_bytes];
        let dst_f = &mut out[f * dst_h * dst_stride..(f + 1) * dst_h * dst_stride];
        for y in 0..dst_h {
            let s_off = (y0 + y) * src_stride + x0 * 3;
            let d_off = y * dst_stride;
            dst_f[d_off..d_off + dst_stride].copy_from_slice(&src_f[s_off..s_off + dst_stride]);
        }
    }
    out
}

pub(super) fn align_frame_count(n: i32) -> i32 {
    let mut f = n.clamp(5, 362);
    while f % 17 != 5 {
        if f >= 362 {
            f -= 1;
            while f % 17 != 5 && f > 5 {
                f -= 1;
            }
            break;
        }
        f += 1;
    }
    f
}

pub(super) fn duration_to_native_frames(dur_sec: f32) -> i32 {
    let raw = (dur_sec.max(0.2) * 24.0).round() as i32;
    align_frame_count(raw)
}

impl MiniMaxH3T2VParams {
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
            .map_err(|e| anyhow!("Invalid minimax_h3/t2v request params: {e}"))?;
        if p.shots.is_empty() {
            if p.prompt.trim().is_empty() {
                bail!("'prompt' must be a non-empty string (or provide non-empty 'shots').");
            }
        } else {
            if p.shots.len() > 24 {
                bail!("'shots' allows at most 24 shots (got {}).", p.shots.len());
            }
            for (idx, shot) in p.shots.iter_mut().enumerate() {
                if shot.prompt.trim().is_empty() {
                    bail!("Shot #{} prompt must be a non-empty string.", idx + 1);
                }
                if let Some(dur) = shot.duration_sec {
                    if !(0.2..=15.1).contains(&dur) || !dur.is_finite() {
                        bail!("Shot #{} duration_sec must be between 0.2 and 15.1s.", idx + 1);
                    }
                    shot.frames = Some(duration_to_native_frames(dur));
                } else if let Some(f) = shot.frames {
                    if !(5..=362).contains(&f) {
                        bail!("Shot #{} frames must be between 5 and 362.", idx + 1);
                    }
                    let aligned = align_frame_count(f);
                    shot.frames = Some(aligned);
                    shot.duration_sec = Some(((aligned as f32) / 24.0 * 100.0).round() / 100.0);
                }
            }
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
                bail!("'frames' must be between 5 and 362 (snapped to 17k+5 at 24 fps).");
            }
            let aligned = align_frame_count(f);
            p.frames = Some(aligned);
            if p.duration_sec.is_none() {
                p.duration_sec = Some((aligned as f32) / 24.0);
            }
        } else {
            let dur = default_duration_sec();
            p.duration_sec = Some(dur);
            p.frames = Some(duration_to_native_frames(dur));
        }
        if p.steps <= 0 || p.steps > 100 {
            bail!("'steps' must be between 1 and 100.");
        }
        if p.shift_video <= 0.0 || p.shift_audio <= 0.0 {
            bail!("'shift_video' and 'shift_audio' must be > 0.");
        }
        p.sampler = match p.sampler.to_ascii_lowercase().as_str() {
            "res_multistep" => "res_multistep".to_string(),
            "euler" => "euler".to_string(),
            other => bail!("'sampler' must be one of: res_multistep, euler (got '{other}')."),
        };
        if !(0.0..=2.0).contains(&p.upscale_factor) || !p.upscale_factor.is_finite() {
            bail!("'upscale_factor' must be between 0.0 and 2.0 (<= 1.0 skips upscaler).");
        }
        if !(0.1..=0.9).contains(&p.upscale_refine_ratio) || !p.upscale_refine_ratio.is_finite() {
            bail!("'upscale_refine_ratio' must be between 0.1 and 0.9.");
        }
        p.transition = match p.transition.to_ascii_lowercase().as_str() {
            "fade" => "fade".to_string(),
            "cut" => "cut".to_string(),
            other => bail!("'transition' must be one of: fade, cut (got '{other}')."),
        };
        if !(0.0..=2.0).contains(&p.transition_sec) || !p.transition_sec.is_finite() {
            bail!("'transition_sec' must be between 0.0 and 2.0 seconds.");
        }
        p.video_container = match p.video_container.trim().to_ascii_lowercase().as_str() {
            "" | "mp4" => "mp4".to_string(),
            "mkv" | "matroska" => "mkv".to_string(),
            other => bail!("'video_container' must be one of: mp4, mkv (got '{other}')."),
        };
        p.video_encoder = match p.video_encoder.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => "auto".to_string(),
            "nvenc" | "hevc_nvenc" => "hevc_nvenc".to_string(),
            "h264_nvenc" => "h264_nvenc".to_string(),
            "x265" | "libx265" => "libx265".to_string(),
            "x264" | "libx264" => "libx264".to_string(),
            other => bail!(
                "'video_encoder' must be one of: auto, hevc_nvenc, h264_nvenc, libx265, libx264 (got '{other}')."
            ),
        };
        let _ = crate::video_encode::parse_extra_ffmpeg_args(&p.ffmpeg_args)?;
        Ok(p)
    }
}

fn parse_h3_residency(residency: &str) -> Result<i32> {
    match residency {
        "stage_partitioned" => Ok(0),
        "dit_resident" => Ok(1),
        _ => bail!(
            "Invalid MiniMax H3 residency '{residency}' (expected stage_partitioned or dit_resident)"
        ),
    }
}

fn file_basename(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string())
}

pub struct MiniMaxH3T2VRegistered;

impl MiniMaxH3T2VRegistered {
    fn default_models(models_dir: &Path) -> MiniMaxH3T2VModels {
        let scanned = scan_models_dir(models_dir);
        let list_for = |cat: &str| -> Vec<String> {
            scanned
                .categories
                .get(cat)
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let pick = |cat: &str, preferred: &[&str]| -> String {
            let list = list_for(cat);
            for pref in preferred {
                if let Some(hit) = list.iter().find(|s| s.ends_with(pref)) {
                    return hit.clone();
                }
            }
            list.first().cloned().unwrap_or_default()
        };
        MiniMaxH3T2VModels {
            text_encoder: pick(
                "text_encoders",
                &["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
            ),
            dit: pick(
                "diffusion_models",
                &["minimax_h3_fl2va_pruned_int8_convrot.safetensors"],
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
            loras: Vec::new(),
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
                    "Describe scene, motion, camera movement, lighting, and sound/dialogue...",
                ),
                description: Some(
                    "Generates synchronized 24 fps video + 32 kHz stereo audio (supports optional First/Last Frame I2V)",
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
                key: "first_frame",
                label: "First Frame",
                group: "primary",
                widget: "image",
                default: json!(""),
                required: false,
                placeholder: Some("Optional start keyframe (Image-to-Video)"),
                description: Some(
                    "Anchor the opening frame (stretched to canvas as geometry anchor; leave empty for T2V)",
                ),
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
                label: "Last Frame",
                group: "primary",
                widget: "image",
                default: json!(""),
                required: false,
                placeholder: Some("Optional end keyframe (First-Last Frame)"),
                description: Some(
                    "Anchor the closing frame (cover-cropped to canvas; works alone or paired with First Frame)",
                ),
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
                key: "shots",
                label: "Storyboard Shots",
                group: "primary",
                widget: "storyboard",
                default: json!([]),
                required: false,
                placeholder: Some("Describe this shot's scene, action, camera, and audio..."),
                description: Some(
                    "Multi-shot storyboard: generates each shot separately in a folder and stitches them into a full video with reproducible scripts",
                ),
                rows: Some(3),
                min: Some(0.0),
                max: Some(24.0),
                step: Some(1.0),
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
                description: Some(
                    "Any even dimensions (internally padded to 32× grid and losslessly center-cropped)",
                ),
                rows: None,
                min: Some(256.0),
                max: Some(1920.0),
                step: Some(2.0),
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: Some(vec![
                    ResolutionPreset {
                        label: "480p",
                        tag: "16:9",
                        width: 854,
                        height: 480,
                    },
                    ResolutionPreset {
                        label: "480p",
                        tag: "9:16",
                        width: 480,
                        height: 854,
                    },
                    ResolutionPreset {
                        label: "Square",
                        tag: "1:1",
                        width: 768,
                        height: 768,
                    },
                    ResolutionPreset {
                        label: "720p",
                        tag: "16:9",
                        width: 1280,
                        height: 720,
                    },
                    ResolutionPreset {
                        label: "1080p",
                        tag: "16:9",
                        width: 1920,
                        height: 1080,
                    },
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
                    SelectOption {
                        value: "24",
                        label: "24 FPS",
                    },
                    SelectOption {
                        value: "30",
                        label: "30 FPS",
                    },
                    SelectOption {
                        value: "60",
                        label: "60 FPS",
                    },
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
                default: json!(20),
                required: true,
                placeholder: None,
                description: Some("Guidance-distilled (20 steps base; 4-8 with turbo LoRA)"),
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
                    SelectOption {
                        value: "res_multistep",
                        label: "res_multistep",
                    },
                    SelectOption {
                        value: "euler",
                        label: "Euler",
                    },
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
                description: Some(
                    "<= 1.0 skips upscaler; 1.5–2.0 enables 3D Latent Upscaler + Pass-2 refine",
                ),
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
                key: "upscale_refine",
                label: "Refine",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some(
                    "Run second-stage SplitSigmas DiT denoising after 3D latent upscaling",
                ),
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
                description: Some("Fraction of tail sigmas denoised in Pass 2 (0.5 = steps/2)"),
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
                key: "transition",
                label: "Transition",
                group: "advanced",
                widget: "select",
                default: json!("fade"),
                required: false,
                placeholder: None,
                description: Some("Transition used when stitching multi-shot storyboards"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "fade",
                        label: "Crossfade",
                    },
                    SelectOption {
                        value: "cut",
                        label: "Hard Cut",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "continue_shots",
                label: "Continue Shots",
                group: "advanced",
                widget: "boolean",
                default: json!(false),
                required: false,
                placeholder: None,
                description: Some(
                    "In Storyboard mode, chain each shot's final frame as the next shot's First Frame (I2V continuation)",
                ),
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
                key: "transition_sec",
                label: "Transition (s)",
                group: "advanced",
                widget: "number",
                default: json!(0.35),
                required: false,
                placeholder: None,
                description: Some("Crossfade overlap duration in seconds (0 = hard cut)"),
                rows: None,
                min: Some(0.0),
                max: Some(2.0),
                step: Some(0.05),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "audio_loudnorm",
                label: "Loudnorm",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some("Apply EBU R128 loudness normalization when stitching shots"),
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
                key: "video_container",
                label: "Container",
                group: "advanced",
                widget: "select",
                default: json!("mp4"),
                required: false,
                placeholder: None,
                description: Some("Output video container format (MP4 or Matroska MKV)"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "mp4",
                        label: "MP4 (.mp4)",
                    },
                    SelectOption {
                        value: "mkv",
                        label: "MKV (.mkv)",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "video_encoder",
                label: "Encoder",
                group: "advanced",
                widget: "select",
                default: json!("auto"),
                required: false,
                placeholder: None,
                description: Some("FFmpeg video encoder (auto prefers HEVC NVENC with x265 fallback)"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "auto",
                        label: "Auto (HEVC NVENC)",
                    },
                    SelectOption {
                        value: "hevc_nvenc",
                        label: "HEVC NVENC (H.265)",
                    },
                    SelectOption {
                        value: "h264_nvenc",
                        label: "H.264 NVENC",
                    },
                    SelectOption {
                        value: "libx265",
                        label: "CPU x265 (HEVC)",
                    },
                    SelectOption {
                        value: "libx264",
                        label: "CPU x264 (H.264)",
                    },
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
                placeholder: Some("e.g. -cq 16 -preset p7"),
                description: Some("Extra FFmpeg output flags appended after encoder defaults"),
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

impl RegisteredRecipe for MiniMaxH3T2VRegistered {
    fn id(&self) -> &'static str {
        "minimax_h3/t2v"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::default_models(models_dir);
        let default_models_val =
            serde_json::to_value(&default_models).unwrap_or_else(|_| json!({}));
        let default_params_val =
            serde_json::to_value(MiniMaxH3T2VParams::default()).unwrap_or_else(|_| json!({}));

        RecipeDescriptorJson {
            id: self.id(),
            family: "minimax_h3",
            label: "MiniMax H3 · Text-to-Video + Audio",
            description: "Qwen3-VL-32B NVFP4 Streaming + MiniMax H3 50L INT8 ConvRot256 DiT (Hybrid Residency + Turbo LoRA) + 3D Latent Upscaler + Sol-H3-VAE + BigVGAN 32 kHz Stereo Audio VAE.",
            residency_options: vec!["stage_partitioned", "dit_resident"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "Text Encoder (Qwen3-VL-32B NVFP4-AWQ)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "Diffusion Backbone (MiniMax H3 INT8 ConvRot256)",
                    kind: "model_file",
                    category: "diffusion_models",
                    required: true,
                },
                ModelFieldSpec {
                    key: "video_vae",
                    label: "Video VAE (Sol-H3-VAE INT8 / ViT3D)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "audio_vae",
                    label: "Audio VAE (BigVGAN 32 kHz FP32)",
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
                    label: "LoRAs (e.g. Turbo 8-Step)",
                    kind: "lora_list",
                    category: "loras",
                    required: false,
                },
            ],
            request_schema: Self::request_schema(),
            default_load: LoadRecipeRequest {
                recipe: self.id().to_string(),
                residency: "stage_partitioned".to_string(),
                models: default_models_val,
                dp: None,
                pp: None,
            },
            default_params: default_params_val,
        }
    }

    fn load(
        &self,
        device_id: i32,
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Box<dyn LoadedRecipe>> {
        let residency_code = parse_h3_residency(&req.residency)?;
        let mut models: MiniMaxH3T2VModels = if req.models.is_null() {
            MiniMaxH3T2VModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid minimax_h3/t2v models config: {e}"))?
        };
        let defaults = Self::default_models(models_dir);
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
        let video_vae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.video_vae,
            allow_absolute_paths,
        )?;
        let audio_vae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.audio_vae,
            allow_absolute_paths,
        )?;
        let upscaler_path = if models.latent_upscaler.trim().is_empty() {
            None
        } else {
            Some(resolve_model_path(
                models_dir,
                "latent_upscale_models",
                &models.latent_upscaler,
                allow_absolute_paths,
            )?)
        };
        let upscaler_path_str = upscaler_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let mut ffi_loras = Vec::with_capacity(models.loras.len());
        let mut resolved_loras = Vec::with_capacity(models.loras.len());
        for l in &models.loras {
            if l.strength == 0.0 || l.path.trim().is_empty() {
                continue;
            }
            let lp = resolve_model_path(models_dir, "loras", &l.path, allow_absolute_paths)?;
            ffi_loras.push(h3_ffi::LoraSpecFfi {
                path: lp.to_string_lossy().into_owned(),
                strength: l.strength,
            });
            resolved_loras.push((lp, l.strength));
        }

        let tokenizer = MiniMaxH3Tokenizer::from_embedded()?;
        let handle = h3_ffi::create_minimax_h3_t2v(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &video_vae_path.to_string_lossy(),
            &audio_vae_path.to_string_lossy(),
            &upscaler_path_str,
            &ffi_loras,
            residency_code,
        )
        .map_err(|e| anyhow!("load minimax_h3/t2v failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(MiniMaxH3T2VLoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            video_vae_path,
            audio_vae_path,
            upscaler_path,
            resolved_loras,
            tokenizer,
            handle: H3Handle::Single(Mutex::new(SendMiniMaxH3Handle(handle))),
        }))
    }

    fn supports_pp(&self) -> bool {
        true
    }

    fn pp_fallback_vram_mib(&self) -> u64 {
        // 50L INT8 DiT (~21 GB) + workspace + Sol-H3-VAE needs >=28 GiB for full single-card residency;
        // on 16/20/24 GB cards, multi-GPU auto falls back to 2-stage PP (50/50 full resident).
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
        let residency_code = parse_h3_residency(&req.residency)?;
        let defaults = Self::default_models(models_dir);
        let mut models: MiniMaxH3T2VModels = if req.models.is_null() {
            defaults.clone()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid minimax_h3/t2v models config: {e}"))?
        };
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
        let video_vae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.video_vae,
            allow_absolute_paths,
        )?;
        let audio_vae_path = resolve_model_path(
            models_dir,
            "vae",
            &models.audio_vae,
            allow_absolute_paths,
        )?;
        let upscaler_path = if models.latent_upscaler.trim().is_empty() {
            None
        } else {
            Some(resolve_model_path(
                models_dir,
                "latent_upscale_models",
                &models.latent_upscaler,
                allow_absolute_paths,
            )?)
        };
        let upscaler_path_str = upscaler_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();

        let mut ffi_loras = Vec::with_capacity(models.loras.len());
        let mut resolved_loras = Vec::with_capacity(models.loras.len());
        for l in &models.loras {
            if l.strength == 0.0 || l.path.trim().is_empty() {
                continue;
            }
            let lp = resolve_model_path(models_dir, "loras", &l.path, allow_absolute_paths)?;
            ffi_loras.push(h3_ffi::LoraSpecFfi {
                path: lp.to_string_lossy().into_owned(),
                strength: l.strength,
            });
            resolved_loras.push((lp, l.strength));
        }

        let tokenizer = MiniMaxH3Tokenizer::from_embedded()?;
        let handle = h3_ffi::create_minimax_h3_t2v_pp(
            devices,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &video_vae_path.to_string_lossy(),
            &audio_vae_path.to_string_lossy(),
            &upscaler_path_str,
            &ffi_loras,
            residency_code,
        )
        .map_err(|e| anyhow!("load_pp minimax_h3/t2v failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(devices[0]).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(MiniMaxH3T2VLoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            video_vae_path,
            audio_vae_path,
            upscaler_path,
            resolved_loras,
            tokenizer,
            handle: H3Handle::Pp(SyncMiniMaxH3Handle(handle)),
        }))
    }
}

struct MiniMaxH3T2VLoaded {
    device_arch: i32,
    residency: String,
    startup_load_ms: f64,
    models: MiniMaxH3T2VModels,
    te_path: PathBuf,
    dit_path: PathBuf,
    video_vae_path: PathBuf,
    audio_vae_path: PathBuf,
    upscaler_path: Option<PathBuf>,
    resolved_loras: Vec<(PathBuf, f32)>,
    tokenizer: MiniMaxH3Tokenizer,
    handle: H3Handle,
}

impl LoadedRecipe for MiniMaxH3T2VLoaded {
    fn id(&self) -> &'static str {
        "minimax_h3/t2v"
    }

    fn residency(&self) -> &str {
        &self.residency
    }

    fn startup_load_ms(&self) -> f64 {
        self.startup_load_ms
    }

    fn models_json(&self) -> Value {
        serde_json::to_value(&self.models).unwrap_or_else(|_| json!({}))
    }

    fn validate_params(&self, params: &Value) -> Result<()> {
        let _ = MiniMaxH3T2VParams::parse_and_validate(params)?;
        Ok(())
    }

    fn storyboard_plan(&self, params: &Value) -> Result<Option<StoryboardPlan>> {
        let p = MiniMaxH3T2VParams::parse_and_validate(params)?;
        if p.shots.len() < 2 {
            return Ok(None);
        }
        let default_frames = p.resolved_native_frames();
        let mut shot_plans = Vec::with_capacity(p.shots.len());
        for (idx, s) in p.shots.iter().enumerate() {
            let frames = s
                .frames
                .or_else(|| s.duration_sec.map(duration_to_native_frames))
                .unwrap_or(default_frames);
            let dur = s.duration_sec.unwrap_or((frames as f32) / 24.0);
            let seed = s
                .seed
                .or_else(|| p.seed.map(|base| base.wrapping_add(idx as u64)));
            let shot_first = if !s.first_frame.trim().is_empty() {
                s.first_frame.clone()
            } else if idx == 0 {
                p.first_frame.clone()
            } else {
                String::new()
            };
            let shot_last = if !s.last_frame.trim().is_empty() {
                s.last_frame.clone()
            } else if idx + 1 == p.shots.len() {
                p.last_frame.clone()
            } else {
                String::new()
            };
            let single = MiniMaxH3T2VParams {
                prompt: s.prompt.clone(),
                first_frame: shot_first,
                last_frame: shot_last,
                shots: Vec::new(),
                continue_shots: false,
                width: p.width,
                height: p.height,
                duration_sec: Some(dur),
                frames: Some(frames),
                fps: p.fps,
                steps: p.steps,
                seed,
                shift_video: p.shift_video,
                shift_audio: p.shift_audio,
                sampler: p.sampler.clone(),
                upscale_factor: p.upscale_factor,
                upscale_refine: p.upscale_refine,
                upscale_refine_ratio: p.upscale_refine_ratio,
                transition: p.transition.clone(),
                transition_sec: p.transition_sec,
                audio_loudnorm: p.audio_loudnorm,
                video_container: p.video_container.clone(),
                video_encoder: p.video_encoder.clone(),
                ffmpeg_args: p.ffmpeg_args.clone(),
            };
            shot_plans.push(StoryboardShotPlan {
                shot_index: idx + 1,
                prompt: s.prompt.clone(),
                params: serde_json::to_value(&single)?,
                frames,
            });
        }
        let mut sanitized = p.clone();
        if sanitized.first_frame.trim().starts_with("data:") {
            sanitized.first_frame = "[uploaded image]".to_string();
        }
        if sanitized.last_frame.trim().starts_with("data:") {
            sanitized.last_frame = "[uploaded image]".to_string();
        }
        for s in &mut sanitized.shots {
            if s.first_frame.trim().starts_with("data:") {
                s.first_frame = "[uploaded image]".to_string();
            }
            if s.last_frame.trim().starts_with("data:") {
                s.last_frame = "[uploaded image]".to_string();
            }
        }
        Ok(Some(StoryboardPlan {
            shots: shot_plans,
            fps: p.fps,
            transition: p.transition.clone(),
            transition_sec: p.transition_sec as f64,
            audio_loudnorm: p.audio_loudnorm,
            continue_shots: p.continue_shots,
            video_encode: p.video_encode_options(),
            resolved_params: serde_json::to_value(&sanitized)?,
        }))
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

        let vvae_is_sol = vvae_name.to_ascii_lowercase().contains("sol");
        let vvae_is_int8 = vvae_name.to_ascii_lowercase().contains("int8");
        let vvae_title = if vvae_is_sol {
            "Sol-H3-VAE (24L)"
        } else {
            "ViT3D Video VAE (36L)"
        };
        let vvae_prec = match (vvae_is_sol, vvae_is_int8) {
            (true, true) => "W8A8 INT8 ConvRot256 Windowed",
            (true, false) => "BF16 24-Layer Windowed",
            (false, true) => "W8A8 INT8 ConvRot256 Tiled",
            (false, false) => "BF16 36-Layer ViT3D",
        };
        let upscaler_name = self
            .upscaler_path
            .as_ref()
            .map(|p| file_basename(&p.to_string_lossy()));

        let mut nodes = vec![
                json!({
                    "id": "prompt",
                    "stage": "started",
                    "title": "Prompt",
                    "subtitle": "MiniMax H3 BPE",
                    "kind": "input",
                    "precision": "UTF-8 / BPE",
                    "details": {
                        "Modality": "Joint Video (24 fps) + Stereo Audio (32 kHz)",
                        "Guidance": "Guidance-Distilled (No CFG needed)"
                    }
                }),
                json!({
                    "id": "text_encoder",
                    "stage": "text_encode",
                    "title": "Qwen3-VL-32B",
                    "subtitle": te_name,
                    "kind": "encoder",
                    "precision": "NVFP4-AWQ Streaming (~1.2 GB)",
                    "details": {
                        "Weights": te_name,
                        "Streaming": "2-Slot Ping-Pong Async H2D",
                        "Output": "Layer 50 Hidden States [L, 5120]"
                    }
                }),
                json!({
                    "id": "dit",
                    "stage": "denoise",
                    "title": "MiniMax H3 DiT (50L)",
                    "subtitle": dit_name,
                    "kind": "diffusion",
                    "precision": "W8A8 INT8 ConvRot256",
                    "items": lora_items,
                    "details": {
                        "Weights": dit_name,
                        "Residency": "Hybrid Partial Residency + Pure-DMA Ping-Pong Streaming",
                        "Attention": prec.attention,
                        "Schedule": "Dual-Stream Shifted Flow (Video 12.0 / Audio 3.0) + res_multistep"
                    }
                }),
        ];
        if let Some(ref up_name) = upscaler_name {
            nodes.push(json!({
                "id": "latent_upscaler",
                "stage": "latent_upscale",
                "title": "3D Latent Upscaler",
                "subtitle": up_name,
                "kind": "processor",
                "precision": "BF16 3D Conv + Pass-2 Refine",
                "details": {
                    "Weights": up_name,
                    "Mode": "Optional 1.0–2.0× spatial latent upscale + SplitSigmas Pass-2"
                }
            }));
        }
        nodes.extend([
                json!({
                    "id": "video_vae",
                    "stage": "vae_decode",
                    "title": vvae_title,
                    "subtitle": vvae_name,
                    "kind": "decoder",
                    "precision": vvae_prec,
                    "details": {
                        "Weights": vvae_name,
                        "Decode": if vvae_is_sol {
                            "Full-Clip Windowed Attention (No Spatial Tiling)"
                        } else {
                            "Temporal Chunking + 256px Spatial Tiling"
                        }
                    }
                }),
                json!({
                    "id": "audio_vae",
                    "stage": "audio_decode",
                    "title": "BigVGAN Audio VAE",
                    "subtitle": avae_name,
                    "kind": "decoder",
                    "precision": "FP32 32 kHz Stereo",
                    "details": {
                        "Weights": avae_name,
                        "Sample Rate": "32 kHz Stereo (800 samples/latent)"
                    }
                }),
                json!({
                    "id": "output",
                    "stage": "image_encode",
                    "title": "MP4 Muxer",
                    "subtitle": out_sub,
                    "kind": "output",
                    "precision": "HEVC / H.264 yuv420p + AAC 192k"
                }),
        ]);
        let mut edges = vec![
            json!({ "from": "prompt", "to": "text_encoder", "label": "token_ids" }),
            json!({ "from": "text_encoder", "to": "dit", "label": "hidden [L, 5120]" }),
        ];
        if upscaler_name.is_some() {
            edges.push(json!({ "from": "dit", "to": "latent_upscaler", "label": "video latent" }));
            edges.push(json!({ "from": "latent_upscaler", "to": "video_vae", "label": "upscaled [24, T, H'/16, W'/16]" }));
        } else {
            edges.push(json!({ "from": "dit", "to": "video_vae", "label": "video [24, T, H/16, W/16]" }));
        }
        edges.extend([
            json!({ "from": "dit", "to": "audio_vae", "label": "audio [32, 2, T_a]" }),
            json!({ "from": "video_vae", "to": "output", "label": "RGB8 24fps" }),
            json!({ "from": "audio_vae", "to": "output", "label": "PCM 32kHz" }),
        ]);

        json!({
            "nodes": nodes,
            "edges": edges
        })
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
        let mut p = MiniMaxH3T2VParams::parse_and_validate(params_val)?;
        if p.shots.len() == 1 {
            let only = p.shots[0].clone();
            p.prompt = only.prompt;
            if let Some(d) = only.duration_sec {
                p.duration_sec = Some(d);
            }
            if let Some(f) = only.frames {
                p.frames = Some(f);
            }
            if only.seed.is_some() {
                p.seed = only.seed;
            }
            if !only.first_frame.trim().is_empty() {
                p.first_frame = only.first_frame;
            }
            if !only.last_frame.trim().is_empty() {
                p.last_frame = only.last_frame;
            }
        }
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

        // Compute exact Pass-2 internal grid dims matching C++ T2VRecipe::generate.
        let uf = p.upscale_factor.clamp(1.0, 2.0);
        let (gen_p2_w, gen_p2_h, need_p2_kf) = if uf > 1.01 {
            let fw = (((gen_base_w as f32) * uf / 32.0).ceil() as i32 * 32).max(32);
            let fh = (((gen_base_h as f32) * uf / 32.0).ceil() as i32 * 32).max(32);
            let do_p2 = (fw != gen_base_w || fh != gen_base_h) && p.upscale_refine && p.steps >= 2;
            (fw, fh, do_p2)
        } else {
            (gen_base_w, gen_base_h, false)
        };

        let mut num_kf_images = 0usize;
        let mut first_frame_rgb8 = Vec::new();
        let mut first_frame_p2_rgb8 = Vec::new();
        let mut last_frame_rgb8 = Vec::new();
        let mut last_frame_p2_rgb8 = Vec::new();
        let mut resolved_meta_params = p.clone();

        if !p.first_frame.trim().is_empty() {
            let loaded = decode_image_spec(
                &p.first_frame,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            // ComfyUI MiniMaxH3ImageToVideo: first_frame is stretched ("disabled" crop)
            // to canvas as geometry anchor.
            first_frame_rgb8 = resize_to_rgb8(&loaded.img, gen_base_w, gen_base_h);
            if need_p2_kf {
                first_frame_p2_rgb8 = resize_to_rgb8(&loaded.img, gen_p2_w, gen_p2_h);
            }
            resolved_meta_params.first_frame = loaded.summary;
            num_kf_images += 1;
        }
        if !p.last_frame.trim().is_empty() {
            let loaded = decode_image_spec(
                &p.last_frame,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            // ComfyUI MiniMaxH3ImageToVideo: last_frame uses aspect-preserving cover crop ("center").
            last_frame_rgb8 = resize_cover_to_rgb8(&loaded.img, gen_base_w, gen_base_h);
            if need_p2_kf {
                last_frame_p2_rgb8 = resize_cover_to_rgb8(&loaded.img, gen_p2_w, gen_p2_h);
            }
            resolved_meta_params.last_frame = loaded.summary;
            num_kf_images += 1;
        }

        let token_ids = self.tokenizer.encode_fl2va(&p.prompt, num_kf_images);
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
            first_frame_rgb8,
            first_frame_p2_rgb8,
            last_frame_rgb8,
            last_frame_p2_rgb8,
            ref_blocks: Vec::new(),
            guides: Vec::new(),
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
            resolved_params: serde_json::to_value(&resolved_meta_params)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::RecipeRegistry;

    #[test]
    fn validates_minimax_h3_t2v_params_and_schema() {
        let valid = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "A golden retriever running on a sunny beach with waves crashing",
            "width": 832,
            "height": 480,
            "frames": 40,
            "steps": 20
        }))
        .unwrap();
        assert_eq!(valid.resolved_native_frames(), 56); // 40 snaps up to 17*3+5=56

        let by_dur = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "test duration",
            "duration_sec": 5.0,
            "fps": "60"
        }))
        .unwrap();
        assert_eq!(by_dur.resolved_native_frames(), 124); // round(5*24)=120 -> 17*7+5=124
        assert_eq!(by_dur.fps, 60);

        let exact = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "test",
            "frames": 39,
            "fps": 30
        }))
        .unwrap();
        assert_eq!(exact.resolved_native_frames(), 39);
        assert_eq!(exact.fps, 30);

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "bad fps",
            "fps": 48
        }))
        .is_err());

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "exact 720p",
            "width": 1280,
            "height": 720
        }))
        .is_ok());
        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "exact 1080p",
            "width": 1920,
            "height": 1080
        }))
        .is_ok());
        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "odd width rejected",
            "width": 853,
            "height": 480
        }))
        .is_err());
        assert_eq!(compute_final_target_dims(854, 480, 1.5), (1280, 720));
        assert_eq!(compute_final_target_dims(1280, 720, 1.5), (1920, 1080));
        assert_eq!(compute_final_target_dims(1280, 720, 1.0), (1280, 720));

        let sb = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "shots": [
                { "prompt": "Shot 1 wide shrine view", "duration_sec": 5.0, "seed": 11 },
                { "prompt": "Shot 2 tea pouring" }
            ],
            "width": 832,
            "height": 480,
            "duration_sec": 3.0,
            "transition": "fade",
            "transition_sec": 0.35
        }))
        .unwrap();
        assert_eq!(sb.shots.len(), 2);
        assert_eq!(sb.shots[0].frames, Some(124));
        assert_eq!(sb.shots[1].frames, None);

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "shots": [{ "prompt": "ok" }, { "prompt": "   " }]
        }))
        .is_err());

        let up_skip = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "skip upscale",
            "upscale_factor": 0.5
        }))
        .unwrap();
        assert!((up_skip.upscale_factor - 0.5).abs() < 1e-6);

        let up = MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "upscale test",
            "sampler": "res_multistep",
            "upscale_factor": 1.5,
            "upscale_refine": true,
            "upscale_refine_ratio": 0.5,
            "video_container": "mkv",
            "video_encoder": "hevc_nvenc",
            "ffmpeg_args": "-cq 16 -preset p7"
        }))
        .unwrap();
        assert_eq!(up.sampler, "res_multistep");
        assert!((up.upscale_factor - 1.5).abs() < 1e-6);
        assert!(up.upscale_refine);
        assert_eq!(up.video_container, "mkv");
        assert_eq!(up.video_encoder, "hevc_nvenc");

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "bad container",
            "video_container": "avi"
        }))
        .is_err());

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "bad ffmpeg args",
            "ffmpeg_args": "-i /etc/passwd"
        }))
        .is_err());

        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "bad sampler",
            "sampler": "ddim"
        }))
        .is_err());
        assert!(MiniMaxH3T2VParams::parse_and_validate(&json!({
            "prompt": "bad upscale",
            "upscale_factor": 2.5
        }))
        .is_err());

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.ids().contains(&"minimax_h3/t2v"));
    }
}
