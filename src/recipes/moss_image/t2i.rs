use crate::ffi::moss_image::{
    ffi as moss_ffi, ProgressEvent, ProgressSink, SendMossImageHandle,
};
use crate::recipes::{
    arch_precision_labels, parse_residency_i32, FieldSpec, GenerateContext, GeneratedImage,
    GeneratedOutput, LoadedRecipe, ModelFieldSpec, RecipeDescriptorJson, RegisteredRecipe,
    ResolutionPreset, SelectOption,
};
use crate::request::{resolve_model_path, scan_models_dir, LoadRecipeRequest};
use crate::tokenizer::Qwen35Tokenizer;

use anyhow::{anyhow, bail, Result};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const DEFAULT_NEGATIVE_PROMPT: &str =
    "nsfw, worst quality, bad anatomy, watermark, jpeg artifact";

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
struct MossImageT2IModels {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    vae: String,
    #[serde(default)]
    loras: Vec<LoraEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MossImageT2IParams {
    #[serde(default)]
    prompt: String,
    #[serde(default = "default_negative_prompt")]
    negative_prompt: String,
    #[serde(default = "default_width")]
    width: i32,
    #[serde(default = "default_height")]
    height: i32,
    #[serde(default = "default_steps")]
    steps: i32,
    #[serde(default = "default_cfg_scale")]
    cfg_scale: f32,
    #[serde(default = "default_shift")]
    shift: f32,
    #[serde(default = "default_sampler")]
    sampler: String,
    #[serde(default = "default_slg_layer")]
    slg_layer: i32,
    #[serde(default = "default_slg_start_percent")]
    slg_start_percent: f32,
    #[serde(default = "default_slg_end_percent")]
    slg_end_percent: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default = "default_vae_tile_size")]
    vae_tile_size: i32,
    #[serde(default = "default_vae_tile_overlap")]
    vae_tile_overlap: i32,
    #[serde(default = "default_true")]
    use_cuda_graph: bool,
    #[serde(default = "default_image_format")]
    image_format: String,
    #[serde(default = "default_png_compress")]
    png_compress: u8,
    #[serde(default = "default_jpeg_quality")]
    jpeg_quality: u8,
}

fn default_negative_prompt() -> String {
    DEFAULT_NEGATIVE_PROMPT.to_string()
}
fn default_width() -> i32 {
    1024
}
fn default_height() -> i32 {
    1024
}
fn default_steps() -> i32 {
    25
}
fn default_cfg_scale() -> f32 {
    2.5
}
fn default_shift() -> f32 {
    5.0
}
fn default_sampler() -> String {
    "er_sde".to_string()
}
fn default_slg_layer() -> i32 {
    -1
}
fn default_slg_start_percent() -> f32 {
    0.0
}
fn default_slg_end_percent() -> f32 {
    0.5
}
fn default_vae_tile_size() -> i32 {
    128
}
fn default_vae_tile_overlap() -> i32 {
    16
}
fn default_true() -> bool {
    true
}
fn default_image_format() -> String {
    "png".to_string()
}
fn default_png_compress() -> u8 {
    1
}
fn default_jpeg_quality() -> u8 {
    95
}

impl Default for MossImageT2IParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            negative_prompt: default_negative_prompt(),
            width: 1024,
            height: 1024,
            steps: 25,
            cfg_scale: 2.5,
            shift: 5.0,
            sampler: "er_sde".to_string(),
            slg_layer: -1,
            slg_start_percent: 0.0,
            slg_end_percent: 0.5,
            seed: None,
            vae_tile_size: 128,
            vae_tile_overlap: 16,
            use_cuda_graph: true,
            image_format: "png".to_string(),
            png_compress: 1,
            jpeg_quality: 95,
        }
    }
}

impl MossImageT2IParams {
    fn parse_and_validate(v: &Value) -> Result<Self> {
        let mut p: Self = serde_json::from_value(v.clone())
            .map_err(|e| anyhow!("Invalid moss_image/t2i request params: {e}"))?;
        if p.prompt.trim().is_empty() {
            bail!("'prompt' must be a non-empty string.");
        }
        if p.width <= 0 || p.height <= 0 || (p.width % 16) != 0 || (p.height % 16) != 0 {
            bail!("'width' and 'height' must be positive multiples of 16.");
        }
        if p.steps <= 0 {
            bail!("'steps' must be > 0.");
        }
        if !p.cfg_scale.is_finite() || p.cfg_scale < 1.0 {
            bail!("'cfg_scale' must be a finite number >= 1.0.");
        }
        if !p.shift.is_finite() || p.shift <= 0.0 {
            bail!("'shift' must be a finite positive number.");
        }
        p.sampler = match p.sampler.to_ascii_lowercase().as_str() {
            "er_sde" | "ersde" => "er_sde".to_string(),
            "euler" => "euler".to_string(),
            _ => bail!("'sampler' must be one of: er_sde, euler."),
        };
        if p.slg_layer < -1 || p.slg_layer >= 42 {
            bail!("'slg_layer' must be -1 (disabled) or in 0..41.");
        }
        if !p.slg_start_percent.is_finite()
            || !p.slg_end_percent.is_finite()
            || p.slg_start_percent < 0.0
            || p.slg_end_percent > 1.0
            || p.slg_start_percent > p.slg_end_percent
        {
            bail!("'slg_start_percent' / 'slg_end_percent' must satisfy 0.0 <= start <= end <= 1.0.");
        }
        if p.vae_tile_size <= 0 || p.vae_tile_overlap < 0 || p.vae_tile_overlap >= p.vae_tile_size {
            bail!("Invalid 'vae_tile_size' / 'vae_tile_overlap'.");
        }
        p.image_format = match p.image_format.to_ascii_lowercase().as_str() {
            "png" => "png".to_string(),
            "jpeg" | "jpg" => "jpeg".to_string(),
            "webp" => "webp".to_string(),
            _ => bail!("'image_format' must be one of: png, jpeg, webp."),
        };
        Ok(p)
    }

    fn sampler_code(&self) -> i32 {
        match self.sampler.as_str() {
            "euler" => 1,
            _ => 0,
        }
    }
}

fn file_basename(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string())
}

pub struct MossImageT2IRegistered;

impl MossImageT2IRegistered {
    fn default_models(models_dir: &Path) -> MossImageT2IModels {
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
        MossImageT2IModels {
            text_encoder: pick(
                "text_encoders",
                &[
                    "qwen3.5_9b_w4a8_gptq.safetensors",
                    "qwen3.5_9b_int8_convrot.safetensors",
                ],
            ),
            dit: pick(
                "diffusion_models",
                &[
                    "moss_image_sft_int8_convrot.safetensors",
                    "moss_image_base_int8_convrot.safetensors",
                ],
            ),
            vae: pick(
                "vae",
                &[
                    "flux2_vae_full.safetensors",
                    "flux2-vae.safetensors",
                    "flux2-vae_small.safetensors",
                ],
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
                placeholder: Some("Describe subject, scene, typography, and lighting..."),
                description: Some("Supports long bilingual English/Chinese prompts and signage"),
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
                key: "negative_prompt",
                label: "Negative Prompt",
                group: "primary",
                widget: "textarea",
                default: json!(DEFAULT_NEGATIVE_PROMPT),
                required: false,
                placeholder: Some("Optional; active when CFG > 1.0"),
                description: Some("Used by the unconditional branch when CFG > 1.0"),
                rows: Some(2),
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
                default: json!({ "width": 1024, "height": 1024 }),
                required: true,
                placeholder: None,
                description: None,
                rows: None,
                min: Some(512.0),
                max: Some(4096.0),
                step: Some(16.0),
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: Some(vec![
                    ResolutionPreset { label: "1K", tag: "1:1", width: 1024, height: 1024 },
                    ResolutionPreset { label: "Wide", tag: "16:9", width: 1344, height: 768 },
                    ResolutionPreset { label: "Portrait", tag: "3:4", width: 1056, height: 1408 },
                    ResolutionPreset { label: "2MP", tag: "1:1", width: 1440, height: 1440 },
                    ResolutionPreset { label: "FHD", tag: "16:9", width: 1920, height: 1088 },
                    ResolutionPreset { label: "4MP", tag: "1:1", width: 2048, height: 2048 },
                ]),
            },
            FieldSpec {
                key: "steps",
                label: "Steps",
                group: "sampling",
                widget: "integer",
                default: json!(25),
                required: false,
                placeholder: None,
                description: Some("25 steps for ER-SDE; 50 steps for deterministic Euler"),
                rows: None,
                min: Some(1.0),
                max: Some(100.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "cfg_scale",
                label: "CFG",
                group: "sampling",
                widget: "number",
                default: json!(2.5),
                required: false,
                placeholder: None,
                description: Some("2.5 for ER-SDE, 3.0 for Euler; 1.0 disables CFG"),
                rows: None,
                min: Some(1.0),
                max: Some(12.0),
                step: Some(0.1),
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
                default: json!("er_sde"),
                required: false,
                placeholder: None,
                description: Some("ER-SDE for fast 25-step sampling; Euler for deterministic ODE"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "er_sde", label: "ER-SDE-Solver-3" },
                    SelectOption { value: "euler", label: "Euler" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "shift",
                label: "Shift",
                group: "sampling",
                widget: "number",
                default: json!(5.0),
                required: false,
                placeholder: None,
                description: Some("DiscreteFlow shift factor (default 5.0)"),
                rows: None,
                min: Some(0.5),
                max: Some(16.0),
                step: Some(0.5),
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
                key: "slg_layer",
                label: "SLG Layer",
                group: "advanced",
                widget: "integer",
                default: json!(-1),
                required: false,
                placeholder: None,
                description: Some("Skip-layer guidance index (-1 = off, 22 = official)"),
                rows: None,
                min: Some(-1.0),
                max: Some(41.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "slg_start_percent",
                label: "SLG Start",
                group: "advanced",
                widget: "number",
                default: json!(0.0),
                required: false,
                placeholder: None,
                description: None,
                rows: None,
                min: Some(0.0),
                max: Some(1.0),
                step: Some(0.05),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "slg_end_percent",
                label: "SLG End",
                group: "advanced",
                widget: "number",
                default: json!(0.5),
                required: false,
                placeholder: None,
                description: None,
                rows: None,
                min: Some(0.0),
                max: Some(1.0),
                step: Some(0.05),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "image_format",
                label: "Output Format",
                group: "advanced",
                widget: "select",
                default: json!("png"),
                required: false,
                placeholder: None,
                description: None,
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption { value: "png", label: "PNG (Lossless)" },
                    SelectOption { value: "jpeg", label: "JPEG (95%)" },
                    SelectOption { value: "webp", label: "WebP (Lossless)" },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "vae_tile_size",
                label: "VAE Tile Size",
                group: "advanced",
                widget: "integer",
                default: json!(128),
                required: false,
                placeholder: None,
                description: Some("FLUX.2 VAE tile size (128 = single tile at 1024px)"),
                rows: None,
                min: Some(16.0),
                max: Some(256.0),
                step: Some(8.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "vae_tile_overlap",
                label: "VAE Tile Overlap",
                group: "advanced",
                widget: "integer",
                default: json!(16),
                required: false,
                placeholder: None,
                description: None,
                rows: None,
                min: Some(0.0),
                max: Some(64.0),
                step: Some(2.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "use_cuda_graph",
                label: "CUDA Graph",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some("Reuse static cond/uncond CUDA Graphs across denoise steps"),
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

impl RegisteredRecipe for MossImageT2IRegistered {
    fn id(&self) -> &'static str {
        "moss_image/t2i"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::default_models(models_dir);
        let default_models_val = serde_json::to_value(&default_models).unwrap_or_else(|_| json!({}));
        let default_params_val =
            serde_json::to_value(MossImageT2IParams::default()).unwrap_or_else(|_| json!({}));

        RecipeDescriptorJson {
            id: self.id(),
            family: "moss_image",
            label: "MOSS-Image · Text-to-Image",
            description: "Qwen3.5-9B (W4A8-ConvRot) + MOSS-Image 5B DiT (INT8-ConvRot + SiTU) + FLUX.2 Tiled VAE.",
            residency_options: vec!["dit_resident", "all_resident", "stage_partitioned"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "Text Encoder (Qwen3.5-9B W4A8)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "Diffusion Backbone (MOSS-Image INT8 ConvRot)",
                    kind: "model_file",
                    category: "diffusion_models",
                    required: true,
                },
                ModelFieldSpec {
                    key: "vae",
                    label: "VAE Decoder (FLUX.2 VAE)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "loras",
                    label: "LoRAs (ConvRot256 Load-Time Merge)",
                    kind: "lora_list",
                    category: "loras",
                    required: false,
                },
            ],
            request_schema: Self::request_schema(),
            default_load: LoadRecipeRequest {
                recipe: self.id().to_string(),
                residency: "dit_resident".to_string(),
                models: default_models_val,
                devices: None,
                parallel: None,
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
        let residency_code = parse_residency_i32(&req.residency)?;
        let mut models: MossImageT2IModels = if req.models.is_null() {
            MossImageT2IModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid moss_image/t2i models config: {e}"))?
        };
        let defaults = Self::default_models(models_dir);
        if models.text_encoder.trim().is_empty() {
            models.text_encoder = defaults.text_encoder;
        }
        if models.dit.trim().is_empty() {
            models.dit = defaults.dit;
        }
        if models.vae.trim().is_empty() {
            models.vae = defaults.vae;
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
        let vae_path =
            resolve_model_path(models_dir, "vae", &models.vae, allow_absolute_paths)?;

        let mut ffi_loras = Vec::with_capacity(models.loras.len());
        let mut resolved_loras = Vec::with_capacity(models.loras.len());
        for l in &models.loras {
            if l.path.trim().is_empty() {
                continue;
            }
            let lp = resolve_model_path(models_dir, "loras", &l.path, allow_absolute_paths)?;
            ffi_loras.push(moss_ffi::LoraSpecFfi {
                path: lp.to_string_lossy().into_owned(),
                strength: l.strength,
            });
            resolved_loras.push((lp, l.strength));
        }

        let tokenizer = Qwen35Tokenizer::from_embedded()?;
        let handle = moss_ffi::create_moss_image_t2i(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vae_path.to_string_lossy(),
            &ffi_loras,
            residency_code,
        )
        .map_err(|e| anyhow!("load moss_image/t2i failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(MossImageT2ILoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            vae_path,
            resolved_loras,
            tokenizer,
            handle: Mutex::new(SendMossImageHandle(handle)),
        }))
    }
}

struct MossImageT2ILoaded {
    device_arch: i32,
    residency: String,
    startup_load_ms: f64,
    models: MossImageT2IModels,
    te_path: PathBuf,
    dit_path: PathBuf,
    vae_path: PathBuf,
    resolved_loras: Vec<(PathBuf, f32)>,
    tokenizer: Qwen35Tokenizer,
    handle: Mutex<SendMossImageHandle>,
}

impl LoadedRecipe for MossImageT2ILoaded {
    fn id(&self) -> &'static str {
        "moss_image/t2i"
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
        let _ = MossImageT2IParams::parse_and_validate(params)?;
        Ok(())
    }

    fn text_encoder_info(&self) -> Option<(&'static str, String, bool)> {
        Some((
            "qwen35",
            self.models.text_encoder.clone(),
            self.residency == "all_resident",
        ))
    }

    fn generate_text(
        &self,
        req: &crate::ffi::core::ffi::LlmGenerateReqFfi,
        sink: crate::ffi::core::LlmTokenSink,
    ) -> Result<Option<crate::ffi::core::ffi::LlmGenerateOutFfi>> {
        let mut guard = self
            .handle
            .lock()
            .map_err(|_| anyhow!("GPU handle mutex poisoned"))?;
        let mut llm_sink = crate::ffi::moss_image::LlmSink(sink);
        let out = guard
            .0
            .pin_mut()
            .generate_text(req, &mut llm_sink)
            .map_err(|e| anyhow!("{e}"))?;
        Ok(Some(out))
    }

    fn pipeline_spec(&self, output_dir: Option<&Path>) -> Value {
        let te_name = file_basename(&self.te_path.to_string_lossy());
        let dit_name = file_basename(&self.dit_path.to_string_lossy());
        let vae_name = file_basename(&self.vae_path.to_string_lossy());
        let prec = arch_precision_labels(self.device_arch);
        let out_sub = output_dir
            .and_then(|d| d.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "In-Memory SSE".to_string());
        let out_full = output_dir
            .map(|d| d.display().to_string())
            .unwrap_or_else(|| "Disabled".to_string());
        let te_res = if self.residency == "all_resident" {
            "Resident"
        } else {
            "On-demand Stage"
        };
        let dit_res = if self.residency == "dit_resident" || self.residency == "all_resident" {
            "Resident"
        } else {
            "Stage Partitioned"
        };
        let lora_items: Vec<Value> = self
            .resolved_loras
            .iter()
            .map(|(p, s)| json!({ "name": file_basename(&p.to_string_lossy()), "strength": s }))
            .collect();

        json!({
            "nodes": [
                {
                    "id": "prompt",
                    "stage": "started",
                    "title": "Prompt & Conditioning",
                    "subtitle": "Embedded Qwen3.5 BPE",
                    "kind": "input",
                    "precision": "UTF-8 / BPE (248K vocab)",
                    "details": {
                        "Template": "Qwen3.5 ChatML (enable_thinking=True)",
                        "CFG": "Positive + Negative (+ optional SLG)"
                    }
                },
                {
                    "id": "text_encoder",
                    "stage": "text_encode",
                    "title": "Qwen3.5-9B",
                    "subtitle": te_name,
                    "kind": "encoder",
                    "precision": "Asym W4A8-INT8 ConvRot256",
                    "details": {
                        "Weights": te_name,
                        "Architecture": "24 GatedDeltaNet + 8 GatedAttention (D=256)",
                        "Output": "Final Norm Hidden State (4096d)",
                        "Residency": te_res
                    }
                },
                {
                    "id": "loras",
                    "stage": "prepare_cond",
                    "title": format!("LoRA Stack ({})", lora_items.len()),
                    "subtitle": if lora_items.is_empty() { "No LoRA attached" } else { "ConvRot256 Load-Time Merge" },
                    "kind": "adapter",
                    "precision": "BF16/FP16 -> FP32 Merge -> INT8",
                    "items": lora_items,
                    "details": {
                        "Count": lora_items.len().to_string(),
                        "Merge": "GPU dequant + LoRA merge + ConvRot256 re-quant"
                    }
                },
                {
                    "id": "dit",
                    "stage": "denoise",
                    "title": "MOSS-Image DiT",
                    "subtitle": dit_name,
                    "kind": "diffusion",
                    "precision": "W8A8-INT8 ConvRot256 + CUDA Graph",
                    "details": {
                        "Weights": dit_name,
                        "Attention": prec.attention,
                        "Architecture": "2 TextBlocks + 42 Single-Stream Blocks (3072d, SiTU)",
                        "Samplers": "VP ER-SDE-Solver-3 / Rectified-Flow Euler",
                        "Residency": dit_res
                    }
                },
                {
                    "id": "vae",
                    "stage": "vae_decode",
                    "title": "FLUX.2 VAE",
                    "subtitle": vae_name,
                    "kind": "decoder",
                    "precision": "BF16 Tiled 2D (128ch -> 32ch -> RGB8)",
                    "details": {
                        "Weights": vae_name,
                        "Decode Mode": "BN Denorm + Unpatchify + Tiled Conv Decode",
                        "Residency": dit_res
                    }
                },
                {
                    "id": "output",
                    "stage": "image_encode",
                    "title": "Image Output",
                    "subtitle": out_sub,
                    "kind": "output",
                    "precision": "RGB8 -> PNG / JPEG / WebP",
                    "details": {
                        "Output Dir": out_full,
                        "Metadata": "Embedded PNG iTXt / JPEG COM (mdit Request JSON)"
                    }
                }
            ],
            "edges": [
                { "from": "prompt", "to": "text_encoder", "label": "pos/neg token_ids" },
                { "from": "text_encoder", "to": "dit", "label": "context [L, 4096]" },
                { "from": "loras", "to": "dit", "label": format!("{} merged", self.resolved_loras.len()) },
                { "from": "dit", "to": "vae", "label": "latents [128, H/16, W/16]" },
                { "from": "vae", "to": "output", "label": "RGB8 [H, W, 3]" }
            ]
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
        let mut p = MossImageT2IParams::parse_and_validate(params_val)?;
        let seeds: Vec<u64> = if !ctx.batch_seeds.is_empty() {
            ctx.batch_seeds.clone()
        } else {
            vec![p
                .seed
                .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF)]
        };
        let seed = seeds[0];
        p.seed = Some(seed);

        let pos_token_ids = self.tokenizer.encode_moss_image(&p.prompt);
        let neg_token_ids = if (p.cfg_scale - 1.0).abs() > 1.0e-5 {
            self.tokenizer.encode_moss_image(&p.negative_prompt)
        } else {
            Vec::new()
        };

        let pos_len = pos_token_ids.len();
        let neg_len = neg_token_ids.len();

        let req = moss_ffi::T2IRequestFfi {
            pos_token_ids,
            neg_token_ids,
            width: p.width,
            height: p.height,
            steps: p.steps,
            cfg_scale: p.cfg_scale,
            shift: p.shift,
            sampler: p.sampler_code(),
            slg_layer: p.slg_layer,
            slg_start_percent: p.slg_start_percent,
            slg_end_percent: p.slg_end_percent,
            seed,
            seeds,
            vae_tile_size: p.vae_tile_size,
            vae_tile_overlap: p.vae_tile_overlap,
            use_cuda_graph: p.use_cuda_graph,
        };

        let mut guard = self
            .handle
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
                "width": p.width,
                "height": p.height,
                "steps": p.steps,
                "cfg_scale": p.cfg_scale,
                "sampler": p.sampler,
                "seed": seed,
                "pos_tokens": pos_len,
                "neg_tokens": neg_len,
            }),
        );

        let req_id_owned = request_id.to_string();
        let emit_cb = Arc::clone(&emit);
        let mut sink = ProgressSink::new(Arc::clone(&cancel), move |ev: ProgressEvent| {
            emit_cb(
                "progress",
                json!({
                    "request_id": req_id_owned,
                    "stage": ev.stage,
                    "step": ev.step,
                    "total_steps": ev.total_steps,
                    "step_ms": ev.step_ms,
                    "elapsed_ms": ev.elapsed_ms,
                    "progress": ev.progress,
                    "image_index": ev.image_index,
                    "batch_size": ev.batch_size,
                }),
            );
        });

        let out = guard
            .0
            .pin_mut()
            .generate(&req, &mut sink)
            .map_err(|e| anyhow!("{e}"))?;

        let mut raw_images = sink.take_images();
        raw_images.sort_by_key(|(idx, _, _)| *idx);
        let images = raw_images
            .into_iter()
            .map(|(_, s, rgb_u8)| GeneratedImage { seed: s, rgb_u8 })
            .collect();

        let timings = json!({
            "load_text_ms": out.timings.load_text_ms,
            "encode_text_ms": out.timings.encode_text_ms,
            "load_dit_ms": out.timings.load_dit_ms,
            "prepare_cond_ms": out.timings.prepare_cond_ms,
            "graph_capture_ms": out.timings.graph_capture_ms,
            "denoise_ms": out.timings.denoise_ms,
            "load_vae_ms": out.timings.load_vae_ms,
            "vae_decode_ms": out.timings.vae_decode_ms,
            "total_ms": out.timings.total_ms,
        });

        Ok(GeneratedOutput {
            width: out.width,
            height: out.height,
            image_format: p.image_format.clone(),
            png_compress: p.png_compress,
            jpeg_quality: p.jpeg_quality,
            images,
            videos: Vec::new(),
            timings,
            resolved_params: serde_json::to_value(&p)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipes::RecipeRegistry;

    #[test]
    fn validates_moss_image_t2i_params_and_schema() {
        let valid = MossImageT2IParams::parse_and_validate(&json!({
            "prompt": "Marquee spelling \"MOSS\"",
            "width": 1024,
            "height": 1024,
            "steps": 25,
            "cfg_scale": 2.5,
            "sampler": "ER_SDE",
            "slg_layer": 22,
            "image_format": "JPG"
        }))
        .expect("valid params");
        assert_eq!(valid.image_format, "jpeg");
        assert_eq!(valid.sampler, "er_sde");
        assert_eq!(valid.sampler_code(), 0);
        assert_eq!(valid.slg_layer, 22);

        let euler = MossImageT2IParams::parse_and_validate(&json!({
            "prompt": "ok",
            "sampler": "euler"
        }))
        .expect("valid euler");
        assert_eq!(euler.sampler_code(), 1);

        assert!(MossImageT2IParams::parse_and_validate(&json!({ "prompt": "   " })).is_err());
        assert!(
            MossImageT2IParams::parse_and_validate(&json!({ "prompt": "ok", "width": 1000, "height": 1000 })).is_err()
        );
        assert!(MossImageT2IParams::parse_and_validate(&json!({ "prompt": "ok", "cfg_scale": 0.5 })).is_err());
        assert!(MossImageT2IParams::parse_and_validate(&json!({ "prompt": "ok", "sampler": "ddim" })).is_err());
        assert!(MossImageT2IParams::parse_and_validate(&json!({ "prompt": "ok", "slg_layer": 42 })).is_err());

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.ids().contains(&"moss_image/t2i"));
        let desc = reg
            .get("moss_image/t2i")
            .unwrap()
            .descriptor(Path::new("models"));
        assert_eq!(desc.model_schema.len(), 4);
        assert!(desc.model_schema.iter().any(|m| m.key == "loras" && m.kind == "lora_list"));
        assert!(!desc.request_schema.is_empty());
    }
}
