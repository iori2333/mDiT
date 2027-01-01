use crate::ffi::flux3_klein::{
    ffi as flux3_ffi, ProgressEvent, ProgressSink, SendFlux3KleinI2IHandle,
};
use crate::image_input::{decode_image_spec, resize_by_megapixels_rgb8, resize_to_rgb8};
use crate::recipes::{
    arch_precision_labels, parse_residency_i32, FieldSpec, GenerateContext, GeneratedImage,
    GeneratedOutput, LoadedRecipe, ModelFieldSpec, RecipeDescriptorJson, RegisteredRecipe,
    ResolutionPreset, SelectOption,
};
use crate::request::{resolve_model_path, scan_models_dir, LoadRecipeRequest};
use crate::tokenizer::Krea2Tokenizer;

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
struct Flux3KleinI2IModels {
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
struct Flux3KleinI2IParams {
    #[serde(default)]
    reference_images: Vec<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default = "default_width")]
    width: i32,
    #[serde(default = "default_height")]
    height: i32,
    #[serde(default = "default_steps")]
    steps: i32,
    #[serde(default = "default_alpha")]
    alpha: f32,
    #[serde(default = "default_denoise")]
    denoise: f32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default = "default_ref_megapixels")]
    ref_megapixels: f32,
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

fn default_width() -> i32 {
    1024
}
fn default_height() -> i32 {
    1024
}
fn default_steps() -> i32 {
    16
}
fn default_alpha() -> f32 {
    16.0
}
fn default_denoise() -> f32 {
    1.0
}
fn default_ref_megapixels() -> f32 {
    1.0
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

impl Default for Flux3KleinI2IParams {
    fn default() -> Self {
        Self {
            reference_images: Vec::new(),
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 16,
            alpha: 16.0,
            denoise: 1.0,
            seed: None,
            ref_megapixels: 1.0,
            vae_tile_size: 128,
            vae_tile_overlap: 16,
            use_cuda_graph: true,
            image_format: "png".to_string(),
            png_compress: 1,
            jpeg_quality: 95,
        }
    }
}

impl Flux3KleinI2IParams {
    fn parse_and_validate(v: &Value) -> Result<Self> {
        let mut p: Self = serde_json::from_value(v.clone())
            .map_err(|e| anyhow!("Invalid flux3_klein/i2i request params: {e}"))?;
        p.reference_images.retain(|s| !s.trim().is_empty());
        if p.reference_images.is_empty() {
            bail!("'reference_images' requires at least 1 reference image.");
        }
        if p.reference_images.len() > 10 {
            bail!("'reference_images' supports at most 10 reference images.");
        }
        if p.prompt.trim().is_empty() {
            bail!("'prompt' must be a non-empty string.");
        }
        if p.width < 0 || p.height < 0 || (p.width % 16) != 0 || (p.height % 16) != 0 {
            bail!("'width' and 'height' must be 0 (auto) or positive multiples of 16.");
        }
        if (p.width == 0) != (p.height == 0) {
            bail!("'width' and 'height' must both be 0 (auto) or both be positive.");
        }
        if p.steps <= 0 {
            bail!("'steps' must be > 0.");
        }
        if !p.alpha.is_finite() || p.alpha <= 0.0 {
            bail!("'alpha' must be a finite positive number.");
        }
        if !p.denoise.is_finite() || p.denoise <= 0.0 || p.denoise > 1.0 {
            bail!("'denoise' must be in (0.0, 1.0].");
        }
        if !p.ref_megapixels.is_finite() || p.ref_megapixels < 0.0 || p.ref_megapixels > 16.0 {
            bail!("'ref_megapixels' must be in [0.0, 16.0].");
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
}

fn file_basename(p: &str) -> String {
    Path::new(p)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string())
}

pub struct Flux3KleinI2IRegistered;

impl Flux3KleinI2IRegistered {
    fn default_models(models_dir: &Path) -> Flux3KleinI2IModels {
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
        Flux3KleinI2IModels {
            text_encoder: pick("text_encoders", &["qwen3vl_4b_fp8_scaled.safetensors"]),
            dit: pick(
                "diffusion_models",
                &[
                    "flux3_image_klein_nvfp4.safetensors",
                    "flux3-image-klein-nvfp4.safetensors",
                ],
            ),
            vae: pick(
                "vae",
                &["flux2_vae_full.safetensors", "flux2-vae.safetensors"],
            ),
            loras: Vec::new(),
        }
    }

    fn request_schema() -> Vec<FieldSpec> {
        vec![
            FieldSpec {
                key: "reference_images",
                label: "Reference Images",
                group: "primary",
                widget: "image_list",
                default: json!([]),
                required: true,
                placeholder: Some("Drop or click to add 1–10 reference images (<ref_image_0>, ...)"),
                description: Some("Encoded via FLUX.2 VAE into native image_cond stream"),
                rows: None,
                min: Some(1.0),
                max: Some(10.0),
                step: None,
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: None,
            },
            FieldSpec {
                key: "prompt",
                label: "Prompt",
                group: "primary",
                widget: "textarea",
                default: json!(""),
                required: true,
                placeholder: Some("In <ref_image_0>, change the lighting to golden sunset..."),
                description: Some("Native multi-reference editing (CFG-free distilled flow)"),
                rows: Some(4),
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
                min: Some(256.0),
                max: Some(4096.0),
                step: Some(16.0),
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: Some(vec![
                    ResolutionPreset { label: "1K", tag: "1:1", width: 1024, height: 1024 },
                    ResolutionPreset { label: "Wide", tag: "16:9", width: 1344, height: 768 },
                    ResolutionPreset { label: "Tall", tag: "9:16", width: 768, height: 1344 },
                    ResolutionPreset { label: "2MP", tag: "1:1", width: 1440, height: 1440 },
                    ResolutionPreset { label: "2K", tag: "16:9", width: 2560, height: 1440 },
                ]),
            },
            FieldSpec {
                key: "steps",
                label: "Steps",
                group: "sampling",
                widget: "integer",
                default: json!(16),
                required: false,
                placeholder: None,
                description: Some("16 steps recommended for distilled flow matching"),
                rows: None,
                min: Some(1.0),
                max: Some(50.0),
                step: Some(1.0),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "alpha",
                label: "Alpha",
                group: "sampling",
                widget: "number",
                default: json!(16.0),
                required: false,
                placeholder: None,
                description: Some("Timestep shift parameter mu = ln(alpha)"),
                rows: None,
                min: Some(0.5),
                max: Some(64.0),
                step: Some(0.5),
                options: None,
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "denoise",
                label: "Denoise",
                group: "sampling",
                widget: "number",
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("1.0 for native reference edit; < 1.0 blends SDEdit init"),
                rows: None,
                min: Some(0.05),
                max: Some(1.0),
                step: Some(0.05),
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
                key: "ref_megapixels",
                label: "Ref Megapixels",
                group: "advanced",
                widget: "number",
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("Aspect-preserving reference scaling target MP (0 = keep native)"),
                rows: None,
                min: Some(0.0),
                max: Some(4.0),
                step: Some(0.25),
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
                description: Some("Reuse a single parameterized CUDA Graph across denoise steps"),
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

impl RegisteredRecipe for Flux3KleinI2IRegistered {
    fn id(&self) -> &'static str {
        "flux3_klein/i2i"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::default_models(models_dir);
        let default_models_val = serde_json::to_value(&default_models).unwrap_or_else(|_| json!({}));
        let default_params_val =
            serde_json::to_value(Flux3KleinI2IParams::default()).unwrap_or_else(|_| json!({}));

        RecipeDescriptorJson {
            id: self.id(),
            family: "flux3_klein",
            label: "FLUX.3 Klein · Image-to-Image / Edit",
            description: "FLUX.2 Full VAE Encoder + Qwen3-VL-4B + FLUX.3 Klein DiT (multi-reference native edit).",
            residency_options: vec!["dit_resident", "all_resident", "stage_partitioned"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "Text Encoder (Qwen3-VL-4B)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "Diffusion Backbone (FLUX.3 Klein DiT)",
                    kind: "model_file",
                    category: "diffusion_models",
                    required: true,
                },
                ModelFieldSpec {
                    key: "vae",
                    label: "VAE Encoder/Decoder (FLUX.2 Full VAE)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "loras",
                    label: "LoRAs (K-loop Fused)",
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
        let mut models: Flux3KleinI2IModels = if req.models.is_null() {
            Flux3KleinI2IModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid flux3_klein/i2i models config: {e}"))?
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
            ffi_loras.push(flux3_ffi::LoraSpecFfi {
                path: lp.to_string_lossy().into_owned(),
                strength: l.strength,
            });
            resolved_loras.push((lp, l.strength));
        }

        let tokenizer = Krea2Tokenizer::from_embedded()?;
        let handle = flux3_ffi::create_flux3_klein_i2i(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vae_path.to_string_lossy(),
            &ffi_loras,
            residency_code,
        )
        .map_err(|e| anyhow!("load flux3_klein/i2i failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(Flux3KleinI2ILoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            vae_path,
            resolved_loras,
            tokenizer,
            handle: Mutex::new(SendFlux3KleinI2IHandle(handle)),
        }))
    }
}

struct Flux3KleinI2ILoaded {
    device_arch: i32,
    residency: String,
    startup_load_ms: f64,
    models: Flux3KleinI2IModels,
    te_path: PathBuf,
    dit_path: PathBuf,
    vae_path: PathBuf,
    resolved_loras: Vec<(PathBuf, f32)>,
    tokenizer: Krea2Tokenizer,
    handle: Mutex<SendFlux3KleinI2IHandle>,
}

impl LoadedRecipe for Flux3KleinI2ILoaded {
    fn id(&self) -> &'static str {
        "flux3_klein/i2i"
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
        let _ = Flux3KleinI2IParams::parse_and_validate(params)?;
        Ok(())
    }

    fn text_encoder_info(&self) -> Option<(&'static str, String, bool)> {
        Some((
            "qwen3vl",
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
        let mut llm_sink = crate::ffi::flux3_klein::LlmSink(sink);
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
                    "id": "ref_images",
                    "stage": "vae_encode",
                    "title": "FLUX.2 VAE Encode",
                    "subtitle": vae_name,
                    "kind": "encoder",
                    "precision": "BF16/FP16 Implicit-GEMM Stride-2",
                    "details": {
                        "Weights": vae_name,
                        "Encode": "RGB8 -> 32ch -> 2x2 Patchify + BN Norm (128ch)",
                        "References": "1–10 Reference Images -> image_cond stream",
                        "Residency": dit_res
                    }
                },
                {
                    "id": "text_encoder",
                    "stage": "text_encode",
                    "title": "Qwen3-VL-4B",
                    "subtitle": te_name,
                    "kind": "encoder",
                    "precision": prec.fp8_te,
                    "details": {
                        "Weights": te_name,
                        "Precision": prec.fp8_te,
                        "Hidden Layers": "Layers 4,8,12,16,20,24,28,32 (20480d)",
                        "Residency": te_res
                    }
                },
                {
                    "id": "loras",
                    "stage": "prepare_cond",
                    "title": format!("LoRA Stack ({})", lora_items.len()),
                    "subtitle": if lora_items.is_empty() { "No LoRA attached" } else { "K-loop Fused NVFP4 + BF16 Merge" },
                    "kind": "adapter",
                    "precision": "NVFP4 K-loop + BF16 Lossless",
                    "items": lora_items,
                    "details": {
                        "Count": lora_items.len().to_string(),
                        "Fusion": "Fused-A + K-loop LoRA-B on NVFP4; FP32 merge on BF16"
                    }
                },
                {
                    "id": "dit",
                    "stage": "denoise",
                    "title": "FLUX.3 Klein DiT (Edit)",
                    "subtitle": dit_name,
                    "kind": "diffusion",
                    "precision": prec.flux3_dit_short,
                    "details": {
                        "Weights": dit_name,
                        "Precision": prec.flux3_dit_detail,
                        "Attention": prec.attention,
                        "Architecture": "5 Early (image + image_cond + txt) + 28 3-Span Joint Blocks",
                        "Execution": "Single Parameterized CUDA Graph",
                        "Residency": dit_res
                    }
                },
                {
                    "id": "vae",
                    "stage": "vae_decode",
                    "title": "FLUX.2 VAE Decode",
                    "subtitle": vae_name,
                    "kind": "decoder",
                    "precision": "BF16/FP16 Tiled 2D",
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
                        "Output Dir": out_full
                    }
                }
            ],
            "edges": [
                { "from": "ref_images", "to": "dit", "label": "ref_latents [128, Hr, Wr] (l=-1,-2...)" },
                { "from": "text_encoder", "to": "dit", "label": "context [L, 20480]" },
                { "from": "loras", "to": "dit", "label": format!("{} attached", self.resolved_loras.len()) },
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
        let mut p = Flux3KleinI2IParams::parse_and_validate(params_val)?;
        let seeds: Vec<u64> = if !ctx.batch_seeds.is_empty() {
            ctx.batch_seeds.clone()
        } else {
            vec![p
                .seed
                .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF)]
        };
        let seed = seeds[0];
        p.seed = Some(seed);

        let mut loaded_refs = Vec::with_capacity(p.reference_images.len());
        let mut ref_images_ffi = Vec::with_capacity(p.reference_images.len());
        let mut summaries = Vec::with_capacity(p.reference_images.len());
        for spec in &p.reference_images {
            let loaded = decode_image_spec(
                spec,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            let (rw, rh, rgb) = resize_by_megapixels_rgb8(&loaded.img, p.ref_megapixels, 16);
            ref_images_ffi.push(flux3_ffi::ImageInputFfi {
                width: rw,
                height: rh,
                rgb_u8: rgb,
            });
            summaries.push(loaded.summary.clone());
            loaded_refs.push(loaded);
        }

        let (target_w, target_h) = if p.width == 0 && p.height == 0 {
            (ref_images_ffi[0].width, ref_images_ffi[0].height)
        } else {
            (p.width, p.height)
        };
        p.width = target_w;
        p.height = target_h;

        let need_sdedit = p.denoise <= 0.9999;
        let mut init_image = flux3_ffi::ImageInputFfi::default();
        let mut reuse_first_ref_as_init = false;
        if need_sdedit {
            if ref_images_ffi[0].width == target_w && ref_images_ffi[0].height == target_h {
                reuse_first_ref_as_init = true;
            } else {
                init_image = flux3_ffi::ImageInputFfi {
                    width: target_w,
                    height: target_h,
                    rgb_u8: resize_to_rgb8(&loaded_refs[0].img, target_w, target_h),
                };
            }
        }

        let (token_ids, valid_len) = self.tokenizer.encode_flux3(&p.prompt);
        let padded_tokens = token_ids.len();

        let req = flux3_ffi::I2IRequestFfi {
            token_ids,
            valid_len,
            ref_images: ref_images_ffi,
            init_image,
            reuse_first_ref_as_init,
            width: target_w,
            height: target_h,
            steps: p.steps,
            alpha: p.alpha,
            denoise: p.denoise,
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
                "width": target_w,
                "height": target_h,
                "steps": p.steps,
                "denoise": p.denoise,
                "ref_count": req.ref_images.len(),
                "seed": seed,
                "valid_tokens": valid_len,
                "padded_tokens": padded_tokens,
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
            "load_vae_ms": out.timings.load_vae_ms,
            "vae_encode_ms": out.timings.vae_encode_ms,
            "load_text_ms": out.timings.load_text_ms,
            "encode_text_ms": out.timings.encode_text_ms,
            "load_dit_ms": out.timings.load_dit_ms,
            "prepare_cond_ms": out.timings.prepare_cond_ms,
            "graph_capture_ms": out.timings.graph_capture_ms,
            "denoise_ms": out.timings.denoise_ms,
            "vae_decode_ms": out.timings.vae_decode_ms,
            "total_ms": out.timings.total_ms,
        });

        p.reference_images = summaries;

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
    fn validates_flux3_klein_i2i_params_and_schema() {
        let valid = Flux3KleinI2IParams::parse_and_validate(&json!({
            "reference_images": ["output:ref0.png"],
            "prompt": "In <ref_image_0>, turn the sky into a starry night",
            "width": 1024,
            "height": 1024,
            "steps": 16,
            "alpha": 16.0,
            "denoise": 1.0
        }))
        .expect("valid flux3_klein/i2i params");
        assert_eq!(valid.reference_images.len(), 1);
        assert_eq!(valid.denoise, 1.0);

        assert!(Flux3KleinI2IParams::parse_and_validate(&json!({
            "reference_images": [],
            "prompt": "ok"
        }))
        .is_err());
        assert!(Flux3KleinI2IParams::parse_and_validate(&json!({
            "reference_images": ["output:a.png"],
            "prompt": "   "
        }))
        .is_err());

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.ids().contains(&"flux3_klein/i2i"));
        let desc = reg
            .get("flux3_klein/i2i")
            .unwrap()
            .descriptor(Path::new("models"));
        assert_eq!(desc.model_schema.len(), 4);
        assert!(desc.model_schema.iter().any(|m| m.key == "loras" && m.kind == "lora_list"));
    }
}
