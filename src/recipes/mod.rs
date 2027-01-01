pub mod flux3_klein;
pub mod krea2;
pub mod minimax_h3;
pub mod moss_image;

use crate::request::LoadRecipeRequest;
use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize)]
pub struct SelectOption {
    pub value: &'static str,
    pub label: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResolutionPreset {
    pub label: &'static str,
    pub tag: &'static str,
    pub width: i32,
    pub height: i32,
}

/// Generic, recipe-declared UI field descriptor so the frontend never needs
/// to hardcode any recipe's request struct.
#[derive(Debug, Clone, Serialize)]
pub struct FieldSpec {
    pub key: &'static str,
    pub label: &'static str,
    /// "primary" | "sampling" | "advanced"
    pub group: &'static str,
    /// "textarea" | "text" | "integer" | "number" | "seed" | "boolean" | "select" | "resolution"
    pub widget: &'static str,
    pub default: Value,
    #[serde(default)]
    pub required: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rows: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub options: Option<Vec<SelectOption>>,
    /// For `widget == "resolution"`: paired keys in `params` (e.g. "width" / "height")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width_key: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height_key: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presets: Option<Vec<ResolutionPreset>>,
}

/// Generic, recipe-declared model input descriptor.
#[derive(Debug, Clone, Serialize)]
pub struct ModelFieldSpec {
    pub key: &'static str,
    pub label: &'static str,
    /// "model_file" | "lora_list"
    pub kind: &'static str,
    /// Category key under `/v1/models/scan` (e.g. "diffusion_models", "text_encoders", "vae", "loras")
    pub category: &'static str,
    pub required: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecipeDescriptorJson {
    pub id: &'static str,
    pub family: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub residency_options: Vec<&'static str>,
    pub model_schema: Vec<ModelFieldSpec>,
    pub request_schema: Vec<FieldSpec>,
    pub default_load: LoadRecipeRequest,
    pub default_params: Value,
}

pub struct GeneratedImage {
    pub seed: u64,
    pub rgb_u8: Vec<u8>,
}

pub struct GeneratedVideo {
    pub seed: u64,
    pub frames: i32,
    pub fps: i32,
    pub output_fps: i32,
    pub audio_sample_rate: i32,
    pub audio_channels: i32,
    pub rgb_u8: Vec<u8>,
    pub audio_pcm_f32: Vec<f32>,
    pub video_encode: crate::video_encode::VideoEncodeOptions,
}

pub struct GeneratedOutput {
    pub width: i32,
    pub height: i32,
    pub image_format: String,
    pub png_compress: u8,
    pub jpeg_quality: u8,
    pub images: Vec<GeneratedImage>,
    pub videos: Vec<GeneratedVideo>,
    pub timings: Value,
    /// Normalized params written back to metadata (with defaults filled; per-image seed set on save)
    pub resolved_params: Value,
}

#[derive(Debug, Clone)]
pub struct StoryboardShotPlan {
    pub shot_index: usize, // 1-based
    pub prompt: String,
    pub params: Value, // single-shot params passed to LoadedRecipe::generate
    pub frames: i32,
}

#[derive(Debug, Clone)]
pub struct StoryboardPlan {
    pub shots: Vec<StoryboardShotPlan>,
    pub fps: i32,
    pub transition: String, // "fade" | "cut"
    pub transition_sec: f64,
    pub audio_loudnorm: bool,
    pub continue_shots: bool,
    pub video_encode: crate::video_encode::VideoEncodeOptions,
    pub resolved_params: Value,
}

/// Runtime context passed into `LoadedRecipe::generate` for safe image input resolution.
#[derive(Debug, Clone, Default)]
pub struct GenerateContext {
    pub output_dir: Option<PathBuf>,
    pub allow_local_image_paths: bool,
    /// Explicit seeds for a batch run. When empty, the recipe uses `params.seed` (or 1 random seed).
    pub batch_seeds: Vec<u64>,
}

pub trait LoadedRecipe: Send + Sync {
    fn id(&self) -> &'static str;
    fn residency(&self) -> &str;
    fn startup_load_ms(&self) -> f64;
    fn models_json(&self) -> Value;
    fn pipeline_spec(&self, output_dir: Option<&Path>) -> Value;

    /// Validate recipe-specific `params` before enqueuing.
    fn validate_params(&self, params: &Value) -> Result<()>;

    /// When a request specifies multiple storyboard shots, expand into an ordered
    /// shot execution + stitching plan. Returns `Ok(None)` for normal single-clip runs.
    fn storyboard_plan(&self, _params: &Value) -> Result<Option<StoryboardPlan>> {
        Ok(None)
    }

    fn generate(
        &self,
        request_id: &str,
        params: &Value,
        ctx: &GenerateContext,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<GeneratedOutput>;

    /// Returns `(arch, model_rel_path, is_resident)` for this recipe's built-in text encoder
    /// when it supports autoregressive text generation (prompt polish / translation).
    fn text_encoder_info(&self) -> Option<(&'static str, String, bool)> {
        None
    }

    /// Generate text using this recipe's text encoder (reusing resident weights in `all_resident`).
    fn generate_text(
        &self,
        _req: &crate::ffi::core::ffi::LlmGenerateReqFfi,
        _sink: crate::ffi::core::LlmTokenSink,
    ) -> Result<Option<crate::ffi::core::ffi::LlmGenerateOutFfi>> {
        Ok(None)
    }
}

pub trait RegisteredRecipe: Send + Sync {
    fn id(&self) -> &'static str;
    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson;
    fn load(
        &self,
        device_id: i32,
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Box<dyn LoadedRecipe>>;

    /// Whether this recipe natively supports multi-GPU Pipeline Parallelism (PP).
    fn supports_pp(&self) -> bool {
        false
    }

    /// Approximate single-GPU VRAM (in MiB) needed for comfortable full-residency DP.
    /// When a recipe supports PP and available per-GPU VRAM is below this threshold,
    /// dynamic auto mode falls back to Pipeline Parallelism across multiple visible GPUs.
    fn pp_fallback_vram_mib(&self) -> u64 {
        0
    }

    /// Load a multi-GPU Pipeline Parallel instance spanning `devices`.
    fn load_pp(
        &self,
        _devices: &[i32],
        _models_dir: &Path,
        _req: LoadRecipeRequest,
        _allow_absolute_paths: bool,
    ) -> Result<Box<dyn LoadedRecipe>> {
        bail!("Recipe '{}' does not support Pipeline Parallelism", self.id())
    }
}

pub struct RecipeRegistry {
    recipes: Vec<Box<dyn RegisteredRecipe>>,
}

impl RecipeRegistry {
    pub fn with_compiled_recipes() -> Self {
        let mut reg = Self {
            recipes: Vec::new(),
        };
        krea2::register(&mut reg);
        flux3_klein::register(&mut reg);
        moss_image::register(&mut reg);
        minimax_h3::register(&mut reg);
        reg
    }

    pub fn register(&mut self, recipe: Box<dyn RegisteredRecipe>) {
        self.recipes.push(recipe);
    }

    pub fn ids(&self) -> Vec<&'static str> {
        self.recipes.iter().map(|r| r.id()).collect()
    }

    pub fn get(&self, id: &str) -> Result<&dyn RegisteredRecipe> {
        self.recipes
            .iter()
            .find(|r| r.id() == id)
            .map(|r| r.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Recipe '{id}' is not registered in this binary. Available recipes: {:?}",
                    self.ids()
                )
            })
    }

    pub fn descriptors(&self, models_dir: &Path) -> Vec<RecipeDescriptorJson> {
        self.recipes
            .iter()
            .map(|r| r.descriptor(models_dir))
            .collect()
    }
}

pub fn is_cancelled_err(err: &anyhow::Error) -> bool {
    err.to_string().contains("MDIT_CANCELLED")
}

pub fn parse_residency_i32(residency: &str) -> Result<i32> {
    match residency {
        "stage_partitioned" => Ok(0),
        "dit_resident" => Ok(1),
        "all_resident" => Ok(2),
        _ => bail!(
            "Invalid residency mode '{residency}' (expected stage_partitioned, dit_resident, or all_resident)"
        ),
    }
}

/// Canonical per-architecture precision labels mirroring C++ `ArchPrecisionPolicy`.
#[derive(Debug, Clone, Copy)]
pub struct ArchPrecisionLabels {
    pub nvfp4_smooth: &'static str,
    pub nvfp4_sensitive: &'static str,
    pub fp8_te: &'static str,
    pub attention: &'static str,
    pub krea2_dit_short: &'static str,
    pub krea2_dit_smooth_detail: &'static str,
    pub krea2_dit_sens_detail: &'static str,
    pub flux3_dit_short: &'static str,
    pub flux3_dit_detail: &'static str,
}

pub fn arch_precision_labels(device_arch: i32) -> ArchPrecisionLabels {
    if device_arch >= 120 {
        ArchPrecisionLabels {
            nvfp4_smooth: "W4A4 (NVFP4 TC)",
            nvfp4_sensitive: "W4A8-FP8",
            fp8_te: "W8A8 FP8",
            attention: "FP8->FP16 FA2",
            krea2_dit_short: "W4A4 / W4A8-FP8 + CUDA Graph",
            krea2_dit_smooth_detail: "SM120 NVFP4 W4A4 Tensor Core",
            krea2_dit_sens_detail: "attn.gate / attn.wo / mlp.down (W4A8-FP8)",
            flux3_dit_short: "Mixed BF16 + W4A4/W4A8-FP8 NVFP4 + CUDA Graph",
            flux3_dit_detail: "Official BFL Mixed BF16 + SM120 Hybrid W4A4/W4A8-FP8 NVFP4",
        }
    } else if device_arch >= 89 {
        ArchPrecisionLabels {
            nvfp4_smooth: "W4A8-FP8",
            nvfp4_sensitive: "W4A8-FP8",
            fp8_te: "W8A8 FP8",
            attention: "FP8->FP16 FA2",
            krea2_dit_short: "W4A8-FP8 + CUDA Graph",
            krea2_dit_smooth_detail: "SM89 NVFP4 W4A8-FP8 Tensor Core",
            krea2_dit_sens_detail: "attn.gate / attn.wo / mlp.down (W4A8-FP8)",
            flux3_dit_short: "Mixed BF16 + W4A8-FP8 NVFP4 + CUDA Graph",
            flux3_dit_detail: "Official BFL Mixed BF16 + SM89 W4A8-FP8 NVFP4",
        }
    } else if device_arch == 80 {
        ArchPrecisionLabels {
            nvfp4_smooth: "W4A8-INT8",
            nvfp4_sensitive: "W4A8-INT8",
            fp8_te: "W8A16 (FP8->BF16 TC)",
            attention: "Full-INT8 SageAttention (kv>=256) / BF16 FA2",
            krea2_dit_short: "W4A8-INT8 + SageAttn + CUDA Graph",
            krea2_dit_smooth_detail: "SM80 NVFP4 W4A8-INT8 Tensor Core",
            krea2_dit_sens_detail: "attn.gate / attn.wo / mlp.down (W4A8-INT8)",
            flux3_dit_short: "Mixed BF16 + W4A8-INT8 NVFP4 + SageAttn + CUDA Graph",
            flux3_dit_detail: "Official BFL Mixed BF16 + SM80 W4A8-INT8 NVFP4",
        }
    } else {
        ArchPrecisionLabels {
            nvfp4_smooth: "W4A8-INT8",
            nvfp4_sensitive: "W4A8-INT8",
            fp8_te: "W8A16 (FP8->BF16 TC)",
            attention: "Full-INT8 SageAttention (kv>=256) / BF16 FA2",
            krea2_dit_short: "W4A8-INT8 + SageAttn + CUDA Graph",
            krea2_dit_smooth_detail: "SM86 NVFP4 W4A8-INT8 Tensor Core",
            krea2_dit_sens_detail: "attn.gate / attn.wo / mlp.down (W4A8-INT8)",
            flux3_dit_short: "Mixed BF16 + W4A8-INT8 NVFP4 + SageAttn + CUDA Graph",
            flux3_dit_detail: "Official BFL Mixed BF16 + SM86 W4A8-INT8 NVFP4",
        }
    }
}
