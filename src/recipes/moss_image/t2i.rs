use crate::ffi::moss_image::{
    ffi as moss_ffi, ProgressEvent, ProgressSink, SendMossImageHandle,
};
use crate::recipes::{
    arch_precision_labels, parse_residency_i32, FieldSpec, GenerateContext, GeneratedOutput,
    LoadedRecipe, ModelFieldSpec, RecipeDescriptorJson, RegisteredRecipe, ResolutionPreset,
    SelectOption,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct MossImageT2IModels {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    vae: String,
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
        }
    }

    fn request_schema() -> Vec<FieldSpec> {
        vec![
            FieldSpec {
                key: "prompt",
                label: "提示词 (Prompt)",
                group: "primary",
                widget: "textarea",
                default: json!(""),
                required: true,
                placeholder: Some("描述画面主体、场景、文字排版与光线细节... (支持中英双语)"),
                description: Some("MOSS-Image SFT 支持长文本与中英双语精确文字渲染"),
                rows: Some(6),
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
                label: "负向提示词 (Negative Prompt)",
                group: "primary",
                widget: "textarea",
                default: json!(DEFAULT_NEGATIVE_PROMPT),
                required: false,
                placeholder: Some("可留空或保留官方默认负向词"),
                description: Some("仅在 cfg_scale > 1.0 时参与无条件引导分支"),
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
                label: "输出分辨率 (16 的倍数)",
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
                    ResolutionPreset {
                        label: "1K 1:1",
                        tag: "1024×1024",
                        width: 1024,
                        height: 1024,
                    },
                    ResolutionPreset {
                        label: "1K 16:9",
                        tag: "1344×768",
                        width: 1344,
                        height: 768,
                    },
                    ResolutionPreset {
                        label: "1.5MP 3:4",
                        tag: "1056×1408",
                        width: 1056,
                        height: 1408,
                    },
                    ResolutionPreset {
                        label: "2MP 1:1",
                        tag: "1440×1440",
                        width: 1440,
                        height: 1440,
                    },
                    ResolutionPreset {
                        label: "2MP 16:9",
                        tag: "1920×1088",
                        width: 1920,
                        height: 1088,
                    },
                    ResolutionPreset {
                        label: "4MP 1:1",
                        tag: "2048×2048",
                        width: 2048,
                        height: 2048,
                    },
                ]),
            },
            FieldSpec {
                key: "steps",
                label: "去噪步数 (Steps)",
                group: "sampling",
                widget: "integer",
                default: json!(25),
                required: false,
                placeholder: None,
                description: Some("ComfyUI ER-SDE 默认 25 步；OpenMOSS 官方 Euler 默认 50 步"),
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
                label: "引导强度 (CFG Scale)",
                group: "sampling",
                widget: "number",
                default: json!(2.5),
                required: false,
                placeholder: None,
                description: Some("ER-SDE 推荐 2.5，Euler 推荐 3.0；设为 1.0 关闭 CFG"),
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
                label: "采样器 (Sampler)",
                group: "sampling",
                widget: "select",
                default: json!("er_sde"),
                required: false,
                placeholder: None,
                description: Some("er_sde 适合 25 步快速高质量采样；euler 为确定性常微分采样"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "er_sde",
                        label: "ER-SDE-Solver-3 (推荐 25 步)",
                    },
                    SelectOption {
                        value: "euler",
                        label: "Euler (确定性 / 50 步)",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "shift",
                label: "时间步偏移 (Shift)",
                group: "sampling",
                widget: "number",
                default: json!(5.0),
                required: false,
                placeholder: None,
                description: Some("DiscreteFlow 偏移系数（MOSS-Image 官方默认 5.0）"),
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
                label: "随机种子 (Seed)",
                group: "sampling",
                widget: "seed",
                default: Value::Null,
                required: false,
                placeholder: Some("留空自动随机"),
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
                label: "SLG 跳层索引 (Skip Layer)",
                group: "advanced",
                widget: "integer",
                default: json!(-1),
                required: false,
                placeholder: None,
                description: Some("-1 关闭（ComfyUI 默认）；22 为官方负向分支跳层引导"),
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
                label: "SLG 起始进度",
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
                label: "SLG 结束进度",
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
                label: "输出格式",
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
                    SelectOption {
                        value: "png",
                        label: "PNG (无损)",
                    },
                    SelectOption {
                        value: "jpeg",
                        label: "JPEG (体积小)",
                    },
                    SelectOption {
                        value: "webp",
                        label: "WebP",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "vae_tile_size",
                label: "VAE 分块尺寸 (H/8)",
                group: "advanced",
                widget: "integer",
                default: json!(128),
                required: false,
                placeholder: None,
                description: Some("FLUX.2 VAE 空间分块大小（128 = 1024px 单块免重叠）"),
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
                label: "VAE 分块重叠",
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
                label: "静态 CUDA Graph 加速",
                group: "advanced",
                widget: "boolean",
                default: json!(true),
                required: false,
                placeholder: None,
                description: Some("复用 cond / uncond 静态图消除 host 发射间隙"),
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
            description: "OpenMOSS 5B 单流文生图管线：Qwen3.5-9B (3:1 GatedDeltaNet+GatedAttn W4A8-ConvRot) + MOSS-Image DiT (42层 INT8-ConvRot + SiTU + ER-SDE/Euler) + FLUX.2 Tiled VAE。",
            residency_options: vec!["dit_resident", "all_resident", "stage_partitioned"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "文本编码器 (Qwen3.5-9B W4A8)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "扩散主干 (MOSS-Image INT8 ConvRot)",
                    kind: "model_file",
                    category: "diffusion_models",
                    required: true,
                },
                ModelFieldSpec {
                    key: "vae",
                    label: "VAE 解码器 (FLUX.2 VAE)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
            ],
            request_schema: Self::request_schema(),
            default_load: LoadRecipeRequest {
                recipe: self.id().to_string(),
                residency: "dit_resident".to_string(),
                models: default_models_val,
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

        let tokenizer = Qwen35Tokenizer::from_embedded()?;
        let handle = moss_ffi::create_moss_image_t2i(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vae_path.to_string_lossy(),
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
                { "from": "dit", "to": "vae", "label": "latents [128, H/16, W/16]" },
                { "from": "vae", "to": "output", "label": "RGB8 [H, W, 3]" }
            ]
        })
    }

    fn generate(
        &self,
        request_id: &str,
        params_val: &Value,
        _ctx: &GenerateContext,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<GeneratedOutput> {
        if cancel.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before execution");
        }
        let mut p = MossImageT2IParams::parse_and_validate(params_val)?;
        let seed = p
            .seed
            .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF);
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
                }),
            );
        });

        let out = guard
            .0
            .pin_mut()
            .generate(&req, &mut sink)
            .map_err(|e| anyhow!("{e}"))?;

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
            seed,
            image_format: p.image_format.clone(),
            png_compress: p.png_compress,
            jpeg_quality: p.jpeg_quality,
            rgb_u8: out.rgb_u8,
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
        assert_eq!(desc.model_schema.len(), 3);
        assert!(!desc.request_schema.is_empty());
    }
}
