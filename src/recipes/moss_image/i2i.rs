use crate::ffi::moss_image::{
    ffi as moss_ffi, ProgressEvent, ProgressSink, SendMossImageI2IHandle,
};
use crate::image_input::{decode_image_spec, resize_by_megapixels_rgb8, resize_to_rgb8};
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
struct MossImageI2IModels {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    vae: String,
    #[serde(default)]
    loras: Vec<LoraEntry>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct MossImageI2IModelsInput {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    vae: String,
    #[serde(default)]
    loras: Option<Vec<LoraEntry>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MossImageI2IParams {
    #[serde(default)]
    reference_images: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    input_image: String,
    #[serde(default = "default_mode")]
    mode: String,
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
    #[serde(default = "default_denoise")]
    denoise: f32,
    #[serde(default = "default_cfg_scale")]
    cfg_scale: f32,
    #[serde(default = "default_shift")]
    shift: f32,
    #[serde(default = "default_sampler")]
    sampler: String,
    #[serde(default = "default_scheduler")]
    scheduler: String,
    #[serde(default = "default_slg_layer")]
    slg_layer: i32,
    #[serde(default = "default_slg_start_percent")]
    slg_start_percent: f32,
    #[serde(default = "default_slg_end_percent")]
    slg_end_percent: f32,
    #[serde(default = "default_ref_megapixels")]
    ref_megapixels: f32,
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

fn default_mode() -> String {
    "edit".to_string()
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
    30
}
fn default_denoise() -> f32 {
    1.0
}
fn default_cfg_scale() -> f32 {
    4.0
}
fn default_shift() -> f32 {
    5.0
}
fn default_sampler() -> String {
    "euler".to_string()
}
fn default_scheduler() -> String {
    "normal".to_string()
}
fn default_slg_layer() -> i32 {
    22
}
fn default_slg_start_percent() -> f32 {
    0.0
}
fn default_slg_end_percent() -> f32 {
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

impl Default for MossImageI2IParams {
    fn default() -> Self {
        Self {
            reference_images: Vec::new(),
            input_image: String::new(),
            mode: default_mode(),
            prompt: String::new(),
            negative_prompt: default_negative_prompt(),
            width: 1024,
            height: 1024,
            steps: 30,
            denoise: 1.0,
            cfg_scale: 4.0,
            shift: 5.0,
            sampler: "euler".to_string(),
            scheduler: "normal".to_string(),
            slg_layer: 22,
            slg_start_percent: 0.0,
            slg_end_percent: 1.0,
            ref_megapixels: 1.0,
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

impl MossImageI2IParams {
    fn parse_and_validate(v: &Value) -> Result<Self> {
        let mut p: Self = serde_json::from_value(v.clone())
            .map_err(|e| anyhow!("Invalid moss_image/i2i request params: {e}"))?;
        p.reference_images.retain(|s| !s.trim().is_empty());
        if p.reference_images.is_empty() && !p.input_image.trim().is_empty() {
            p.reference_images.push(p.input_image.trim().to_string());
        }
        p.input_image.clear();

        if p.reference_images.is_empty() {
            bail!("'reference_images' requires at least 1 reference image.");
        }
        if p.reference_images.len() > 4 {
            bail!("'reference_images' supports at most 4 reference images.");
        }
        p.mode = match p.mode.to_ascii_lowercase().as_str() {
            "edit" | "reference" | "moss_edit" | "moss-image-edit" => "edit".to_string(),
            "sdedit" => "sdedit".to_string(),
            _ => bail!("'mode' must be one of: edit, sdedit."),
        };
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
        if !p.denoise.is_finite() || p.denoise <= 0.0 || p.denoise > 1.0 {
            bail!("'denoise' must be in (0.0, 1.0].");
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
            _ => bail!("'sampler' must be one of: euler, er_sde."),
        };
        p.scheduler = match p.scheduler.to_ascii_lowercase().as_str() {
            "normal" => "normal".to_string(),
            "simple" => "simple".to_string(),
            _ => bail!("'scheduler' must be one of: normal, simple."),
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
            bail!(
                "'slg_start_percent' / 'slg_end_percent' must satisfy 0.0 <= start <= end <= 1.0."
            );
        }
        if !p.ref_megapixels.is_finite() || p.ref_megapixels < 0.0 || p.ref_megapixels > 16.0 {
            bail!("'ref_megapixels' must be in [0.0, 16.0].");
        }
        if p.vae_tile_size <= 0
            || p.vae_tile_overlap < 0
            || p.vae_tile_overlap >= p.vae_tile_size
        {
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

    fn mode_code(&self) -> i32 {
        match self.mode.as_str() {
            "sdedit" => 1,
            _ => 0,
        }
    }

    fn sampler_code(&self) -> i32 {
        match self.sampler.as_str() {
            "euler" => 1,
            _ => 0,
        }
    }

    fn scheduler_code(&self) -> i32 {
        match self.scheduler.as_str() {
            "normal" => 1,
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

pub struct MossImageI2IRegistered;

impl MossImageI2IRegistered {
    fn default_models(models_dir: &Path) -> MossImageI2IModels {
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

        let mut loras = Vec::new();
        let lora_list = list_for("loras");
        if let Some(edit_lora) = lora_list
            .iter()
            .find(|s| s.ends_with("moss_image_edit_lora_rank_64_bf16.safetensors"))
        {
            loras.push(LoraEntry {
                path: edit_lora.clone(),
                strength: 1.0,
            });
        }

        MossImageI2IModels {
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
                &["flux2_vae_full.safetensors", "flux2-vae.safetensors"],
            ),
            loras,
        }
    }

    fn request_schema() -> Vec<FieldSpec> {
        vec![
            FieldSpec {
                key: "reference_images",
                label: "参考图像列表 (1–4 张，支持多图编辑)",
                group: "primary",
                widget: "image_list",
                default: json!([]),
                required: true,
                placeholder: Some("拖拽或点击添加待编辑图/参考图（Edit 模式最多 4 张）"),
                description: Some(
                    "Edit 模式经 FLUX.2 VAE 编码并一次性预计算 t=0 Ref-KV；SDEdit 模式取首图重绘",
                ),
                rows: None,
                min: Some(1.0),
                max: Some(4.0),
                step: None,
                options: None,
                width_key: Some("width"),
                height_key: Some("height"),
                presets: None,
            },
            FieldSpec {
                key: "mode",
                label: "图生图模式 (Mode)",
                group: "primary",
                widget: "select",
                default: json!("edit"),
                required: false,
                placeholder: None,
                description: Some(
                    "Edit：官方 Moss-Image-Edit（t=0 Ref-KV + Edit LoRA）；SDEdit：零 LoRA 局部/风格重绘",
                ),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "edit",
                        label: "Moss-Image-Edit 参考编辑 (推荐，搭配 Edit LoRA)",
                    },
                    SelectOption {
                        value: "sdedit",
                        label: "SDEdit 重绘 (零 LoRA，denoise < 1.0)",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "prompt",
                label: "编辑指令 (Prompt)",
                group: "primary",
                widget: "textarea",
                default: json!(""),
                required: true,
                placeholder: Some(
                    "Change only the X to Y. Keep the subject, face, pose, background and composition unchanged.",
                ),
                description: Some(
                    "官方 Edit LoRA 推荐明确写出保留项（支持中英双语编辑指令）",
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
                key: "negative_prompt",
                label: "负向提示词 (Negative Prompt)",
                group: "primary",
                widget: "textarea",
                default: json!(DEFAULT_NEGATIVE_PROMPT),
                required: false,
                placeholder: Some("保留官方默认负向词；负向分支共享同一份 Ref-KV"),
                description: Some("Edit 模式默认 CFG=4.0，建议保留官方默认负向词"),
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
                description: Some("CLI/JSON 设为 0×0 时自动匹配首张参考图缩放后的分辨率"),
                rows: None,
                min: Some(256.0),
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
                        label: "1K 3:4",
                        tag: "864×1152",
                        width: 864,
                        height: 1152,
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
                ]),
            },
            FieldSpec {
                key: "steps",
                label: "去噪步数 (Steps)",
                group: "sampling",
                widget: "integer",
                default: json!(30),
                required: false,
                placeholder: None,
                description: Some("官方 Moss-Image-Edit 推荐 30 步（Euler + Normal）"),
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
                default: json!(4.0),
                required: false,
                placeholder: None,
                description: Some("Edit LoRA 官方推荐 4.0；SDEdit 推荐 2.5–3.0"),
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
                key: "denoise",
                label: "重绘强度 (Denoise)",
                group: "sampling",
                widget: "number",
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("Edit 模式默认 1.0；SDEdit 模式推荐 0.55–0.80"),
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
                key: "sampler",
                label: "采样器 (Sampler)",
                group: "sampling",
                widget: "select",
                default: json!("euler"),
                required: false,
                placeholder: None,
                description: Some("Edit 官方默认 euler；也可切换 er_sde"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "euler",
                        label: "Euler (官方 Edit 推荐 30 步)",
                    },
                    SelectOption {
                        value: "er_sde",
                        label: "ER-SDE-Solver-3",
                    },
                ]),
                width_key: None,
                height_key: None,
                presets: None,
            },
            FieldSpec {
                key: "scheduler",
                label: "时间表 (Scheduler)",
                group: "sampling",
                widget: "select",
                default: json!("normal"),
                required: false,
                placeholder: None,
                description: Some("normal 对齐官方 Edit 工作流；simple 对齐 T2I 工作流"),
                rows: None,
                min: None,
                max: None,
                step: None,
                options: Some(vec![
                    SelectOption {
                        value: "normal",
                        label: "Normal (官方 Edit 默认)",
                    },
                    SelectOption {
                        value: "simple",
                        label: "Simple (DiscreteFlow)",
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
                default: json!(22),
                required: false,
                placeholder: None,
                description: Some("官方 Edit 工作流默认开启第 22 层跳层引导；-1 关闭"),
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
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("官方 Edit 工作流默认全程开启 (0.0 → 1.0)"),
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
                key: "ref_megapixels",
                label: "参考图缩放 (MP)",
                group: "advanced",
                widget: "number",
                default: json!(1.0),
                required: false,
                placeholder: None,
                description: Some("对齐官方 ImageScaleToTotalPixels (1.0 MP, 16px 对齐；0 = 保持原尺寸)"),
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
                description: Some("复用 cond / uncond (含 Ref-KV) 静态图消除 host 发射间隙"),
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

impl RegisteredRecipe for MossImageI2IRegistered {
    fn id(&self) -> &'static str {
        "moss_image/i2i"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::default_models(models_dir);
        let default_models_val = serde_json::to_value(&default_models).unwrap_or_else(|_| json!({}));
        let default_params_val =
            serde_json::to_value(MossImageI2IParams::default()).unwrap_or_else(|_| json!({}));

        RecipeDescriptorJson {
            id: self.id(),
            family: "moss_image",
            label: "MOSS-Image · Image-to-Image / Edit",
            description: "OpenMOSS 5B 单流图像编辑与图生图管线：FLUX.2 Full VAE 编码器 + Qwen3.5-9B (W4A8-ConvRot) + MOSS-Image DiT（ConvRot256 基下零开销 LoRA 加载期融合 + t=0 Ref-KV 一次性缓存 + Euler/ER-SDE + SLG + 静态 CUDA Graph）。",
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
                    label: "VAE 编解码器 (FLUX.2 Full VAE)",
                    kind: "model_file",
                    category: "vae",
                    required: true,
                },
                ModelFieldSpec {
                    key: "loras",
                    label: "LoRA 列表 (ConvRot256 基加载期零开销融合)",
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
        let raw_models: MossImageI2IModelsInput = if req.models.is_null() {
            MossImageI2IModelsInput::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid moss_image/i2i models config: {e}"))?
        };
        let defaults = Self::default_models(models_dir);
        let models = MossImageI2IModels {
            text_encoder: if raw_models.text_encoder.trim().is_empty() {
                defaults.text_encoder
            } else {
                raw_models.text_encoder
            },
            dit: if raw_models.dit.trim().is_empty() {
                defaults.dit
            } else {
                raw_models.dit
            },
            vae: if raw_models.vae.trim().is_empty() {
                defaults.vae
            } else {
                raw_models.vae
            },
            loras: raw_models.loras.unwrap_or(defaults.loras),
        };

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
            if l.strength == 0.0 || l.path.trim().is_empty() {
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
        let handle = moss_ffi::create_moss_image_i2i(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vae_path.to_string_lossy(),
            &ffi_loras,
            residency_code,
        )
        .map_err(|e| anyhow!("load moss_image/i2i failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(MossImageI2ILoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            vae_path,
            resolved_loras,
            tokenizer,
            handle: Mutex::new(SendMossImageI2IHandle(handle)),
        }))
    }
}

struct MossImageI2ILoaded {
    device_arch: i32,
    residency: String,
    startup_load_ms: f64,
    models: MossImageI2IModels,
    te_path: PathBuf,
    dit_path: PathBuf,
    vae_path: PathBuf,
    resolved_loras: Vec<(PathBuf, f32)>,
    tokenizer: Qwen35Tokenizer,
    handle: Mutex<SendMossImageI2IHandle>,
}

impl LoadedRecipe for MossImageI2ILoaded {
    fn id(&self) -> &'static str {
        "moss_image/i2i"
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
        let _ = MossImageI2IParams::parse_and_validate(params)?;
        Ok(())
    }

    fn pipeline_spec(&self, output_dir: Option<&Path>) -> Value {
        let te_name = file_basename(&self.te_path.to_string_lossy());
        let dit_name = file_basename(&self.dit_path.to_string_lossy());
        let vae_name = file_basename(&self.vae_path.to_string_lossy());
        let prec = arch_precision_labels(self.device_arch);
        let lora_items: Vec<Value> = self
            .resolved_loras
            .iter()
            .map(|(p, s)| json!({ "name": file_basename(&p.to_string_lossy()), "strength": s }))
            .collect();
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
                    "id": "ref_images",
                    "stage": "vae_encode",
                    "title": "FLUX.2 VAE Encode",
                    "subtitle": vae_name,
                    "kind": "encoder",
                    "precision": "BF16/FP16 Implicit-GEMM Stride-2",
                    "details": {
                        "Weights": vae_name,
                        "Encode": "RGB8 -> 32ch -> 2x2 Patchify + BN Norm (128ch)",
                        "References": "1–4 Reference Images -> t=0 Ref-KV Cache / SDEdit Init",
                        "Residency": dit_res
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
                    "stage": "startup",
                    "title": format!("Edit LoRA ({})", lora_items.len()),
                    "subtitle": if lora_items.is_empty() { "No LoRA attached (SDEdit ready)" } else { "ConvRot256 Basis Load-Time Merge" },
                    "kind": "adapter",
                    "precision": "INT8 ConvRot256 (0 runtime overhead)",
                    "items": lora_items,
                    "details": {
                        "Count": lora_items.len().to_string(),
                        "Merge": "W_rot + scale * B @ (A @ H_256) -> Rowwise INT8"
                    }
                },
                {
                    "id": "dit",
                    "stage": "denoise",
                    "title": "MOSS-Image DiT (Edit)",
                    "subtitle": dit_name,
                    "kind": "diffusion",
                    "precision": "W8A8-INT8 ConvRot256 + Ref-KV Cache + CUDA Graph",
                    "details": {
                        "Weights": dit_name,
                        "Attention": prec.attention,
                        "Architecture": "42 Single-Stream Blocks + Precomputed t=0 Ref-KV (cond & uncond shared)",
                        "Samplers": "Euler / ER-SDE + Normal/Simple Scheduler + SLG",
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
                        "Output Dir": out_full,
                        "Metadata": "Embedded PNG iTXt / JPEG COM (mdit Request JSON)"
                    }
                }
            ],
            "edges": [
                { "from": "ref_images", "to": "dit", "label": "ref_latents -> t=0 Ref-KV [42, 2, L_ref, 3072]" },
                { "from": "text_encoder", "to": "dit", "label": "pos/neg context [L, 4096]" },
                { "from": "loras", "to": "dit", "label": "ConvRot256 merged INT8" },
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
        let mut p = MossImageI2IParams::parse_and_validate(params_val)?;
        let seed = p
            .seed
            .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF);
        p.seed = Some(seed);

        let is_edit = p.mode == "edit";
        let mut loaded_refs = Vec::with_capacity(p.reference_images.len());
        let mut ref_images_ffi = Vec::with_capacity(p.reference_images.len());
        let mut summaries = Vec::with_capacity(p.reference_images.len());

        let count_to_decode = if is_edit {
            p.reference_images.len()
        } else {
            1
        };
        for spec in p.reference_images.iter().take(count_to_decode) {
            let loaded = decode_image_spec(
                spec,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )?;
            let (rw, rh, rgb) = resize_by_megapixels_rgb8(&loaded.img, p.ref_megapixels, 16);
            ref_images_ffi.push(moss_ffi::ImageInputFfi {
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

        let need_sdedit = !is_edit || p.denoise <= 0.9999;
        let mut init_image = moss_ffi::ImageInputFfi::default();
        let mut reuse_first_ref_as_init = false;
        if need_sdedit {
            if is_edit
                && ref_images_ffi[0].width == target_w
                && ref_images_ffi[0].height == target_h
            {
                reuse_first_ref_as_init = true;
            } else {
                init_image = moss_ffi::ImageInputFfi {
                    width: target_w,
                    height: target_h,
                    rgb_u8: resize_to_rgb8(&loaded_refs[0].img, target_w, target_h),
                };
            }
        }
        if !is_edit {
            ref_images_ffi.clear();
        }

        let pos_token_ids = self.tokenizer.encode_moss_image(&p.prompt);
        let neg_token_ids = if (p.cfg_scale - 1.0).abs() > 1.0e-5 {
            self.tokenizer.encode_moss_image(&p.negative_prompt)
        } else {
            Vec::new()
        };
        let pos_len = pos_token_ids.len();
        let neg_len = neg_token_ids.len();

        let ref_count = ref_images_ffi.len();
        let req = moss_ffi::I2IRequestFfi {
            pos_token_ids,
            neg_token_ids,
            mode: p.mode_code(),
            ref_images: ref_images_ffi,
            init_image,
            reuse_first_ref_as_init,
            width: target_w,
            height: target_h,
            steps: p.steps,
            denoise: p.denoise,
            cfg_scale: p.cfg_scale,
            shift: p.shift,
            sampler: p.sampler_code(),
            scheduler: p.scheduler_code(),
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
                "mode": p.mode,
                "width": target_w,
                "height": target_h,
                "steps": p.steps,
                "denoise": p.denoise,
                "cfg_scale": p.cfg_scale,
                "sampler": p.sampler,
                "scheduler": p.scheduler,
                "ref_count": ref_count,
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
            "load_vae_ms": out.timings.load_vae_ms,
            "vae_encode_ms": out.timings.vae_encode_ms,
            "load_text_ms": out.timings.load_text_ms,
            "encode_text_ms": out.timings.encode_text_ms,
            "load_dit_ms": out.timings.load_dit_ms,
            "prepare_cond_ms": out.timings.prepare_cond_ms,
            "preprocess_refs_ms": out.timings.preprocess_refs_ms,
            "graph_capture_ms": out.timings.graph_capture_ms,
            "denoise_ms": out.timings.denoise_ms,
            "vae_decode_ms": out.timings.vae_decode_ms,
            "total_ms": out.timings.total_ms,
        });

        p.reference_images = summaries;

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
    fn validates_moss_image_i2i_params_and_schema() {
        let valid = MossImageI2IParams::parse_and_validate(&json!({
            "reference_images": ["output:ref0.png"],
            "prompt": "Change only the jacket to crimson leather. Keep everything else unchanged.",
            "width": 0,
            "height": 0,
            "steps": 30,
            "cfg_scale": 4.0,
            "sampler": "EULER",
            "scheduler": "NORMAL",
            "slg_layer": 22,
            "slg_end_percent": 1.0,
            "denoise": 1.0
        }))
        .expect("valid moss_image/i2i edit params");
        assert_eq!(valid.mode, "edit");
        assert_eq!(valid.mode_code(), 0);
        assert_eq!(valid.sampler_code(), 1);
        assert_eq!(valid.scheduler_code(), 1);
        assert_eq!(valid.slg_layer, 22);

        let sdedit = MossImageI2IParams::parse_and_validate(&json!({
            "input_image": "output:src.png",
            "mode": "sdedit",
            "prompt": "Turn into watercolor painting",
            "denoise": 0.7,
            "sampler": "er_sde",
            "scheduler": "simple"
        }))
        .expect("valid moss_image/i2i sdedit params");
        assert_eq!(sdedit.mode_code(), 1);
        assert_eq!(sdedit.reference_images, vec!["output:src.png"]);
        assert_eq!(sdedit.sampler_code(), 0);
        assert_eq!(sdedit.scheduler_code(), 0);

        assert!(MossImageI2IParams::parse_and_validate(&json!({
            "reference_images": [],
            "prompt": "ok"
        }))
        .is_err());
        assert!(MossImageI2IParams::parse_and_validate(&json!({
            "reference_images": ["a.png", "b.png", "c.png", "d.png", "e.png"],
            "prompt": "too many refs"
        }))
        .is_err());
        assert!(MossImageI2IParams::parse_and_validate(&json!({
            "reference_images": ["a.png"],
            "prompt": "ok",
            "mode": "unknown"
        }))
        .is_err());
        assert!(MossImageI2IParams::parse_and_validate(&json!({
            "reference_images": ["a.png"],
            "prompt": "ok",
            "scheduler": "karras"
        }))
        .is_err());

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.ids().contains(&"moss_image/i2i"));
        let desc = reg
            .get("moss_image/i2i")
            .unwrap()
            .descriptor(Path::new("models"));
        assert_eq!(desc.model_schema.len(), 4);
        assert!(!desc.request_schema.is_empty());
    }
}
