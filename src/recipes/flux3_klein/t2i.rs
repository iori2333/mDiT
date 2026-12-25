use crate::ffi::flux3_klein_t2i::{
    ffi as flux3_ffi, ProgressEvent, ProgressSink, SendFlux3KleinHandle,
};
use crate::recipes::{
    parse_residency_i32, FieldSpec, GeneratedOutput, LoadedRecipe, ModelFieldSpec,
    RecipeDescriptorJson, RegisteredRecipe, ResolutionPreset, SelectOption,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Flux3KleinT2IModels {
    #[serde(default)]
    text_encoder: String,
    #[serde(default)]
    dit: String,
    #[serde(default)]
    vae: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Flux3KleinT2IParams {
    #[serde(default)]
    prompt: String,
    #[serde(default = "default_width")]
    width: i32,
    #[serde(default = "default_height")]
    height: i32,
    #[serde(default = "default_steps")]
    steps: i32,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default = "default_alpha")]
    alpha: f32,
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
fn default_vae_tile_size() -> i32 {
    128
}
fn default_vae_tile_overlap() -> i32 {
    8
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

impl Default for Flux3KleinT2IParams {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: 16,
            seed: None,
            alpha: 16.0,
            vae_tile_size: 128,
            vae_tile_overlap: 8,
            use_cuda_graph: true,
            image_format: "png".to_string(),
            png_compress: 1,
            jpeg_quality: 95,
        }
    }
}

impl Flux3KleinT2IParams {
    fn parse_and_validate(v: &Value) -> Result<Self> {
        let mut p: Self = serde_json::from_value(v.clone())
            .map_err(|e| anyhow!("Invalid flux3_klein/t2i request params: {e}"))?;
        if p.prompt.trim().is_empty() {
            bail!("'prompt' must be a non-empty string.");
        }
        if p.width <= 0 || p.height <= 0 || (p.width % 16) != 0 || (p.height % 16) != 0 {
            bail!("'width' and 'height' must be positive multiples of 16.");
        }
        if p.steps <= 0 {
            bail!("'steps' must be > 0.");
        }
        if !p.alpha.is_finite() || p.alpha <= 0.0 {
            bail!("'alpha' must be a finite positive number.");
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

fn infer_te_precision(path: &str) -> &'static str {
    if file_basename(path).to_ascii_lowercase().contains("fp8") {
        "W8A8 FP8"
    } else {
        "W4A8 NVFP4"
    }
}

pub struct Flux3KleinT2IRegistered;

impl Flux3KleinT2IRegistered {
    fn default_models(models_dir: &Path) -> Flux3KleinT2IModels {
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
        Flux3KleinT2IModels {
            text_encoder: pick(
                "text_encoders",
                &[
                    "qwen3vl_4b_fp8_scaled.safetensors",
                    "qwen3vl_4b_nvfp4.safetensors",
                ],
            ),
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
                placeholder: Some("描述画面主体、光线、构图与细节... (Ctrl+Enter 生成)"),
                description: Some("FLUX.3 Klein 为蒸馏步数流匹配模型，无需负向提示词 / CFG"),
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
                key: "resolution",
                label: "输出分辨率 (16 的倍数)",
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
                        label: "2MP 1:1",
                        tag: "1440×1440",
                        width: 1440,
                        height: 1440,
                    },
                    ResolutionPreset {
                        label: "2K 16:9",
                        tag: "2560×1440",
                        width: 2560,
                        height: 1440,
                    },
                    ResolutionPreset {
                        label: "4MP 1:1",
                        tag: "2048×2048",
                        width: 2048,
                        height: 2048,
                    },
                    ResolutionPreset {
                        label: "2K 9:16",
                        tag: "1440×2560",
                        width: 1440,
                        height: 2560,
                    },
                ]),
            },
            FieldSpec {
                key: "steps",
                label: "去噪步数 (Steps)",
                group: "sampling",
                widget: "integer",
                default: json!(16),
                required: false,
                placeholder: None,
                description: Some("官方推荐 16 步蒸馏流映射（无 CFG）"),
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
                label: "时间步偏移 Alpha",
                group: "sampling",
                widget: "number",
                default: json!(16.0),
                required: false,
                placeholder: None,
                description: Some("mu = ln(alpha)；官方工作流默认 16.0（模型参考值 6.93）"),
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
                default: json!(8),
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
                description: Some("中低分辨率单步静态图复用，超高分辨率自动防 WDDM TDR 回退"),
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

impl RegisteredRecipe for Flux3KleinT2IRegistered {
    fn id(&self) -> &'static str {
        "flux3_klein/t2i"
    }

    fn descriptor(&self, models_dir: &Path) -> RecipeDescriptorJson {
        let default_models = Self::default_models(models_dir);
        let default_models_val = serde_json::to_value(&default_models).unwrap_or_else(|_| json!({}));
        let default_params_val =
            serde_json::to_value(Flux3KleinT2IParams::default()).unwrap_or_else(|_| json!({}));

        RecipeDescriptorJson {
            id: self.id(),
            family: "flux3_klein",
            label: "FLUX.3 Klein · Text-to-Image",
            description: "BFL 官方混合精度 NVFP4+BF16 流映射文生图管线：Qwen3-VL-4B (8层特征 20480d) + FLUX.3 Klein DiT (16步无CFG + 静态 CUDA Graph) + FLUX.2 Tiled VAE。",
            residency_options: vec!["dit_resident", "all_resident", "stage_partitioned"],
            model_schema: vec![
                ModelFieldSpec {
                    key: "text_encoder",
                    label: "文本编码器 (Qwen3-VL-4B)",
                    kind: "model_file",
                    category: "text_encoders",
                    required: true,
                },
                ModelFieldSpec {
                    key: "dit",
                    label: "扩散主干 (FLUX.3 Klein DiT)",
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
        let mut models: Flux3KleinT2IModels = if req.models.is_null() {
            Flux3KleinT2IModels::default()
        } else {
            serde_json::from_value(req.models)
                .map_err(|e| anyhow!("Invalid flux3_klein/t2i models config: {e}"))?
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

        let tokenizer = Krea2Tokenizer::from_embedded()?;
        let handle = flux3_ffi::create_flux3_klein_t2i(
            device_id,
            &te_path.to_string_lossy(),
            &dit_path.to_string_lossy(),
            &vae_path.to_string_lossy(),
            residency_code,
        )
        .map_err(|e| anyhow!("load flux3_klein/t2i failed: {e}"))?;

        let device_arch = crate::ffi::core::ffi::query_device_arch(device_id).unwrap_or(120);
        let startup_load_ms = handle.startup_load_ms();
        Ok(Box::new(Flux3KleinT2ILoaded {
            device_arch,
            residency: req.residency,
            startup_load_ms,
            models,
            te_path,
            dit_path,
            vae_path,
            tokenizer,
            handle: Mutex::new(SendFlux3KleinHandle(handle)),
        }))
    }
}

struct Flux3KleinT2ILoaded {
    device_arch: i32,
    residency: String,
    startup_load_ms: f64,
    models: Flux3KleinT2IModels,
    te_path: PathBuf,
    dit_path: PathBuf,
    vae_path: PathBuf,
    tokenizer: Krea2Tokenizer,
    handle: Mutex<SendFlux3KleinHandle>,
}

impl LoadedRecipe for Flux3KleinT2ILoaded {
    fn id(&self) -> &'static str {
        "flux3_klein/t2i"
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
        let _ = Flux3KleinT2IParams::parse_and_validate(params)?;
        Ok(())
    }

    fn pipeline_spec(&self, output_dir: Option<&Path>) -> Value {
        let te_name = file_basename(&self.te_path.to_string_lossy());
        let dit_name = file_basename(&self.dit_path.to_string_lossy());
        let vae_name = file_basename(&self.vae_path.to_string_lossy());
        let te_prec = infer_te_precision(&te_name);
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
                    "subtitle": "Embedded Qwen3-VL BPE",
                    "kind": "input",
                    "precision": "UTF-8 / BPE (pad×80)",
                    "details": {
                        "Template": "FLUX.3 ChatML (user -> assistant)",
                        "CFG": "Distilled Flow-Map (1 pass/step)"
                    }
                },
                {
                    "id": "text_encoder",
                    "stage": "text_encode",
                    "title": "Qwen3-VL-4B",
                    "subtitle": te_name,
                    "kind": "encoder",
                    "precision": te_prec,
                    "details": {
                        "Weights": te_name,
                        "Precision": te_prec,
                        "Hidden Layers": "Layers 4,8,12,16,20,24,28,32 (20480d)",
                        "Residency": te_res
                    }
                },
                {
                    "id": "dit",
                    "stage": "denoise",
                    "title": "FLUX.3 Klein DiT",
                    "subtitle": dit_name,
                    "kind": "diffusion",
                    "precision": if self.device_arch >= 120 { "Mixed BF16 + W4A4/W4A8 NVFP4 + CUDA Graph" } else { "Mixed BF16 + W4A8 NVFP4 + CUDA Graph" },
                    "details": {
                        "Weights": dit_name,
                        "Precision": if self.device_arch >= 120 {
                            "Official BFL Mixed BF16 + SM120 Hybrid W4A4/W4A8 NVFP4"
                        } else {
                            "Official BFL Mixed BF16 + SM89 W4A8 NVFP4"
                        },
                        "Architecture": "5 Early + 28 Joint Parallel Blocks (3072d)",
                        "Execution": "Static Parameterized CUDA Graph",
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
                { "from": "prompt", "to": "text_encoder", "label": "token_ids (pad×80)" },
                { "from": "text_encoder", "to": "dit", "label": "context [L, 20480]" },
                { "from": "dit", "to": "vae", "label": "latents [128, H/16, W/16]" },
                { "from": "vae", "to": "output", "label": "RGB8 [H, W, 3]" }
            ]
        })
    }

    fn generate(
        &self,
        request_id: &str,
        params_val: &Value,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<GeneratedOutput> {
        if cancel.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before execution");
        }
        let mut p = Flux3KleinT2IParams::parse_and_validate(params_val)?;
        let seed = p
            .seed
            .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF);
        p.seed = Some(seed);

        let (token_ids, valid_len) = self.tokenizer.encode_flux3(&p.prompt);

        let req = flux3_ffi::T2IRequestFfi {
            token_ids,
            valid_len,
            width: p.width,
            height: p.height,
            steps: p.steps,
            alpha: p.alpha,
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
                "seed": seed,
                "valid_tokens": valid_len,
                "padded_tokens": req.token_ids.len(),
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
    fn validates_flux3_klein_t2i_params_and_schema() {
        let valid = Flux3KleinT2IParams::parse_and_validate(&json!({
            "prompt": "A fox in a sunlit forest",
            "width": 1024,
            "height": 1024,
            "steps": 16,
            "alpha": 16.0,
            "image_format": "JPG"
        }))
        .expect("valid params");
        assert_eq!(valid.image_format, "jpeg");
        assert_eq!(valid.alpha, 16.0);
        assert!(valid.use_cuda_graph);

        assert!(Flux3KleinT2IParams::parse_and_validate(&json!({ "prompt": "   " })).is_err());
        assert!(
            Flux3KleinT2IParams::parse_and_validate(&json!({ "prompt": "ok", "width": 1000, "height": 1000 })).is_err()
        );
        assert!(Flux3KleinT2IParams::parse_and_validate(&json!({ "prompt": "ok", "steps": 0 })).is_err());
        assert!(
            Flux3KleinT2IParams::parse_and_validate(&json!({ "prompt": "ok", "alpha": 0.0 })).is_err()
        );

        let reg = RecipeRegistry::with_compiled_recipes();
        assert!(reg.ids().contains(&"flux3_klein/t2i"));
        let desc = reg
            .get("flux3_klein/t2i")
            .unwrap()
            .descriptor(Path::new("models"));
        assert_eq!(desc.model_schema.len(), 3);
        assert!(!desc.request_schema.is_empty());
    }
}
