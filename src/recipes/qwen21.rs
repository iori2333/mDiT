use super::*;
use crate::ffi::qwen21::{ffi, Sink};
use crate::request::resolve_model_path;
use crate::tokenizer::Krea2Tokenizer;
use anyhow::{ensure, Context};
use serde_json::json;
use std::time::Instant;
struct Recipe(bool);
struct Loaded {
    session: std::sync::Mutex<cxx::UniquePtr<ffi::Session>>,
    residency: String,
    id: &'static str,
    device: i32,
    models: Value,
    paths: Vec<String>,
    tokenizer: Krea2Tokenizer,
    lora_paths: Vec<String>,
    strengths: Vec<f32>,
}
pub fn register(reg: &mut RecipeRegistry) {
    for image in [false, true] {
        reg.register(Box::new(Recipe(image)))
    }
}
const FILES: [(&str, &str, &str, &str); 3] = [
    (
        "text_encoder",
        "Text encoder",
        "text_encoders",
        "qwen3vl_8b_int8_convrot.safetensors",
    ),
    (
        "dit",
        "DiT",
        "diffusion_models",
        "qwen_image_2.1_int8_convrot.safetensors",
    ),
    ("vae", "VAE", "vae", "qwen_image_2.1_vae_bf16.safetensors"),
];
fn field(
    key: &'static str,
    label: &'static str,
    widget: &'static str,
    default: Value,
) -> FieldSpec {
    FieldSpec {
        key,
        label,
        widget,
        group: if widget == "image_list" || widget == "image" || widget == "textarea" {
            "primary"
        } else {
            "sampling"
        },
        default,
        required: true,
        placeholder: None,
        description: None,
        rows: None,
        min: (widget == "image_list").then_some(1.0),
        max: (widget == "image_list").then_some(16.0),
        step: None,
        options: None,
        width_key: None,
        height_key: None,
        presets: None,
    }
}
impl RegisteredRecipe for Recipe {
    fn id(&self) -> &'static str {
        if self.0 {
            "qwen_image21/i2i"
        } else {
            "qwen_image21/t2i"
        }
    }
    fn descriptor(&self, _: &Path) -> RecipeDescriptorJson {
        let mut models = json!({});
        let mut fields = vec![field("prompt", "Prompt", "textarea", json!(""))];
        if self.0 {
            fields.push(field(
                "reference_images",
                "References (first image is the base)",
                "image_list",
                json!([]),
            ));
            let mut mask = field(
                "mask",
                "Mask • white edits, black preserves",
                "image",
                json!(""),
            );
            mask.required = false;
            fields.push(mask)
        }
        for (key, label, default, min, max, step) in [
            ("width", "Width", 768, 256, 4096, 16),
            ("height", "Height", 768, 256, 4096, 16),
            ("steps", "Steps", 40, 1, 100, 1),
        ] {
            let mut f = field(key, label, "integer", json!(default));
            f.min = Some(min as f64);
            f.max = Some(max as f64);
            f.step = Some(step as f64);
            fields.push(f)
        }
        fields.push(field("seed", "Seed", "seed", json!(42)));
        let mut params = json!({});
        for f in &fields {
            params[f.key] = f.default.clone();
        }
        let mut schema: Vec<ModelFieldSpec> = FILES
            .iter()
            .map(|&(key, label, category, file)| {
                models[key] = json!(format!("{category}/{file}"));
                ModelFieldSpec {
                    key,
                    label,
                    category,
                    required: true,
                    kind: "model_file",
                }
            })
            .collect();
        models["loras"] = json!([]);
        schema.push(ModelFieldSpec {
            key: "loras",
            label: "Qwen 2.1 DiT LoRA",
            category: "loras",
            kind: "lora_list",
            required: false,
        });
        RecipeDescriptorJson {
            id: self.id(),
            family: "qwen_image21",
            label: if self.0 {
                "Qwen-Image 2.1 Edit"
            } else {
                "Qwen-Image 2.1"
            },
            description: "Native CUDA • INT8 ConvRot • Euler CFG 1 • up to 4096 × 4096 • 1–16 RGB references for editing",
            residency_options: vec!["stage_partitioned", "dit_resident"],
            model_schema: schema,
            request_schema: fields,
            default_load: LoadRecipeRequest {
                recipe: self.id().into(),
                residency: "stage_partitioned".into(),
                models,
            },
            default_params: params,
        }
    }
    fn load(
        &self,
        device: i32,
        root: &Path,
        mut req: LoadRecipeRequest,
        allow: bool,
    ) -> Result<Box<dyn LoadedRecipe>> {
        ensure!(req.models.is_object(), "Expected a model mapping");
        let directory = root.canonicalize()?;
        let display = |path: &Path| {
            path.strip_prefix(&directory)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/")
        };
        let mut paths = vec![];
        for (key, _, cat, name) in FILES {
            let path = resolve_model_path(
                root,
                cat,
                match req.models.get(key) {
                    Some(value) => value.as_str().context("Expected model path")?,
                    None => name,
                },
                allow,
            )?;
            ensure!(
                path.file_name().and_then(|s| s.to_str()) == Some(name),
                "Expected {name}"
            );
            paths.push(path.to_string_lossy().into_owned());
            req.models[key] = json!(display(&path));
        }
        let mut lora_paths = vec![];
        let mut strengths = vec![];
        if let Some(adapters) = req.models.get_mut("loras") {
            let adapters = adapters.as_array_mut().context("LoRAs must be an array")?;
            ensure!(adapters.len() <= 8, "At most 8 LoRAs");
            for l in adapters {
                let strength = match l.get("strength") {
                    Some(v) => v.as_f64().context("Invalid LoRA strength")?,
                    None => 1.,
                };
                ensure!(
                    (-4.0..=4.0).contains(&strength),
                    "LoRA strength outside -4 to 4"
                );
                if strength == 0. {
                    continue;
                }
                let raw = l["path"].as_str().context("Expected a LoRA path")?;
                let path = resolve_model_path(root, "loras", raw, allow)?;
                l["path"] = json!(display(&path));
                lora_paths.push(path.to_string_lossy().into_owned());
                strengths.push(strength as f32);
            }
        }
        ensure!(
            matches!(req.residency.as_str(), "stage_partitioned" | "dit_resident"),
            "Qwen-Image 2.1 supports stage_partitioned or dit_resident"
        );
        let session = ffi::make_session(device, req.residency == "dit_resident")?;
        Ok(Box::new(Loaded {
            session: std::sync::Mutex::new(session),
            residency: req.residency,
            lora_paths,
            strengths,
            id: self.id(),
            device,
            models: req.models,
            paths,
            tokenizer: Krea2Tokenizer::from_embedded()?,
        }))
    }
}
#[derive(serde::Deserialize)]
struct Args {
    prompt: String,
    width: i32,
    height: i32,
    steps: i32,
    input_image: Option<String>,
    #[serde(default)]
    reference_images: Vec<String>,
    #[serde(default)]
    mask: String,
    seed: Option<u64>,
}
impl LoadedRecipe for Loaded {
    fn id(&self) -> &'static str {
        self.id
    }
    fn residency(&self) -> &str {
        &self.residency
    }
    fn startup_load_ms(&self) -> f64 {
        0.
    }
    fn models_json(&self) -> Value {
        self.models.clone()
    }
    fn pipeline_spec(&self, _: Option<&Path>) -> Value {
        json!({"recipe":self.id,"nodes":[
 {"id":"text_encoder","title":"Qwen3-VL 8B","kind":"encoder","precision":"INT8","stage":"text_encode","subtitle":"36 layers","details":{}},
 {"id":"dit","title":"Qwen-Image 2.1","kind":"dit","precision":"INT8","stage":"denoise","subtitle":"32 layers","details":{}},
 {"id":"vae","title":"Qwen VAE","kind":"decoder","precision":"BF16","stage":"vae_decode","subtitle":"64 channels","details":{}}],
 "edges":[{"from":"text_encoder","to":"dit","label":"context"},{"from":"dit","to":"vae","label":"latents"}]})
    }
    fn validate_params(&self, p: &Value) -> Result<()> {
        let a: Args = serde_json::from_value(p.clone())?;
        ensure!(
            !a.prompt.trim().is_empty() && a.prompt.len() <= 8192,
            "Prompt required (up to 8192 bytes)"
        );
        ensure!(
            [a.width, a.height]
                .iter()
                .all(|x| (256..=4096).contains(x) && x % 16 == 0),
            "Use multiples of 16 from 256 to 4096"
        );
        ensure!((1..=100).contains(&a.steps), "Invalid steps");
        if self.id.ends_with("i2i") {
            ensure!(
                (1..=16).contains(&a.reference_images.len())
                    || (a.reference_images.is_empty()
                        && !a.input_image.as_deref().unwrap_or("").is_empty()),
                "Use 1 to 16 reference images"
            );
        } else {
            ensure!(
                a.mask.is_empty() && a.reference_images.is_empty() && a.input_image.is_none(),
                "Use i2i for image input"
            );
        }
        Ok(())
    }
    fn generate(
        &self,
        request_id: &str,
        p: &Value,
        ctx: &GenerateContext,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<GeneratedOutput> {
        self.validate_params(p)?;
        let start = Instant::now();
        let a: Args = serde_json::from_value(p.clone())?;
        let (width, height, steps) = (a.width, a.height, a.steps);
        use image::imageops::FilterType;
        let mut rgb = Vec::new();
        let mut widths = vec![];
        let mut heights = vec![];
        let mut mask = Vec::new();
        let mut base = Vec::new();
        let check_cancel = || -> Result<()> {
            ensure!(
                !cancel.load(std::sync::atomic::Ordering::Relaxed),
                "MDIT_CANCELLED: Qwen21"
            );
            Ok(())
        };
        let decode = |name: &str| {
            check_cancel()?;
            crate::image_input::decode_image_spec(
                name,
                ctx.output_dir.as_deref(),
                ctx.allow_local_image_paths,
            )
            .map(|v| v.img)
        };
        if self.id.ends_with("i2i") {
            let mut refs = a.reference_images;
            if refs.is_empty() {
                refs.push(a.input_image.context("Missing reference")?);
            }
            if !a.mask.is_empty() {
                let m = decode(&a.mask)?;
                mask = m
                    .resize_exact(width as u32, height as u32, FilterType::Nearest)
                    .to_luma8()
                    .into_raw();
                ensure!(
                    mask.iter().any(|x| *x > 0),
                    "Empty mask: paint white where you want to edit"
                );
            }
            // Bound the total reference KV cache independently of the target grid.
            let budget = (if width * height > 4194304 {
                524288.0
            } else {
                1048576.0
            }) / refs.len() as f64;
            for (i, name) in refs.iter().enumerate() {
                let img = decode(name)?;
                if i == 0 && !mask.is_empty() {
                    base = img
                        .resize_exact(width as u32, height as u32, FilterType::Lanczos3)
                        .to_rgb8()
                        .into_raw();
                }
                let ratio = (img.width() as f64 / img.height() as f64).clamp(0.125, 8.0);
                let pixels = budget.min((width * height) as f64);
                let dim = |size: f64| ((size / 32.).round() as i32).clamp(2, 64) * 32;
                let w = dim((pixels * ratio).sqrt());
                let h = dim((pixels / ratio).sqrt());
                widths.push(w);
                heights.push(h);
                rgb.extend(
                    img.resize_exact(w as u32, h as u32, FilterType::Lanczos3)
                        .to_rgb8()
                        .into_raw(),
                );
            }
        }
        let (ids, cut, slots) = self.tokenizer.qwen21_tokens(&a.prompt, widths.len());
        ensure!(ids.len() <= 1024, "Input exceeds 1024 tokens");
        let mut seeds = ctx.batch_seeds.clone();
        if seeds.is_empty() {
            seeds.push(a.seed.unwrap_or_else(rand::random))
        }
        let stages = Arc::new(std::sync::Mutex::new([0f64; 6]));
        let mut images = vec![];
        let mut denoise_ms = 0.;
        let batch_size = seeds.len();
        let mut j = ffi::Params {
            te: self.paths[0].clone(),
            dit: self.paths[1].clone(),
            vae: self.paths[2].clone(),
            ids,
            cut,
            slots,
            widths,
            heights,
            mask,
            base,
            lora_paths: self.lora_paths.clone(),
            strengths: self.strengths.clone(),
            width,
            height,
            steps,
            device: self.device,
            seed: 0,
        };
        for (index, seed) in seeds.into_iter().enumerate() {
            check_cancel()?;
            j.seed = seed;
            let mut out = vec![0; (width * height * 3) as usize];
            emit(
                "started",
                json!({"request_id":request_id,"recipe":self.id,"width":width,"height":height,"steps":steps,"seed":seed}),
            );
            let cb = emit.clone();
            let rid = request_id.to_owned();
            let mut last = Instant::now();
            let elapsed = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let counter = elapsed.clone();
            let totals = stages.clone();
            let mut sink = Sink {
                cancel: cancel.clone(),
                emit: Box::new(move |step| {
                    let ms = last.elapsed().as_secs_f64() * 1000.;
                    last = Instant::now();
                    if step <= 0 {
                        totals.lock().unwrap()[(-step) as usize] += ms;
                    }
                    if step > 0 {
                        counter
                            .fetch_add((ms * 1000.) as u64, std::sync::atomic::Ordering::Relaxed);
                        cb(
                            "progress",
                            json!({"request_id":rid,"stage":"denoise","step":step,"total_steps":steps,"step_ms":ms,"elapsed_ms":start.elapsed().as_secs_f64()*1000.,"progress":step as f64/steps as f64,"image_index":index,"batch_size":batch_size}),
                        );
                    }
                }),
            };
            let mut session = self
                .session
                .lock()
                .map_err(|_| anyhow::anyhow!("Qwen session poisoned"))?;
            ffi::infer(session.pin_mut(), &j, &rgb, &mut out, &mut sink)?;
            drop(session);
            denoise_ms += elapsed.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.;
            check_cancel()?;
            if !j.mask.is_empty() {
                for ((dst, src), &alpha) in out
                    .chunks_exact_mut(3)
                    .zip(j.base.chunks_exact(3))
                    .zip(&j.mask)
                {
                    for c in 0..3 {
                        dst[c] = ((dst[c] as u32 * alpha as u32
                            + src[c] as u32 * (255 - alpha as u32)
                            + 127)
                            / 255) as u8;
                    }
                }
            }
            images.push(GeneratedImage { seed, rgb_u8: out });
        }
        let totals = stages.lock().unwrap();
        let timings = json!({"vae_encode_ms":totals[2],"encode_text_ms":totals[3],"prepare_cond_ms":totals[0],"vae_decode_ms":totals[5],"denoise_ms":denoise_ms,"total_ms":start.elapsed().as_secs_f64()*1000.});
        eprintln!("[qwen21] {timings}");
        Ok(GeneratedOutput {
            width,
            height,
            image_format: "png".into(),
            png_compress: 1,
            jpeg_quality: 95,
            images,
            videos: Vec::new(),
            timings,
            resolved_params: p.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_descriptor_exposes_only_supported_modes() {
        for edit in [false, true] {
            let recipe = Recipe(edit);
            let d = recipe.descriptor(Path::new("."));
            assert_eq!(d.residency_options, ["stage_partitioned", "dit_resident"]);
            assert_eq!(d.default_load.residency, "stage_partitioned");
            assert_eq!(d.default_load.recipe, recipe.id());
            assert_eq!(d.default_params.get("reference_images").is_some(), edit);
        }
    }

    #[test]
    fn token_cache_key_distinguishes_prompt_and_reference_layout() {
        let tok = Krea2Tokenizer::from_embedded().unwrap();
        let (ids, cut, slots) = tok.qwen21_tokens("blue teapot", 0);
        assert!(slots.is_empty());
        assert_ne!(ids, tok.qwen21_tokens("orange cat", 0).0);
        let (with_refs, other_cut, slots) = tok.qwen21_tokens("blue teapot", 2);
        assert_ne!(ids, with_refs);
        assert_eq!(cut, other_cut);
        assert_eq!(slots.len(), 2);
        assert!(slots[0] >= cut && slots[0] < slots[1]);
        assert!((slots[1] as usize) < with_refs.len());
    }
}
