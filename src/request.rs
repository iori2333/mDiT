use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadRecipeRequest {
    pub recipe: String,
    #[serde(default = "default_residency")]
    pub residency: String,
    /// Recipe-defined model mapping (validated & resolved by the target recipe).
    #[serde(default = "default_empty_obj")]
    pub models: Value,
    /// Optional device ordinals override (e.g. `[0, 1]`). Omit to inherit server/CLI devices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devices: Option<Vec<i32>>,
    /// Optional parallel execution mode override (`"auto" | "dp" | "pp"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel: Option<String>,
}

fn default_residency() -> String {
    "dit_resident".to_string()
}

fn default_empty_obj() -> Value {
    json!({})
}

/// Canonical on-disk Request JSON binding a recipe, its model configuration,
/// and its recipe-defined request `params` object.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MditRequestFile {
    pub recipe: String,
    #[serde(default = "default_residency")]
    pub residency: String,
    #[serde(default = "default_empty_obj")]
    pub models: Value,
    #[serde(default = "default_empty_obj")]
    pub params: Value,
}

impl MditRequestFile {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("read request JSON {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse mdit request JSON {}", path.display()))?;
        if parsed.recipe.trim().is_empty() {
            bail!("Request JSON missing 'recipe' field");
        }
        if !parsed.params.is_object() {
            bail!("Request JSON 'params' must be a JSON object");
        }
        Ok(parsed)
    }

    pub fn to_load_request(&self) -> LoadRecipeRequest {
        LoadRecipeRequest {
            recipe: self.recipe.clone(),
            residency: self.residency.clone(),
            models: self.models.clone(),
            devices: None,
            parallel: None,
        }
    }

    pub fn write_to_dir(&self, dir: &Path) -> Result<PathBuf> {
        let dest = dir.join("request.json");
        let text = serde_json::to_string_pretty(self)?;
        fs::write(&dest, text)
            .with_context(|| format!("write request JSON {}", dest.display()))?;
        Ok(dest)
    }
}

pub fn default_models_dir() -> PathBuf {
    let cwd = PathBuf::from("models");
    if cwd.is_dir() {
        return cwd;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("models");
            if sibling.is_dir() {
                return sibling;
            }
            if let Some(repo) = dir.parent().and_then(|p| p.parent()) {
                let candidate = repo.join("models");
                if candidate.is_dir() {
                    return candidate;
                }
            }
        }
    }
    cwd
}

/// Resolve a model path relative to `models_dir` (or fallback category subdir)
/// with strict containment validation for API callers.
pub fn resolve_model_path(
    models_dir: &Path,
    default_subdir: &str,
    raw: &str,
    allow_absolute: bool,
) -> Result<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Model path cannot be empty");
    }
    let normalized = trimmed.replace('\\', "/");
    let p = PathBuf::from(&normalized);
    if p.is_absolute() {
        if !allow_absolute {
            bail!("Absolute model paths are not allowed via HTTP API: {raw}");
        }
        if !p.is_file() {
            bail!("Model file not found: {}", p.display());
        }
        return Ok(p);
    }

    if normalized.contains("..") || normalized.starts_with('/') {
        bail!("Invalid relative model path: {raw}");
    }

    let root = models_dir
        .canonicalize()
        .unwrap_or_else(|_| models_dir.to_path_buf());

    let direct = root.join(&normalized);
    let candidate = if direct.is_file() {
        direct
    } else {
        root.join(default_subdir).join(&normalized)
    };

    if !candidate.is_file() {
        bail!("Model file not found under {}: {raw}", models_dir.display());
    }
    let canon = candidate.canonicalize().unwrap_or(candidate);
    if !canon.starts_with(&root) {
        bail!("Resolved model path escapes models directory: {raw}");
    }
    Ok(canon)
}

fn scan_category(models_dir: &Path, subdir: &str) -> Vec<String> {
    let base = models_dir.join(subdir);
    if !base.is_dir() {
        return Vec::new();
    }
    let mut results = Vec::new();
    fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(root, &p, out);
            } else if p.is_file() {
                let is_st = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("safetensors"))
                    .unwrap_or(false);
                if is_st {
                    if let Ok(rel) = p.strip_prefix(root) {
                        out.push(rel.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
    }
    walk(models_dir, &base, &mut results);
    results.sort();
    results
}

#[derive(Debug, Clone, Serialize)]
pub struct ScannedModels {
    pub models_dir: String,
    pub categories: serde_json::Map<String, Value>,
}

pub fn scan_models_dir(models_dir: &Path) -> ScannedModels {
    let mut categories = serde_json::Map::new();
    for cat in [
        "diffusion_models",
        "text_encoders",
        "vae",
        "loras",
        "latent_upscale_models",
    ] {
        categories.insert(cat.to_string(), json!(scan_category(models_dir, cat)));
    }
    ScannedModels {
        models_dir: models_dir.display().to_string(),
        categories,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_request_json() {
        let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
        for (file, expected_recipe) in [
            ("krea2_t2i_request.example.json", "krea2/t2i"),
            ("krea2_i2i_request.example.json", "krea2/i2i"),
            ("flux3_klein_t2i_request.example.json", "flux3_klein/t2i"),
            ("flux3_klein_i2i_request.example.json", "flux3_klein/i2i"),
            ("moss_image_t2i_request.example.json", "moss_image/t2i"),
            ("moss_image_i2i_request.example.json", "moss_image/i2i"),
        ] {
            let req = MditRequestFile::from_file(&examples_dir.join(file))
                .unwrap_or_else(|e| panic!("parse {file}: {e}"));
            assert_eq!(req.recipe, expected_recipe);
            assert!(req.params.is_object());
            assert!(req.models.is_object());
        }
    }

    #[test]
    fn resolve_model_path_enforces_containment_and_scans() {
        let root = std::env::temp_dir().join(format!("mdit_req_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("diffusion_models")).unwrap();
        fs::create_dir_all(root.join("loras").join("pack")).unwrap();
        fs::write(root.join("diffusion_models").join("m.safetensors"), b"ok").unwrap();
        fs::write(root.join("loras").join("pack").join("a.safetensors"), b"ok").unwrap();
        fs::write(root.join("loras").join("pack").join("ignore.txt"), b"no").unwrap();

        // Relative direct & category-fallback paths succeed
        assert!(resolve_model_path(&root, "diffusion_models", "diffusion_models/m.safetensors", false).is_ok());
        assert!(resolve_model_path(&root, "diffusion_models", "m.safetensors", false).is_ok());
        assert!(resolve_model_path(&root, "loras", "pack/a.safetensors", false).is_ok());

        // Directory traversal & disallowed absolute paths fail
        assert!(resolve_model_path(&root, "diffusion_models", "../Cargo.toml", false).is_err());
        let abs = root.join("diffusion_models").join("m.safetensors");
        assert!(resolve_model_path(&root, "diffusion_models", &abs.to_string_lossy(), false).is_err());
        assert!(resolve_model_path(&root, "diffusion_models", &abs.to_string_lossy(), true).is_ok());

        // Scan discovers only .safetensors
        let scanned = scan_models_dir(&root);
        assert_eq!(
            scanned.categories["diffusion_models"],
            json!(["diffusion_models/m.safetensors"])
        );
        assert_eq!(
            scanned.categories["loras"],
            json!(["loras/pack/a.safetensors"])
        );

        let _ = fs::remove_dir_all(&root);
    }
}
