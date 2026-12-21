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
        }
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
    for cat in ["diffusion_models", "text_encoders", "vae", "loras"] {
        categories.insert(cat.to_string(), json!(scan_category(models_dir, cat)));
    }
    ScannedModels {
        models_dir: models_dir.display().to_string(),
        categories,
    }
}
