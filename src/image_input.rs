use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};
use std::fs;
use std::path::{Path, PathBuf};

/// Decoded source image in memory.
pub struct LoadedImage {
    pub img: DynamicImage,
    pub orig_width: u32,
    pub orig_height: u32,
    pub summary: String,
}

fn safe_contained_filename(dir: &Path, filename: &str) -> Result<PathBuf> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.starts_with('.')
        || filename.contains('\0')
    {
        bail!("Invalid gallery image filename: {filename}");
    }
    let root = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let dest = root.join(filename);
    if dest.parent() != Some(root.as_path()) {
        bail!("Gallery image path escapes output directory: {filename}");
    }
    if !dest.is_file() {
        bail!("Gallery image not found: {filename}");
    }
    Ok(dest)
}

/// Decode an image reference from a recipe parameter string:
///   - `data:image/...;base64,<payload>` (Web UI & HTTP API)
///   - `output:<filename>` (contained inside `output_dir`, safe over HTTP)
///   - local filesystem path (CLI only, when `allow_local_paths == true`)
pub fn decode_image_spec(
    raw: &str,
    output_dir: Option<&Path>,
    allow_local_paths: bool,
) -> Result<LoadedImage> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Image input cannot be empty.");
    }

    let (bytes, label_kind) = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((header, payload)) = rest.split_once(',') else {
            bail!("Invalid data URL image input (missing comma separator).");
        };
        if !header.to_ascii_lowercase().contains(";base64") {
            bail!("Only base64-encoded data:image/... URLs are supported.");
        }
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .map_err(|e| anyhow!("Failed to decode base64 image data: {e}"))?;
        (decoded, None)
    } else if let Some(fname) = trimmed.strip_prefix("output:") {
        let dir = output_dir.ok_or_else(|| {
            anyhow!("Cannot resolve 'output:{fname}': output directory is not configured.")
        })?;
        let path = safe_contained_filename(dir, fname.trim())?;
        let data = fs::read(&path)
            .with_context(|| format!("read gallery image {}", path.display()))?;
        (data, Some(format!("output:{}", fname.trim())))
    } else {
        if !allow_local_paths {
            bail!(
                "Local filesystem image paths are not allowed via HTTP API; upload image as data:image/...;base64,... or reference output:<filename>."
            );
        }
        let path = PathBuf::from(trimmed);
        if !path.is_file() {
            bail!("Input image file not found: {}", path.display());
        }
        let data = fs::read(&path)
            .with_context(|| format!("read input image {}", path.display()))?;
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| trimmed.to_string());
        (data, Some(fname))
    };

    let img = image::load_from_memory(&bytes)
        .map_err(|e| anyhow!("Failed to decode input image (PNG/JPEG/WebP): {e}"))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        bail!("Input image has zero dimensions.");
    }
    let summary = label_kind.unwrap_or_else(|| format!("[uploaded image {w}x{h}]"));
    Ok(LoadedImage {
        img,
        orig_width: w,
        orig_height: h,
        summary,
    })
}

pub fn align_dim_multiple(v: u32, multiple: u32) -> i32 {
    let m = multiple.max(1);
    let rounded = ((v + m / 2) / m).max(1) * m;
    rounded as i32
}

/// Resize image to exact `(target_w, target_h)` using Lanczos3 and return RGB8 bytes.
pub fn resize_to_rgb8(img: &DynamicImage, target_w: i32, target_h: i32) -> Vec<u8> {
    let tw = target_w.max(1) as u32;
    let th = target_h.max(1) as u32;
    let rgb = if img.width() == tw && img.height() == th {
        img.to_rgb8()
    } else {
        img.resize_exact(tw, th, FilterType::Lanczos3).to_rgb8()
    };
    rgb.into_raw()
}

/// Resize preserving aspect ratio to match ComfyUI `ReferenceMultiLatent` target megapixels
/// (`scale = sqrt(mp * 1024 * 1024 / (w * h))`), rounded to `align` (16), returning `(w, h, rgb8)`.
/// When `target_megapixels <= 0.0`, keeps original dimensions rounded to `align`.
pub fn resize_by_megapixels_rgb8(
    img: &DynamicImage,
    target_megapixels: f32,
    align: u32,
) -> (i32, i32, Vec<u8>) {
    let (w0, h0) = img.dimensions();
    let (tw, th) = if target_megapixels > 0.0 {
        let scale = ((target_megapixels as f64) * 1024.0 * 1024.0 / ((w0 as f64) * (h0 as f64)))
            .sqrt();
        let rw = (w0 as f64 * scale).round().max(align as f64) as u32;
        let rh = (h0 as f64 * scale).round().max(align as f64) as u32;
        (align_dim_multiple(rw, align), align_dim_multiple(rh, align))
    } else {
        (align_dim_multiple(w0, align), align_dim_multiple(h0, align))
    };
    let rgb = resize_to_rgb8(img, tw, th);
    (tw, th, rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::encode_image_bytes;

    #[test]
    fn decodes_data_url_and_blocks_http_local_paths() {
        let rgb = vec![128u8; 32 * 24 * 3];
        let (png, _) = encode_image_bytes(&rgb, 32, 24, "png", 1, 95, None).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let data_url = format!("data:image/png;base64,{b64}");

        let loaded = decode_image_spec(&data_url, None, false).expect("decode data url");
        assert_eq!((loaded.orig_width, loaded.orig_height), (32, 24));
        assert!(loaded.summary.contains("32x24"));

        // Local filesystem path rejected when allow_local_paths == false
        assert!(decode_image_spec("/etc/hosts", None, false).is_err());
        assert!(decode_image_spec("output:../secret.png", Some(Path::new(".")), false).is_err());

        // Aspect-preserving resize to ~1MP aligned to 16
        let (rw, rh, buf) = resize_by_megapixels_rgb8(&loaded.img, 0.0625, 16);
        assert_eq!(rw % 16, 0);
        assert_eq!(rh % 16, 0);
        assert_eq!(buf.len(), (rw as usize) * (rh as usize) * 3);
    }
}
