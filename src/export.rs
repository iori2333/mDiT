use crate::ffi::core::ffi as core_ffi;
use anyhow::{anyhow, bail, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const COPY_CHUNK: usize = 16 * 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 100_000_000;
const COMFY_NVFP4_QUANT_JSON: &[u8] = br#"{"format":"nvfp4"}"#;

#[derive(Debug, Clone)]
struct TensorSpan {
    offset: u64,
    size: u64,
    shape: Vec<u64>,
    dtype: String,
}

pub struct ExportStats {
    pub output: PathBuf,
    pub source_bytes: u64,
    pub output_bytes: u64,
    pub quantized_layers: usize,
    pub copied_tensors: usize,
    pub min_snr_db: f32,
    pub mean_snr_db: f32,
    pub max_rel_l2_err: f32,
    pub wall_seconds: f64,
}

fn dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "I8" | "U8" | "F8_E4M3" | "BOOL" => Some(1),
        "F16" | "BF16" => Some(2),
        "F32" => Some(4),
        _ => None,
    }
}

fn index_safetensors(path: &Path) -> Result<(BTreeMap<String, TensorSpan>, BTreeMap<String, String>)> {
    let mut fp = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let file_size = fp.metadata()?.len();
    let mut prefix = [0u8; 8];
    fp.read_exact(&mut prefix)?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len == 0 || header_len > MAX_HEADER_BYTES.min(file_size.saturating_sub(8)) {
        bail!("Invalid SafeTensors header size in {}", path.display());
    }
    let mut header_raw = vec![0u8; header_len as usize];
    fp.read_exact(&mut header_raw)?;
    let header: Map<String, Value> =
        serde_json::from_slice(&header_raw).context("parse SafeTensors header JSON")?;

    let payload_start = 8 + header_len;
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();

    for (name, desc) in header {
        if name == "__metadata__" {
            if let Some(obj) = desc.as_object() {
                for (k, v) in obj {
                    let s = v
                        .as_str()
                        .map(|x| x.to_string())
                        .unwrap_or_else(|| v.to_string());
                    metadata.insert(k.clone(), s);
                }
            }
            continue;
        }
        let obj = desc
            .as_object()
            .ok_or_else(|| anyhow!("Invalid tensor descriptor for {name}"))?;
        let dtype = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("Missing dtype for {name}"))?
            .to_string();
        let elem_bytes =
            dtype_bytes(&dtype).ok_or_else(|| anyhow!("Unsupported dtype {dtype} for {name}"))?;
        let shape: Vec<u64> = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("Missing shape for {name}"))?
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| anyhow!("Invalid shape dim in {name}")))
            .collect::<Result<Vec<_>>>()?;
        let offsets = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("Missing data_offsets for {name}"))?;
        if offsets.len() != 2 {
            bail!("Invalid data_offsets for {name}");
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| anyhow!("Invalid start offset for {name}"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| anyhow!("Invalid end offset for {name}"))?;
        let expected: u64 = shape.iter().product::<u64>() * elem_bytes;
        if end < start || (end - start) != expected {
            bail!("Invalid payload size for {name}");
        }
        tensors.insert(
            name,
            TensorSpan {
                offset: payload_start + start,
                size: end - start,
                shape,
                dtype,
            },
        );
    }
    Ok((tensors, metadata))
}

fn read_span(fp: &mut File, span: &TensorSpan) -> Result<Vec<u8>> {
    fp.seek(SeekFrom::Start(span.offset))?;
    let mut buf = vec![0u8; span.size as usize];
    fp.read_exact(&mut buf)?;
    Ok(buf)
}

fn is_quantizable_linear(
    name: &str,
    span: &TensorSpan,
    all: &BTreeMap<String, TensorSpan>,
    skip_prefixes: &[&str],
) -> bool {
    if !name.ends_with(".weight") || span.shape.len() != 2 {
        return false;
    }
    if skip_prefixes.iter().any(|p| name.starts_with(p)) {
        return false;
    }
    if name.contains("embed_tokens") || name.contains("lm_head") {
        return false;
    }
    let (rows, cols) = (span.shape[0], span.shape[1]);
    if (rows % 16) != 0 || (cols % 16) != 0 {
        return false;
    }
    if span.dtype == "F8_E4M3" {
        let scale_key = format!("{}.weight_scale", &name[..name.len() - 7]);
        return all.contains_key(&scale_key);
    }
    span.dtype == "BF16"
}

pub fn export_comfy_nvfp4(
    src_path: &Path,
    dst_path: &Path,
    device_id: i32,
    keep_vision: bool,
) -> Result<ExportStats> {
    let t0 = Instant::now();
    let skip_prefixes: &[&str] = if keep_vision { &[] } else { &["model.visual."] };
    let (spans, src_meta) = index_safetensors(src_path)?;
    let source_bytes = fs::metadata(src_path)?.len();

    let mut quant_weights = Vec::new();
    let mut consumed = HashSet::new();
    for (name, span) in &spans {
        if is_quantizable_linear(name, span, &spans, skip_prefixes) {
            quant_weights.push(name.clone());
            let prefix = &name[..name.len() - 7];
            consumed.insert(name.clone());
            for suffix in [".weight_scale", ".weight_scale_2", ".comfy_quant", ".input_scale"] {
                let k = format!("{prefix}{suffix}");
                if spans.contains_key(&k) {
                    consumed.insert(k);
                }
            }
        }
    }

    let mut copied_keys = Vec::new();
    for name in spans.keys() {
        if consumed.contains(name) {
            continue;
        }
        if !keep_vision && skip_prefixes.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        copied_keys.push(name.clone());
    }

    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let parent_dir = dst_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let tmp_pay_path = parent_dir.join(format!(".mdit_pay_{}.tmp", std::process::id()));
    let tmp_out_path = parent_dir.join(format!(".mdit_out_{}.tmp", std::process::id()));

    let mut header_entries = Map::new();
    let mut out_meta = Map::new();
    for (k, v) in src_meta {
        out_meta.insert(k, Value::String(v));
    }
    out_meta.insert("mdit_format".into(), Value::String("comfy_nvfp4".into()));
    header_entries.insert("__metadata__".into(), Value::Object(out_meta));

    let mut snr_list = Vec::with_capacity(quant_weights.len());
    let mut max_rel_l2 = 0.0f32;
    let mut cursor = 0u64;

    let pb = ProgressBar::new(quant_weights.len() as u64);
    pb.set_style(
        ProgressStyle::with_template("{msg} [{bar:32.cyan/blue}] {pos}/{len} ({eta})")
            .unwrap()
            .progress_chars("=> "),
    );
    pb.set_message("Quantizing NVFP4");

    let write_result: Result<()> = (|| {
        let mut src_fp = File::open(src_path)?;
        let mut pay_out = BufWriter::with_capacity(COPY_CHUNK, File::create(&tmp_pay_path)?);

        for name in &quant_weights {
            let span = &spans[name];
            let rows = span.shape[0] as i32;
            let cols = span.shape[1] as i32;
            let prefix = &name[..name.len() - 7];

            let raw_w = read_span(&mut src_fp, span)?;
            let res = if span.dtype == "F8_E4M3" {
                let sc_span = &spans[&format!("{prefix}.weight_scale")];
                let sc_raw = read_span(&mut src_fp, sc_span)?;
                if sc_span.dtype != "F32" || sc_raw.len() != 4 {
                    bail!("Expected scalar F32 scale for {name}");
                }
                let w_scale = f32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
                core_ffi::quantize_fp8_to_nvfp4(device_id, &raw_w, w_scale, rows, cols, true)?
            } else {
                core_ffi::quantize_bf16_to_nvfp4(device_id, &raw_w, rows, cols, true)?
            };

            snr_list.push(res.snr_db);
            max_rel_l2 = max_rel_l2.max(res.rel_l2_err);

            let s2_bytes = res.scale_2.to_le_bytes();
            let padded_rows = (((rows as u64) + 127) / 128) * 128;
            let padded_cols = ((((cols as u64) / 16) + 3) / 4) * 4;

            let entries: [(&str, &str, Vec<u64>, &[u8]); 4] = [
                (name.as_str(), "U8", vec![rows as u64, (cols / 2) as u64], &res.packed),
                (
                    &format!("{prefix}.weight_scale"),
                    "F8_E4M3",
                    vec![padded_rows, padded_cols],
                    &res.scales_e4m3,
                ),
                (&format!("{prefix}.weight_scale_2"), "F32", vec![], &s2_bytes),
                (
                    &format!("{prefix}.comfy_quant"),
                    "U8",
                    vec![COMFY_NVFP4_QUANT_JSON.len() as u64],
                    COMFY_NVFP4_QUANT_JSON,
                ),
            ];
            for (tname, td, tshape, tbytes) in entries {
                pay_out.write_all(tbytes)?;
                header_entries.insert(
                    tname.to_string(),
                    json!({
                        "dtype": td,
                        "shape": tshape,
                        "data_offsets": [cursor, cursor + tbytes.len() as u64],
                    }),
                );
                cursor += tbytes.len() as u64;
            }
            pb.inc(1);
        }
        pb.finish_and_clear();

        let mut chunk_buf = vec![0u8; COPY_CHUNK];
        for name in &copied_keys {
            let span = &spans[name];
            src_fp.seek(SeekFrom::Start(span.offset))?;
            let mut rem = span.size as usize;
            while rem > 0 {
                let n = rem.min(chunk_buf.len());
                src_fp.read_exact(&mut chunk_buf[..n])?;
                pay_out.write_all(&chunk_buf[..n])?;
                rem -= n;
            }
            header_entries.insert(
                name.clone(),
                json!({
                    "dtype": span.dtype,
                    "shape": span.shape,
                    "data_offsets": [cursor, cursor + span.size],
                }),
            );
            cursor += span.size;
        }
        pay_out.flush()?;
        drop(pay_out);

        let mut header_bytes = serde_json::to_vec(&Value::Object(header_entries))?;
        let pad = (8 - (header_bytes.len() % 8)) % 8;
        header_bytes.resize(header_bytes.len() + pad, b' ');

        let mut out_fp = BufWriter::with_capacity(COPY_CHUNK, File::create(&tmp_out_path)?);
        let mut pay_in = File::open(&tmp_pay_path)?;
        out_fp.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        out_fp.write_all(&header_bytes)?;
        std::io::copy(&mut pay_in, &mut out_fp)?;
        out_fp.flush()?;
        drop(out_fp);
        drop(pay_in);

        if dst_path.exists() {
            let _ = fs::remove_file(dst_path);
        }
        fs::rename(&tmp_out_path, dst_path)?;
        Ok(())
    })();

    let _ = fs::remove_file(&tmp_pay_path);
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_out_path);
        write_result?;
    }

    let output_bytes = fs::metadata(dst_path)?.len();
    let min_snr_db = snr_list.iter().copied().fold(f32::INFINITY, f32::min);
    let mean_snr_db = if snr_list.is_empty() {
        0.0
    } else {
        snr_list.iter().sum::<f32>() / snr_list.len() as f32
    };

    Ok(ExportStats {
        output: dst_path.to_path_buf(),
        source_bytes,
        output_bytes,
        quantized_layers: quant_weights.len(),
        copied_tensors: copied_keys.len(),
        min_snr_db: if min_snr_db.is_finite() { min_snr_db } else { 0.0 },
        mean_snr_db,
        max_rel_l2_err: max_rel_l2,
        wall_seconds: t0.elapsed().as_secs_f64(),
    })
}
