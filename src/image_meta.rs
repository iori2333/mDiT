use anyhow::{bail, Result};
use serde_json::Value;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MDIT_KEYWORD: &str = "mdit";
const JPEG_COM_PREFIX: &[u8] = b"mdit:";

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
}

fn build_png_itxt_data(keyword: &str, text: &str) -> Vec<u8> {
    // PNG iTXt: keyword \0 compression_flag(0) compression_method(0) language_tag \0 translated_keyword \0 utf8_text
    let mut data = Vec::with_capacity(keyword.len() + 5 + text.len());
    data.extend_from_slice(keyword.as_bytes());
    data.push(0); // null separator after keyword
    data.push(0); // uncompressed
    data.push(0); // compression method 0
    data.push(0); // empty language tag
    data.push(0); // empty translated keyword
    data.extend_from_slice(text.as_bytes());
    data
}

fn build_png_text_data(keyword: &str, text: &str) -> Vec<u8> {
    let mut data = Vec::with_capacity(keyword.len() + 1 + text.len());
    data.extend_from_slice(keyword.as_bytes());
    data.push(0);
    data.extend_from_slice(text.as_bytes());
    data
}

/// Inject UTF-8 JSON metadata into an encoded PNG right after the IHDR chunk
/// (matching ComfyUI's self-contained PNG text-chunk metadata convention).
pub fn inject_png_metadata(png_bytes: Vec<u8>, meta: &Value) -> Result<Vec<u8>> {
    if png_bytes.len() < 33 || &png_bytes[..8] != PNG_SIG {
        bail!("Invalid PNG buffer");
    }
    let ihdr_len = u32::from_be_bytes([png_bytes[8], png_bytes[9], png_bytes[10], png_bytes[11]]) as usize;
    if &png_bytes[12..16] != b"IHDR" {
        bail!("PNG missing leading IHDR chunk");
    }
    let insert_pos = 8 + 4 + 4 + ihdr_len + 4;
    if insert_pos > png_bytes.len() {
        bail!("Truncated PNG IHDR chunk");
    }

    let json_text = serde_json::to_string(meta)?;
    let itxt_data = build_png_itxt_data(MDIT_KEYWORD, &json_text);
    let sw_data = build_png_text_data("Software", "mdit");

    let mut out = Vec::with_capacity(png_bytes.len() + itxt_data.len() + sw_data.len() + 32);
    out.extend_from_slice(&png_bytes[..insert_pos]);
    write_png_chunk(&mut out, b"iTXt", &itxt_data);
    write_png_chunk(&mut out, b"tEXt", &sw_data);
    out.extend_from_slice(&png_bytes[insert_pos..]);
    Ok(out)
}

/// Inject UTF-8 JSON metadata into an encoded JPEG via a standard COM (0xFF 0xFE) segment.
pub fn inject_jpeg_metadata(jpeg_bytes: Vec<u8>, meta: &Value) -> Result<Vec<u8>> {
    if jpeg_bytes.len() < 4 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        bail!("Invalid JPEG buffer");
    }
    let json_bytes = serde_json::to_vec(meta)?;
    let seg_payload_len = JPEG_COM_PREFIX.len() + json_bytes.len();
    if seg_payload_len + 2 > 65535 {
        // JPEG COM segment max length is 65535 bytes; skip embedding if unusually huge.
        return Ok(jpeg_bytes);
    }

    let mut out = Vec::with_capacity(jpeg_bytes.len() + seg_payload_len + 4);
    out.extend_from_slice(&jpeg_bytes[..2]); // SOI
    out.push(0xFF);
    out.push(0xFE); // COM marker
    out.extend_from_slice(&((seg_payload_len + 2) as u16).to_be_bytes());
    out.extend_from_slice(JPEG_COM_PREFIX);
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&jpeg_bytes[2..]);
    Ok(out)
}

pub fn embed_metadata(img_bytes: Vec<u8>, format: &str, meta: &Value) -> Result<Vec<u8>> {
    match format {
        "png" => inject_png_metadata(img_bytes, meta),
        "jpeg" | "jpg" => inject_jpeg_metadata(img_bytes, meta),
        _ => Ok(img_bytes),
    }
}

fn parse_png_itxt(data: &[u8]) -> Option<(&str, &str)> {
    let kw_end = data.iter().position(|&b| b == 0)?;
    let keyword = std::str::from_utf8(&data[..kw_end]).ok()?;
    let rest = data.get(kw_end + 1..)?;
    if rest.len() < 2 {
        return None;
    }
    let comp_flag = rest[0];
    if comp_flag != 0 {
        return None;
    }
    let after_comp = &rest[2..];
    let lang_end = after_comp.iter().position(|&b| b == 0)?;
    let after_lang = after_comp.get(lang_end + 1..)?;
    let trans_end = after_lang.iter().position(|&b| b == 0)?;
    let text_bytes = after_lang.get(trans_end + 1..)?;
    let text = std::str::from_utf8(text_bytes).ok()?;
    Some((keyword, text))
}

fn parse_png_text(data: &[u8]) -> Option<(&str, &str)> {
    let kw_end = data.iter().position(|&b| b == 0)?;
    let keyword = std::str::from_utf8(&data[..kw_end]).ok()?;
    let text = std::str::from_utf8(data.get(kw_end + 1..)?).ok()?;
    Some((keyword, text))
}

/// Fast header-only scan of PNG chunks (stops at IDAT/IEND without reading pixel payload).
pub fn read_png_metadata(path: &Path) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut sig = [0u8; 8];
    reader.read_exact(&mut sig).ok()?;
    if &sig != PNG_SIG {
        return None;
    }

    let mut hdr = [0u8; 8];
    let mut crc = [0u8; 4];
    while reader.read_exact(&mut hdr).is_ok() {
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let ctype = &hdr[4..8];
        if ctype == b"IDAT" || ctype == b"IEND" {
            break;
        }
        if (ctype == b"iTXt" || ctype == b"tEXt") && len <= 4 * 1024 * 1024 {
            let mut data = vec![0u8; len];
            reader.read_exact(&mut data).ok()?;
            reader.read_exact(&mut crc).ok()?;
            let parsed = if ctype == b"iTXt" {
                parse_png_itxt(&data)
            } else {
                parse_png_text(&data)
            };
            if let Some((kw, txt)) = parsed {
                if kw == MDIT_KEYWORD {
                    if let Ok(val) = serde_json::from_str::<Value>(txt) {
                        return Some(val);
                    }
                }
            }
        } else {
            // Skip chunk body + CRC without loading into memory
            std::io::copy(&mut reader.by_ref().take((len as u64) + 4), &mut std::io::sink()).ok()?;
        }
    }
    None
}

/// Fast header-only scan of JPEG markers (stops at SOS 0xFF 0xDA).
pub fn read_jpeg_metadata(path: &Path) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut soi = [0u8; 2];
    reader.read_exact(&mut soi).ok()?;
    if soi != [0xFF, 0xD8] {
        return None;
    }

    let mut b = [0u8; 1];
    loop {
        // Find 0xFF marker prefix
        loop {
            if reader.read_exact(&mut b).is_err() {
                return None;
            }
            if b[0] == 0xFF {
                break;
            }
        }
        // Skip padding 0xFF bytes
        loop {
            if reader.read_exact(&mut b).is_err() {
                return None;
            }
            if b[0] != 0xFF {
                break;
            }
        }
        let marker = b[0];
        if marker == 0xDA || marker == 0xD9 {
            // SOS or EOI
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        let mut len_buf = [0u8; 2];
        reader.read_exact(&mut len_buf).ok()?;
        let seg_len = u16::from_be_bytes(len_buf) as usize;
        if seg_len < 2 {
            break;
        }
        let payload_len = seg_len - 2;
        if marker == 0xFE {
            let mut data = vec![0u8; payload_len];
            reader.read_exact(&mut data).ok()?;
            if let Some(json_slice) = data.strip_prefix(JPEG_COM_PREFIX) {
                if let Ok(val) = serde_json::from_slice::<Value>(json_slice) {
                    return Some(val);
                }
            }
        } else {
            std::io::copy(
                &mut reader.by_ref().take(payload_len as u64),
                &mut std::io::sink(),
            )
            .ok()?;
        }
    }
    None
}

/// Read embedded `mdit` metadata from a PNG or JPEG file (header-only scan).
pub fn read_embedded_metadata(path: &Path) -> Option<Value> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => read_png_metadata(path),
        "jpg" | "jpeg" => read_jpeg_metadata(path),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use image::codecs::png::PngEncoder;
    use image::{ExtendedColorType, ImageEncoder};
    use serde_json::json;

    #[test]
    fn png_and_jpeg_metadata_roundtrip_with_unicode() {
        let rgb = vec![120u8; 16 * 16 * 3];
        let meta = json!({
            "recipe": "krea2/t2i",
            "residency": "dit_resident",
            "models": { "dit": "diffusion_models/krea2_turbo_nvfp4.safetensors" },
            "params": { "prompt": "夕阳下的高山天文台 · Zelda 4K", "width": 3840, "height": 2160, "steps": 8, "seed": 42 }
        });

        let mut png_raw = Vec::new();
        PngEncoder::new(&mut png_raw)
            .write_image(&rgb, 16, 16, ExtendedColorType::Rgb8)
            .unwrap();
        let png_with_meta = embed_metadata(png_raw, "png", &meta).unwrap();
        // Verify image still decodes cleanly
        let decoded = image::load_from_memory(&png_with_meta).unwrap();
        assert_eq!(decoded.width(), 16);
        let tmp_png = std::env::temp_dir().join("mdit_meta_test.png");
        std::fs::write(&tmp_png, &png_with_meta).unwrap();
        let extracted_png = read_embedded_metadata(&tmp_png).unwrap();
        let _ = std::fs::remove_file(&tmp_png);
        assert_eq!(extracted_png, meta);

        let mut jpg_raw = Vec::new();
        JpegEncoder::new(&mut jpg_raw)
            .write_image(&rgb, 16, 16, ExtendedColorType::Rgb8)
            .unwrap();
        let jpg_with_meta = embed_metadata(jpg_raw, "jpeg", &meta).unwrap();
        let decoded_jpg = image::load_from_memory(&jpg_with_meta).unwrap();
        assert_eq!(decoded_jpg.width(), 16);
        let tmp_jpg = std::env::temp_dir().join("mdit_meta_test.jpg");
        std::fs::write(&tmp_jpg, &jpg_with_meta).unwrap();
        let extracted_jpg = read_embedded_metadata(&tmp_jpg).unwrap();
        let _ = std::fs::remove_file(&tmp_jpg);
        assert_eq!(extracted_jpg, meta);
    }

    #[test]
    fn handles_missing_and_invalid_buffers() {
        let meta = json!({"recipe": "krea2/t2i"});
        assert!(inject_png_metadata(vec![0, 1, 2], &meta).is_err());
        assert!(inject_jpeg_metadata(vec![0, 1, 2], &meta).is_err());

        // Unsupported format returns bytes unchanged
        let raw = vec![1u8, 2, 3, 4];
        assert_eq!(embed_metadata(raw.clone(), "webp", &meta).unwrap(), raw);

        // Plain PNG without embedded metadata returns None
        let rgb = vec![42u8; 8 * 8 * 3];
        let mut png_raw = Vec::new();
        PngEncoder::new(&mut png_raw)
            .write_image(&rgb, 8, 8, ExtendedColorType::Rgb8)
            .unwrap();
        let tmp_plain = std::env::temp_dir().join("mdit_plain_nometa.png");
        std::fs::write(&tmp_plain, &png_raw).unwrap();
        assert!(read_embedded_metadata(&tmp_plain).is_none());
        let _ = std::fs::remove_file(&tmp_plain);
    }
}
