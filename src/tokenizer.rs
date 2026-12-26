use anyhow::{Context, Result};
use fancy_regex::Regex;
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Read;
use std::sync::Mutex;

const QWEN3_VOCAB_JSON_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen_tokenizer/vocab.json.gz"));
const QWEN3_MERGES_TXT_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen_tokenizer/merges.txt.gz"));
const QWEN3_TOKENIZER_CONFIG_JSON_GZ: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/qwen_tokenizer/tokenizer_config.json.gz"
));

const QWEN35_VOCAB_JSON_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen35_tokenizer/vocab.json.gz"));
const QWEN35_MERGES_TXT_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen35_tokenizer/merges.txt.gz"));
const QWEN35_TOKENIZER_CONFIG_JSON_GZ: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/qwen35_tokenizer/tokenizer_config.json.gz"
));

fn gunzip_to_string(gz: &[u8]) -> Result<String> {
    let mut dec = GzDecoder::new(gz);
    let mut out = String::new();
    dec.read_to_string(&mut out)?;
    Ok(out)
}

const KREA2_PREFIX: &str = "<|im_start|>system\n\
Describe the image by detailing the color, shape, size, texture, quantity, \
text, spatial relationships of the objects and background:<|im_end|>\n\
<|im_start|>user\n";
const KREA2_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

const IM_START_ID: i32 = 151644;
const USER_TOKEN_ID: i32 = 872;
const NEWLINE_TOKEN_ID: i32 = 198;
const QWEN_PAD_ID: i32 = 151643;

const QWEN2_SPLIT_PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35_SPLIT_PAT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut table = ['\0'; 256];
    let mut present = [false; 256];
    for &b in &bs {
        present[b as usize] = true;
        table[b as usize] = b as char;
    }
    let mut n = 0u32;
    for b in 0u16..256 {
        if !present[b as usize] {
            table[b as usize] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

fn escape_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for ch in s.chars() {
        match ch {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' => {
                out.push('\\');
                out.push(ch);
            }
            _ => out.push(ch),
        }
    }
    out
}

struct BpeTokenizer {
    encoder: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    special: HashMap<String, i32>,
    special_re: Regex,
    split_re: Regex,
    byte_encoder: [char; 256],
    bpe_cache: Mutex<HashMap<String, Vec<String>>>,
}

impl BpeTokenizer {
    fn from_gzipped(
        vocab_gz: &[u8],
        merges_gz: &[u8],
        cfg_gz: &[u8],
        split_pat: &str,
    ) -> Result<Self> {
        let vocab_json = gunzip_to_string(vocab_gz).context("decompress vocab.json.gz")?;
        let merges_txt = gunzip_to_string(merges_gz).context("decompress merges.txt.gz")?;
        let cfg_json =
            gunzip_to_string(cfg_gz).context("decompress tokenizer_config.json.gz")?;

        let encoder: HashMap<String, i32> =
            serde_json::from_str(&vocab_json).context("parse embedded vocab.json")?;

        let mut bpe_ranks = HashMap::with_capacity(encoder.len());
        let mut rank = 0usize;
        for line in merges_txt.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with("#version:") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }

        let cfg: TokenizerConfig = serde_json::from_str(&cfg_json)
            .context("parse embedded tokenizer_config.json")?;
        let mut special = HashMap::new();
        for (tid_str, info) in cfg.added_tokens_decoder {
            if let Ok(tid) = tid_str.parse::<i32>() {
                special.insert(info.content, tid);
            }
        }

        let mut special_sorted: Vec<&String> = special.keys().collect();
        special_sorted.sort_by(|a, b| b.len().cmp(&a.len()));
        let special_pat = special_sorted
            .iter()
            .map(|s| escape_regex_literal(s))
            .collect::<Vec<_>>()
            .join("|");
        let special_re = Regex::new(&special_pat).context("compile special token regex")?;
        let split_re = Regex::new(split_pat).context("compile BPE split regex")?;

        Ok(Self {
            encoder,
            bpe_ranks,
            special,
            special_re,
            split_re,
            byte_encoder: bytes_to_unicode(),
            bpe_cache: Mutex::new(HashMap::new()),
        })
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        if let Ok(cache) = self.bpe_cache.lock() {
            if let Some(hit) = cache.get(token) {
                return hit.clone();
            }
        }

        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            if let Ok(mut cache) = self.bpe_cache.lock() {
                cache.insert(token.to_string(), word.clone());
            }
            return word;
        }

        loop {
            let mut best_pair: Option<(String, String)> = None;
            let mut best_rank = usize::MAX;
            for i in 0..(word.len() - 1) {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = self.bpe_ranks.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }

        if let Ok(mut cache) = self.bpe_cache.lock() {
            cache.insert(token.to_string(), word.clone());
        }
        word
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        let mut cursor = 0usize;
        for m in self.special_re.find_iter(text).flatten() {
            if m.start() > cursor {
                self.encode_plain(&text[cursor..m.start()], &mut ids);
            }
            if let Some(&tid) = self.special.get(m.as_str()) {
                ids.push(tid);
            }
            cursor = m.end();
        }
        if cursor < text.len() {
            self.encode_plain(&text[cursor..], &mut ids);
        }
        ids
    }

    fn encode_plain(&self, chunk: &str, ids: &mut Vec<i32>) {
        for m in self.split_re.find_iter(chunk).flatten() {
            let piece = m.as_str();
            let mut encoded = String::with_capacity(piece.len() * 2);
            for b in piece.as_bytes() {
                encoded.push(self.byte_encoder[*b as usize]);
            }
            for tok in self.bpe(&encoded) {
                if let Some(&tid) = self.encoder.get(&tok) {
                    ids.push(tid);
                }
            }
        }
    }
}

pub struct Krea2Tokenizer {
    inner: BpeTokenizer,
}

impl Krea2Tokenizer {
    pub fn from_embedded() -> Result<Self> {
        Ok(Self {
            inner: BpeTokenizer::from_gzipped(
                QWEN3_VOCAB_JSON_GZ,
                QWEN3_MERGES_TXT_GZ,
                QWEN3_TOKENIZER_CONFIG_JSON_GZ,
                QWEN2_SPLIT_PAT,
            )?,
        })
    }

    pub fn encode_krea2(&self, prompt: &str) -> (Vec<i32>, i32) {
        let mut formatted =
            String::with_capacity(KREA2_PREFIX.len() + prompt.len() + KREA2_SUFFIX.len());
        formatted.push_str(KREA2_PREFIX);
        formatted.push_str(prompt);
        formatted.push_str(KREA2_SUFFIX);

        let ids = self.inner.encode(&formatted);
        let mut count_im_start = 0;
        let mut template_end = 0usize;
        for (i, &tid) in ids.iter().enumerate() {
            if tid == IM_START_ID && count_im_start < 2 {
                template_end = i;
                count_im_start += 1;
            }
        }
        if ids.len() > template_end + 3
            && ids[template_end + 1] == USER_TOKEN_ID
            && ids[template_end + 2] == NEWLINE_TOKEN_ID
        {
            template_end += 3;
        }
        (ids, template_end as i32)
    }

    /// Exact FLUX.3 Qwen3-VL chat template:
    ///   `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
    /// right-padded with `<|endoftext|>` (151643) to a multiple of 80 tokens.
    /// Returns `(padded_ids, valid_len)`.
    pub fn encode_flux3(&self, prompt: &str) -> (Vec<i32>, i32) {
        let mut formatted = String::with_capacity(prompt.len() + 64);
        if prompt.starts_with("<|im_start|>") {
            formatted.push_str(prompt);
        } else {
            formatted.push_str("<|im_start|>user\n");
            formatted.push_str(prompt);
            formatted.push_str("<|im_end|>\n<|im_start|>assistant\n");
        }
        let mut ids = self.inner.encode(&formatted);
        let valid_len = ids.len() as i32;
        let rem = ids.len() % 80;
        if rem != 0 {
            ids.resize(ids.len() + (80 - rem), QWEN_PAD_ID);
        }
        (ids, valid_len)
    }
}

pub struct Qwen35Tokenizer {
    inner: BpeTokenizer,
}

impl Qwen35Tokenizer {
    pub fn from_embedded() -> Result<Self> {
        Ok(Self {
            inner: BpeTokenizer::from_gzipped(
                QWEN35_VOCAB_JSON_GZ,
                QWEN35_MERGES_TXT_GZ,
                QWEN35_TOKENIZER_CONFIG_JSON_GZ,
                QWEN35_SPLIT_PAT,
            )?,
        })
    }

    /// Exact MOSS-Image Qwen3.5 chat template (`enable_thinking=True`):
    ///   `<|im_start|>user\n{prompt.trim()}<|im_end|>\n<|im_start|>assistant\n<think>\n`
    /// No padding is added (variable-length unpadded sequence).
    pub fn encode_moss_image(&self, prompt: &str) -> Vec<i32> {
        let mut formatted = String::with_capacity(prompt.len() + 72);
        if prompt.starts_with("<|im_start|>") {
            formatted.push_str(prompt);
        } else {
            formatted.push_str("<|im_start|>user\n");
            formatted.push_str(prompt.trim());
            formatted.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n");
        }
        self.inner.encode(&formatted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_qwen_tokenizer_encodes_english_chinese_and_template() {
        let tok = Krea2Tokenizer::from_embedded().expect("load embedded gzipped tokenizer");

        let (ids, strip) = tok.encode_krea2("A serene alpine observatory 夕阳下的天文台");
        assert!(strip > 10, "expected template strip prefix > 10, got {strip}");
        assert!(ids.len() > strip as usize + 4);
        assert_eq!(ids[0], IM_START_ID);
        let s = strip as usize;
        assert_eq!(ids[s - 3], IM_START_ID);
        assert_eq!(ids[s - 2], USER_TOKEN_ID);
        assert_eq!(ids[s - 1], NEWLINE_TOKEN_ID);

        let (ids2, strip2) = tok.encode_krea2("A serene alpine observatory 夕阳下的天文台");
        assert_eq!(ids, ids2);
        assert_eq!(strip, strip2);
    }

    #[test]
    fn embedded_qwen_tokenizer_encodes_flux3_template_and_padding() {
        let tok = Krea2Tokenizer::from_embedded().expect("load embedded gzipped tokenizer");

        let (ids, valid_len) = tok.encode_flux3("A red fox in a sunlit pine forest");
        assert_eq!(ids.len() % 80, 0);
        assert_eq!(ids.len(), 80);
        assert!(valid_len > 10 && (valid_len as usize) < ids.len());
        assert_eq!(ids[0], IM_START_ID);
        assert_eq!(ids[1], USER_TOKEN_ID);
        assert_eq!(ids[2], NEWLINE_TOKEN_ID);
        assert!(ids[valid_len as usize..].iter().all(|&t| t == QWEN_PAD_ID));
    }

    #[test]
    fn embedded_qwen35_tokenizer_encodes_moss_image_template() {
        let tok = Qwen35Tokenizer::from_embedded().expect("load embedded Qwen3.5 tokenizer");
        let ids = tok.encode_moss_image("  Marquee spelling \"MOSS\" 霓虹招牌  ");
        assert!(ids.len() > 14);
        assert_eq!(ids[0], 248045, "first token must be <|im_start|>");
        assert_eq!(ids[ids.len() - 2], 248068, "penultimate token must be <think>");
        assert!(ids.contains(&248046), "must contain <|im_end|>");

        let empty_ids = tok.encode_moss_image("");
        assert_eq!(empty_ids[0], 248045);
        assert!(empty_ids.contains(&248046));
        assert_eq!(empty_ids[empty_ids.len() - 2], 248068);
    }
}
