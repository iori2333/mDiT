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
const IM_END_ID: i32 = 151645;
const USER_TOKEN_ID: i32 = 872;
const NEWLINE_TOKEN_ID: i32 = 198;
const QWEN_PAD_ID: i32 = 151643;

const QWEN35_PAD_ID: i32 = 248044;
const QWEN35_IM_END_ID: i32 = 248046;

const MINIMAX_H3_EXTRA_SPECIAL: &[(&str, i32)] = &[
    ("<d>", 151669),
    ("</d>", 151670),
    ("<|cutoff|>", 151671),
    ("<|lyrics_start|>", 151672),
    ("<|lyrics_end|>", 151673),
    ("<|caption_start|>", 151674),
    ("<|caption_end|>", 151675),
];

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
    decoder: HashMap<i32, String>,
    bpe_ranks: HashMap<(String, String), usize>,
    special: HashMap<String, i32>,
    special_decoder: HashMap<i32, String>,
    special_re: Regex,
    split_re: Regex,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    bpe_cache: Mutex<HashMap<String, Vec<String>>>,
}

impl BpeTokenizer {
    fn from_gzipped(
        vocab_gz: &[u8],
        merges_gz: &[u8],
        cfg_gz: &[u8],
        split_pat: &str,
    ) -> Result<Self> {
        Self::from_gzipped_with_extras(vocab_gz, merges_gz, cfg_gz, split_pat, &[])
    }

    fn from_gzipped_with_extras(
        vocab_gz: &[u8],
        merges_gz: &[u8],
        cfg_gz: &[u8],
        split_pat: &str,
        extra_special: &[(&str, i32)],
    ) -> Result<Self> {
        let vocab_json = gunzip_to_string(vocab_gz).context("decompress vocab.json.gz")?;
        let merges_txt = gunzip_to_string(merges_gz).context("decompress merges.txt.gz")?;
        let cfg_json =
            gunzip_to_string(cfg_gz).context("decompress tokenizer_config.json.gz")?;

        let encoder: HashMap<String, i32> =
            serde_json::from_str(&vocab_json).context("parse embedded vocab.json")?;
        let mut decoder = HashMap::with_capacity(encoder.len());
        for (tok, &id) in &encoder {
            decoder.insert(id, tok.clone());
        }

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
        let mut special_decoder = HashMap::new();
        for (tid_str, info) in cfg.added_tokens_decoder {
            if let Ok(tid) = tid_str.parse::<i32>() {
                special_decoder.insert(tid, info.content.clone());
                special.insert(info.content, tid);
            }
        }
        for &(tok, tid) in extra_special {
            special_decoder.insert(tid, tok.to_string());
            special.insert(tok.to_string(), tid);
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

        let byte_encoder = bytes_to_unicode();
        let mut byte_decoder = HashMap::with_capacity(256);
        for (b, &ch) in byte_encoder.iter().enumerate() {
            byte_decoder.insert(ch, b as u8);
        }

        Ok(Self {
            encoder,
            decoder,
            bpe_ranks,
            special,
            special_decoder,
            special_re,
            split_re,
            byte_encoder,
            byte_decoder,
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

    fn append_token_bytes(&self, id: i32, skip_special: bool, out: &mut Vec<u8>) {
        if let Some(s) = self.special_decoder.get(&id) {
            if !skip_special {
                out.extend_from_slice(s.as_bytes());
            }
            return;
        }
        if let Some(tok) = self.decoder.get(&id) {
            for ch in tok.chars() {
                if let Some(&b) = self.byte_decoder.get(&ch) {
                    out.push(b);
                }
            }
        }
    }

    fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.append_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// UTF-8-safe incremental BPE token stream decoder (holds incomplete trailing
/// multi-byte UTF-8 sequences across token boundaries without emitting U+FFFD).
pub struct StreamingUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamingUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    fn drain_valid(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        let prefix =
                            std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or("");
                        out.push_str(prefix);
                        self.pending.drain(..valid_up_to);
                    }
                    match e.error_len() {
                        Some(err_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..err_len.min(self.pending.len()));
                        }
                        None => break, // Incomplete trailing UTF-8 sequence; wait for next token
                    }
                }
            }
        }
        out
    }

    #[cfg(test)]
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

pub struct Krea2Tokenizer {
    inner: BpeTokenizer,
}

impl Krea2Tokenizer {
    pub fn qwen21_tokens(&self, prompt: &str, count: usize) -> (Vec<i32>, i32, Vec<i32>) {
        let system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
        let mut text = format!("{system}<|im_start|>user\n");
        let mut slots = Vec::new();
        for i in 1..=count {
            if i > 1 {
                text.push(' ');
            }
            text.push_str(&format!("<image{i}><|vision_start|>"));
            slots.push(self.inner.encode(&text).len() as i32);
            text.push_str("<|vision_end|>");
        }
        text.push_str(&format!("{prompt}<|im_end|>\n<|im_start|>assistant\n"));
        (
            self.inner.encode(&text),
            self.inner.encode(system).len() as i32,
            slots,
        )
    }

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

    pub fn encode_chat(&self, system: &str, user: &str) -> Vec<i32> {
        let mut formatted = String::with_capacity(system.len() + user.len() + 96);
        if !system.is_empty() {
            formatted.push_str("<|im_start|>system\n");
            formatted.push_str(system);
            formatted.push_str("<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>user\n");
        formatted.push_str(user);
        formatted.push_str("<|im_end|>\n<|im_start|>assistant\n");
        self.inner.encode(&formatted)
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.inner.encode(text).len()
    }

    pub fn stop_token_ids(&self) -> Vec<i32> {
        vec![IM_END_ID, QWEN_PAD_ID]
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        self.inner.decode(ids, skip_special)
    }

    pub fn decode_stream_token(
        &self,
        dec: &mut StreamingUtf8Decoder,
        id: i32,
        skip_special: bool,
    ) -> String {
        self.inner
            .append_token_bytes(id, skip_special, &mut dec.pending);
        dec.drain_valid()
    }
}

#[derive(Debug, Clone)]
pub enum MiniMaxH3RefTokItem {
    Image,
    Audio,
    Video { num_frames_24fps: usize },
}

pub struct MiniMaxH3Tokenizer {
    inner: BpeTokenizer,
}

impl MiniMaxH3Tokenizer {
    pub fn from_embedded() -> Result<Self> {
        Ok(Self {
            inner: BpeTokenizer::from_gzipped_with_extras(
                QWEN3_VOCAB_JSON_GZ,
                QWEN3_MERGES_TXT_GZ,
                QWEN3_TOKENIZER_CONFIG_JSON_GZ,
                QWEN2_SPLIT_PAT,
                MINIMAX_H3_EXTRA_SPECIAL,
            )?,
        })
    }

    /// MiniMax H3 T2VA conditioning uses raw prompt tokens with NO chat template
    /// (falling back to a single Qwen pad token 151643 if the prompt is empty).
    pub fn encode_t2va(&self, prompt: &str) -> Vec<i32> {
        let mut ids = self.inner.encode(prompt);
        if ids.is_empty() {
            ids.push(QWEN_PAD_ID);
        }
        ids
    }

    /// MiniMax H3 FL2VA conditioning (T2V / I2V / FLF2V):
    ///   `"<Picture 1>: " <|vision_start|> <|image_pad|> <|vision_end|> ... <prompt>`
    /// Matches ComfyUI `MiniMaxH3Tokenizer.tokenize_with_weights(prompt, images=...)`.
    pub fn encode_fl2va(&self, prompt: &str, num_images: usize) -> Vec<i32> {
        if num_images == 0 {
            return self.encode_t2va(prompt);
        }
        const VISION_START_ID: i32 = 151652;
        const IMAGE_PAD_ID: i32 = 151655;
        const VISION_END_ID: i32 = 151653;
        let mut ids = Vec::with_capacity(prompt.len() + num_images * 12);
        for i in 1..=num_images {
            let label = format!("<Picture {i}>: ");
            ids.extend(self.inner.encode(&label));
            ids.push(VISION_START_ID);
            ids.push(IMAGE_PAD_ID);
            ids.push(VISION_END_ID);
        }
        if !prompt.is_empty() {
            ids.extend(self.inner.encode(prompt));
        }
        if ids.is_empty() {
            ids.push(QWEN_PAD_ID);
        }
        ids
    }

    /// MiniMax H3 Ref2VA multimodal conditioning (exact ComfyUI `minimax.py` order):
    ///   - Image -> `"<Picture i>: "` + `<|vision_start|><|image_pad|><|vision_end|>`
    ///   - Audio -> `"<Audio j>: "` (audio never enters Qwen)
    ///   - Video -> `"<Video k>: "` + per 2-frame pair at 2 fps:
    ///              `"<T.T seconds>"` + `<|vision_start|><|image_pad|><|vision_end|>`
    ///   then `<prompt>`.
    pub fn encode_ref2va(&self, prompt: &str, items: &[MiniMaxH3RefTokItem]) -> Vec<i32> {
        if items.is_empty() {
            return self.encode_t2va(prompt);
        }
        const VISION_START_ID: i32 = 151652;
        const IMAGE_PAD_ID: i32 = 151655;
        const VISION_END_ID: i32 = 151653;
        let mut ids = Vec::with_capacity(prompt.len() + items.len() * 16);
        let mut img_ord = 0usize;
        let mut aud_ord = 0usize;
        let mut vid_ord = 0usize;

        for item in items {
            match *item {
                MiniMaxH3RefTokItem::Image => {
                    img_ord += 1;
                    ids.extend(self.inner.encode(&format!("<Picture {img_ord}>: ")));
                    ids.push(VISION_START_ID);
                    ids.push(IMAGE_PAD_ID);
                    ids.push(VISION_END_ID);
                }
                MiniMaxH3RefTokItem::Audio => {
                    aud_ord += 1;
                    ids.extend(self.inner.encode(&format!("<Audio {aud_ord}>: ")));
                }
                MiniMaxH3RefTokItem::Video { num_frames_24fps } => {
                    vid_ord += 1;
                    ids.extend(self.inner.encode(&format!("<Video {vid_ord}>: ")));
                    // Sample at 2 fps (every 12 frames at 24 fps), pad odd tail.
                    let mut n_sampled = (num_frames_24fps + 11) / 12;
                    if n_sampled == 0 {
                        n_sampled = 1;
                    }
                    let mut timestamps: Vec<f64> =
                        (0..n_sampled).map(|i| (i as f64) / 2.0).collect();
                    if timestamps.len() % 2 == 1 {
                        timestamps.push(*timestamps.last().unwrap());
                    }
                    for pair in timestamps.chunks_exact(2) {
                        let block_ts = (pair[0] + pair[1]) / 2.0;
                        ids.extend(self.inner.encode(&format!("<{block_ts:.1} seconds>")));
                        ids.push(VISION_START_ID);
                        ids.push(IMAGE_PAD_ID);
                        ids.push(VISION_END_ID);
                    }
                }
            }
        }
        if !prompt.is_empty() {
            ids.extend(self.inner.encode(prompt));
        }
        if ids.is_empty() {
            ids.push(QWEN_PAD_ID);
        }
        ids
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

    /// Qwen3.5 chat template for direct non-thinking assistant generation
    /// (`enable_thinking=False` pre-fills `<think>\n\n</think>\n\n`).
    pub fn encode_chat(&self, system: &str, user: &str, enable_thinking: bool) -> Vec<i32> {
        let mut formatted = String::with_capacity(system.len() + user.len() + 128);
        if !system.is_empty() {
            formatted.push_str("<|im_start|>system\n");
            formatted.push_str(system);
            formatted.push_str("<|im_end|>\n");
        }
        formatted.push_str("<|im_start|>user\n");
        formatted.push_str(user);
        formatted.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if enable_thinking {
            formatted.push_str("<think>\n");
        } else {
            formatted.push_str("<think>\n\n</think>\n\n");
        }
        self.inner.encode(&formatted)
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        self.inner.encode(text).len()
    }

    pub fn stop_token_ids(&self) -> Vec<i32> {
        vec![QWEN35_IM_END_ID, QWEN35_PAD_ID]
    }

    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        self.inner.decode(ids, skip_special)
    }

    pub fn decode_stream_token(
        &self,
        dec: &mut StreamingUtf8Decoder,
        id: i32,
        skip_special: bool,
    ) -> String {
        self.inner
            .append_token_bytes(id, skip_special, &mut dec.pending);
        dec.drain_valid()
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

    #[test]
    fn detokenize_and_streaming_utf8_roundtrip() {
        let sample = "A neon café sign reading \"霓虹夜市\" in heavy rain, 8k cinematic lighting.";
        let q3 = Krea2Tokenizer::from_embedded().expect("load qwen3");
        let ids3 = q3.inner.encode(sample);
        assert_eq!(q3.decode(&ids3, true), sample);
        let mut stream3 = StreamingUtf8Decoder::new();
        let mut acc3 = String::new();
        for &id in &ids3 {
            let chunk = q3.decode_stream_token(&mut stream3, id, true);
            assert!(!chunk.contains('\u{FFFD}'), "unexpected U+FFFD mid-stream");
            acc3.push_str(&chunk);
        }
        acc3.push_str(&stream3.flush());
        assert_eq!(acc3, sample);

        let q35 = Qwen35Tokenizer::from_embedded().expect("load qwen3.5");
        let ids35 = q35.inner.encode(sample);
        assert_eq!(q35.decode(&ids35, true), sample);
        let mut stream35 = StreamingUtf8Decoder::new();
        let mut acc35 = String::new();
        for &id in &ids35 {
            let chunk = q35.decode_stream_token(&mut stream35, id, true);
            assert!(!chunk.contains('\u{FFFD}'), "unexpected U+FFFD mid-stream");
            acc35.push_str(&chunk);
        }
        acc35.push_str(&stream35.flush());
        assert_eq!(acc35, sample);
    }
}
