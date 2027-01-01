use crate::ffi::core::{ffi as core_ffi, SendLlmSessionHandle};
use crate::prompt_assist::{
    run_prompt_assist_session, run_prompt_assist_with, PromptAssistMode, PromptAssistOptions,
};
use crate::ratings::{self, ImageAnnotation};
use crate::recipes::{
    is_cancelled_err, GenerateContext, GeneratedOutput, LoadedRecipe, RecipeRegistry, StoryboardPlan,
};
use crate::request::{resolve_model_path, scan_models_dir, LoadRecipeRequest, MditRequestFile};
use crate::scheduler::{
    validate_devices_against_count, LoadedPool, QueueTask, QueueTaskStatus, QueuedTaskPayload,
    TaskQueue, WorkerLease,
};

use anyhow::{bail, Result};
use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use chrono::Local;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use rand::RngCore;
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncSeekExt};
use tokio::sync::{
    broadcast, mpsc, Mutex as AsyncMutex, Notify, OwnedRwLockReadGuard, RwLock as AsyncRwLock,
    Semaphore,
};
use tower_http::cors::{Any, CorsLayer};

const DEFAULT_THUMB_SIZE: u32 = 160;
const MIN_THUMB_SIZE: u32 = 32;
const MAX_THUMB_SIZE: u32 = 512;
const THUMB_JPEG_QUALITY: u8 = 82;
const POSTER_JPEG_QUALITY: u8 = 90;
const FILE_STREAM_CHUNK_BYTES: usize = 64 * 1024;
const THUMB_CACHE_MAX_ENTRIES: usize = 1024;
const THUMB_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
const THUMB_MAX_CONCURRENT_DECODES: usize = 4;
const MAX_CONCURRENT_ENCODES: usize = 2;
const QUEUE_PROGRESS_THROTTLE_MS: u64 = 120;

#[derive(RustEmbed)]
#[folder = "web/dist"]
struct WebAssets;

const SUPPORTED_EXTS: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("webp", "image/webp"),
    ("mp4", "video/mp4"),
    ("mkv", "video/x-matroska"),
];

const PATH_SEGMENT_SET: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_').remove(b'.');

fn mime_for_image_ext(ext: &str) -> Option<&'static str> {
    let lower = ext.to_ascii_lowercase();
    SUPPORTED_EXTS
        .iter()
        .find(|(e, _)| *e == lower)
        .map(|(_, m)| *m)
}

fn is_sidecar_preview_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".poster.jpg") || lower.ends_with(".thumb.jpg")
}

fn mime_for_output_path(path: &Path) -> Option<&'static str> {
    let name = path.file_name().and_then(|s| s.to_str())?;
    if is_sidecar_preview_name(name) {
        return None;
    }
    let ext = path.extension().and_then(|e| e.to_str())?;
    mime_for_image_ext(ext)
}

fn encode_url_segment(name: &str) -> String {
    utf8_percent_encode(name, PATH_SEGMENT_SET).to_string()
}

fn safe_output_path(output_dir: &Path, filename: &str) -> std::result::Result<PathBuf, String> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.starts_with('.')
        || filename.contains('\0')
        || filename.contains(':')
    {
        return Err("Invalid filename.".to_string());
    }
    let root = output_dir
        .canonicalize()
        .unwrap_or_else(|_| output_dir.to_path_buf());
    let dest = root.join(filename);
    if dest.parent() != Some(root.as_path()) {
        return Err("Resolved path escapes output directory.".to_string());
    }
    Ok(dest)
}

/// Validates either a root output file (`foo.png`) or a 1-level storyboard folder file
/// (`my_storyboard/shot_01.mp4`), returning `(canonical_abs_path, normalized_rel_name)`.
fn safe_output_rel_path(
    output_dir: &Path,
    filename: &str,
) -> std::result::Result<(PathBuf, String), String> {
    if filename.is_empty()
        || filename.contains('\\')
        || filename.contains("..")
        || filename.contains('\0')
        || filename.contains(':')
        || filename.starts_with('/')
        || filename.ends_with('/')
    {
        return Err("Invalid filename.".to_string());
    }
    let parts: Vec<&str> = filename.split('/').collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err("Invalid filename.".to_string());
    }
    for seg in &parts {
        if seg.is_empty() || *seg == "." || *seg == ".." || seg.starts_with('.') {
            return Err("Invalid filename.".to_string());
        }
    }
    let root = output_dir
        .canonicalize()
        .unwrap_or_else(|_| output_dir.to_path_buf());
    if parts.len() == 1 {
        let dest = root.join(parts[0]);
        if dest.parent() != Some(root.as_path()) {
            return Err("Resolved path escapes output directory.".to_string());
        }
        Ok((dest, parts[0].to_string()))
    } else {
        let sub = root.join(parts[0]);
        let dest = sub.join(parts[1]);
        if dest.parent() != Some(sub.as_path()) || sub.parent() != Some(root.as_path()) {
            return Err("Resolved path escapes output directory.".to_string());
        }
        Ok((dest, format!("{}/{}", parts[0], parts[1])))
    }
}

fn build_output_folder_name(
    save_name: Option<&str>,
    prefix: &str,
    ts: &str,
    short_id: &str,
    fallback_stem: &str,
) -> String {
    match save_name {
        Some(name) if !name.trim().is_empty() && !name.eq_ignore_ascii_case("auto") => {
            let stem = Path::new(name)
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback_stem);
            let cleaned: String = stem
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            if cleaned.is_empty() {
                format!("{prefix}_{ts}_{short_id}")
            } else {
                format!("{cleaned}_{ts}_{short_id}")
            }
        }
        _ => format!("{prefix}_{ts}_{short_id}"),
    }
}

fn cleanup_empty_output_subdir(output_dir: &Path, deleted_file: &Path) {
    let root = output_dir
        .canonicalize()
        .unwrap_or_else(|_| output_dir.to_path_buf());
    let Some(parent) = deleted_file.parent() else {
        return;
    };
    if parent == root.as_path() || parent.parent() != Some(root.as_path()) {
        return;
    }
    let Ok(rd) = fs::read_dir(parent) else {
        return;
    };
    let mut has_media = false;
    let mut leftover_helpers: Vec<PathBuf> = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            return;
        }
        if mime_for_output_path(&p).is_some() {
            has_media = true;
            break;
        }
        leftover_helpers.push(p);
    }
    if !has_media {
        for p in leftover_helpers {
            let _ = fs::remove_file(p);
        }
        let _ = fs::remove_dir(parent);
    }
}

fn meta_path_for(img_path: &Path) -> PathBuf {
    let mut name = img_path.file_name().unwrap_or_default().to_os_string();
    name.push(".meta.json");
    img_path.with_file_name(name)
}

pub fn poster_path_for(video_path: &Path) -> PathBuf {
    let mut name = video_path.file_name().unwrap_or_default().to_os_string();
    name.push(".poster.jpg");
    video_path.with_file_name(name)
}

pub fn thumb_path_for(video_path: &Path) -> PathBuf {
    let mut name = video_path.file_name().unwrap_or_default().to_os_string();
    name.push(".thumb.jpg");
    video_path.with_file_name(name)
}

fn write_sidecar_atomic(dest: &Path, bytes: &[u8]) {
    let mut tmp_name = dest.file_name().unwrap_or_default().to_os_string();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp_path = dest.with_file_name(tmp_name);
    if fs::write(&tmp_path, bytes).is_ok() && fs::rename(&tmp_path, dest).is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
}

/// Immediately extract and persist full-resolution frame-0 `.poster` and
/// 160x160 `.thumb` sidecars for a newly generated video so gallery/player
/// loads never have to re-decode the MP4 on demand.
pub fn write_video_preview_sidecars(
    video_path: &Path,
    rgb_u8: &[u8],
    width: u32,
    height: u32,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let frame0_len = (width as usize) * (height as usize) * 3;
    if frame0_len == 0 || rgb_u8.len() < frame0_len {
        return (None, None);
    }
    let frame0 = &rgb_u8[..frame0_len];
    let poster = encode_image_bytes(frame0, width, height, "jpeg", 1, POSTER_JPEG_QUALITY, None)
        .ok()
        .map(|(b, _)| b);
    let thumb = encode_square_thumbnail_from_rgb(
        frame0.to_vec(),
        width,
        height,
        DEFAULT_THUMB_SIZE,
    )
    .ok();
    if let Some(ref p) = poster {
        write_sidecar_atomic(&poster_path_for(video_path), p);
    }
    if let Some(ref t) = thumb {
        write_sidecar_atomic(&thumb_path_for(video_path), t);
    }
    (poster, thumb)
}

fn file_basename(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.display().to_string())
}

pub fn encode_image_bytes(
    rgb_u8: &[u8],
    width: u32,
    height: u32,
    format: &str,
    png_compress: u8,
    jpeg_quality: u8,
    metadata: Option<&Value>,
) -> Result<(Vec<u8>, &'static str)> {
    let mut buf = Vec::with_capacity((width as usize) * (height as usize) / 2);
    let mime = match format {
        "png" => {
            let comp = match png_compress {
                0 | 1 | 2 => CompressionType::Fast,
                7..=9 => CompressionType::Best,
                _ => CompressionType::Default,
            };
            let enc = PngEncoder::new_with_quality(&mut buf, comp, FilterType::Adaptive);
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/png"
        }
        "jpeg" | "jpg" => {
            let enc = JpegEncoder::new_with_quality(&mut buf, jpeg_quality.clamp(1, 100));
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/jpeg"
        }
        "webp" => {
            let enc = WebPEncoder::new_lossless(&mut buf);
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/webp"
        }
        other => bail!("Unsupported image format: {other}"),
    };
    if let Some(meta) = metadata {
        buf = crate::image_meta::embed_metadata(buf, format, meta)?;
    }
    Ok((buf, mime))
}

fn encode_square_thumbnail_from_dynamic(
    img: &image::DynamicImage,
    target: u32,
) -> Result<Vec<u8>> {
    let (w, h) = (img.width(), img.height());
    let side = w.min(h).max(1);
    let x = (w.saturating_sub(side)) / 2;
    let y = (h.saturating_sub(side)) / 2;
    let cropped = img.crop_imm(x, y, side, side);
    let resized = if side > target {
        cropped.resize_exact(target, target, image::imageops::FilterType::Triangle)
    } else {
        cropped
    };
    let rgb = resized.to_rgb8();
    let mut out = Vec::with_capacity(8192);
    let enc = JpegEncoder::new_with_quality(&mut out, THUMB_JPEG_QUALITY);
    enc.write_image(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        ExtendedColorType::Rgb8,
    )?;
    Ok(out)
}

fn encode_square_thumbnail_from_rgb(
    rgb_u8: Vec<u8>,
    width: u32,
    height: u32,
    target: u32,
) -> Result<Vec<u8>> {
    let Some(img) = image::RgbImage::from_raw(width, height, rgb_u8) else {
        bail!("Invalid RGB buffer dimensions for thumbnail");
    };
    encode_square_thumbnail_from_dynamic(&image::DynamicImage::ImageRgb8(img), target)
}

fn etag_matches(if_none_match: Option<&HeaderValue>, etag: &str) -> bool {
    let Some(raw) = if_none_match.and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed == "*" {
        return true;
    }
    trimmed.split(',').any(|part| {
        let candidate = part.trim();
        let candidate = candidate.strip_prefix("W/").unwrap_or(candidate);
        candidate == etag
    })
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct ThumbCacheKey {
    filename: String,
    mtime_ms: u64,
    size_bytes: u64,
    size: u32,
}

struct ThumbCacheEntry {
    bytes: Bytes,
    tick: u64,
}

struct ThumbCache {
    entries: HashMap<ThumbCacheKey, ThumbCacheEntry>,
    total_bytes: usize,
    clock: u64,
}

impl ThumbCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            clock: 0,
        }
    }

    fn get(&mut self, key: &ThumbCacheKey) -> Option<Bytes> {
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        let entry = self.entries.get_mut(key)?;
        entry.tick = tick;
        Some(entry.bytes.clone())
    }

    fn insert(&mut self, key: ThumbCacheKey, bytes: Bytes) {
        let len = bytes.len();
        if len > THUMB_CACHE_MAX_BYTES {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let tick = self.clock;
        if let Some(prev) = self.entries.insert(key, ThumbCacheEntry { bytes, tick }) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes.len());
        }
        self.total_bytes += len;
        while self.entries.len() > THUMB_CACHE_MAX_ENTRIES
            || self.total_bytes > THUMB_CACHE_MAX_BYTES
        {
            let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.tick)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
            }
        }
    }

    fn remove_filename(&mut self, filename: &str) {
        let keys: Vec<ThumbCacheKey> = self
            .entries
            .keys()
            .filter(|k| k.filename == filename)
            .cloned()
            .collect();
        for k in keys {
            if let Some(removed) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes.len());
            }
        }
    }
}

struct OutputFileMeta {
    path: PathBuf,
    safe_name: String,
    mime: &'static str,
    size_bytes: u64,
    mtime_ms: u64,
}

const MAX_BATCH_COUNT: u32 = 64;
const MAX_BATCH_SIZE: u32 = 16;

#[derive(Debug, Deserialize)]
pub struct GenerateApiBody {
    pub recipe: String,
    /// Opaque recipe-specific request parameters validated and consumed by the bound recipe.
    pub params: Value,
    #[serde(default = "default_true")]
    pub return_base64: bool,
    #[serde(default)]
    pub save_name: Option<String>,
    #[serde(default = "default_one_u32")]
    pub batch_count: u32,
    #[serde(default = "default_one_u32")]
    pub batch_size: u32,
}

fn default_true() -> bool {
    true
}

fn default_one_u32() -> u32 {
    1
}

fn format_err_chain(err: &anyhow::Error) -> String {
    format!("{err:#}")
}

impl GenerateApiBody {
    fn validate_envelope(&self) -> std::result::Result<(), String> {
        if self.recipe.trim().is_empty() {
            return Err("'recipe' must be a non-empty string.".to_string());
        }
        if !self.params.is_object() {
            return Err("'params' must be a JSON object.".to_string());
        }
        if self.batch_count == 0 || self.batch_count > MAX_BATCH_COUNT {
            return Err(format!(
                "'batch_count' must be between 1 and {MAX_BATCH_COUNT}."
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return Err(format!(
                "'batch_size' must be between 1 and {MAX_BATCH_SIZE}."
            ));
        }
        if let Some(ref name) = self.save_name {
            if name.contains('/') || name.contains('\\') || name.contains("..") {
                return Err(
                    "'save_name' must be a plain filename without path separators.".to_string(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
pub struct PromptAssistApiBody {
    pub mode: String,
    pub prompt: String,
    #[serde(default)]
    pub target_lang: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_new_tokens: Option<i32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

impl PromptAssistApiBody {
    fn validate(&self) -> std::result::Result<PromptAssistMode, String> {
        if self.prompt.trim().is_empty() {
            return Err("'prompt' must be non-empty.".to_string());
        }
        if let Some(max_tok) = self.max_new_tokens {
            if !(1..=2048).contains(&max_tok) {
                return Err("'max_new_tokens' must be between 1 and 2048.".to_string());
            }
        }
        PromptAssistMode::parse(&self.mode, self.target_lang.as_deref())
            .map_err(|e| e.to_string())
    }
}

#[derive(Clone)]
struct LoadedSnapshot {
    recipe_id: String,
    residency: String,
    startup_load_ms: f64,
    devices: Vec<i32>,
    dp: usize,
    pp: usize,
    parallel_mode: String,
    concurrency: usize,
    models: Value,
    pipeline: Value,
}

struct JobEntry {
    cancel: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

struct CachedLlm {
    device_id: i32,
    model_path: PathBuf,
    arch: String,
    handle: SendLlmSessionHandle,
}

pub struct ServerState {
    pub registry: Arc<RecipeRegistry>,
    pub devices: Vec<i32>,
    pub min_gpu_vram_mib: u64,
    pub models_dir: PathBuf,
    pub output_dir: Option<PathBuf>,
    ratings_lock: StdMutex<()>,
    recipe_pool: Arc<AsyncRwLock<Option<Arc<LoadedPool>>>>,
    standalone_llm_lock: AsyncMutex<()>,
    cached_llm: StdMutex<Option<CachedLlm>>,
    snapshot: RwLock<Option<LoadedSnapshot>>,
    loading_recipe: RwLock<Option<String>>,
    /// Ephemeral jobs (`prompt_assist`) cancelled immediately if owning WS disconnects.
    ephemeral_jobs: StdMutex<HashMap<String, JobEntry>>,
    /// Persistent multi-GPU generation task queue (survives WS disconnects).
    pub queue: Arc<TaskQueue>,
    encode_sem: Arc<Semaphore>,
    dispatcher_started: AtomicBool,
    thumb_cache: StdMutex<ThumbCache>,
    thumb_sem: Arc<Semaphore>,
    ws_broadcast: broadcast::Sender<String>,
    shutdown_notify: Notify,
    shutting_down: AtomicBool,
}

impl ServerState {
    #[cfg(test)]
    pub fn new(
        registry: RecipeRegistry,
        device_id: i32,
        models_dir: PathBuf,
        output_dir: Option<PathBuf>,
    ) -> Result<Self> {
        Self::with_devices(registry, vec![device_id], models_dir, output_dir)
    }

    pub fn with_devices(
        registry: RecipeRegistry,
        devices: Vec<i32>,
        models_dir: PathBuf,
        output_dir: Option<PathBuf>,
    ) -> Result<Self> {
        if devices.is_empty() {
            bail!("At least one CUDA device must be configured.");
        }
        let min_gpu_vram_mib = devices
            .iter()
            .filter_map(|&d| core_ffi::query_device_profile(d).ok())
            .map(|p| p.total_vram_bytes / (1024 * 1024))
            .filter(|&mb| mb > 0)
            .min()
            .unwrap_or(0);
        let output_dir = match output_dir {
            Some(d) => {
                fs::create_dir_all(&d)?;
                Some(d.canonicalize().unwrap_or(d))
            }
            None => None,
        };
        let models_dir = models_dir.canonicalize().unwrap_or(models_dir);
        let (ws_broadcast, _) = broadcast::channel(128);
        Ok(Self {
            registry: Arc::new(registry),
            devices,
            min_gpu_vram_mib,
            models_dir,
            output_dir,
            ratings_lock: StdMutex::new(()),
            recipe_pool: Arc::new(AsyncRwLock::new(None)),
            standalone_llm_lock: AsyncMutex::new(()),
            cached_llm: StdMutex::new(None),
            snapshot: RwLock::new(None),
            loading_recipe: RwLock::new(None),
            ephemeral_jobs: StdMutex::new(HashMap::new()),
            queue: Arc::new(TaskQueue::new()),
            encode_sem: Arc::new(Semaphore::new(MAX_CONCURRENT_ENCODES)),
            dispatcher_started: AtomicBool::new(false),
            thumb_cache: StdMutex::new(ThumbCache::new()),
            thumb_sem: Arc::new(Semaphore::new(THUMB_MAX_CONCURRENT_DECODES)),
            ws_broadcast,
            shutdown_notify: Notify::new(),
            shutting_down: AtomicBool::new(false),
        })
    }

    fn broadcast_ws(&self, msg_type: &str, data: Value) {
        let payload = json!({ "type": msg_type, "data": data }).to_string();
        let _ = self.ws_broadcast.send(payload);
    }

    pub fn broadcast_server_info(&self) {
        self.broadcast_ws("server_info", self.info_json());
    }

    pub fn broadcast_queue_snapshot(&self) {
        self.broadcast_ws("queue_snapshot", self.queue.snapshot_json());
    }

    fn broadcast_queue_progress(&self, request_id: &str, progress: Value) {
        self.broadcast_ws(
            "queue_progress",
            json!({
                "request_id": request_id,
                "progress": progress,
            }),
        );
    }

    pub fn broadcast_outputs_changed(&self) {
        self.broadcast_ws("outputs_changed", self.outputs_json());
    }

    pub fn outputs_json(&self) -> Value {
        let out_dir = self.output_dir.as_ref().map(|d| d.display().to_string());
        json!({
            "output_dir": out_dir,
            "items": self.list_outputs(),
        })
    }

    fn register_ephemeral_job(&self, request_id: &str) -> (Arc<AtomicBool>, Arc<Notify>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        if let Ok(mut map) = self.ephemeral_jobs.lock() {
            map.insert(
                request_id.to_string(),
                JobEntry {
                    cancel: Arc::clone(&cancel),
                    notify: Arc::clone(&notify),
                },
            );
        }
        (cancel, notify)
    }

    fn unregister_ephemeral_job(&self, request_id: &str) {
        if let Ok(mut map) = self.ephemeral_jobs.lock() {
            map.remove(request_id);
        }
    }

    pub fn cancel_job(&self, request_id: &str) -> bool {
        let mut found = false;
        if let Ok(map) = self.ephemeral_jobs.lock() {
            if let Some(entry) = map.get(request_id) {
                entry.cancel.store(true, Ordering::SeqCst);
                entry.notify.notify_waiters();
                found = true;
            }
        }
        let (q_found, _) = self.queue.cancel_task(request_id, "Cancelled by user");
        if q_found {
            found = true;
            self.broadcast_queue_snapshot();
            self.broadcast_server_info();
            self.queue.wake();
        }
        found
    }

    pub fn cancel_all(&self, reason: &str) -> usize {
        let mut count = 0;
        if let Ok(map) = self.ephemeral_jobs.lock() {
            for entry in map.values() {
                entry.cancel.store(true, Ordering::SeqCst);
                entry.notify.notify_waiters();
                count += 1;
            }
        }
        let q_count = self.queue.cancel_all(reason);
        count += q_count;
        if q_count > 0 {
            self.broadcast_queue_snapshot();
            self.broadcast_server_info();
            self.queue.wake();
        }
        if count > 0 {
            println!("[mdit-server] cancelling {count} active/queued request(s): {reason}");
        }
        count
    }

    fn active_ephemeral_count(&self) -> usize {
        self.ephemeral_jobs.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn ensure_dispatcher_started(self: &Arc<Self>) {
        if self.dispatcher_started.swap(true, Ordering::SeqCst) {
            self.queue.wake();
            return;
        }
        let st = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                if st.shutting_down.load(Ordering::SeqCst) {
                    break;
                }
                let notified = st.queue.notified();
                tokio::pin!(notified);

                if st.try_dispatch_one() {
                    continue;
                }

                tokio::select! {
                    _ = st.shutdown_notify.notified() => break,
                    _ = notified => {}
                }
            }
        });
    }

    fn try_dispatch_one(self: &Arc<Self>) -> bool {
        if self.shutting_down.load(Ordering::SeqCst) || self.queue.pending_len() == 0 {
            return false;
        }
        let Ok(pool_read) = Arc::clone(&self.recipe_pool).try_read_owned() else {
            return false;
        };
        let Some(pool) = pool_read.as_ref().map(Arc::clone) else {
            return false;
        };
        let Some(lease) = pool.try_acquire_lease() else {
            return false;
        };
        let Some(task) = self.queue.pop_next_pending(lease.label.clone()) else {
            return false;
        };

        self.broadcast_queue_snapshot();
        self.broadcast_server_info();

        let st = Arc::clone(self);
        tokio::spawn(async move {
            let req_id = task.request_id.clone();
            let last_bcast = Arc::new(StdMutex::new((
                Instant::now() - Duration::from_secs(1),
                String::new(),
                -1i64,
            )));
            let st_ev = Arc::clone(&st);
            let task_ev = Arc::clone(&task);
            let req_ev = req_id.clone();
            let last_bcast_ev = Arc::clone(&last_bcast);

            let emit: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(move |ev_name, payload| {
                task_ev.record_event(ev_name, payload.clone());
                if ev_name == "progress" {
                    let stage = payload
                        .get("stage")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let step = payload.get("step").and_then(|v| v.as_i64()).unwrap_or(-1);
                    let should_bcast = if let Ok(mut guard) = last_bcast_ev.lock() {
                        let now = Instant::now();
                        let changed = guard.1 != stage || guard.2 != step;
                        if changed
                            || now.duration_since(guard.0)
                                >= Duration::from_millis(QUEUE_PROGRESS_THROTTLE_MS)
                        {
                            *guard = (now, stage, step);
                            true
                        } else {
                            false
                        }
                    } else {
                        true
                    };
                    if should_bcast {
                        st_ev.broadcast_queue_progress(&req_ev, payload);
                    }
                } else if ev_name == "batch_completed" || ev_name == "started" {
                    st_ev.broadcast_queue_snapshot();
                }
            });

            let outcome = Arc::clone(&st)
                .execute_queued_task(Arc::clone(&task), pool_read, pool, lease, emit)
                .await;

            let (status, term_ev, term_payload, err_opt) = match outcome {
                Ok(val) => (QueueTaskStatus::Completed, "result", val, None),
                Err(e) if is_cancelled_err(&e) => {
                    let msg = format_err_chain(&e);
                    (
                        QueueTaskStatus::Cancelled,
                        "cancelled",
                        json!({ "request_id": req_id, "reason": msg }),
                        Some(msg),
                    )
                }
                Err(e) => {
                    let msg = format_err_chain(&e);
                    (
                        QueueTaskStatus::Failed,
                        "error",
                        json!({ "request_id": req_id, "error": msg }),
                        Some(msg),
                    )
                }
            };

            st.queue
                .finish_task(&req_id, status, term_ev, term_payload, err_opt);
            st.broadcast_queue_snapshot();
            st.broadcast_server_info();
            st.queue.wake();
        });

        true
    }

    pub fn submit_generate_task(
        self: &Arc<Self>,
        body: GenerateApiBody,
    ) -> std::result::Result<
        (Arc<QueueTask>, usize, broadcast::Receiver<(String, Value)>),
        (StatusCode, String),
    > {
        body.validate_envelope()
            .map_err(|m| (StatusCode::BAD_REQUEST, m))?;
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "Server is shutting down.".to_string(),
            ));
        }
        if let Ok(lr) = self.loading_recipe.read() {
            if let Some(ref loading) = *lr {
                return Err((
                    StatusCode::CONFLICT,
                    format!("Recipe '{loading}' is currently loading. Please wait."),
                ));
            }
        }
        {
            let snap = self.snapshot.read().ok().and_then(|g| g.clone());
            match snap {
                None => {
                    return Err((
                        StatusCode::CONFLICT,
                        "No recipe is currently loaded. Select and load a recipe first."
                            .to_string(),
                    ));
                }
                Some(ref s) if s.recipe_id != body.recipe => {
                    return Err((
                        StatusCode::CONFLICT,
                        format!(
                            "Loaded recipe '{}' does not match requested recipe '{}'. Switch recipe first.",
                            s.recipe_id, body.recipe
                        ),
                    ));
                }
                _ => {}
            }
        }
        if let Ok(pool_guard) = self.recipe_pool.try_read() {
            if let Some(ref pool) = *pool_guard {
                pool.primary_recipe()
                    .validate_params(&body.params)
                    .map_err(|e| (StatusCode::BAD_REQUEST, format_err_chain(&e)))?;
            }
        }

        let request_id = format!("{:012x}", rand::rng().next_u64() & 0xFFFF_FFFF_FFFF);
        let payload = QueuedTaskPayload {
            recipe: body.recipe,
            params: body.params,
            return_base64: body.return_base64,
            save_name: body.save_name,
            batch_count: body.batch_count.max(1),
            batch_size: body.batch_size.max(1),
        };
        let (task, pos, ev_rx) = self
            .queue
            .submit_and_subscribe(request_id, payload)
            .map_err(|m| (StatusCode::TOO_MANY_REQUESTS, m))?;
        self.ensure_dispatcher_started();
        self.broadcast_queue_snapshot();
        self.broadcast_server_info();
        Ok((task, pos, ev_rx))
    }

    fn spawn_generate_forwarder(
        mut ev_rx: broadcast::Receiver<(String, Value)>,
        tx: mpsc::UnboundedSender<String>,
        correlation_id: Option<String>,
    ) {
        tokio::spawn(async move {
            loop {
                match ev_rx.recv().await {
                    Ok((ev_name, payload)) => {
                        let is_terminal =
                            matches!(ev_name.as_str(), "result" | "cancelled" | "error");
                        if tx
                            .send(ws_generate_event(
                                correlation_id.as_deref(),
                                &ev_name,
                                payload,
                            ))
                            .is_err()
                        {
                            break;
                        }
                        if is_terminal {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });
    }

    fn attach_generate_job(
        self: &Arc<Self>,
        request_id: Option<&str>,
        correlation_id: Option<String>,
        tx: mpsc::UnboundedSender<String>,
    ) {
        let task_opt = match request_id {
            Some(req_id) => self.queue.get_task(req_id),
            None => self.queue.first_active_task(),
        };

        let Some(task) = task_opt else {
            let _ = tx.send(ws_generate_event(
                correlation_id.as_deref(),
                "not_found",
                json!({ "request_id": request_id }),
            ));
            return;
        };

        let ev_rx = task.events.subscribe();
        let (terminal, last_progress, started_at_ms) = task.replay_snapshot();
        let status = task.status();

        let _ = tx.send(ws_generate_event(
            correlation_id.as_deref(),
            "accepted",
            json!({
                "request_id": task.request_id,
                "recipe": task.recipe,
                "batch_count": task.batch_count,
                "batch_size": task.batch_size,
                "started_at_ms": started_at_ms,
                "attached": true,
                "finished": terminal.is_some(),
                "status": status.as_str(),
            }),
        ));

        if let Some((ev_name, payload)) = terminal {
            let _ = tx.send(ws_generate_event(
                correlation_id.as_deref(),
                &ev_name,
                payload,
            ));
            return;
        }

        if let Some(progress) = last_progress {
            let _ = tx.send(ws_generate_event(
                correlation_id.as_deref(),
                "progress",
                progress,
            ));
        } else if status == QueueTaskStatus::Queued {
            let _ = tx.send(ws_generate_event(
                correlation_id.as_deref(),
                "queued",
                json!({ "request_id": task.request_id }),
            ));
        } else if status == QueueTaskStatus::Running {
            let _ = tx.send(ws_generate_event(
                correlation_id.as_deref(),
                "started",
                json!({ "request_id": task.request_id }),
            ));
        }

        Self::spawn_generate_forwarder(ev_rx, tx, correlation_id);
    }

    fn clear_cached_llm(&self, device_filter: Option<i32>) {
        if let Ok(mut guard) = self.cached_llm.lock() {
            let should_clear = match (guard.as_ref(), device_filter) {
                (Some(c), Some(dev)) => c.device_id == dev,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if should_clear && guard.take().is_some() {
                println!("[mdit-server] released cached prompt-assist LLM from VRAM");
            }
        }
    }

    pub async fn load_recipe(
        self: &Arc<Self>,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Value> {
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("Server is shutting down");
        }
        // Validate recipe exists, visible device list, and dynamic load topology before interrupting active requests.
        let desc = self.registry.get(&req.recipe)?;
        let dev_count = core_ffi::cuda_device_count()?;
        validate_devices_against_count(&self.devices, dev_count)?;
        let eff_topology = crate::scheduler::resolve_dynamic_load_topology(
            req.dp,
            req.pp,
            self.devices.len(),
            self.min_gpu_vram_mib,
            desc.supports_pp(),
            desc.pp_fallback_vram_mib(),
        )?;
        let eff_dp = eff_topology.dp;
        let eff_pp = eff_topology.pp;
        let target_devices: Vec<i32> = self.devices[..eff_topology.world_size()].to_vec();

        // Atomically claim the loading_recipe slot so concurrent tabs cannot stack
        // duplicate multi-GB weight reloads.
        {
            let mut lr = self
                .loading_recipe
                .write()
                .map_err(|_| anyhow::anyhow!("loading_recipe lock poisoned"))?;
            if let Some(ref active_loading) = *lr {
                bail!("Recipe '{active_loading}' is already loading. Please wait.");
            }
            *lr = Some(req.recipe.clone());
        }
        struct LoadingGuard<'a> {
            state: &'a ServerState,
        }
        impl Drop for LoadingGuard<'_> {
            fn drop(&mut self) {
                if let Ok(mut lr) = self.state.loading_recipe.write() {
                    *lr = None;
                }
                self.state.broadcast_server_info();
            }
        }
        let _loading_guard = LoadingGuard { state: self };

        // Interrupt all running / queued generation requests before acquiring exclusive pool lock.
        let cancelled = self.cancel_all(&format!("switching/loading recipe '{}'", req.recipe));
        if cancelled > 0 {
            println!("[mdit-server] waiting for {cancelled} cancelled request(s) to unwind...");
        }
        self.broadcast_server_info();

        let mut pool_guard = self.recipe_pool.write().await;
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("Server is shutting down");
        }

        // Release any cached standalone LLM and previous recipe pool before loading new weights.
        self.clear_cached_llm(None);
        if pool_guard.is_some() {
            println!("[mdit-server] unloading previous recipe pool to release VRAM...");
            *pool_guard = None;
            if let Ok(mut snap) = self.snapshot.write() {
                *snap = None;
            }
        }

        println!(
            "[mdit-server] loading recipe={} residency={} devices={:?} dp={} pp={}...",
            req.recipe,
            req.residency,
            target_devices,
            eff_dp,
            eff_pp
        );

        let registry = Arc::clone(&self.registry);
        let devices_c = target_devices.clone();
        let models_dir = self.models_dir.clone();
        let req_clone = req.clone();
        let pool = tokio::task::spawn_blocking(move || {
            LoadedPool::load(
                &registry,
                &devices_c,
                eff_topology,
                &models_dir,
                req_clone,
                allow_absolute_paths,
            )
        })
        .await??;

        let primary = pool.primary_recipe();
        let snap = LoadedSnapshot {
            recipe_id: primary.id().to_string(),
            residency: primary.residency().to_string(),
            startup_load_ms: primary.startup_load_ms(),
            devices: pool.devices().to_vec(),
            dp: pool.dp_size(),
            pp: pool.pp_size(),
            parallel_mode: pool.mode_label(),
            concurrency: pool.concurrency(),
            models: primary.models_json(),
            pipeline: primary.pipeline_spec(self.output_dir.as_deref()),
        };

        println!(
            "[mdit-server] recipe '{}' ready on {:?} (dp={}, pp={}, mode={}, concurrency={}) in {:.2}s",
            snap.recipe_id,
            snap.devices,
            snap.dp,
            snap.pp,
            snap.parallel_mode,
            snap.concurrency,
            snap.startup_load_ms / 1000.0
        );

        *pool_guard = Some(Arc::new(pool));
        if let Ok(mut s) = self.snapshot.write() {
            *s = Some(snap);
        }
        drop(pool_guard);
        drop(_loading_guard);
        self.ensure_dispatcher_started();
        self.broadcast_queue_snapshot();

        Ok(self.info_json())
    }

    pub async fn unload_recipe(self: &Arc<Self>) -> Value {
        self.cancel_all("unloading recipe");
        let mut pool_guard = self.recipe_pool.write().await;
        self.clear_cached_llm(None);
        if pool_guard.is_some() {
            println!("[mdit-server] recipe pool unloaded; VRAM released");
        }
        *pool_guard = None;
        if let Ok(mut s) = self.snapshot.write() {
            *s = None;
        }
        drop(pool_guard);
        let info = self.info_json();
        self.broadcast_ws("server_info", info.clone());
        self.broadcast_queue_snapshot();
        info
    }

    pub fn info_json(&self) -> Value {
        let (q_running, q_queued, q_history) = self.queue.counts();
        let active_ephemeral = self.active_ephemeral_count();
        let active_requests = q_running + q_queued + active_ephemeral;
        let loading = self.loading_recipe.read().ok().and_then(|g| g.clone());
        let snap = self.snapshot.read().ok().and_then(|g| g.clone());
        let descriptors = self.registry.descriptors(&self.models_dir);

        let recipes_json: Vec<Value> = descriptors
            .into_iter()
            .map(|d| {
                let is_active = snap.as_ref().map(|s| s.recipe_id == d.id).unwrap_or(false);
                let active_meta = if is_active { snap.as_ref() } else { None };
                let supports_pp = self
                    .registry
                    .get(&d.id)
                    .map(|r| r.supports_pp())
                    .unwrap_or(false);
                let pp_vram_mib = self
                    .registry
                    .get(&d.id)
                    .map(|r| r.pp_fallback_vram_mib())
                    .unwrap_or(0);
                let auto_topo = crate::scheduler::resolve_auto_topology(
                    self.devices.len(),
                    self.min_gpu_vram_mib,
                    supports_pp,
                    pp_vram_mib,
                );
                json!({
                    "id": d.id,
                    "family": d.family,
                    "label": d.label,
                    "description": d.description,
                    "active": is_active,
                    "loaded": is_active,
                    "supports_pp": supports_pp,
                    "auto_dp": auto_topo.dp,
                    "auto_pp": auto_topo.pp,
                    "residency_options": d.residency_options,
                    "model_schema": d.model_schema,
                    "request_schema": d.request_schema,
                    "default_load": d.default_load,
                    "default_params": d.default_params,
                    "residency": active_meta.map(|m| m.residency.as_str()),
                    "startup_load_ms": active_meta.map(|m| (m.startup_load_ms * 100.0).round() / 100.0),
                    "active_models": active_meta.map(|m| &m.models),
                    "pipeline": active_meta.map(|m| &m.pipeline),
                })
            })
            .collect();

        let active_job = self.queue.first_running_legacy_json();
        let devices = snap
            .as_ref()
            .map(|s| s.devices.as_slice())
            .unwrap_or(self.devices.as_slice());
        let parallel_mode = snap
            .as_ref()
            .map(|s| s.parallel_mode.clone())
            .unwrap_or_else(|| {
                if self.devices.len() <= 1 {
                    "single".to_string()
                } else {
                    "auto".to_string()
                }
            });
        let dp = snap.as_ref().map(|s| s.dp);
        let pp = snap.as_ref().map(|s| s.pp);
        let concurrency = snap
            .as_ref()
            .map(|s| s.concurrency)
            .unwrap_or(self.devices.len());

        json!({
            "status": "ok",
            "runtime": "rust+cxx",
            "device": devices.first().copied().unwrap_or(0),
            "devices": devices,
            "default_devices": &self.devices,
            "visible_gpu_count": self.devices.len(),
            "gpu_vram_mib": self.min_gpu_vram_mib,
            "dp": dp,
            "pp": pp,
            "parallel_mode": parallel_mode,
            "concurrency": concurrency,
            "recipe": snap.as_ref().map(|s| s.recipe_id.as_str()),
            "residency": snap.as_ref().map(|s| s.residency.as_str()),
            "startup_load_ms": snap.as_ref().map(|s| (s.startup_load_ms * 100.0).round() / 100.0).unwrap_or(0.0),
            "loading_recipe": loading,
            "busy": q_running > 0 || active_ephemeral > 0,
            "active_requests": active_requests,
            "active_job": active_job,
            "queue_counts": {
                "running": q_running,
                "queued": q_queued,
                "history": q_history,
            },
            "models_dir": self.models_dir.display().to_string(),
            "output_dir": self.output_dir.as_ref().map(|d| d.display().to_string()),
            "active_models": snap.as_ref().map(|s| &s.models),
            "pipeline": snap.as_ref().map(|s| &s.pipeline),
            "available_recipes": recipes_json,
        })
    }

    pub fn list_outputs(&self) -> Vec<Value> {
        let Some(ref dir) = self.output_dir else {
            return Vec::new();
        };
        let Ok(read_dir) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut entries: Vec<(u128, PathBuf, String, &'static str, u64)> = Vec::new();
        let mut collect_file = |p: PathBuf, rel_name: String| {
            let Some(mime) = mime_for_output_path(&p) else {
                return;
            };
            let Ok(meta) = p.metadata() else {
                return;
            };
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis())
                .unwrap_or(0);
            entries.push((mtime_ms, p, rel_name, mime, meta.len()));
        };

        for entry in read_dir.flatten() {
            let p = entry.path();
            let base = file_basename(&p);
            if base.starts_with('.') {
                continue;
            }
            if p.is_file() {
                collect_file(p, base);
            } else if p.is_dir() {
                if let Ok(sub_rd) = fs::read_dir(&p) {
                    for sub_entry in sub_rd.flatten() {
                        let sp = sub_entry.path();
                        if !sp.is_file() {
                            continue;
                        }
                        let sname = file_basename(&sp);
                        if sname.starts_with('.') {
                            continue;
                        }
                        collect_file(sp, format!("{base}/{sname}"));
                    }
                }
            }
        }
        entries.sort_by(|a, b| b.0.cmp(&a.0));

        let annotations: HashMap<String, ImageAnnotation> = {
            let _guard = self.ratings_lock.lock().ok();
            ratings::load_all(dir)
        };

        entries
            .into_iter()
            .map(|(mtime_ms, p, name, mime, size_bytes)| {
                let is_video = mime.starts_with("video/");
                let dims = if is_video {
                    None
                } else {
                    image::image_dimensions(&p).ok()
                };
                let meta: Option<Value> = crate::image_meta::read_embedded_metadata(&p)
                    .or_else(|| {
                        fs::read_to_string(meta_path_for(&p))
                            .ok()
                            .and_then(|s| serde_json::from_str(&s).ok())
                    });
                let width = dims.map(|d| d.0).or_else(|| {
                    meta.as_ref().and_then(|m| {
                        m.get("width")
                            .or_else(|| m.get("params").and_then(|pr| pr.get("width")))
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32)
                    })
                });
                let height = dims.map(|d| d.1).or_else(|| {
                    meta.as_ref().and_then(|m| {
                        m.get("height")
                            .or_else(|| m.get("params").and_then(|pr| pr.get("height")))
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32)
                    })
                });
                let frames = meta.as_ref().and_then(|m| m.get("frames").and_then(|v| v.as_u64()));
                let fps = meta.as_ref().and_then(|m| m.get("fps").and_then(|v| v.as_u64()));
                let duration_sec = meta
                    .as_ref()
                    .and_then(|m| m.get("duration_sec").and_then(|v| v.as_f64()));
                let ann = annotations.get(&name).copied().unwrap_or_default();
                let encoded = encode_url_segment(&name);
                let mtime_u64 = mtime_ms as u64;
                let mut obj = json!({
                    "filename": name,
                    "url": format!("/v1/outputs/{encoded}"),
                    "thumb_url": format!("/v1/outputs/{encoded}?thumb={DEFAULT_THUMB_SIZE}&v={mtime_u64}"),
                    "mime_type": mime,
                    "size_bytes": size_bytes,
                    "width": width,
                    "height": height,
                    "modified_ms": mtime_u64,
                    "favorite": ann.favorite,
                    "rating": ann.rating,
                    "meta": meta,
                });
                if let Some(map) = obj.as_object_mut() {
                    if mime.starts_with("video/") {
                        map.insert(
                            "poster_url".into(),
                            json!(format!("/v1/outputs/{encoded}?poster=1&v={mtime_u64}")),
                        );
                    }
                    if let Some(f) = frames {
                        map.insert("frames".into(), json!(f));
                    }
                    if let Some(r) = fps {
                        map.insert("fps".into(), json!(r));
                    }
                    if let Some(d) = duration_sec {
                        map.insert("duration_sec".into(), json!(d));
                    }
                }
                obj
            })
            .collect()
    }

    fn resolve_output_file(
        &self,
        filename: &str,
    ) -> std::result::Result<OutputFileMeta, (StatusCode, String)> {
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let (dest, safe_name) =
            safe_output_rel_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let mime = mime_for_output_path(&dest)
            .ok_or_else(|| (StatusCode::NOT_FOUND, format!("Output not found: {filename}")))?;
        let md = fs::metadata(&dest)
            .map_err(|_| (StatusCode::NOT_FOUND, format!("Output not found: {filename}")))?;
        if !md.is_file() {
            return Err((StatusCode::NOT_FOUND, format!("Output not found: {filename}")));
        }
        let mtime_ms = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Ok(OutputFileMeta {
            safe_name,
            path: dest,
            mime,
            size_bytes: md.len(),
            mtime_ms,
        })
    }

    fn get_cached_thumb(&self, key: &ThumbCacheKey) -> Option<Bytes> {
        self.thumb_cache.lock().ok()?.get(key)
    }

    fn put_cached_thumb(&self, key: ThumbCacheKey, bytes: Bytes) {
        if let Ok(mut cache) = self.thumb_cache.lock() {
            cache.insert(key, bytes);
        }
    }

    pub fn delete_output(
        &self,
        filename: &str,
    ) -> std::result::Result<Value, (StatusCode, String)> {
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let (dest, safe_name) =
            safe_output_rel_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        if mime_for_output_path(&dest).is_none() || !dest.is_file() {
            return Err((StatusCode::NOT_FOUND, format!("Output not found: {filename}")));
        }
        fs::remove_file(&dest)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let mp = meta_path_for(&dest);
        if mp.is_file() {
            let _ = fs::remove_file(mp);
        }
        let pp = poster_path_for(&dest);
        if pp.is_file() {
            let _ = fs::remove_file(pp);
        }
        let tp = thumb_path_for(&dest);
        if tp.is_file() {
            let _ = fs::remove_file(tp);
        }
        if let Ok(_guard) = self.ratings_lock.lock() {
            let _ = ratings::remove_filenames(dir, std::slice::from_ref(&safe_name));
        }
        cleanup_empty_output_subdir(dir, &dest);
        if let Ok(mut cache) = self.thumb_cache.lock() {
            cache.remove_filename(&safe_name);
        }
        let res = json!({ "deleted": true, "filename": safe_name });
        self.broadcast_outputs_changed();
        Ok(res)
    }

    pub fn delete_outputs_batch(
        &self,
        filenames: &[String],
    ) -> std::result::Result<Value, (StatusCode, String)> {
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        if filenames.is_empty() {
            return Ok(json!({ "deleted_count": 0, "filenames": [] }));
        }
        let mut resolved = Vec::with_capacity(filenames.len());
        for filename in filenames {
            let (dest, safe_name) =
                safe_output_rel_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            if mime_for_output_path(&dest).is_some() && dest.is_file() {
                resolved.push((dest, safe_name));
            }
        }
        let mut deleted = Vec::with_capacity(resolved.len());
        for (dest, safe_name) in resolved {
            if fs::remove_file(&dest).is_ok() {
                let mp = meta_path_for(&dest);
                if mp.is_file() {
                    let _ = fs::remove_file(mp);
                }
                let pp = poster_path_for(&dest);
                if pp.is_file() {
                    let _ = fs::remove_file(pp);
                }
                let tp = thumb_path_for(&dest);
                if tp.is_file() {
                    let _ = fs::remove_file(tp);
                }
                cleanup_empty_output_subdir(dir, &dest);
                if let Ok(mut cache) = self.thumb_cache.lock() {
                    cache.remove_filename(&safe_name);
                }
                deleted.push(safe_name);
            }
        }
        if !deleted.is_empty() {
            if let Ok(_guard) = self.ratings_lock.lock() {
                let _ = ratings::remove_filenames(dir, &deleted);
            }
            self.broadcast_outputs_changed();
        }
        Ok(json!({
            "deleted_count": deleted.len(),
            "filenames": deleted,
        }))
    }

    pub fn update_output_meta(
        &self,
        filename: &str,
        favorite: Option<bool>,
        rating: Option<u8>,
    ) -> std::result::Result<Value, (StatusCode, String)> {
        if favorite.is_none() && rating.is_none() {
            return Err((
                StatusCode::BAD_REQUEST,
                "At least one of 'favorite' or 'rating' must be provided.".into(),
            ));
        }
        if let Some(r) = rating {
            if r > 5 {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "'rating' must be between 0 and 5.".into(),
                ));
            }
        }
        let meta = self.resolve_output_file(filename)?;
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let updated = {
            let _guard = self.ratings_lock.lock().map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Ratings lock poisoned.".into(),
                )
            })?;
            ratings::update_one(dir, &meta.safe_name, favorite, rating)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format_err_chain(&e)))?
        };
        self.broadcast_outputs_changed();
        Ok(json!({
            "filename": meta.safe_name,
            "favorite": updated.favorite,
            "rating": updated.rating,
        }))
    }

    pub fn update_outputs_meta_batch(
        &self,
        filenames: &[String],
        favorite: Option<bool>,
        rating: Option<u8>,
    ) -> std::result::Result<Value, (StatusCode, String)> {
        if favorite.is_none() && rating.is_none() {
            return Err((
                StatusCode::BAD_REQUEST,
                "At least one of 'favorite' or 'rating' must be provided.".into(),
            ));
        }
        if let Some(r) = rating {
            if r > 5 {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "'rating' must be between 0 and 5.".into(),
                ));
            }
        }
        if filenames.is_empty() {
            return Ok(json!({
                "updated_count": 0,
                "filenames": [],
                "favorite": favorite,
                "rating": rating,
            }));
        }
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let mut valid_names = Vec::with_capacity(filenames.len());
        for filename in filenames {
            let (dest, safe_name) =
                safe_output_rel_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
            if mime_for_output_path(&dest).is_some() && dest.is_file() {
                valid_names.push(safe_name);
            }
        }
        let count = {
            let _guard = self.ratings_lock.lock().map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Ratings lock poisoned.".into(),
                )
            })?;
            ratings::update_batch(dir, &valid_names, favorite, rating)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format_err_chain(&e)))?
        };
        if count > 0 {
            self.broadcast_outputs_changed();
        }
        Ok(json!({
            "updated_count": count,
            "filenames": valid_names,
            "favorite": favorite,
            "rating": rating,
        }))
    }

    async fn execute_storyboard(
        self: &Arc<Self>,
        request_id: String,
        save_name: Option<String>,
        pool_read: OwnedRwLockReadGuard<Option<Arc<LoadedPool>>>,
        pool: Arc<LoadedPool>,
        lease: WorkerLease,
        plan: StoryboardPlan,
        cancel: Arc<AtomicBool>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<Value> {
        let Some(ref out_dir) = self.output_dir else {
            drop(lease);
            drop(pool_read);
            self.queue.wake();
            bail!("Storyboard generation requires an output directory.");
        };

        let loaded = Arc::clone(&lease.recipe);
        let models_cfg = loaded.models_json();
        let residency = loaded.residency().to_string();
        let recipe_id = loaded.id().to_string();
        let shot_count = plan.shots.len();
        let total_items = shot_count + 1; // index 0 = final.<ext>, index 1..=N = shot_01..shot_NN
        let vid_ext = plan.video_encode.normalized_container();
        let vid_mime = plan.video_encode.mime_type();

        let ts = Local::now().format("%Y%m%d_%H%M%S").to_string();
        let short_id = &request_id[..request_id.len().min(4)];
        let prefix = recipe_id.replace('/', "_");
        let folder_name = build_output_folder_name(
            save_name.as_deref(),
            &prefix,
            &ts,
            short_id,
            "storyboard",
        );

        let sb_dir = safe_output_path(out_dir, &folder_name).map_err(|e| anyhow::anyhow!(e))?;
        fs::create_dir_all(&sb_dir)?;
        let mut req_params = plan.resolved_params.clone();
        MditRequestFile {
            recipe: recipe_id.clone(),
            residency: residency.clone(),
            models: models_cfg.clone(),
            params: req_params.clone(),
        }
        .write_to_dir(&sb_dir)?;

        let sb_batch_id = request_id.clone();
        let t_total0 = Instant::now();

        struct ShotCompleted {
            idx: usize,
            width: i32,
            height: i32,
            fps: i32,
            seed: u64,
            entry_json: Value,
            stitch_spec: crate::video_encode::StitchShotSpec,
            poster_bytes: Option<Vec<u8>>,
            thumb_bytes: Option<Bytes>,
        }

        let encode_and_save_shot = {
            let st_enc = Arc::clone(self);
            let req_id_enc = request_id.clone();
            let sb_batch_enc = sb_batch_id.clone();
            let folder_enc = folder_name.clone();
            let sb_dir_enc = sb_dir.clone();
            let recipe_enc = recipe_id.clone();
            let residency_enc = residency.clone();
            let models_enc = models_cfg.clone();
            let emit_enc = Arc::clone(&emit);
            let cancel_enc = Arc::clone(&cancel);
            move |i: usize, shot_index: usize, gen_out: GeneratedOutput| {
                let st = Arc::clone(&st_enc);
                let request_id = req_id_enc.clone();
                let sb_batch_id = sb_batch_enc.clone();
                let folder_name = folder_enc.clone();
                let sb_dir = sb_dir_enc.clone();
                let recipe_id = recipe_enc.clone();
                let residency = residency_enc.clone();
                let models_cfg = models_enc.clone();
                let emit = Arc::clone(&emit_enc);
                let cancel = Arc::clone(&cancel_enc);
                async move {
                    if cancel.load(Ordering::SeqCst) || st.shutting_down.load(Ordering::SeqCst) {
                        bail!("MDIT_CANCELLED: cancelled after shot {shot_index}");
                    }
                    let _enc_permit = st
                        .encode_sem
                        .acquire()
                        .await
                        .map_err(|_| anyhow::anyhow!("Encode semaphore closed"))?;
                    let Some(vid) = gen_out.videos.into_iter().next() else {
                        bail!("Storyboard shot #{shot_index} produced no video output");
                    };
                    let width = gen_out.width;
                    let height = gen_out.height;
                    let src_fps = vid.fps.max(1);
                    let out_fps = if vid.output_fps > 0 { vid.output_fps } else { src_fps };
                    let width_u32 = width as u32;
                    let height_u32 = height as u32;
                    let shot_frames = vid.frames;
                    let shot_dur = (shot_frames as f64) / (src_fps as f64);
                    let has_audio = !vid.audio_pcm_f32.is_empty();
                    let shot_seed = vid.seed;
                    let shot_audio_sr = vid.audio_sample_rate;
                    let shot_audio_ch = vid.audio_channels;

                    let encode_overall =
                        (((i as f64) + 0.99) / ((shot_count as f64) + 0.08)).clamp(0.0, 0.96);
                    emit(
                        "progress",
                        json!({
                            "request_id": request_id,
                            "stage": "image_encode",
                            "step": 0,
                            "total_steps": 0,
                            "step_ms": 0.0,
                            "progress": encode_overall,
                            "shot_index": i,
                            "shot_count": shot_count,
                            "shot_progress": 0.99,
                            "batch_index": i,
                            "batch_count": shot_count,
                            "batch_size": 1,
                        }),
                    );

                    let shot_file = format!("shot_{:02}.{vid_ext}", shot_index);
                    let rel_shot = format!("{folder_name}/{shot_file}");
                    let shot_dest = sb_dir.join(&shot_file);

                    let created_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    let mut per_params = gen_out.resolved_params.clone();
                    if let Some(obj) = per_params.as_object_mut() {
                        obj.insert("seed".into(), json!(shot_seed));
                    }
                    let mut shot_meta = serde_json::to_value(MditRequestFile {
                        recipe: recipe_id.clone(),
                        residency: residency.clone(),
                        models: models_cfg.clone(),
                        params: per_params,
                    })?;
                    if let Some(obj) = shot_meta.as_object_mut() {
                        obj.insert("width".into(), json!(width));
                        obj.insert("height".into(), json!(height));
                        obj.insert("frames".into(), json!(shot_frames));
                        obj.insert("fps".into(), json!(out_fps));
                        obj.insert("duration_sec".into(), json!(shot_dur));
                        obj.insert("audio_sample_rate".into(), json!(shot_audio_sr));
                        obj.insert("audio_channels".into(), json!(shot_audio_ch));
                        obj.insert("timings".into(), gen_out.timings.clone());
                        obj.insert("created_at_ms".into(), json!(created_ms));
                        obj.insert(
                            "batch".into(),
                            json!({
                                "id": sb_batch_id,
                                "index": i + 1,
                                "size": total_items,
                                "batch_index": i,
                                "batch_count": shot_count,
                            }),
                        );
                        obj.insert(
                            "storyboard".into(),
                            json!({
                                "role": "shot",
                                "shot_index": shot_index,
                                "shot_count": shot_count,
                                "folder": folder_name,
                            }),
                        );
                    }

                    let shot_meta_c = shot_meta.clone();
                    let (video_bytes, poster_jpg, thumb_bytes) =
                        tokio::task::spawn_blocking(move || {
                            let encoded = crate::video_encode::encode_video_bytes(
                                &vid.rgb_u8,
                                width_u32,
                                height_u32,
                                shot_frames as u32,
                                src_fps as u32,
                                out_fps as u32,
                                &vid.audio_pcm_f32,
                                shot_audio_sr as u32,
                                shot_audio_ch as u32,
                                &vid.video_encode,
                                Some(&shot_meta_c),
                            )?;
                            let frame0_len = (width_u32 as usize) * (height_u32 as usize) * 3;
                            let (poster, th) = if vid.rgb_u8.len() >= frame0_len {
                                let f0 = &vid.rgb_u8[..frame0_len];
                                let p = encode_image_bytes(
                                    f0, width_u32, height_u32, "jpeg", 1, 88, None,
                                )
                                .ok()
                                .map(|(b, _)| b);
                                let t = encode_square_thumbnail_from_rgb(
                                    f0.to_vec(),
                                    width_u32,
                                    height_u32,
                                    DEFAULT_THUMB_SIZE,
                                )
                                .ok()
                                .map(Bytes::from);
                                (p, t)
                            } else {
                                (None, None)
                            };
                            Ok::<_, anyhow::Error>((encoded, poster, th))
                        })
                        .await??;

                    fs::write(&shot_dest, &video_bytes)?;
                    if let Some(ref pbytes) = poster_jpg {
                        write_sidecar_atomic(&poster_path_for(&shot_dest), pbytes);
                    }
                    if let Some(ref tbytes) = thumb_bytes {
                        write_sidecar_atomic(&thumb_path_for(&shot_dest), tbytes);
                    }

                    let mut mtime_ms = created_ms;
                    if let Ok(md) = fs::metadata(&shot_dest) {
                        mtime_ms = md
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(created_ms);
                        if let Some(ref tb) = thumb_bytes {
                            st.put_cached_thumb(
                                ThumbCacheKey {
                                    filename: rel_shot.clone(),
                                    mtime_ms,
                                    size_bytes: md.len(),
                                    size: DEFAULT_THUMB_SIZE,
                                },
                                tb.clone(),
                            );
                        }
                    }

                    let enc_shot = encode_url_segment(&rel_shot);
                    let entry_json = json!({
                        "width": width,
                        "height": height,
                        "seed": shot_seed,
                        "mime_type": vid_mime,
                        "image_bytes": video_bytes.len(),
                        "frames": shot_frames,
                        "fps": out_fps,
                        "duration_sec": shot_dur,
                        "batch_id": sb_batch_id,
                        "batch_index": i,
                        "image_index": i + 1,
                        "saved_path": shot_dest.display().to_string(),
                        "filename": rel_shot,
                        "url": format!("/v1/outputs/{enc_shot}"),
                        "thumb_url": format!("/v1/outputs/{enc_shot}?thumb={DEFAULT_THUMB_SIZE}&v={mtime_ms}"),
                        "poster_url": format!("/v1/outputs/{enc_shot}?poster=1&v={mtime_ms}"),
                    });

                    st.broadcast_outputs_changed();
                    emit(
                        "batch_completed",
                        json!({
                            "request_id": request_id,
                            "batch_index": i,
                            "batch_count": shot_count,
                            "batch_size": 1,
                            "batch_id": sb_batch_id,
                            "filenames": [rel_shot],
                            "first_filename": rel_shot,
                        }),
                    );

                    Ok::<_, anyhow::Error>(ShotCompleted {
                        idx: i,
                        width,
                        height,
                        fps: out_fps,
                        seed: shot_seed,
                        entry_json,
                        stitch_spec: crate::video_encode::StitchShotSpec {
                            filename: shot_file,
                            duration_sec: shot_dur,
                            has_audio,
                        },
                        poster_bytes: poster_jpg,
                        thumb_bytes,
                    })
                }
            }
        };

        let mut completed_shots: Vec<ShotCompleted> = Vec::with_capacity(shot_count);

        if plan.continue_shots || shot_count <= 1 || pool.concurrency() <= 1 {
            let mut primary_lease = Some(lease);
            let mut pool_read_opt = Some(pool_read);
            let mut prev_last_frame_url: Option<String> = None;
            let mut encode_tasks: tokio::task::JoinSet<Result<ShotCompleted>> =
                tokio::task::JoinSet::new();

            for (i, shot) in plan.shots.iter().enumerate() {
                if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
                    drop(primary_lease.take());
                    drop(pool_read_opt.take());
                    self.queue.wake();
                    bail!("MDIT_CANCELLED: cancelled before shot {}", shot.shot_index);
                }

                let shot_start_overall =
                    ((i as f64) / ((shot_count as f64) + 0.08)).clamp(0.0, 0.96);
                emit(
                    "progress",
                    json!({
                        "request_id": request_id,
                        "stage": "started",
                        "step": 0,
                        "total_steps": 0,
                        "step_ms": 0.0,
                        "progress": shot_start_overall,
                        "shot_index": i,
                        "shot_count": shot_count,
                        "shot_progress": 0.0,
                        "batch_index": i,
                        "batch_count": shot_count,
                        "batch_size": 1,
                    }),
                );

                let req_id_c = request_id.clone();
                let mut shot_params_c = shot.params.clone();
                if plan.continue_shots {
                    if let Some(ref prev_url) = prev_last_frame_url {
                        if let Some(obj) = shot_params_c.as_object_mut() {
                            let has_explicit = obj
                                .get("first_frame")
                                .and_then(|v| v.as_str())
                                .map(|s| !s.trim().is_empty())
                                .unwrap_or(false);
                            if !has_explicit {
                                obj.insert("first_frame".into(), json!(prev_url));
                            }
                        }
                    }
                }
                let gen_ctx = GenerateContext {
                    output_dir: self.output_dir.clone(),
                    allow_local_image_paths: false,
                    batch_seeds: Vec::new(),
                };
                let cancel_c = Arc::clone(&cancel);
                let loaded_c = Arc::clone(&loaded);
                let emit_c = Arc::clone(&emit);
                let emit_mapped: Arc<dyn Fn(&str, Value) + Send + Sync> =
                    Arc::new(move |ev, mut v| {
                        if ev == "progress" {
                            if let Some(obj) = v.as_object_mut() {
                                let sub = obj
                                    .get("progress")
                                    .and_then(|p| p.as_f64())
                                    .unwrap_or(0.0)
                                    .clamp(0.0, 1.0);
                                let overall = ((i as f64) + sub) / ((shot_count as f64) + 0.08);
                                obj.insert("progress".into(), json!(overall.clamp(0.0, 0.96)));
                                obj.insert("shot_index".into(), json!(i));
                                obj.insert("shot_count".into(), json!(shot_count));
                                obj.insert("shot_progress".into(), json!(sub));
                                obj.insert("batch_index".into(), json!(i));
                                obj.insert("batch_count".into(), json!(shot_count));
                                obj.insert("batch_size".into(), json!(1));
                            }
                            emit_c(ev, v);
                        } else if ev == "started" && i == 0 {
                            emit_c(ev, v);
                        }
                    });

                let gen_out_res = tokio::task::spawn_blocking(move || {
                    loaded_c.generate(&req_id_c, &shot_params_c, &gen_ctx, cancel_c, emit_mapped)
                })
                .await?;

                let gen_out = match gen_out_res {
                    Ok(o) => o,
                    Err(e) => {
                        drop(primary_lease.take());
                        drop(pool_read_opt.take());
                        self.queue.wake();
                        return Err(e);
                    }
                };

                if plan.continue_shots {
                    if let Some(vid) = gen_out.videos.first() {
                        let w = gen_out.width as u32;
                        let h = gen_out.height as u32;
                        if vid.frames > 0 {
                            let frame_bytes = (w as usize) * (h as usize) * 3;
                            let last_off = ((vid.frames - 1) as usize) * frame_bytes;
                            if last_off + frame_bytes <= vid.rgb_u8.len() {
                                prev_last_frame_url = Some(
                                    crate::image_input::encode_rgb8_to_data_url(
                                        &vid.rgb_u8[last_off..last_off + frame_bytes],
                                        w,
                                        h,
                                    )?,
                                );
                            }
                        }
                    }
                }

                // Release GPU immediately after the final shot finishes GPU inference
                // (before final shot video encoding & ffmpeg stitching!).
                if i + 1 == shot_count {
                    drop(primary_lease.take());
                    drop(pool_read_opt.take());
                    self.queue.wake();
                }

                encode_tasks.spawn(encode_and_save_shot(i, shot.shot_index, gen_out));
            }
            drop(primary_lease.take());
            drop(pool_read_opt.take());
            self.queue.wake();

            while let Some(res) = encode_tasks.join_next().await {
                completed_shots.push(res??);
            }
        } else {
            // Non-chained multi-shot storyboard on multi-GPU pool: fan out shots across
            // primary lease + opportunistic idle peer leases (yield peer leases whenever
            // another user task enters the queue).
            let next_idx = Arc::new(AtomicUsize::new(0));
            let shot_progress = Arc::new(StdMutex::new(vec![0.0f64; shot_count]));
            let worker_abort = Arc::new(AtomicBool::new(false));
            let shots_arc = Arc::new(plan.shots.clone());
            let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<(usize, usize, GeneratedOutput)>();

            let mut gpu_tasks: tokio::task::JoinSet<Result<()>> = tokio::task::JoinSet::new();
            let extra_workers = pool.concurrency().saturating_sub(1).min(shot_count.saturating_sub(1));

            // Primary GPU worker (holds primary lease until all shots are claimed).
            {
                let st = Arc::clone(self);
                let next_idx = Arc::clone(&next_idx);
                let shot_progress = Arc::clone(&shot_progress);
                let shots = Arc::clone(&shots_arc);
                let cancel = Arc::clone(&cancel);
                let worker_abort = Arc::clone(&worker_abort);
                let emit = Arc::clone(&emit);
                let req_id = request_id.clone();
                let raw_tx = raw_tx.clone();
                gpu_tasks.spawn(async move {
                    let _primary_lease = lease;
                    loop {
                        if cancel.load(Ordering::SeqCst)
                            || worker_abort.load(Ordering::SeqCst)
                            || st.shutting_down.load(Ordering::SeqCst)
                        {
                            break;
                        }
                        let i = next_idx.fetch_add(1, Ordering::SeqCst);
                        if i >= shot_count {
                            break;
                        }
                        let shot = &shots[i];
                        let shot_index = shot.shot_index;
                        let shot_params_c = shot.params.clone();
                        let gen_ctx = GenerateContext {
                            output_dir: st.output_dir.clone(),
                            allow_local_image_paths: false,
                            batch_seeds: Vec::new(),
                        };
                        let cancel_c = Arc::clone(&cancel);
                        let loaded_c = Arc::clone(&_primary_lease.recipe);
                        let emit_c = Arc::clone(&emit);
                        let prog_c = Arc::clone(&shot_progress);
                        let req_id_c = req_id.clone();
                        let emit_mapped: Arc<dyn Fn(&str, Value) + Send + Sync> =
                            Arc::new(move |ev, mut v| {
                                if ev == "progress" {
                                    if let Some(obj) = v.as_object_mut() {
                                        let sub = obj
                                            .get("progress")
                                            .and_then(|p| p.as_f64())
                                            .unwrap_or(0.0)
                                            .clamp(0.0, 1.0);
                                        let overall = if let Ok(mut vec) = prog_c.lock() {
                                            vec[i] = sub;
                                            vec.iter().sum::<f64>() / ((shot_count as f64) + 0.08)
                                        } else {
                                            ((i as f64) + sub) / ((shot_count as f64) + 0.08)
                                        };
                                        obj.insert("progress".into(), json!(overall.clamp(0.0, 0.96)));
                                        obj.insert("shot_index".into(), json!(i));
                                        obj.insert("shot_count".into(), json!(shot_count));
                                        obj.insert("shot_progress".into(), json!(sub));
                                        obj.insert("batch_index".into(), json!(i));
                                        obj.insert("batch_count".into(), json!(shot_count));
                                        obj.insert("batch_size".into(), json!(1));
                                    }
                                    emit_c(ev, v);
                                } else if ev == "started" && i == 0 {
                                    emit_c(ev, v);
                                }
                            });
                        let gen_out = tokio::task::spawn_blocking(move || {
                            loaded_c.generate(
                                &req_id_c,
                                &shot_params_c,
                                &gen_ctx,
                                cancel_c,
                                emit_mapped,
                            )
                        })
                        .await??;
                        let _ = raw_tx.send((i, shot_index, gen_out));
                    }
                    Ok(())
                });
            }

            // Opportunistic peer GPU workers (acquire 1-shot lease only when queue is idle).
            for _ in 0..extra_workers {
                let st = Arc::clone(self);
                let pool = Arc::clone(&pool);
                let next_idx = Arc::clone(&next_idx);
                let shot_progress = Arc::clone(&shot_progress);
                let shots = Arc::clone(&shots_arc);
                let cancel = Arc::clone(&cancel);
                let worker_abort = Arc::clone(&worker_abort);
                let emit = Arc::clone(&emit);
                let req_id = request_id.clone();
                let raw_tx = raw_tx.clone();
                gpu_tasks.spawn(async move {
                    loop {
                        if cancel.load(Ordering::SeqCst)
                            || worker_abort.load(Ordering::SeqCst)
                            || st.shutting_down.load(Ordering::SeqCst)
                            || next_idx.load(Ordering::SeqCst) >= shot_count
                            || st.queue.pending_len() > 0
                        {
                            break;
                        }
                        let Some(peer_lease) = pool.try_acquire_lease() else {
                            break;
                        };
                        let i = next_idx.fetch_add(1, Ordering::SeqCst);
                        if i >= shot_count {
                            drop(peer_lease);
                            st.queue.wake();
                            break;
                        }
                        let shot = &shots[i];
                        let shot_index = shot.shot_index;
                        let shot_params_c = shot.params.clone();
                        let gen_ctx = GenerateContext {
                            output_dir: st.output_dir.clone(),
                            allow_local_image_paths: false,
                            batch_seeds: Vec::new(),
                        };
                        let cancel_c = Arc::clone(&cancel);
                        let loaded_c = Arc::clone(&peer_lease.recipe);
                        let emit_c = Arc::clone(&emit);
                        let prog_c = Arc::clone(&shot_progress);
                        let req_id_c = req_id.clone();
                        let emit_mapped: Arc<dyn Fn(&str, Value) + Send + Sync> =
                            Arc::new(move |ev, mut v| {
                                if ev == "progress" {
                                    if let Some(obj) = v.as_object_mut() {
                                        let sub = obj
                                            .get("progress")
                                            .and_then(|p| p.as_f64())
                                            .unwrap_or(0.0)
                                            .clamp(0.0, 1.0);
                                        let overall = if let Ok(mut vec) = prog_c.lock() {
                                            vec[i] = sub;
                                            vec.iter().sum::<f64>() / ((shot_count as f64) + 0.08)
                                        } else {
                                            ((i as f64) + sub) / ((shot_count as f64) + 0.08)
                                        };
                                        obj.insert("progress".into(), json!(overall.clamp(0.0, 0.96)));
                                        obj.insert("shot_index".into(), json!(i));
                                        obj.insert("shot_count".into(), json!(shot_count));
                                        obj.insert("shot_progress".into(), json!(sub));
                                        obj.insert("batch_index".into(), json!(i));
                                        obj.insert("batch_count".into(), json!(shot_count));
                                        obj.insert("batch_size".into(), json!(1));
                                    }
                                    emit_c(ev, v);
                                }
                            });
                        let res = tokio::task::spawn_blocking(move || {
                            loaded_c.generate(
                                &req_id_c,
                                &shot_params_c,
                                &gen_ctx,
                                cancel_c,
                                emit_mapped,
                            )
                        })
                        .await;
                        drop(peer_lease);
                        st.queue.wake();
                        let gen_out = res??;
                        let _ = raw_tx.send((i, shot_index, gen_out));
                    }
                    Ok(())
                });
            }
            drop(raw_tx);

            let mut encode_tasks: tokio::task::JoinSet<Result<ShotCompleted>> =
                tokio::task::JoinSet::new();
            let mut first_gpu_err: Option<anyhow::Error> = None;

            // Pump completed raw shots into async CPU encoding while draining all GPU tasks.
            loop {
                tokio::select! {
                    Some((i, shot_index, gen_out)) = raw_rx.recv() => {
                        encode_tasks.spawn(encode_and_save_shot(i, shot_index, gen_out));
                    }
                    Some(joined) = gpu_tasks.join_next() => {
                        match joined {
                            Ok(Ok(())) => {}
                            Ok(Err(e)) => {
                                worker_abort.store(true, Ordering::SeqCst);
                                if first_gpu_err.is_none() {
                                    first_gpu_err = Some(e);
                                }
                            }
                            Err(e) => {
                                worker_abort.store(true, Ordering::SeqCst);
                                if first_gpu_err.is_none() {
                                    first_gpu_err = Some(anyhow::anyhow!("GPU worker failed: {e}"));
                                }
                            }
                        }
                        if gpu_tasks.is_empty() {
                            break;
                        }
                    }
                    else => break,
                }
            }
            while let Ok((i, shot_index, gen_out)) = raw_rx.try_recv() {
                encode_tasks.spawn(encode_and_save_shot(i, shot_index, gen_out));
            }
            // All GPU workers have exited; release pool_read and wake next queued task BEFORE encoding/stitching finishes!
            drop(pool_read);
            self.queue.wake();

            if let Some(err) = first_gpu_err {
                return Err(err);
            }
            while let Some(res) = encode_tasks.join_next().await {
                completed_shots.push(res??);
            }
        }

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before storyboard stitch");
        }

        completed_shots.sort_by_key(|s| s.idx);
        let mut shot_entries_json: Vec<Value> = Vec::with_capacity(shot_count);
        let mut stitch_specs: Vec<crate::video_encode::StitchShotSpec> =
            Vec::with_capacity(shot_count);
        let mut shot_seeds: Vec<u64> = Vec::with_capacity(shot_count);
        let mut total_width = 0i32;
        let mut total_height = 0i32;
        let mut fps_common = 24i32;
        let mut first_seed = 0u64;
        let mut first_poster_bytes: Option<Vec<u8>> = None;
        let mut first_thumb_bytes: Option<Bytes> = None;
        for (idx, sc) in completed_shots.into_iter().enumerate() {
            total_width = sc.width;
            total_height = sc.height;
            fps_common = sc.fps;
            if idx == 0 {
                first_seed = sc.seed;
                first_poster_bytes = sc.poster_bytes;
                first_thumb_bytes = sc.thumb_bytes;
            }
            shot_entries_json.push(sc.entry_json);
            stitch_specs.push(sc.stitch_spec);
            shot_seeds.push(sc.seed);
        }

        emit(
            "progress",
            json!({
                "request_id": request_id,
                "stage": "video_stitch",
                "step": shot_count,
                "total_steps": shot_count,
                "step_ms": 0.0,
                "shot_count": shot_count,
                "batch_index": shot_count.saturating_sub(1),
                "batch_count": shot_count,
                "batch_size": 1,
                "image_index": 0,
                "progress": 0.97,
            }),
        );

        // Update folder request.json with resolved per-shot seeds for exact reproduction
        if let Some(sb_arr) = req_params
            .get_mut("shots")
            .and_then(|v| v.as_array_mut())
        {
            for (idx, &seed_val) in shot_seeds.iter().enumerate() {
                if let Some(dst_shot) = sb_arr.get_mut(idx).and_then(|v| v.as_object_mut()) {
                    dst_shot.insert("seed".into(), json!(seed_val));
                }
            }
        }
        let _ = MditRequestFile {
            recipe: recipe_id.clone(),
            residency: residency.clone(),
            models: models_cfg.clone(),
            params: req_params.clone(),
        }
        .write_to_dir(&sb_dir);

        let t_stitch0 = Instant::now();
        let sb_dir_c = sb_dir.clone();
        let stitch_opts = crate::video_encode::StitchOptions {
            transition: plan.transition.clone(),
            transition_sec: plan.transition_sec,
            audio_loudnorm: plan.audio_loudnorm,
            fps: plan.fps.max(1) as u32,
            video_encode: plan.video_encode.clone(),
        };
        let est_final_dur =
            crate::video_encode::estimate_stitched_duration(&stitch_specs, &stitch_opts);
        let est_final_frames = (est_final_dur * (fps_common as f64)).round() as i32;
        let created_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut final_meta = serde_json::to_value(MditRequestFile {
            recipe: recipe_id.clone(),
            residency: residency.clone(),
            models: models_cfg.clone(),
            params: req_params,
        })?;
        if let Some(obj) = final_meta.as_object_mut() {
            obj.insert("width".into(), json!(total_width));
            obj.insert("height".into(), json!(total_height));
            obj.insert("frames".into(), json!(est_final_frames));
            obj.insert("fps".into(), json!(fps_common));
            obj.insert("duration_sec".into(), json!(est_final_dur));
            obj.insert("audio_sample_rate".into(), json!(32000));
            obj.insert("audio_channels".into(), json!(2));
            obj.insert("created_at_ms".into(), json!(created_ms));
            obj.insert(
                "batch".into(),
                json!({
                    "id": sb_batch_id,
                    "index": 0,
                    "size": total_items,
                    "batch_index": 0,
                    "batch_count": shot_count,
                }),
            );
            obj.insert(
                "storyboard".into(),
                json!({
                    "role": "final",
                    "shot_count": shot_count,
                    "folder": folder_name,
                    "transition": plan.transition,
                    "transition_sec": plan.transition_sec,
                    "audio_loudnorm": plan.audio_loudnorm,
                    "scripts": ["stitch.sh", "stitch.ps1"],
                }),
            );
        }

        let final_name = format!("final.{vid_ext}");
        let final_name_c = final_name.clone();
        let final_meta_c = final_meta.clone();
        let (final_dest, final_dur) = tokio::task::spawn_blocking(move || {
            crate::video_encode::stitch_storyboard_folder(
                &sb_dir_c,
                &stitch_specs,
                &final_name_c,
                &stitch_opts,
                Some(&final_meta_c),
            )
        })
        .await??;
        let stitch_ms = t_stitch0.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total0.elapsed().as_secs_f64() * 1000.0;

        let rel_final = format!("{folder_name}/{final_name}");
        if let Some(ref pbytes) = first_poster_bytes {
            write_sidecar_atomic(&poster_path_for(&final_dest), pbytes);
        }
        if let Some(ref tbytes) = first_thumb_bytes {
            write_sidecar_atomic(&thumb_path_for(&final_dest), tbytes);
        }

        let final_frames = (final_dur * (fps_common as f64)).round() as i32;
        let final_timings = json!({
            "shot_count": shot_count,
            "video_stitch_ms": stitch_ms,
            "total_ms": total_ms,
        });

        let final_md = fs::metadata(&final_dest)?;
        let final_bytes = final_md.len() as usize;
        let final_mtime_ms = final_md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(created_ms);
        if let Some(tb) = first_thumb_bytes {
            self.put_cached_thumb(
                ThumbCacheKey {
                    filename: rel_final.clone(),
                    mtime_ms: final_mtime_ms,
                    size_bytes: final_md.len(),
                    size: DEFAULT_THUMB_SIZE,
                },
                tb,
            );
        }

        let enc_final = encode_url_segment(&rel_final);
        let final_entry = json!({
            "width": total_width,
            "height": total_height,
            "seed": first_seed,
            "mime_type": vid_mime,
            "image_bytes": final_bytes,
            "frames": final_frames,
            "fps": fps_common,
            "duration_sec": final_dur,
            "batch_id": sb_batch_id,
            "batch_index": 0,
            "image_index": 0,
            "saved_path": final_dest.display().to_string(),
            "filename": rel_final,
            "url": format!("/v1/outputs/{enc_final}"),
            "thumb_url": format!("/v1/outputs/{enc_final}?thumb={DEFAULT_THUMB_SIZE}&v={final_mtime_ms}"),
            "poster_url": format!("/v1/outputs/{enc_final}?poster=1&v={final_mtime_ms}"),
        });

        let mut all_entries = Vec::with_capacity(total_items);
        all_entries.push(final_entry);
        all_entries.extend(shot_entries_json);

        self.broadcast_outputs_changed();
        emit(
            "batch_completed",
            json!({
                "request_id": request_id,
                "batch_index": shot_count,
                "batch_count": shot_count,
                "batch_size": 1,
                "batch_id": sb_batch_id,
                "filenames": [rel_final],
                "first_filename": rel_final,
            }),
        );

        let result = json!({
            "request_id": request_id,
            "recipe": recipe_id,
            "width": total_width,
            "height": total_height,
            "seed": first_seed,
            "mime_type": vid_mime,
            "image_bytes": final_bytes,
            "frames": final_frames,
            "fps": fps_common,
            "duration_sec": final_dur,
            "timings": final_timings,
            "saved_path": final_dest.display().to_string(),
            "filename": rel_final,
            "url": format!("/v1/outputs/{enc_final}"),
            "thumb_url": format!("/v1/outputs/{enc_final}?thumb={DEFAULT_THUMB_SIZE}&v={final_mtime_ms}"),
            "poster_url": format!("/v1/outputs/{enc_final}?poster=1&v={final_mtime_ms}"),
            "batch_count": shot_count,
            "batch_size": 1,
            "total_images": total_items,
            "images": all_entries,
        });
        Ok(result)
    }

    async fn execute_queued_task(
        self: Arc<Self>,
        task: Arc<QueueTask>,
        pool_read: OwnedRwLockReadGuard<Option<Arc<LoadedPool>>>,
        pool: Arc<LoadedPool>,
        lease: WorkerLease,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<Value> {
        let request_id = task.request_id.clone();
        let cancel = Arc::clone(&task.cancel);
        let payload = task.payload.clone();
        let batch_count = payload.batch_count.max(1);
        let batch_size = payload.batch_size.max(1);
        let is_multi_image = batch_count > 1 || batch_size > 1;
        let total_planned_images = (batch_count as usize) * (batch_size as usize);
        let shared_batch_id: Option<String> = if is_multi_image {
            Some(request_id.clone())
        } else {
            None
        };

        emit(
            "accepted",
            json!({
                "request_id": request_id,
                "recipe": payload.recipe,
                "batch_count": batch_count,
                "batch_size": batch_size,
                "worker_label": lease.label,
            }),
        );

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            drop(lease);
            drop(pool_read);
            self.queue.wake();
            bail!("MDIT_CANCELLED: cancelled before GPU execution");
        }

        let loaded = Arc::clone(&lease.recipe);
        if loaded.id() != payload.recipe {
            drop(lease);
            drop(pool_read);
            self.queue.wake();
            bail!(
                "Loaded recipe is '{}', but request requires '{}'. Switch recipe first.",
                loaded.id(),
                payload.recipe
            );
        }

        if let Err(e) = loaded.validate_params(&payload.params) {
            drop(lease);
            drop(pool_read);
            self.queue.wake();
            return Err(e);
        }

        // Reclaim any cached standalone prompt-assist LLM weights on the target device(s)
        // before starting generation so diffusion/VAE have full VRAM headroom.
        for &dev_id in &lease.devices {
            self.clear_cached_llm(Some(dev_id));
        }

        // Native multi-shot storyboard + folder packaging + ffmpeg stitching
        if let Some(plan) = loaded.storyboard_plan(&payload.params)? {
            return self
                .execute_storyboard(
                    request_id,
                    payload.save_name,
                    pool_read,
                    pool,
                    lease,
                    plan,
                    cancel,
                    emit,
                )
                .await;
        }

        let models_cfg = loaded.models_json();
        let residency = loaded.residency().to_string();
        let recipe_id = loaded.id().to_string();

        // Every generation (bs=1 image, multi-image batch, or single-shot video) gets its own
        // dedicated folder under output_dir, keeping media, sidecars, and ratings.json together.
        let output_folder: Option<(String, PathBuf)> =
            if let (Some(ref save_name), Some(ref out_dir)) = (&payload.save_name, &self.output_dir)
            {
                let run_ts = Local::now().format("%Y%m%d_%H%M%S").to_string();
                let short_id = &request_id[..request_id.len().min(4)];
                let prefix = recipe_id.replace('/', "_");
                let folder_name = build_output_folder_name(
                    Some(save_name.as_str()),
                    &prefix,
                    &run_ts,
                    short_id,
                    "output",
                );
                let run_dir =
                    safe_output_path(out_dir, &folder_name).map_err(|e| anyhow::anyhow!(e))?;
                Some((folder_name, run_dir))
            } else {
                None
            };

        let request_json_written = Arc::new(AtomicBool::new(false));
        let all_batch_seeds: Arc<Vec<Vec<u64>>> = Arc::new(
            (0..batch_count)
                .map(|_| {
                    if is_multi_image {
                        let mut rng = rand::rng();
                        (0..batch_size)
                            .map(|_| rng.next_u64() & 0x7FFF_FFFF_FFFF_FFFF)
                            .collect()
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
        );

        struct BatchEncoded {
            batch_idx: u32,
            timings: Value,
            entries: Vec<Value>,
            first_summary: Option<(
                i32,
                i32,
                u64,
                &'static str,
                usize,
                Option<String>,
                Option<String>,
                Option<u64>,
                Option<Vec<u8>>,
            )>,
        }

        let encode_batch = {
            let st_enc = Arc::clone(&self);
            let req_id_enc = request_id.clone();
            let recipe_enc = recipe_id.clone();
            let residency_enc = residency.clone();
            let models_enc = models_cfg.clone();
            let batch_id_enc = shared_batch_id.clone();
            let folder_enc = output_folder.clone();
            let req_json_written = Arc::clone(&request_json_written);
            let cancel_enc = Arc::clone(&cancel);
            let emit_enc = Arc::clone(&emit);
            let return_base64 = payload.return_base64;
            let will_save = payload.save_name.is_some() && self.output_dir.is_some();
            move |batch_idx: u32, gen_out: GeneratedOutput| {
                let st = Arc::clone(&st_enc);
                let request_id = req_id_enc.clone();
                let recipe_id = recipe_enc.clone();
                let residency = residency_enc.clone();
                let models_cfg = models_enc.clone();
                let batch_id = batch_id_enc.clone();
                let output_folder = folder_enc.clone();
                let request_json_written = Arc::clone(&req_json_written);
                let cancel = Arc::clone(&cancel_enc);
                let emit = Arc::clone(&emit_enc);
                async move {
                    if cancel.load(Ordering::SeqCst) || st.shutting_down.load(Ordering::SeqCst) {
                        bail!("MDIT_CANCELLED: cancelled before image encode");
                    }
                    let _enc_permit = st
                        .encode_sem
                        .acquire()
                        .await
                        .map_err(|_| anyhow::anyhow!("Encode semaphore closed"))?;

                    emit(
                        "progress",
                        json!({
                            "request_id": request_id,
                            "stage": "image_encode",
                            "step": 0,
                            "total_steps": gen_out.images.len() + gen_out.videos.len(),
                            "step_ms": 0.0,
                            "batch_index": batch_idx,
                            "batch_count": batch_count,
                            "batch_size": batch_size,
                            "batch_progress": 0.99,
                            "image_index": 0,
                            "progress": ((batch_idx as f64) + 0.99) / (batch_count as f64),
                        }),
                    );

                    let created_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);

                    let t_enc0 = Instant::now();
                    let fmt = gen_out.image_format.clone();
                    let png_comp = gen_out.png_compress;
                    let jpg_q = gen_out.jpeg_quality;
                    let width_u32 = gen_out.width as u32;
                    let height_u32 = gen_out.height as u32;
                    let base_params = gen_out.resolved_params.clone();
                    let batch_timings = gen_out.timings.clone();
                    let recipe_id_c = recipe_id.clone();
                    let residency_c = residency.clone();
                    let models_cfg_c = models_cfg.clone();
                    let batch_id_c = batch_id.clone();
                    let images_raw = gen_out.images;
                    let videos_raw = gen_out.videos;
                    let is_video_output = !videos_raw.is_empty();

                    let encoded_items = tokio::task::spawn_blocking(move || {
                        let mut out = Vec::with_capacity(images_raw.len() + videos_raw.len());
                        for (img_idx, img) in images_raw.into_iter().enumerate() {
                            let global_idx =
                                (batch_idx as usize) * (batch_size as usize) + img_idx;
                            let mut per_params = base_params.clone();
                            if let Some(obj) = per_params.as_object_mut() {
                                obj.insert("seed".into(), json!(img.seed));
                            }
                            let req_record = MditRequestFile {
                                recipe: recipe_id_c.clone(),
                                residency: residency_c.clone(),
                                models: models_cfg_c.clone(),
                                params: per_params,
                            };
                            let mut embed_meta = serde_json::to_value(&req_record)?;
                            if let Some(obj) = embed_meta.as_object_mut() {
                                obj.insert("timings".into(), batch_timings.clone());
                                obj.insert("created_at_ms".into(), json!(created_ms));
                                if let Some(ref bid) = batch_id_c {
                                    obj.insert(
                                        "batch".into(),
                                        json!({
                                            "id": bid,
                                            "index": global_idx,
                                            "size": total_planned_images,
                                            "batch_index": batch_idx,
                                            "batch_count": batch_count,
                                        }),
                                    );
                                }
                            }
                            let (bytes, mime) = encode_image_bytes(
                                &img.rgb_u8,
                                width_u32,
                                height_u32,
                                &fmt,
                                png_comp,
                                jpg_q,
                                Some(&embed_meta),
                            )?;
                            let thumb = if will_save {
                                encode_square_thumbnail_from_rgb(
                                    img.rgb_u8,
                                    width_u32,
                                    height_u32,
                                    DEFAULT_THUMB_SIZE,
                                )
                                .ok()
                                .map(Bytes::from)
                            } else {
                                None
                            };
                            out.push((
                                img_idx,
                                img.seed,
                                bytes,
                                mime,
                                thumb,
                                None::<Vec<u8>>,
                                embed_meta,
                            ));
                        }
                        for (vid_idx, vid) in videos_raw.into_iter().enumerate() {
                            let global_idx =
                                (batch_idx as usize) * (batch_size as usize) + vid_idx;
                            let mut per_params = base_params.clone();
                            if let Some(obj) = per_params.as_object_mut() {
                                obj.insert("seed".into(), json!(vid.seed));
                            }
                            let duration_sec = (vid.frames as f64) / (vid.fps.max(1) as f64);
                            let req_record = MditRequestFile {
                                recipe: recipe_id_c.clone(),
                                residency: residency_c.clone(),
                                models: models_cfg_c.clone(),
                                params: per_params,
                            };
                            let mut embed_meta = serde_json::to_value(&req_record)?;
                            if let Some(obj) = embed_meta.as_object_mut() {
                                obj.insert("width".into(), json!(width_u32));
                                obj.insert("height".into(), json!(height_u32));
                                obj.insert("frames".into(), json!(vid.frames));
                                obj.insert("fps".into(), json!(vid.fps));
                                obj.insert("duration_sec".into(), json!(duration_sec));
                                obj.insert("audio_sample_rate".into(), json!(vid.audio_sample_rate));
                                obj.insert("audio_channels".into(), json!(vid.audio_channels));
                                obj.insert("timings".into(), batch_timings.clone());
                                obj.insert("created_at_ms".into(), json!(created_ms));
                                if let Some(ref bid) = batch_id_c {
                                    obj.insert(
                                        "batch".into(),
                                        json!({
                                            "id": bid,
                                            "index": global_idx,
                                            "size": total_planned_images,
                                            "batch_index": batch_idx,
                                            "batch_count": batch_count,
                                        }),
                                    );
                                }
                            }
                            let src_fps = vid.fps.max(1);
                            let out_fps =
                                if vid.output_fps > 0 { vid.output_fps } else { src_fps };
                            let vid_mime = vid.video_encode.mime_type();
                            let video_bytes = crate::video_encode::encode_video_bytes(
                                &vid.rgb_u8,
                                width_u32,
                                height_u32,
                                vid.frames as u32,
                                src_fps as u32,
                                out_fps as u32,
                                &vid.audio_pcm_f32,
                                vid.audio_sample_rate as u32,
                                vid.audio_channels as u32,
                                &vid.video_encode,
                                Some(&embed_meta),
                            )?;
                            let frame0_len = (width_u32 as usize) * (height_u32 as usize) * 3;
                            let (poster_jpg, thumb) =
                                if will_save && vid.rgb_u8.len() >= frame0_len {
                                    let frame0 = &vid.rgb_u8[..frame0_len];
                                    let poster = encode_image_bytes(
                                        frame0, width_u32, height_u32, "jpeg", 1, 88, None,
                                    )
                                    .ok()
                                    .map(|(b, _)| b);
                                    let th = encode_square_thumbnail_from_rgb(
                                        frame0.to_vec(),
                                        width_u32,
                                        height_u32,
                                        DEFAULT_THUMB_SIZE,
                                    )
                                    .ok()
                                    .map(Bytes::from);
                                    (poster, th)
                                } else {
                                    (None, None)
                                };
                            out.push((
                                vid_idx,
                                vid.seed,
                                video_bytes,
                                vid_mime,
                                thumb,
                                poster_jpg,
                                embed_meta,
                            ));
                        }
                        Ok::<_, anyhow::Error>(out)
                    })
                    .await??;
                    let encode_img_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;

                    let mut timings = gen_out.timings;
                    if let Some(obj) = timings.as_object_mut() {
                        obj.insert("image_encode_ms".into(), json!(encode_img_ms));
                    }

                    let ext = if is_video_output {
                        if encoded_items
                            .first()
                            .map(|it| it.3 == "video/x-matroska")
                            .unwrap_or(false)
                        {
                            "mkv"
                        } else {
                            "mp4"
                        }
                    } else if gen_out.image_format == "jpeg" {
                        "jpg"
                    } else {
                        gen_out.image_format.as_str()
                    };

                    let mut batch_saved_filenames: Vec<String> =
                        Vec::with_capacity(encoded_items.len());
                    let mut entries: Vec<Value> = Vec::with_capacity(encoded_items.len());
                    let mut first_summary = None;

                    for (
                        img_idx,
                        img_seed,
                        img_bytes,
                        mime_type,
                        prebuilt_thumb,
                        poster_jpg,
                        mut embed_meta,
                    ) in encoded_items
                    {
                        let mut saved_path: Option<String> = None;
                        let mut saved_filename: Option<String> = None;
                        let mut saved_mtime_ms: Option<u64> = None;

                        if let Some((ref folder_name, ref run_dir)) = output_folder {
                            fs::create_dir_all(run_dir)?;
                            if !request_json_written.swap(true, Ordering::SeqCst) {
                                let mut req_params = gen_out.resolved_params.clone();
                                if !is_multi_image {
                                    if let Some(obj) = req_params.as_object_mut() {
                                        obj.insert("seed".into(), json!(img_seed));
                                    }
                                }
                                let _ = MditRequestFile {
                                    recipe: recipe_id.clone(),
                                    residency: residency.clone(),
                                    models: models_cfg.clone(),
                                    params: req_params,
                                }
                                .write_to_dir(run_dir);
                            }
                            let leaf_name = if is_video_output {
                                format!(
                                    "shot_{:02}.{ext}",
                                    (batch_idx as usize) * (batch_size as usize) + img_idx + 1
                                )
                            } else {
                                format!("img_{:02}_{:02}.{ext}", batch_idx + 1, img_idx + 1)
                            };
                            let dest = safe_output_path(run_dir, &leaf_name)
                                .map_err(|e| anyhow::anyhow!(e))?;
                            let fname = format!("{folder_name}/{}", file_basename(&dest));
                            fs::write(&dest, &img_bytes)?;

                            if let Ok(md) = fs::metadata(&dest) {
                                let mtime_ms = md
                                    .modified()
                                    .ok()
                                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                    .map(|d| d.as_millis() as u64)
                                    .unwrap_or(0);
                                saved_mtime_ms = Some(mtime_ms);
                                if let Some(ref thumb_bytes) = prebuilt_thumb {
                                    if is_video_output {
                                        write_sidecar_atomic(&thumb_path_for(&dest), thumb_bytes);
                                    }
                                    st.put_cached_thumb(
                                        ThumbCacheKey {
                                            filename: fname.clone(),
                                            mtime_ms,
                                            size_bytes: md.len(),
                                            size: DEFAULT_THUMB_SIZE,
                                        },
                                        thumb_bytes.clone(),
                                    );
                                }
                            }

                            if let Some(ref pbytes) = poster_jpg {
                                write_sidecar_atomic(&poster_path_for(&dest), pbytes);
                            }

                            // PNG, JPEG, and MP4 carry self-contained embedded metadata; keep sidecar only for WebP.
                            if gen_out.image_format == "webp" && !is_video_output {
                                if let Some(obj) = embed_meta.as_object_mut() {
                                    obj.insert("timings".into(), timings.clone());
                                }
                                fs::write(
                                    meta_path_for(&dest),
                                    serde_json::to_string_pretty(&embed_meta)?,
                                )?;
                            }

                            saved_path = Some(dest.display().to_string());
                            saved_filename = Some(fname.clone());
                            batch_saved_filenames.push(fname);
                        }

                        let mut entry = serde_json::Map::new();
                        entry.insert("width".into(), json!(gen_out.width));
                        entry.insert("height".into(), json!(gen_out.height));
                        entry.insert("seed".into(), json!(img_seed));
                        entry.insert("mime_type".into(), json!(mime_type));
                        entry.insert("image_bytes".into(), json!(img_bytes.len()));
                        if is_video_output {
                            if let Some(f) = embed_meta.get("frames") {
                                entry.insert("frames".into(), f.clone());
                            }
                            if let Some(r) = embed_meta.get("fps") {
                                entry.insert("fps".into(), r.clone());
                            }
                            if let Some(d) = embed_meta.get("duration_sec") {
                                entry.insert("duration_sec".into(), d.clone());
                            }
                        }
                        entry.insert("batch_index".into(), json!(batch_idx));
                        entry.insert(
                            "image_index".into(),
                            json!((batch_idx as usize) * (batch_size as usize) + img_idx),
                        );
                        if let Some(ref bid) = batch_id {
                            entry.insert("batch_id".into(), json!(bid));
                        }
                        if let (Some(ref sp), Some(ref sf)) = (&saved_path, &saved_filename) {
                            let encoded = encode_url_segment(sf);
                            entry.insert("saved_path".into(), json!(sp));
                            entry.insert("filename".into(), json!(sf));
                            entry.insert("url".into(), json!(format!("/v1/outputs/{encoded}")));
                            if let Some(mtime_ms) = saved_mtime_ms {
                                entry.insert(
                                    "thumb_url".into(),
                                    json!(format!(
                                        "/v1/outputs/{encoded}?thumb={DEFAULT_THUMB_SIZE}&v={mtime_ms}"
                                    )),
                                );
                                if is_video_output {
                                    entry.insert(
                                        "poster_url".into(),
                                        json!(format!(
                                            "/v1/outputs/{encoded}?poster=1&v={mtime_ms}"
                                        )),
                                    );
                                }
                            }
                        }
                        if return_base64 && !is_multi_image && !is_video_output {
                            let b64 =
                                base64::engine::general_purpose::STANDARD.encode(&img_bytes);
                            entry.insert("image_base64".into(), json!(b64));
                        }
                        entries.push(Value::Object(entry));

                        if first_summary.is_none() {
                            first_summary = Some((
                                gen_out.width,
                                gen_out.height,
                                img_seed,
                                mime_type,
                                img_bytes.len(),
                                saved_path,
                                saved_filename,
                                saved_mtime_ms,
                                if return_base64 && !is_multi_image && !is_video_output {
                                    Some(img_bytes)
                                } else {
                                    None
                                },
                            ));
                        }
                    }

                    if !batch_saved_filenames.is_empty() {
                        st.broadcast_outputs_changed();
                        emit(
                            "batch_completed",
                            json!({
                                "request_id": request_id,
                                "batch_index": batch_idx,
                                "batch_count": batch_count,
                                "batch_size": batch_size,
                                "batch_id": batch_id,
                                "filenames": batch_saved_filenames,
                                "first_filename": batch_saved_filenames.first(),
                            }),
                        );
                    }

                    Ok::<_, anyhow::Error>(BatchEncoded {
                        batch_idx,
                        timings,
                        entries,
                        first_summary,
                    })
                }
            }
        };

        let next_batch = Arc::new(AtomicUsize::new(0));
        let batch_progress = Arc::new(StdMutex::new(vec![0.0f64; batch_count as usize]));
        let worker_abort = Arc::new(AtomicBool::new(false));
        let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<(u32, GeneratedOutput)>();
        let mut gpu_tasks: tokio::task::JoinSet<Result<()>> = tokio::task::JoinSet::new();

        // Primary GPU worker holds `lease` until all batches of this task are claimed.
        {
            let st = Arc::clone(&self);
            let next_batch = Arc::clone(&next_batch);
            let batch_progress = Arc::clone(&batch_progress);
            let all_seeds = Arc::clone(&all_batch_seeds);
            let cancel = Arc::clone(&cancel);
            let worker_abort = Arc::clone(&worker_abort);
            let emit = Arc::clone(&emit);
            let req_id = request_id.clone();
            let params_shared = payload.params.clone();
            let raw_tx = raw_tx.clone();
            gpu_tasks.spawn(async move {
                let primary_lease = lease;
                loop {
                    if cancel.load(Ordering::SeqCst)
                        || worker_abort.load(Ordering::SeqCst)
                        || st.shutting_down.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    let idx_usize = next_batch.fetch_add(1, Ordering::SeqCst);
                    if idx_usize >= batch_count as usize {
                        break;
                    }
                    let batch_idx = idx_usize as u32;
                    let req_id_c = req_id.clone();
                    let params_c = params_shared.clone();
                    let gen_ctx = GenerateContext {
                        output_dir: st.output_dir.clone(),
                        allow_local_image_paths: false,
                        batch_seeds: all_seeds[idx_usize].clone(),
                    };
                    let cancel_c = Arc::clone(&cancel);
                    let emit_outer = Arc::clone(&emit);
                    let prog_c = Arc::clone(&batch_progress);
                    let emit_batch: Arc<dyn Fn(&str, Value) + Send + Sync> =
                        Arc::new(move |ev_name, mut payload| {
                            if let Some(obj) = payload.as_object_mut() {
                                obj.insert("batch_index".into(), json!(batch_idx));
                                obj.insert("batch_count".into(), json!(batch_count));
                                if !obj.contains_key("batch_size") {
                                    obj.insert("batch_size".into(), json!(batch_size));
                                }
                                if ev_name == "progress" {
                                    let local_p = obj
                                        .get("progress")
                                        .and_then(|v| v.as_f64())
                                        .unwrap_or(0.0)
                                        .clamp(0.0, 1.0);
                                    let overall = if let Ok(mut vec) = prog_c.lock() {
                                        vec[idx_usize] = local_p * 0.98;
                                        vec.iter().sum::<f64>() / (batch_count as f64)
                                    } else {
                                        ((batch_idx as f64) + local_p * 0.98) / (batch_count as f64)
                                    };
                                    obj.insert("batch_progress".into(), json!(local_p));
                                    obj.insert("progress".into(), json!(overall));
                                }
                            }
                            emit_outer(ev_name, payload);
                        });
                    let loaded_c = Arc::clone(&primary_lease.recipe);
                    let gen_out = tokio::task::spawn_blocking(move || {
                        loaded_c.generate(&req_id_c, &params_c, &gen_ctx, cancel_c, emit_batch)
                    })
                    .await??;
                    let _ = raw_tx.send((batch_idx, gen_out));
                }
                drop(primary_lease);
                Ok(())
            });
        }

        // Opportunistic peer GPU workers for `batch_count > 1` when idle GPUs/PP slots exist
        // and no newer user task is waiting in the queue.
        let extra_workers = if batch_count > 1 && pool.concurrency() > 1 {
            (pool.concurrency() - 1).min((batch_count as usize) - 1)
        } else {
            0
        };
        for _ in 0..extra_workers {
            let st = Arc::clone(&self);
            let pool = Arc::clone(&pool);
            let next_batch = Arc::clone(&next_batch);
            let batch_progress = Arc::clone(&batch_progress);
            let all_seeds = Arc::clone(&all_batch_seeds);
            let cancel = Arc::clone(&cancel);
            let worker_abort = Arc::clone(&worker_abort);
            let emit = Arc::clone(&emit);
            let req_id = request_id.clone();
            let params_shared = payload.params.clone();
            let raw_tx = raw_tx.clone();
            gpu_tasks.spawn(async move {
                loop {
                    if cancel.load(Ordering::SeqCst)
                        || worker_abort.load(Ordering::SeqCst)
                        || st.shutting_down.load(Ordering::SeqCst)
                        || next_batch.load(Ordering::SeqCst) >= batch_count as usize
                        || st.queue.pending_len() > 0
                    {
                        break;
                    }
                    let Some(peer_lease) = pool.try_acquire_lease() else {
                        break;
                    };
                    let idx_usize = next_batch.fetch_add(1, Ordering::SeqCst);
                    if idx_usize >= batch_count as usize {
                        drop(peer_lease);
                        st.queue.wake();
                        break;
                    }
                    for &dev_id in &peer_lease.devices {
                        st.clear_cached_llm(Some(dev_id));
                    }
                    let batch_idx = idx_usize as u32;
                    let req_id_c = req_id.clone();
                    let params_c = params_shared.clone();
                    let gen_ctx = GenerateContext {
                        output_dir: st.output_dir.clone(),
                        allow_local_image_paths: false,
                        batch_seeds: all_seeds[idx_usize].clone(),
                    };
                    let cancel_c = Arc::clone(&cancel);
                    let emit_outer = Arc::clone(&emit);
                    let prog_c = Arc::clone(&batch_progress);
                    let emit_batch: Arc<dyn Fn(&str, Value) + Send + Sync> =
                        Arc::new(move |ev_name, mut payload| {
                            if let Some(obj) = payload.as_object_mut() {
                                obj.insert("batch_index".into(), json!(batch_idx));
                                obj.insert("batch_count".into(), json!(batch_count));
                                if !obj.contains_key("batch_size") {
                                    obj.insert("batch_size".into(), json!(batch_size));
                                }
                                if ev_name == "progress" {
                                    let local_p = obj
                                        .get("progress")
                                        .and_then(|v| v.as_f64())
                                        .unwrap_or(0.0)
                                        .clamp(0.0, 1.0);
                                    let overall = if let Ok(mut vec) = prog_c.lock() {
                                        vec[idx_usize] = local_p * 0.98;
                                        vec.iter().sum::<f64>() / (batch_count as f64)
                                    } else {
                                        ((batch_idx as f64) + local_p * 0.98) / (batch_count as f64)
                                    };
                                    obj.insert("batch_progress".into(), json!(local_p));
                                    obj.insert("progress".into(), json!(overall));
                                }
                            }
                            emit_outer(ev_name, payload);
                        });
                    let loaded_c = Arc::clone(&peer_lease.recipe);
                    let res = tokio::task::spawn_blocking(move || {
                        loaded_c.generate(&req_id_c, &params_c, &gen_ctx, cancel_c, emit_batch)
                    })
                    .await;
                    drop(peer_lease);
                    st.queue.wake();
                    let gen_out = res??;
                    let _ = raw_tx.send((batch_idx, gen_out));
                }
                Ok(())
            });
        }
        drop(raw_tx);

        let mut encode_tasks: tokio::task::JoinSet<Result<BatchEncoded>> =
            tokio::task::JoinSet::new();
        let mut first_gpu_err: Option<anyhow::Error> = None;

        // Overlap CPU image/video encoding with remaining GPU batches while
        // guaranteeing EVERY GPU task exits before `pool_read` is dropped.
        loop {
            tokio::select! {
                Some((batch_idx, gen_out)) = raw_rx.recv() => {
                    encode_tasks.spawn(encode_batch(batch_idx, gen_out));
                }
                Some(joined) = gpu_tasks.join_next() => {
                    match joined {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            worker_abort.store(true, Ordering::SeqCst);
                            if first_gpu_err.is_none() {
                                first_gpu_err = Some(e);
                            }
                        }
                        Err(e) => {
                            worker_abort.store(true, Ordering::SeqCst);
                            if first_gpu_err.is_none() {
                                first_gpu_err = Some(anyhow::anyhow!("GPU worker failed: {e}"));
                            }
                        }
                    }
                    if gpu_tasks.is_empty() {
                        break;
                    }
                }
                else => break,
            }
        }
        while let Ok((batch_idx, gen_out)) = raw_rx.try_recv() {
            encode_tasks.spawn(encode_batch(batch_idx, gen_out));
        }

        // Release pool_read and wake the queue IMMEDIATELY after GPU inference completes,
        // overlapping CPU PNG/FFmpeg encoding of this task with the next task's GPU run!
        drop(pool_read);
        self.queue.wake();

        if let Some(err) = first_gpu_err {
            return Err(err);
        }

        let mut completed_batches: Vec<BatchEncoded> = Vec::with_capacity(batch_count as usize);
        while let Some(res) = encode_tasks.join_next().await {
            completed_batches.push(res??);
        }
        completed_batches.sort_by_key(|b| b.batch_idx);

        let mut all_images_json: Vec<Value> = Vec::with_capacity(total_planned_images);
        let mut last_timings = json!({});
        let mut first_image_summary = None;
        for b in completed_batches {
            last_timings = b.timings;
            if first_image_summary.is_none() {
                first_image_summary = b.first_summary;
            }
            all_images_json.extend(b.entries);
        }

        let mut result = serde_json::Map::new();
        result.insert("request_id".into(), json!(request_id));
        result.insert("recipe".into(), json!(recipe_id));
        result.insert("batch_count".into(), json!(batch_count));
        result.insert("batch_size".into(), json!(batch_size));
        result.insert("total_images".into(), json!(all_images_json.len()));
        result.insert("timings".into(), last_timings);
        if let Some((w, h, seed, mime_type, len, sp, sf, mtime_opt, maybe_bytes)) =
            first_image_summary
        {
            result.insert("width".into(), json!(w));
            result.insert("height".into(), json!(h));
            result.insert("seed".into(), json!(seed));
            result.insert("mime_type".into(), json!(mime_type));
            result.insert("image_bytes".into(), json!(len));
            if let (Some(sp), Some(sf)) = (sp, sf) {
                let encoded = encode_url_segment(&sf);
                result.insert("saved_path".into(), json!(sp));
                result.insert("filename".into(), json!(sf));
                result.insert("url".into(), json!(format!("/v1/outputs/{encoded}")));
                if let Some(mtime_ms) = mtime_opt {
                    result.insert(
                        "thumb_url".into(),
                        json!(format!(
                            "/v1/outputs/{encoded}?thumb={DEFAULT_THUMB_SIZE}&v={mtime_ms}"
                        )),
                    );
                    if mime_type.starts_with("video/") {
                        result.insert(
                            "poster_url".into(),
                            json!(format!("/v1/outputs/{encoded}?poster=1&v={mtime_ms}")),
                        );
                    }
                }
            }
            if let Some(raw_bytes) = maybe_bytes {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_bytes);
                result.insert("image_base64".into(), json!(b64));
            }
        }
        result.insert("images".into(), Value::Array(all_images_json));
        Ok(Value::Object(result))
    }

    fn pick_default_text_encoder(&self) -> Result<(String, PathBuf)> {
        let scanned = scan_models_dir(&self.models_dir);
        let list: Vec<String> = scanned
            .categories
            .get("text_encoders")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if list.is_empty() {
            bail!("No text encoder checkpoints found under models/text_encoders/.");
        }
        let preferred = [
            "qwen3vl_4b_fp8_scaled.safetensors",
            "qwen3.5_9b_w4a8_gptq.safetensors",
            "qwen3.5_9b_int8_convrot.safetensors",
        ];
        for pref in preferred {
            if let Some(hit) = list.iter().find(|s| s.ends_with(pref)) {
                let abs = resolve_model_path(&self.models_dir, "text_encoders", hit, false)?;
                return Ok((hit.clone(), abs));
            }
        }
        for cand in &list {
            if let Ok(abs) = resolve_model_path(&self.models_dir, "text_encoders", cand, false) {
                if crate::ffi::core::ffi::llm_detect_arch(&abs.to_string_lossy()).is_ok() {
                    return Ok((cand.clone(), abs));
                }
            }
        }
        bail!("No supported Qwen3-VL or Qwen3.5 text encoder found under models/text_encoders/.")
    }

    async fn execute_prompt_assist(
        self: Arc<Self>,
        request_id: String,
        body: PromptAssistApiBody,
        mode: PromptAssistMode,
        cancel: Arc<AtomicBool>,
        _notify: Arc<Notify>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<Value> {
        let Ok(pool_read) = Arc::clone(&self.recipe_pool).try_read_owned() else {
            bail!("MDIT_GPU_BUSY: GPU is busy with an active recipe switch or load.");
        };

        let mut lease_guard: Option<WorkerLease> = None;
        let mut standalone_guard = None;
        let active_device_id: i32;
        let loaded_opt: Option<Arc<dyn LoadedRecipe>>;

        if let Some(ref pool) = *pool_read {
            // In PipelineParallel mode, avoid sharing VRAM while any PP task is active.
            if pool.has_pp() && pool.available_permits() < pool.concurrency() {
                bail!("MDIT_GPU_BUSY: GPU pipeline is busy with an active generation.");
            }
            let Some(lease) = pool.try_acquire_lease() else {
                bail!("MDIT_GPU_BUSY: All GPUs are busy with active generations.");
            };
            active_device_id = lease.device_id;
            loaded_opt = Some(Arc::clone(&lease.recipe));
            lease_guard = Some(lease);
        } else {
            let Ok(g) = self.standalone_llm_lock.try_lock() else {
                bail!("MDIT_GPU_BUSY: GPU is busy with an active prompt-assist request.");
            };
            standalone_guard = Some(g);
            active_device_id = self.devices[0];
            loaded_opt = None;
        }

        emit("accepted", json!({ "request_id": request_id }));

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before start");
        }

        let explicit_model = body
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let use_resident_recipe = match (&explicit_model, &loaded_opt) {
            (None, Some(loaded)) => loaded
                .text_encoder_info()
                .map(|(_, _, is_res)| is_res)
                .unwrap_or(false),
            (Some(req_model), Some(loaded)) => loaded
                .text_encoder_info()
                .map(|(_, rel, is_res)| is_res && rel == *req_model)
                .unwrap_or(false),
            _ => false,
        };

        let opts = PromptAssistOptions {
            mode,
            prompt: body.prompt,
            max_new_tokens: body.max_new_tokens,
            temperature: body.temperature,
            seed: body
                .seed
                .unwrap_or_else(|| rand::rng().next_u64() & 0x7FFF_FFFF_FFFF_FFFF),
            ..Default::default()
        };

        let req_id_chunk = request_id.clone();
        let emit_chunk = Arc::clone(&emit);
        let on_chunk: Arc<dyn Fn(&str, usize) + Send + Sync> = Arc::new(move |delta, tok_count| {
            emit_chunk(
                "delta",
                json!({
                    "request_id": req_id_chunk,
                    "delta": delta,
                    "generated_tokens": tok_count,
                }),
            );
        });

        let cancel_run = Arc::clone(&cancel);
        let result = if use_resident_recipe {
            self.clear_cached_llm(Some(active_device_id));
            let loaded = loaded_opt.expect("checked Some");
            let (arch, rel_model, is_resident) = loaded
                .text_encoder_info()
                .expect("checked Some");
            emit(
                "started",
                json!({
                    "request_id": request_id,
                    "mode": body.mode,
                    "model": rel_model,
                    "arch": arch,
                    "reused_resident": is_resident,
                }),
            );
            tokio::task::spawn_blocking(move || {
                run_prompt_assist_with(arch, &opts, cancel_run, on_chunk, |req, sink| {
                    loaded
                        .generate_text(req, sink)?
                        .ok_or_else(|| anyhow::anyhow!("Loaded recipe does not support text generation"))
                })
            })
            .await??
        } else {
            let (rel_model, abs_path) = if let Some(m) = explicit_model {
                let abs = resolve_model_path(&self.models_dir, "text_encoders", &m, false)?;
                (m, abs)
            } else if let Some((_, rel, _)) =
                loaded_opt.as_ref().and_then(|l| l.text_encoder_info())
            {
                let abs = resolve_model_path(&self.models_dir, "text_encoders", &rel, true)?;
                (rel, abs)
            } else {
                self.pick_default_text_encoder()?
            };

            // Reuse cached VRAM LLM session when device + model match; otherwise evict
            // any previous cached session first and load the new one onto GPU.
            let mut cached = self
                .cached_llm
                .lock()
                .ok()
                .and_then(|mut g| g.take());
            let cache_hit = cached
                .as_ref()
                .map(|c| c.device_id == active_device_id && c.model_path == abs_path)
                .unwrap_or(false);
            if !cache_hit {
                drop(cached);
                cached = None;
            }

            let (arch, reused_resident) = if let Some(ref c) = cached {
                (c.arch.clone(), true)
            } else {
                let detected = core_ffi::llm_detect_arch(&abs_path.to_string_lossy())?;
                (detected, false)
            };

            emit(
                "started",
                json!({
                    "request_id": request_id,
                    "mode": body.mode,
                    "model": rel_model,
                    "arch": arch,
                    "reused_resident": reused_resident,
                }),
            );

            let abs_for_load = abs_path.clone();
            let (gen_res, session_back) = tokio::task::spawn_blocking(move || -> Result<_> {
                let (mut session, load_ms) = match cached {
                    Some(c) => (c.handle, 0.0),
                    None => {
                        let raw = core_ffi::create_llm_session(
                            active_device_id,
                            &abs_for_load.to_string_lossy(),
                        )?;
                        let ms = raw.load_ms();
                        (SendLlmSessionHandle(raw), ms)
                    }
                };
                let res =
                    run_prompt_assist_session(&mut session, load_ms, &opts, cancel_run, on_chunk);
                Ok((res, session))
            })
            .await??;

            // Keep loaded LLM session resident in VRAM until generation on that device / unload / shutdown.
            if !self.shutting_down.load(Ordering::SeqCst) {
                if let Ok(mut guard) = self.cached_llm.lock() {
                    *guard = Some(CachedLlm {
                        device_id: active_device_id,
                        model_path: abs_path,
                        arch,
                        handle: session_back,
                    });
                }
            }

            gen_res?
        };

        drop(lease_guard);
        drop(standalone_guard);
        drop(pool_read);
        self.queue.wake();

        if result.cancelled || cancel.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: prompt assist cancelled");
        }

        Ok(json!({
            "request_id": request_id,
            "text": result.text,
            "arch": result.arch,
            "prompt_tokens": result.prompt_tokens,
            "generated_tokens": result.generated_tokens,
            "finish_reason": result.finish_reason,
            "load_ms": (result.load_ms * 100.0).round() / 100.0,
            "prefill_ms": (result.prefill_ms * 100.0).round() / 100.0,
            "decode_ms": (result.decode_ms * 100.0).round() / 100.0,
            "tokens_per_sec": (result.tokens_per_sec * 10.0).round() / 10.0,
        }))
    }
}

/// Tracks ephemeral jobs (`prompt_assist`) bound to a WebSocket connection so
/// they cancel immediately on disconnect. Generation tasks live in the
/// persistent server `TaskQueue` and survive client disconnects.
#[derive(Default)]
struct ConnJobs {
    ephemeral: HashSet<String>,
}

struct ConnJobsGuard {
    state: Arc<ServerState>,
    jobs: Arc<StdMutex<ConnJobs>>,
}

impl Drop for ConnJobsGuard {
    fn drop(&mut self) {
        let ephemeral: Vec<String> = self
            .jobs
            .lock()
            .map(|mut cj| cj.ephemeral.drain().collect())
            .unwrap_or_default();
        for id in ephemeral {
            self.state.cancel_job(&id);
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMessage {
    Ping {
        #[serde(default)]
        ts: Option<u64>,
    },
    GetState {
        #[serde(default)]
        id: Option<String>,
    },
    ScanModels {
        #[serde(default)]
        id: Option<String>,
    },
    ListOutputs {
        #[serde(default)]
        id: Option<String>,
    },
    DeleteOutput {
        #[serde(default)]
        id: Option<String>,
        filename: String,
    },
    DeleteBatch {
        #[serde(default)]
        id: Option<String>,
        filenames: Vec<String>,
    },
    UpdateOutputMeta {
        #[serde(default)]
        id: Option<String>,
        filename: String,
        #[serde(default)]
        favorite: Option<bool>,
        #[serde(default)]
        rating: Option<u8>,
    },
    UpdateOutputMetaBatch {
        #[serde(default)]
        id: Option<String>,
        filenames: Vec<String>,
        #[serde(default)]
        favorite: Option<bool>,
        #[serde(default)]
        rating: Option<u8>,
    },
    LoadRecipe {
        #[serde(default)]
        id: Option<String>,
        payload: LoadRecipeRequest,
    },
    UnloadRecipe {
        #[serde(default)]
        id: Option<String>,
    },
    Generate {
        #[serde(default)]
        id: Option<String>,
        recipe: String,
        params: Value,
        #[serde(default)]
        save_name: Option<String>,
        #[serde(default)]
        return_base64: bool,
        #[serde(default = "default_one_u32")]
        batch_count: u32,
        #[serde(default = "default_one_u32")]
        batch_size: u32,
    },
    AttachGenerate {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        request_id: Option<String>,
    },
    QueueSubmit {
        #[serde(default)]
        id: Option<String>,
        recipe: String,
        params: Value,
        #[serde(default)]
        save_name: Option<String>,
        #[serde(default)]
        return_base64: bool,
        #[serde(default = "default_one_u32")]
        batch_count: u32,
        #[serde(default = "default_one_u32")]
        batch_size: u32,
    },
    QueueList {
        #[serde(default)]
        id: Option<String>,
    },
    QueueCancel {
        #[serde(default)]
        id: Option<String>,
        request_id: String,
    },
    QueueCancelAll {
        #[serde(default)]
        id: Option<String>,
    },
    QueueReorder {
        #[serde(default)]
        id: Option<String>,
        ordered_ids: Vec<String>,
    },
    QueueGetParams {
        #[serde(default)]
        id: Option<String>,
        request_id: String,
    },
    QueueClearHistory {
        #[serde(default)]
        id: Option<String>,
    },
    PromptAssist {
        #[serde(default)]
        id: Option<String>,
        mode: String,
        prompt: String,
        #[serde(default)]
        target_lang: Option<String>,
        #[serde(default)]
        model: Option<String>,
        #[serde(default)]
        max_new_tokens: Option<i32>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        seed: Option<u64>,
    },
    Cancel {
        #[serde(default)]
        id: Option<String>,
        request_id: String,
    },
    CancelAll {
        #[serde(default)]
        id: Option<String>,
    },
}

fn ws_response_ok(id: Option<String>, data: Value) -> String {
    json!({
        "type": "response",
        "id": id,
        "ok": true,
        "data": data,
    })
    .to_string()
}

fn ws_response_err(id: Option<String>, error: impl Into<String>) -> String {
    json!({
        "type": "response",
        "id": id,
        "ok": false,
        "error": error.into(),
    })
    .to_string()
}

fn ws_generate_event(id: Option<&str>, event: &str, data: Value) -> String {
    json!({
        "type": "generate_event",
        "id": id,
        "event": event,
        "data": data,
    })
    .to_string()
}

fn ws_prompt_assist_event(id: Option<&str>, event: &str, data: Value) -> String {
    json!({
        "type": "prompt_assist_event",
        "id": id,
        "event": event,
        "data": data,
    })
    .to_string()
}

async fn handle_ws(
    State(st): State<Arc<ServerState>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(64 * 1024 * 1024)
        .max_frame_size(64 * 1024 * 1024)
        .on_upgrade(move |socket| handle_ws_connection(socket, st))
}

async fn handle_ws_connection(mut socket: WebSocket, st: Arc<ServerState>) {
    let conn_jobs = Arc::new(StdMutex::new(ConnJobs::default()));
    let _jobs_guard = ConnJobsGuard {
        state: Arc::clone(&st),
        jobs: Arc::clone(&conn_jobs),
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let mut bcast_rx = st.ws_broadcast.subscribe();
    let mut ping_interval = tokio::time::interval(Duration::from_secs(20));
    ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Skip immediate first tick.
    ping_interval.tick().await;

    // Push initial state & queue snapshots immediately on connect.
    let initial = json!({ "type": "server_info", "data": st.info_json() }).to_string();
    if socket.send(Message::Text(initial.into())).await.is_err() {
        return;
    }
    let initial_queue =
        json!({ "type": "queue_snapshot", "data": st.queue.snapshot_json() }).to_string();
    if socket.send(Message::Text(initial_queue.into())).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            _ = st.shutdown_notify.notified() => {
                let _ = socket.send(Message::Close(None)).await;
                break;
            }
            Some(out) = rx.recv() => {
                if socket.send(Message::Text(out.into())).await.is_err() {
                    break;
                }
            }
            bcast = bcast_rx.recv() => {
                match bcast {
                    Ok(msg) => {
                        if socket.send(Message::Text(msg.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let refresh = json!({ "type": "server_info", "data": st.info_json() }).to_string();
                        if socket.send(Message::Text(refresh.into())).await.is_err() {
                            break;
                        }
                        let refresh_q = json!({ "type": "queue_snapshot", "data": st.queue.snapshot_json() }).to_string();
                        if socket.send(Message::Text(refresh_q.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = ping_interval.tick() => {
                if socket.send(Message::Ping(Bytes::new())).await.is_err() {
                    break;
                }
            }
            incoming = socket.recv() => {
                let Some(frame) = incoming else {
                    break;
                };
                let msg = match frame {
                    Ok(m) => m,
                    Err(_) => break,
                };
                match msg {
                    Message::Text(text) => {
                        handle_ws_text_message(text.as_str(), &st, &tx, &conn_jobs);
                    }
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) | Message::Binary(_) => {}
                    Message::Close(_) => break,
                }
            }
        }
    }
}

fn handle_ws_text_message(
    raw: &str,
    st: &Arc<ServerState>,
    tx: &mpsc::UnboundedSender<String>,
    conn_jobs: &Arc<StdMutex<ConnJobs>>,
) {
    let parsed: WsClientMessage = match serde_json::from_str(raw) {
        Ok(m) => m,
        Err(e) => {
            let _ = tx.send(ws_response_err(None, format!("Invalid WebSocket message: {e}")));
            return;
        }
    };

    match parsed {
        WsClientMessage::Ping { ts } => {
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let _ = tx.send(
                json!({
                    "type": "pong",
                    "ts": ts,
                    "server_time_ms": now_ms,
                })
                .to_string(),
            );
        }
        WsClientMessage::GetState { id } => {
            let _ = tx.send(ws_response_ok(id, st.info_json()));
        }
        WsClientMessage::ScanModels { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let models_dir = st_c.models_dir.clone();
                let res = tokio::task::spawn_blocking(move || scan_models_dir(&models_dir)).await;
                match res {
                    Ok(scanned) => {
                        let val = serde_json::to_value(scanned).unwrap_or_else(|_| json!({}));
                        let _ = tx_c.send(ws_response_ok(id, val));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format!("Model scan failed: {e}")));
                    }
                }
            });
        }
        WsClientMessage::ListOutputs { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let res = tokio::task::spawn_blocking(move || st_c.outputs_json()).await;
                match res {
                    Ok(val) => {
                        let _ = tx_c.send(ws_response_ok(id, val));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format!("List outputs failed: {e}")));
                    }
                }
            });
        }
        WsClientMessage::DeleteOutput { id, filename } => match st.delete_output(&filename) {
            Ok(val) => {
                let _ = tx.send(ws_response_ok(id, val));
            }
            Err((_, msg)) => {
                let _ = tx.send(ws_response_err(id, msg));
            }
        },
        WsClientMessage::DeleteBatch { id, filenames } => {
            match st.delete_outputs_batch(&filenames) {
                Ok(val) => {
                    let _ = tx.send(ws_response_ok(id, val));
                }
                Err((_, msg)) => {
                    let _ = tx.send(ws_response_err(id, msg));
                }
            }
        }
        WsClientMessage::UpdateOutputMeta {
            id,
            filename,
            favorite,
            rating,
        } => match st.update_output_meta(&filename, favorite, rating) {
            Ok(val) => {
                let _ = tx.send(ws_response_ok(id, val));
            }
            Err((_, msg)) => {
                let _ = tx.send(ws_response_err(id, msg));
            }
        },
        WsClientMessage::UpdateOutputMetaBatch {
            id,
            filenames,
            favorite,
            rating,
        } => match st.update_outputs_meta_batch(&filenames, favorite, rating) {
            Ok(val) => {
                let _ = tx.send(ws_response_ok(id, val));
            }
            Err((_, msg)) => {
                let _ = tx.send(ws_response_err(id, msg));
            }
        },
        WsClientMessage::LoadRecipe { id, payload } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                match st_c.load_recipe(payload, false).await {
                    Ok(info) => {
                        let _ = tx_c.send(ws_response_ok(id, info));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format_err_chain(&e)));
                    }
                }
            });
        }
        WsClientMessage::UnloadRecipe { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let info = st_c.unload_recipe().await;
                let _ = tx_c.send(ws_response_ok(id, info));
            });
        }
        WsClientMessage::Cancel { id, request_id } => {
            let found = st.cancel_job(&request_id);
            let _ = tx.send(ws_response_ok(
                id,
                json!({ "request_id": request_id, "cancelled": found }),
            ));
        }
        WsClientMessage::CancelAll { id } => {
            let count = st.cancel_all("WS cancel_all");
            let _ = tx.send(ws_response_ok(id, json!({ "cancelled_count": count })));
        }
        WsClientMessage::Generate {
            id,
            recipe,
            params,
            save_name,
            return_base64,
            batch_count,
            batch_size,
        } => {
            let body = GenerateApiBody {
                recipe,
                params,
                return_base64,
                save_name: save_name.or_else(|| Some("auto".to_string())),
                batch_count,
                batch_size,
            };
            match st.submit_generate_task(body) {
                Ok((task, pos, ev_rx)) => {
                    let _ = tx.send(ws_generate_event(
                        id.as_deref(),
                        "queued",
                        json!({
                            "request_id": task.request_id,
                            "queue_position": pos,
                        }),
                    ));
                    ServerState::spawn_generate_forwarder(ev_rx, tx.clone(), id);
                }
                Err((_, msg)) => {
                    let _ = tx.send(ws_generate_event(
                        id.as_deref(),
                        "error",
                        json!({ "error": msg }),
                    ));
                }
            }
        }
        WsClientMessage::AttachGenerate { id, request_id } => {
            st.attach_generate_job(request_id.as_deref(), id, tx.clone());
        }
        WsClientMessage::QueueSubmit {
            id,
            recipe,
            params,
            save_name,
            return_base64,
            batch_count,
            batch_size,
        } => {
            let body = GenerateApiBody {
                recipe,
                params,
                return_base64,
                save_name: save_name.or_else(|| Some("auto".to_string())),
                batch_count,
                batch_size,
            };
            match st.submit_generate_task(body) {
                Ok((task, pos, _)) => {
                    let _ = tx.send(ws_response_ok(
                        id,
                        json!({
                            "request_id": task.request_id,
                            "status": task.status().as_str(),
                            "queue_position": pos,
                            "task": task.to_summary_json(Some(pos)),
                            "queue": st.queue.snapshot_json(),
                        }),
                    ));
                }
                Err((_, msg)) => {
                    let _ = tx.send(ws_response_err(id, msg));
                }
            }
        }
        WsClientMessage::QueueList { id } => {
            let _ = tx.send(ws_response_ok(id, st.queue.snapshot_json()));
        }
        WsClientMessage::QueueCancel { id, request_id } => {
            let found = st.cancel_job(&request_id);
            let _ = tx.send(ws_response_ok(
                id,
                json!({
                    "request_id": request_id,
                    "cancelled": found,
                    "queue": st.queue.snapshot_json(),
                }),
            ));
        }
        WsClientMessage::QueueCancelAll { id } => {
            let count = st.cancel_all("WS queue_cancel_all");
            let _ = tx.send(ws_response_ok(
                id,
                json!({
                    "cancelled_count": count,
                    "queue": st.queue.snapshot_json(),
                }),
            ));
        }
        WsClientMessage::QueueReorder { id, ordered_ids } => {
            let next_order = st.queue.reorder_pending(&ordered_ids);
            st.broadcast_queue_snapshot();
            let _ = tx.send(ws_response_ok(
                id,
                json!({
                    "ordered_ids": next_order,
                    "queue": st.queue.snapshot_json(),
                }),
            ));
        }
        WsClientMessage::QueueGetParams { id, request_id } => match st.queue.get_params(&request_id)
        {
            Some(payload) => {
                let _ = tx.send(ws_response_ok(id, payload));
            }
            None => {
                let _ = tx.send(ws_response_err(
                    id,
                    format!("Task '{request_id}' not found in queue history."),
                ));
            }
        },
        WsClientMessage::QueueClearHistory { id } => {
            let cleared = st.queue.clear_history();
            st.broadcast_queue_snapshot();
            st.broadcast_server_info();
            let _ = tx.send(ws_response_ok(
                id,
                json!({
                    "cleared_count": cleared,
                    "queue": st.queue.snapshot_json(),
                }),
            ));
        }
        WsClientMessage::PromptAssist {
            id,
            mode,
            prompt,
            target_lang,
            model,
            max_new_tokens,
            temperature,
            seed,
        } => {
            let body = PromptAssistApiBody {
                mode,
                prompt,
                target_lang,
                model,
                max_new_tokens,
                temperature,
                seed,
            };
            let parsed_mode = match body.validate() {
                Ok(m) => m,
                Err(msg) => {
                    let _ = tx.send(ws_prompt_assist_event(
                        id.as_deref(),
                        "error",
                        json!({ "error": msg }),
                    ));
                    return;
                }
            };
            if st.shutting_down.load(Ordering::SeqCst) {
                let _ = tx.send(ws_prompt_assist_event(
                    id.as_deref(),
                    "error",
                    json!({ "error": "Server is shutting down." }),
                ));
                return;
            }

            let request_id = format!("{:012x}", rand::rng().next_u64() & 0xFFFF_FFFF_FFFF);
            let (cancel, notify) = st.register_ephemeral_job(&request_id);
            if let Ok(mut cj) = conn_jobs.lock() {
                cj.ephemeral.insert(request_id.clone());
            }

            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            let jobs_c = Arc::clone(conn_jobs);
            let req_id_c = request_id.clone();

            tokio::spawn(async move {
                let tx_ev = tx_c.clone();
                let id_ev = id.clone();
                let emit: Arc<dyn Fn(&str, Value) + Send + Sync> =
                    Arc::new(move |ev_name, payload| {
                        let _ =
                            tx_ev.send(ws_prompt_assist_event(id_ev.as_deref(), ev_name, payload));
                    });

                let outcome = Arc::clone(&st_c)
                    .execute_prompt_assist(req_id_c.clone(), body, parsed_mode, cancel, notify, emit)
                    .await;

                st_c.unregister_ephemeral_job(&req_id_c);
                if let Ok(mut cj) = jobs_c.lock() {
                    cj.ephemeral.remove(&req_id_c);
                }

                match outcome {
                    Ok(val) => {
                        let _ = tx_c.send(ws_prompt_assist_event(id.as_deref(), "result", val));
                    }
                    Err(e) if is_cancelled_err(&e) => {
                        let _ = tx_c.send(ws_prompt_assist_event(
                            id.as_deref(),
                            "cancelled",
                            json!({ "request_id": req_id_c, "reason": format_err_chain(&e) }),
                        ));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_prompt_assist_event(
                            id.as_deref(),
                            "error",
                            json!({ "request_id": req_id_c, "error": format_err_chain(&e) }),
                        ));
                    }
                }
            });
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorBody { error: msg.into() })).into_response()
}

async fn handle_info(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.info_json())
}

async fn handle_recipes(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let info = st.info_json();
    Json(json!({
        "active": info["recipe"],
        "loading": info["loading_recipe"],
        "recipes": info["available_recipes"],
    }))
}

async fn handle_scan_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let scanned = scan_models_dir(&st.models_dir);
    Json(serde_json::to_value(scanned).unwrap_or_else(|_| json!({})))
}

async fn handle_load_recipe(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<LoadRecipeRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    match st.load_recipe(req, false).await {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, format_err_chain(&e)),
    }
}

async fn handle_unload_recipe(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.unload_recipe().await)
}

async fn handle_cancel_job(
    State(st): State<Arc<ServerState>>,
    AxumPath(request_id): AxumPath<String>,
) -> Json<Value> {
    let found = st.cancel_job(&request_id);
    Json(json!({
        "request_id": request_id,
        "cancelled": found,
    }))
}

async fn handle_cancel_all(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let count = st.cancel_all("API cancel_all");
    Json(json!({ "cancelled_count": count }))
}

async fn handle_prompt_assist(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<PromptAssistApiBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let parsed_mode = match req.validate() {
        Ok(m) => m,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, msg),
    };
    if st.shutting_down.load(Ordering::SeqCst) {
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "Server is shutting down.");
    }
    let request_id = format!("{:012x}", rand::rng().next_u64() & 0xFFFF_FFFF_FFFF);
    let (cancel, notify) = st.register_ephemeral_job(&request_id);
    let emit: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(|_, _| {});
    let outcome = Arc::clone(&st)
        .execute_prompt_assist(request_id.clone(), req, parsed_mode, cancel, notify, emit)
        .await;
    st.unregister_ephemeral_job(&request_id);
    match outcome {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) if is_cancelled_err(&e) || e.to_string().contains("MDIT_GPU_BUSY") => {
            json_error(StatusCode::CONFLICT, format_err_chain(&e))
        }
        Err(e) => json_error(StatusCode::BAD_REQUEST, format_err_chain(&e)),
    }
}

async fn handle_list_outputs(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.outputs_json())
}

struct FileChunkStream {
    file: tokio::fs::File,
    remaining: u64,
    buf: Vec<u8>,
}

impl FileChunkStream {
    fn new(file: tokio::fs::File, remaining: u64) -> Self {
        let cap = (remaining as usize).min(FILE_STREAM_CHUNK_BYTES).max(1);
        Self {
            file,
            remaining,
            buf: vec![0u8; cap],
        }
    }
}

impl futures_core::Stream for FileChunkStream {
    type Item = std::io::Result<Bytes>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.remaining == 0 {
            return std::task::Poll::Ready(None);
        }
        let to_read = (this.remaining as usize).min(this.buf.len());
        let mut read_buf = tokio::io::ReadBuf::new(&mut this.buf[..to_read]);
        match std::pin::Pin::new(&mut this.file).poll_read(cx, &mut read_buf) {
            std::task::Poll::Pending => std::task::Poll::Pending,
            std::task::Poll::Ready(Ok(())) => {
                let n = read_buf.filled().len();
                if n == 0 {
                    this.remaining = 0;
                    return std::task::Poll::Ready(None);
                }
                this.remaining = this.remaining.saturating_sub(n as u64);
                std::task::Poll::Ready(Some(Ok(Bytes::copy_from_slice(&this.buf[..n]))))
            }
            std::task::Poll::Ready(Err(e)) => {
                this.remaining = 0;
                std::task::Poll::Ready(Some(Err(e)))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.remaining == 0 {
            (0, Some(0))
        } else {
            let chunks = ((self.remaining - 1) / FILE_STREAM_CHUNK_BYTES as u64 + 1) as usize;
            (1, Some(chunks))
        }
    }
}

async fn handle_get_output(
    State(st): State<Arc<ServerState>>,
    AxumPath(filename): AxumPath<String>,
    Query(query): Query<HashMap<String, String>>,
    req_headers: HeaderMap,
) -> Response {
    let meta = match st.resolve_output_file(&filename) {
        Ok(m) => m,
        Err((status, msg)) => return json_error(status, msg),
    };

    let is_download = query.get("download").map(|v| v.as_str()) == Some("1");
    let is_video = meta.mime.starts_with("video/");
    let is_poster =
        !is_download && is_video && query.get("poster").map(|v| v.as_str()) == Some("1");
    let thumb_size = if is_download || is_poster {
        None
    } else {
        query
            .get("thumb")
            .and_then(|v| v.parse::<u32>().ok())
            .map(|px| px.clamp(MIN_THUMB_SIZE, MAX_THUMB_SIZE))
    };

    let etag = if is_poster {
        format!("\"p-{}-{}\"", meta.size_bytes, meta.mtime_ms)
    } else if let Some(px) = thumb_size {
        format!("\"t-{}-{}-{}\"", meta.size_bytes, meta.mtime_ms, px)
    } else {
        format!("\"{}-{}\"", meta.size_bytes, meta.mtime_ms)
    };
    let cache_ctrl = if is_poster || thumb_size.is_some() {
        if query.contains_key("v") {
            "private, max-age=86400, immutable"
        } else {
            "private, max-age=60, must-revalidate"
        }
    } else {
        "no-cache"
    };

    if etag_matches(req_headers.get(header::IF_NONE_MATCH), &etag) {
        let mut headers = HeaderMap::new();
        if let Ok(val) = HeaderValue::from_str(&etag) {
            headers.insert(header::ETAG, val);
        }
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
        return (StatusCode::NOT_MODIFIED, headers).into_response();
    }

    if is_poster {
        let poster_path = poster_path_for(&meta.path);
        let bytes = if let Ok(existing) = tokio::fs::read(&poster_path).await {
            Bytes::from(existing)
        } else {
            let Ok(_permit) = st.thumb_sem.acquire().await else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Poster generator unavailable.",
                );
            };
            if let Ok(existing) = tokio::fs::read(&poster_path).await {
                Bytes::from(existing)
            } else {
                let video_path = meta.path.clone();
                let poster_dest = poster_path.clone();
                let extracted = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
                    let img = crate::video_encode::extract_first_frame_dynamic(&video_path)?;
                    let rgb = img.to_rgb8();
                    let (jpeg, _) = encode_image_bytes(
                        rgb.as_raw(),
                        rgb.width(),
                        rgb.height(),
                        "jpeg",
                        1,
                        POSTER_JPEG_QUALITY,
                        None,
                    )?;
                    write_sidecar_atomic(&poster_dest, &jpeg);
                    Ok(jpeg)
                })
                .await;
                match extracted {
                    Ok(Ok(vec)) => Bytes::from(vec),
                    Ok(Err(e)) => {
                        return json_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to extract video poster: {e}"),
                        );
                    }
                    Err(e) => {
                        return json_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Poster task failed: {e}"),
                        );
                    }
                }
            }
        };

        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
        if let Ok(v) = HeaderValue::from_str(&bytes.len().to_string()) {
            headers.insert(header::CONTENT_LENGTH, v);
        }
        if let Ok(val) = HeaderValue::from_str(&etag) {
            headers.insert(header::ETAG, val);
        }
        return (StatusCode::OK, headers, bytes).into_response();
    }

    if let Some(size) = thumb_size {
        let cache_key = ThumbCacheKey {
            filename: meta.safe_name.clone(),
            mtime_ms: meta.mtime_ms,
            size_bytes: meta.size_bytes,
            size,
        };
        let bytes = if let Some(hit) = st.get_cached_thumb(&cache_key) {
            hit
        } else if is_video && size == DEFAULT_THUMB_SIZE {
            let thumb_sidecar = thumb_path_for(&meta.path);
            if let Ok(existing) = tokio::fs::read(&thumb_sidecar).await {
                let b = Bytes::from(existing);
                st.put_cached_thumb(cache_key, b.clone());
                b
            } else {
                let Ok(_permit) = st.thumb_sem.acquire().await else {
                    return json_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "Thumbnail generator unavailable.",
                    );
                };
                if let Some(hit) = st.get_cached_thumb(&cache_key) {
                    hit
                } else if let Ok(existing) = tokio::fs::read(&thumb_sidecar).await {
                    let b = Bytes::from(existing);
                    st.put_cached_thumb(cache_key, b.clone());
                    b
                } else {
                    let path = meta.path.clone();
                    let encoded = tokio::task::spawn_blocking(move || {
                        let poster = poster_path_for(&path);
                        let img = if poster.is_file() {
                            image::load_from_memory(&fs::read(&poster)?)?
                        } else {
                            crate::video_encode::extract_first_frame_dynamic(&path)?
                        };
                        let vec = encode_square_thumbnail_from_dynamic(&img, size)?;
                        write_sidecar_atomic(&thumb_path_for(&path), &vec);
                        Ok::<_, anyhow::Error>(vec)
                    })
                    .await;
                    match encoded {
                        Ok(Ok(vec)) => {
                            let b = Bytes::from(vec);
                            st.put_cached_thumb(cache_key, b.clone());
                            b
                        }
                        Ok(Err(e)) => {
                            return json_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("Failed to generate thumbnail: {e}"),
                            );
                        }
                        Err(e) => {
                            return json_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("Thumbnail task failed: {e}"),
                            );
                        }
                    }
                }
            }
        } else {
            let Ok(_permit) = st.thumb_sem.acquire().await else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "Thumbnail generator unavailable.",
                );
            };
            // Re-check cache in case a peer request finished while we waited on the semaphore.
            if let Some(hit) = st.get_cached_thumb(&cache_key) {
                hit
            } else {
                let path = meta.path.clone();
                let encoded = tokio::task::spawn_blocking(move || {
                    let img = if is_video {
                        let poster = poster_path_for(&path);
                        if poster.is_file() {
                            image::load_from_memory(&fs::read(&poster)?)?
                        } else {
                            crate::video_encode::extract_first_frame_dynamic(&path)?
                        }
                    } else {
                        image::open(&path)?
                    };
                    encode_square_thumbnail_from_dynamic(&img, size)
                })
                .await;
                match encoded {
                    Ok(Ok(vec)) => {
                        let b = Bytes::from(vec);
                        st.put_cached_thumb(cache_key, b.clone());
                        b
                    }
                    Ok(Err(e)) => {
                        return json_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Failed to generate thumbnail: {e}"),
                        );
                    }
                    Err(e) => {
                        return json_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("Thumbnail task failed: {e}"),
                        );
                    }
                }
            }
        };

        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("image/jpeg"));
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
        if let Ok(val) = HeaderValue::from_str(&etag) {
            headers.insert(header::ETAG, val);
        }
        return (StatusCode::OK, headers, bytes).into_response();
    }

    let path = meta.path.clone();
    let total_len = meta.size_bytes;

    // Support HTTP Range requests with constant-memory async chunked streaming
    // (critical for browser <video> playback & seeking without buffering whole files in RAM).
    if let Some(range_hdr) = req_headers
        .get(header::RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("bytes="))
    {
        if total_len == 0 {
            let mut headers = HeaderMap::new();
            headers.insert(
                header::CONTENT_RANGE,
                HeaderValue::from_static("bytes */0"),
            );
            return (StatusCode::RANGE_NOT_SATISFIABLE, headers).into_response();
        }
        let first_spec = range_hdr.split(',').next().unwrap_or("").trim();
        let parsed = if let Some((s_str, e_str)) = first_spec.split_once('-') {
            if s_str.is_empty() {
                e_str.parse::<u64>().ok().and_then(|suffix| {
                    if suffix == 0 {
                        None
                    } else {
                        let start = total_len.saturating_sub(suffix);
                        Some((start, total_len - 1))
                    }
                })
            } else if e_str.is_empty() {
                s_str
                    .parse::<u64>()
                    .ok()
                    .filter(|&start| start < total_len)
                    .map(|start| (start, total_len - 1))
            } else {
                match (s_str.parse::<u64>(), e_str.parse::<u64>()) {
                    (Ok(start), Ok(end)) if start <= end && start < total_len => {
                        Some((start, end.min(total_len - 1)))
                    }
                    _ => None,
                }
            }
        } else {
            None
        };

        let Some((start, end)) = parsed else {
            let mut headers = HeaderMap::new();
            if let Ok(v) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                headers.insert(header::CONTENT_RANGE, v);
            }
            return (StatusCode::RANGE_NOT_SATISFIABLE, headers).into_response();
        };

        let slice_len = end - start + 1;
        let mut file = match tokio::fs::File::open(&path).await {
            Ok(f) => f,
            Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
        if start > 0 {
            if let Err(e) = file.seek(std::io::SeekFrom::Start(start)).await {
                return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
            }
        }
        let body = Body::from_stream(FileChunkStream::new(file, slice_len));

        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(meta.mime));
        headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
        if let Ok(v) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total_len}")) {
            headers.insert(header::CONTENT_RANGE, v);
        }
        if let Ok(v) = HeaderValue::from_str(&slice_len.to_string()) {
            headers.insert(header::CONTENT_LENGTH, v);
        }
        if let Ok(val) = HeaderValue::from_str(&etag) {
            headers.insert(header::ETAG, val);
        }
        return (StatusCode::PARTIAL_CONTENT, headers, body).into_response();
    }

    let file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(e) => return json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let body = Body::from_stream(FileChunkStream::new(file, total_len));

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(meta.mime));
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
    if let Ok(v) = HeaderValue::from_str(&total_len.to_string()) {
        headers.insert(header::CONTENT_LENGTH, v);
    }
    if let Ok(val) = HeaderValue::from_str(&etag) {
        headers.insert(header::ETAG, val);
    }
    if is_download {
        let dl_name = meta.safe_name.replace('/', "_");
        if let Ok(val) =
            HeaderValue::from_str(&format!("attachment; filename=\"{}\"", dl_name))
        {
            headers.insert(header::CONTENT_DISPOSITION, val);
        }
    }
    (StatusCode::OK, headers, body).into_response()
}

#[derive(Debug, Deserialize)]
struct DeleteBatchBody {
    filenames: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct UpdateOutputMetaBody {
    #[serde(default)]
    favorite: Option<bool>,
    #[serde(default)]
    rating: Option<u8>,
}

#[derive(Debug, Deserialize)]
struct UpdateOutputMetaBatchBody {
    filenames: Vec<String>,
    #[serde(default)]
    favorite: Option<bool>,
    #[serde(default)]
    rating: Option<u8>,
}

async fn handle_update_output_meta(
    State(st): State<Arc<ServerState>>,
    AxumPath(filename): AxumPath<String>,
    body: std::result::Result<Json<UpdateOutputMetaBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    match st.update_output_meta(&filename, req.favorite, req.rating) {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_update_output_meta_batch(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<
        Json<UpdateOutputMetaBatchBody>,
        axum::extract::rejection::JsonRejection,
    >,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    match st.update_outputs_meta_batch(&req.filenames, req.favorite, req.rating) {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_delete_batch(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<DeleteBatchBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    match st.delete_outputs_batch(&req.filenames) {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_delete_output(
    State(st): State<Arc<ServerState>>,
    AxumPath(filename): AxumPath<String>,
) -> Response {
    match st.delete_output(&filename) {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

#[derive(Debug, Deserialize)]
struct QueueReorderBody {
    ordered_ids: Vec<String>,
}

async fn handle_queue_list(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.queue.snapshot_json())
}

async fn handle_queue_submit(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<GenerateApiBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(mut params) = match body {
        Ok(b) => b,
        Err(err) => return json_error(StatusCode::BAD_REQUEST, err.body_text()),
    };
    if params.save_name.is_none() {
        params.save_name = Some("auto".to_string());
    }
    match st.submit_generate_task(params) {
        Ok((task, pos, _)) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "request_id": task.request_id,
                "status": task.status().as_str(),
                "queue_position": pos,
                "task": task.to_summary_json(Some(pos)),
                "queue": st.queue.snapshot_json(),
            })),
        )
            .into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_queue_reorder(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<QueueReorderBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(err) => return json_error(StatusCode::BAD_REQUEST, err.body_text()),
    };
    let next_order = st.queue.reorder_pending(&req.ordered_ids);
    st.broadcast_queue_snapshot();
    (
        StatusCode::OK,
        Json(json!({
            "ordered_ids": next_order,
            "queue": st.queue.snapshot_json(),
        })),
    )
        .into_response()
}

async fn handle_queue_get_params(
    State(st): State<Arc<ServerState>>,
    AxumPath(request_id): AxumPath<String>,
) -> Response {
    match st.queue.get_params(&request_id) {
        Some(payload) => (StatusCode::OK, Json(payload)).into_response(),
        None => json_error(
            StatusCode::NOT_FOUND,
            format!("Task '{request_id}' not found in queue history."),
        ),
    }
}

async fn handle_queue_clear_history(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let cleared = st.queue.clear_history();
    st.broadcast_queue_snapshot();
    st.broadcast_server_info();
    Json(json!({
        "cleared_count": cleared,
        "queue": st.queue.snapshot_json(),
    }))
}

async fn handle_generate(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<GenerateApiBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(params) = match body {
        Ok(b) => b,
        Err(err) => return json_error(StatusCode::BAD_REQUEST, err.body_text()),
    };
    let (task, _pos, mut ev_rx) = match st.submit_generate_task(params) {
        Ok(v) => v,
        Err((status, msg)) => return json_error(status, msg),
    };

    loop {
        match ev_rx.recv().await {
            Ok((ev_name, payload)) => match ev_name.as_str() {
                "result" => return (StatusCode::OK, Json(payload)).into_response(),
                "cancelled" => {
                    let msg = payload["reason"]
                        .as_str()
                        .unwrap_or("Generation cancelled")
                        .to_string();
                    return json_error(
                        StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
                        msg,
                    );
                }
                "error" => {
                    let msg = payload["error"]
                        .as_str()
                        .unwrap_or("Generation failed")
                        .to_string();
                    return json_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
                }
                _ => {}
            },
            Err(broadcast::error::RecvError::Lagged(_)) => {
                if let (Some((ev_name, payload)), _, _) = task.replay_snapshot() {
                    match ev_name.as_str() {
                        "result" => return (StatusCode::OK, Json(payload)).into_response(),
                        "cancelled" => {
                            let msg = payload["reason"]
                                .as_str()
                                .unwrap_or("Generation cancelled")
                                .to_string();
                            return json_error(
                                StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
                                msg,
                            );
                        }
                        _ => {
                            let msg = payload["error"]
                                .as_str()
                                .unwrap_or("Generation failed")
                                .to_string();
                            return json_error(StatusCode::INTERNAL_SERVER_ERROR, msg);
                        }
                    }
                }
            }
            Err(broadcast::error::RecvError::Closed) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Task event channel closed unexpectedly.",
                );
            }
        }
    }
}

fn static_content_type(path: &str) -> &'static str {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        _ => mime_guess::from_path(path)
            .first_raw()
            .unwrap_or("application/octet-stream"),
    }
}

async fn serve_embedded_ui(uri: Uri) -> Response {
    let path = uri.path();
    if path.starts_with("/v1/") {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Unknown API path: {path}") })),
        )
            .into_response();
    }

    let rel = path.trim_start_matches('/');
    let lookup = if rel.is_empty() { "index.html" } else { rel };

    let (asset_path, asset) = match WebAssets::get(lookup) {
        Some(file) => (lookup, file),
        None => {
            if !lookup.contains('.') {
                match WebAssets::get("index.html") {
                    Some(index) => ("index.html", index),
                    None => {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({ "error": "Embedded Web UI index.html missing" })),
                        )
                            .into_response();
                    }
                }
            } else {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "error": format!("Static asset not found: {path}") })),
                )
                    .into_response();
            }
        }
    };

    let ctype = static_content_type(asset_path);
    let cache_ctrl = if asset_path.ends_with(".html") {
        "no-cache"
    } else {
        "public, max-age=31536000, immutable"
    };
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
    (StatusCode::OK, headers, asset.data.into_owned()).into_response()
}

pub fn has_embedded_ui() -> bool {
    WebAssets::get("index.html").is_some()
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT]);

    Router::new()
        .route("/health", get(handle_info))
        .route("/v1/ws", get(handle_ws))
        .route("/v1/recipe", get(handle_info))
        .route("/v1/models", get(handle_info))
        .route("/v1/models/scan", get(handle_scan_models))
        .route("/v1/recipes", get(handle_recipes))
        .route("/v1/recipes/load", post(handle_load_recipe))
        .route("/v1/recipes/unload", post(handle_unload_recipe))
        .route(
            "/v1/generate",
            post(handle_generate).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/v1/queue", get(handle_queue_list))
        .route(
            "/v1/queue/submit",
            post(handle_queue_submit).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/v1/queue/reorder", post(handle_queue_reorder))
        .route("/v1/queue/clear_history", post(handle_queue_clear_history))
        .route("/v1/queue/{request_id}/params", get(handle_queue_get_params))
        .route("/v1/prompt_assist", post(handle_prompt_assist))
        .route("/v1/generate/{request_id}/cancel", post(handle_cancel_job))
        .route("/v1/cancel_all", post(handle_cancel_all))
        .route("/v1/outputs", get(handle_list_outputs))
        .route("/v1/outputs/delete_batch", post(handle_delete_batch))
        .route("/v1/outputs/meta_batch", post(handle_update_output_meta_batch))
        .route(
            "/v1/outputs/{filename}",
            get(handle_get_output).delete(handle_delete_output),
        )
        .route(
            "/v1/outputs/{filename}/meta",
            post(handle_update_output_meta),
        )
        .fallback(serve_embedded_ui)
        .layer(cors)
        .with_state(state)
}

pub async fn run_server(
    state: Arc<ServerState>,
    host: &str,
    port: u16,
    open_browser: bool,
) -> Result<()> {
    let app = build_router(Arc::clone(&state));

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    let display_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    let base_url = format!("http://{display_host}:{port}");
    println!(
        "[mdit-server] listening on http://{addr} (registered recipes: {:?})",
        state.registry.ids()
    );
    if has_embedded_ui() {
        println!("[mdit-server] Web UI (embedded): {base_url}/");
        if open_browser {
            let _ = open::that(format!("{base_url}/"));
        }
    }

    let shutdown_state = Arc::clone(&state);
    let shutdown_signal = async move {
        #[cfg(windows)]
        {
            let mut ctrl_break = tokio::signal::windows::ctrl_break().ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut sig) = ctrl_break {
                        sig.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(windows))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        shutdown_state.shutting_down.store(true, Ordering::SeqCst);
        let n = shutdown_state.cancel_all("SIGINT (Ctrl+C)");
        shutdown_state.shutdown_notify.notify_waiters();
        println!(
            "\n[mdit-server] SIGINT received (cancelled {n} active request(s)); stopping server..."
        );
    };

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal)
        .await?;

    // Wait briefly for any cancelled GPU job to finish current CUDA step and release VRAM cleanly.
    let cleanup = async {
        let mut pool_guard = state.recipe_pool.write().await;
        state.clear_cached_llm(None);
        *pool_guard = None;
    };
    let _ = tokio::time::timeout(Duration::from_secs(15), cleanup).await;
    println!("[mdit-server] shutdown complete.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn make_test_state() -> (Arc<ServerState>, PathBuf) {
        let base = std::env::temp_dir().join(format!(
            "mdit_srv_test_{}_{}",
            std::process::id(),
            rand::rng().next_u64()
        ));
        let models = base.join("models");
        let output = base.join("output");
        fs::create_dir_all(models.join("diffusion_models")).unwrap();
        fs::create_dir_all(&output).unwrap();
        fs::write(models.join("diffusion_models").join("demo.safetensors"), b"x").unwrap();

        let state = Arc::new(
            ServerState::new(RecipeRegistry::with_compiled_recipes(), 0, models, Some(output))
                .unwrap(),
        );
        (state, base)
    }

    #[test]
    fn safe_output_path_blocks_traversal() {
        let dir = std::env::temp_dir();
        assert!(safe_output_path(&dir, "ok_image.png").is_ok());
        assert!(safe_output_path(&dir, "").is_err());
        assert!(safe_output_path(&dir, "../secret.txt").is_err());
        assert!(safe_output_path(&dir, "sub/a.png").is_err());
        assert!(safe_output_path(&dir, "sub\\a.png").is_err());
        assert!(safe_output_path(&dir, ".hidden.png").is_err());

        // 1-level nested storyboard paths allowed only via safe_output_rel_path
        assert!(safe_output_rel_path(&dir, "ok_image.png").is_ok());
        assert!(safe_output_rel_path(&dir, "sb_folder/final.mp4").is_ok());
        assert!(safe_output_rel_path(&dir, "a/b/c.mp4").is_err());
        assert!(safe_output_rel_path(&dir, "../secret.mp4").is_err());
        assert!(safe_output_rel_path(&dir, "sub/../secret.mp4").is_err());
        assert!(safe_output_rel_path(&dir, ".hidden/a.mp4").is_err());
        assert!(safe_output_rel_path(&dir, "sub/.hidden.mp4").is_err());
        assert!(safe_output_rel_path(&dir, "sub\\a.mp4").is_err());
        assert!(safe_output_rel_path(&dir, "C:/a.mp4").is_err());
    }

    #[tokio::test]
    async fn router_serves_ui_recipes_outputs_metadata_and_enforces_security() {
        let (state, tmp_root) = make_test_state();
        let app = build_router(Arc::clone(&state));

        // 1. Embedded UI root
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .contains("text/html"));

        // 2. /v1/recipes lists registered schema before any recipe is loaded
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/v1/recipes").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(val["active"].is_null());
        assert!(!val["recipes"].as_array().unwrap().is_empty());

        // 3. /v1/models/scan discovers temp model
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/scan")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let scan: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            scan["categories"]["diffusion_models"],
            json!(["diffusion_models/demo.safetensors"])
        );

        // 4. POST /v1/generate before loading returns 409 Conflict
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/generate")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"recipe": "krea2/t2i", "params": {"prompt": "hi"}}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // 5. Path traversal on /v1/outputs returns 400
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/..%2FCargo.toml")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // 6. Write PNG with embedded metadata and verify /v1/outputs + ?thumb + ETag/304 + ?download=1 + DELETE
        let rgb = vec![64u8; 320 * 200 * 3];
        let meta = json!({
            "recipe": "krea2/t2i",
            "params": { "prompt": "测试提示词", "seed": 7 }
        });
        let (png_bytes, _) = encode_image_bytes(&rgb, 320, 200, "png", 1, 95, Some(&meta)).unwrap();
        let out_file = state.output_dir.as_ref().unwrap().join("sample.png");
        fs::write(&out_file, &png_bytes).unwrap();

        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/v1/outputs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let outs: Value = serde_json::from_slice(&body).unwrap();
        let item = &outs["items"][0];
        assert_eq!(item["filename"], "sample.png");
        assert_eq!(item["width"], 320);
        assert_eq!(item["height"], 200);
        assert_eq!(item["meta"]["params"]["prompt"], "测试提示词");
        let thumb_url = item["thumb_url"].as_str().unwrap();
        assert!(thumb_url.starts_with("/v1/outputs/sample.png?thumb=160&v="));

        // Thumbnail endpoint returns square JPEG <= requested size with immutable cache + ETag
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(thumb_url).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "image/jpeg");
        assert!(resp.headers()[header::CACHE_CONTROL]
            .to_str()
            .unwrap()
            .contains("immutable"));
        let thumb_etag = resp.headers()[header::ETAG].to_str().unwrap().to_string();
        let thumb_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let thumb_img = image::load_from_memory(&thumb_bytes).unwrap();
        assert_eq!(thumb_img.width(), 160);
        assert_eq!(thumb_img.height(), 160);

        // Conditional GET with matching ETag returns 304 Not Modified
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(thumb_url)
                    .header(header::IF_NONE_MATCH, thumb_etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_MODIFIED);

        // ?download=1 ignores ?thumb and returns full-resolution PNG attachment
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/sample.png?download=1&thumb=160")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "image/png");
        assert!(resp.headers()[header::CONTENT_DISPOSITION]
            .to_str()
            .unwrap()
            .contains("attachment"));

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/outputs/sample.png")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!out_file.exists());
        assert!(state.thumb_cache.lock().unwrap().entries.is_empty());

        // 6b. Batch delete endpoint deletes multiple files and blocks traversal
        let f1 = state.output_dir.as_ref().unwrap().join("b0.png");
        let f2 = state.output_dir.as_ref().unwrap().join("b1.png");
        fs::write(&f1, &png_bytes).unwrap();
        fs::write(&f2, &png_bytes).unwrap();

        let bad_batch_del = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/delete_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"filenames": ["../Cargo.toml"]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_batch_del.status(), StatusCode::BAD_REQUEST);

        let ok_batch_del = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/delete_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"filenames": ["b0.png", "b1.png"]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_batch_del.status(), StatusCode::OK);
        let del_body = ok_batch_del.into_body().collect().await.unwrap().to_bytes();
        let del_val: Value = serde_json::from_slice(&del_body).unwrap();
        assert_eq!(del_val["deleted_count"], 2);
        assert!(!f1.exists() && !f2.exists());

        // 6d. Gallery rating & favorite endpoints persist in per-folder ratings.json (no sqlite)
        let f3 = state.output_dir.as_ref().unwrap().join("rated.png");
        fs::write(&f3, &png_bytes).unwrap();
        let bad_rate = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/rated.png/meta")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"rating": 6}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_rate.status(), StatusCode::BAD_REQUEST);

        let ok_rate = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/rated.png/meta")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"favorite": true, "rating": 4}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_rate.status(), StatusCode::OK);

        let outs_rated = app
            .clone()
            .oneshot(Request::builder().uri("/v1/outputs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let rated_json: Value = serde_json::from_slice(
            &outs_rated.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        let rated_item = rated_json["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["filename"] == "rated.png")
            .unwrap();
        assert_eq!(rated_item["favorite"], true);
        assert_eq!(rated_item["rating"], 4);

        let batch_fav = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/meta_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"filenames": ["rated.png"], "favorite": false}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(batch_fav.status(), StatusCode::OK);
        let _ = fs::remove_file(&f3);

        // 6c. Envelope validation rejects out-of-range batch_count / batch_size
        let bad_gen = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/generate")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"recipe": "krea2/t2i", "params": {"prompt": "hi"}, "batch_size": 0}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_gen.status(), StatusCode::BAD_REQUEST);

        // 6d. 1-level nested storyboard folder: listing, Range 206 serving, and auto-cleanup on delete
        let sb_dir = state.output_dir.as_ref().unwrap().join("sb_demo_01");
        fs::create_dir_all(&sb_dir).unwrap();
        let fake_mp4 = b"0123456789ABCDEF0123456789abcdef";
        fs::write(sb_dir.join("final.mp4"), fake_mp4).unwrap();
        fs::write(
            sb_dir.join("final.mp4.meta.json"),
            json!({
                "recipe": "minimax_h3/t2v",
                "width": 832,
                "height": 480,
                "duration_sec": 10.0,
                "storyboard": { "role": "final", "shot_count": 2, "folder": "sb_demo_01" }
            })
            .to_string(),
        )
        .unwrap();
        fs::write(sb_dir.join("stitch.sh"), "#!/usr/bin/env bash\n").unwrap();
        fs::write(sb_dir.join("request.json"), "{}").unwrap();

        let sb_list = app
            .clone()
            .oneshot(Request::builder().uri("/v1/outputs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let sb_list_json: Value = serde_json::from_slice(
            &sb_list.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        let sb_item = sb_list_json["items"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["filename"] == "sb_demo_01/final.mp4")
            .expect("nested storyboard final.mp4 listed");
        assert_eq!(sb_item["mime_type"], "video/mp4");
        assert_eq!(sb_item["url"], "/v1/outputs/sb_demo_01%2Ffinal.mp4");

        let range_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/sb_demo_01%2Ffinal.mp4")
                    .header(header::RANGE, "bytes=0-7")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_resp.headers().get(header::CONTENT_RANGE).unwrap(),
            "bytes 0-7/32"
        );
        let range_body = range_resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(&range_body[..], b"01234567");

        let del_sb = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/delete_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"filenames": ["sb_demo_01/final.mp4"]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_sb.status(), StatusCode::OK);
        assert!(
            !sb_dir.exists(),
            "empty storyboard directory + helper scripts should be cleaned up"
        );

        // 7. Cancel endpoints respond cleanly
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/cancel_all")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // 8. POST /v1/prompt_assist returns 409 Conflict immediately while GPU pool / standalone LLM is busy
        let _busy_guard = state.standalone_llm_lock.lock().await;
        let busy_pa = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/prompt_assist")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"mode": "polish", "prompt": "orange cat"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(busy_pa.status(), StatusCode::CONFLICT);
        drop(_busy_guard);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn ws_text_dispatch_handles_ping_state_scan_and_errors() {
        let (state, tmp_root) = make_test_state();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let jobs = Arc::new(StdMutex::new(ConnJobs::default()));

        // 1. Ping -> Pong
        handle_ws_text_message(r#"{"type":"ping","ts":12345}"#, &state, &tx, &jobs);
        let pong: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(pong["type"], "pong");
        assert_eq!(pong["ts"], 12345);
        assert!(pong["server_time_ms"].as_u64().unwrap() > 0);

        // 2. GetState -> response with available_recipes
        handle_ws_text_message(r#"{"type":"get_state","id":"req-1"}"#, &state, &tx, &jobs);
        let st_msg: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(st_msg["type"], "response");
        assert_eq!(st_msg["id"], "req-1");
        assert_eq!(st_msg["ok"], true);
        assert!(!st_msg["data"]["available_recipes"].as_array().unwrap().is_empty());

        // 3. ScanModels -> async response with temp model
        handle_ws_text_message(r#"{"type":"scan_models","id":"req-2"}"#, &state, &tx, &jobs);
        let scan_msg: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(scan_msg["id"], "req-2");
        assert_eq!(scan_msg["ok"], true);
        assert_eq!(
            scan_msg["data"]["categories"]["diffusion_models"],
            json!(["diffusion_models/demo.safetensors"])
        );

        // 4. Generate while unloaded -> generate_event error
        handle_ws_text_message(
            r#"{"type":"generate","id":"gen-1","recipe":"krea2/t2i","params":{"prompt":"hi"}}"#,
            &state,
            &tx,
            &jobs,
        );
        let gen_err: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(gen_err["type"], "generate_event");
        assert_eq!(gen_err["id"], "gen-1");
        assert_eq!(gen_err["event"], "error");
        assert!(gen_err["data"]["error"]
            .as_str()
            .unwrap()
            .contains("No recipe is currently loaded"));

        // 5. Malformed message -> error response
        handle_ws_text_message("{not-json", &state, &tx, &jobs);
        let bad: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(bad["type"], "response");
        assert_eq!(bad["ok"], false);

        // 6. PromptAssist validation errors (empty prompt / invalid mode / path traversal)
        handle_ws_text_message(
            r#"{"type":"prompt_assist","id":"pa-1","mode":"polish","prompt":"   "}"#,
            &state,
            &tx,
            &jobs,
        );
        let pa_err: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(pa_err["type"], "prompt_assist_event");
        assert_eq!(pa_err["id"], "pa-1");
        assert_eq!(pa_err["event"], "error");

        handle_ws_text_message(
            r#"{"type":"prompt_assist","id":"pa-2","mode":"bogus","prompt":"hello"}"#,
            &state,
            &tx,
            &jobs,
        );
        let pa_err2: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(pa_err2["type"], "prompt_assist_event");
        assert_eq!(pa_err2["event"], "error");

        let _ = fs::remove_dir_all(&tmp_root);
    }

    struct MockDpRecipe {
        active_now: Arc<AtomicUsize>,
        max_concurrent: Arc<AtomicUsize>,
        release_gate: Arc<AtomicBool>,
        started_count: Arc<AtomicUsize>,
    }

    impl LoadedRecipe for MockDpRecipe {
        fn id(&self) -> &'static str {
            "krea2/t2i"
        }
        fn residency(&self) -> &str {
            "all_resident"
        }
        fn startup_load_ms(&self) -> f64 {
            1.0
        }
        fn models_json(&self) -> Value {
            json!({})
        }
        fn pipeline_spec(&self, _output_dir: Option<&Path>) -> Value {
            json!({})
        }
        fn validate_params(&self, params: &Value) -> Result<()> {
            if params.get("prompt").and_then(|v| v.as_str()).unwrap_or("").is_empty() {
                bail!("prompt is required");
            }
            Ok(())
        }
        fn generate(
            &self,
            request_id: &str,
            params: &Value,
            _ctx: &GenerateContext,
            cancel: Arc<AtomicBool>,
            emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
        ) -> Result<GeneratedOutput> {
            let cur = self.active_now.fetch_add(1, Ordering::SeqCst) + 1;
            self.started_count.fetch_add(1, Ordering::SeqCst);
            let mut prev = self.max_concurrent.load(Ordering::SeqCst);
            while cur > prev {
                match self.max_concurrent.compare_exchange_weak(
                    prev,
                    cur,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(p) => prev = p,
                }
            }
            emit(
                "progress",
                json!({
                    "request_id": request_id,
                    "stage": "denoise",
                    "step": 1,
                    "total_steps": 2,
                    "progress": 0.5,
                }),
            );
            let mut waited_ms = 0;
            while !self.release_gate.load(Ordering::SeqCst) && waited_ms < 4000 {
                if cancel.load(Ordering::SeqCst) {
                    self.active_now.fetch_sub(1, Ordering::SeqCst);
                    bail!("MDIT_CANCELLED: mock cancelled");
                }
                std::thread::sleep(Duration::from_millis(10));
                waited_ms += 10;
            }
            self.active_now.fetch_sub(1, Ordering::SeqCst);
            if cancel.load(Ordering::SeqCst) {
                bail!("MDIT_CANCELLED: mock cancelled");
            }
            let seed = params.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
            Ok(GeneratedOutput {
                width: 16,
                height: 16,
                images: vec![crate::recipes::GeneratedImage {
                    rgb_u8: vec![128u8; 16 * 16 * 3],
                    seed,
                }],
                videos: Vec::new(),
                image_format: "png".to_string(),
                png_compress: 1,
                jpeg_quality: 90,
                timings: json!({ "total_ms": 5.0 }),
                resolved_params: params.clone(),
            })
        }
    }

    #[tokio::test]
    async fn task_queue_dp_concurrent_execution_reorder_cancel_disconnect_and_restore() {
        let base = std::env::temp_dir().join(format!(
            "mdit_queue_dp_test_{}_{}",
            std::process::id(),
            rand::rng().next_u64()
        ));
        let models = base.join("models");
        let output = base.join("output");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&output).unwrap();

        let state = Arc::new(
            ServerState::with_devices(
                RecipeRegistry::with_compiled_recipes(),
                vec![0, 1],
                models,
                Some(output),
            )
            .unwrap(),
        );

        let active_now = Arc::new(AtomicUsize::new(0));
        let max_concurrent = Arc::new(AtomicUsize::new(0));
        let release_gate = Arc::new(AtomicBool::new(false));
        let started_count = Arc::new(AtomicUsize::new(0));

        let mk_worker = || -> Arc<dyn LoadedRecipe> {
            Arc::new(MockDpRecipe {
                active_now: Arc::clone(&active_now),
                max_concurrent: Arc::clone(&max_concurrent),
                release_gate: Arc::clone(&release_gate),
                started_count: Arc::clone(&started_count),
            })
        };
        let pool = Arc::new(LoadedPool::from_dp_workers(vec![
            (0, mk_worker()),
            (1, mk_worker()),
        ]));
        *state.recipe_pool.write().await = Some(pool);
        *state.snapshot.write().unwrap() = Some(LoadedSnapshot {
            recipe_id: "krea2/t2i".to_string(),
            residency: "all_resident".to_string(),
            startup_load_ms: 1.0,
            devices: vec![0, 1],
            dp: 2,
            pp: 1,
            parallel_mode: "dp".to_string(),
            concurrency: 2,
            models: json!({}),
            pipeline: json!({}),
        });

        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let jobs = Arc::new(StdMutex::new(ConnJobs::default()));

        // 1. Submit 4 tasks over WS -> 2 should run concurrently on cuda:0 and cuda:1, 2 stay queued.
        let mut req_ids = Vec::new();
        for i in 0..4 {
            let msg = json!({
                "type": "queue_submit",
                "id": format!("sub-{i}"),
                "recipe": "krea2/t2i",
                "params": {
                    "prompt": format!("task {i}"),
                    "seed": 100 + i,
                    "ref_image": format!("data:image/png;base64,PAYLOAD_{i}"),
                },
            })
            .to_string();
            handle_ws_text_message(&msg, &state, &tx, &jobs);
            let resp: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
            assert_eq!(resp["ok"], true);
            req_ids.push(resp["data"]["request_id"].as_str().unwrap().to_string());
        }

        // Wait until both DP workers are running concurrently.
        for _ in 0..50 {
            if started_count.load(Ordering::SeqCst) >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(max_concurrent.load(Ordering::SeqCst), 2, "2 DP workers must run in parallel");
        assert_eq!(state.queue.counts(), (2, 2, 0));

        // 2. Reorder pending tasks [req_ids[3], req_ids[2]]
        let reorder_msg = json!({
            "type": "queue_reorder",
            "id": "reord-1",
            "ordered_ids": [req_ids[3], req_ids[2]],
        })
        .to_string();
        handle_ws_text_message(&reorder_msg, &state, &tx, &jobs);
        let reord_resp: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(reord_resp["ok"], true);
        assert_eq!(reord_resp["data"]["ordered_ids"], json!([req_ids[3], req_ids[2]]));

        // 3. Cancel queued task req_ids[2] -> removed immediately without affecting running tasks
        let cancel_q = json!({
            "type": "queue_cancel",
            "id": "can-q",
            "request_id": req_ids[2],
        })
        .to_string();
        handle_ws_text_message(&cancel_q, &state, &tx, &jobs);
        let can_q_resp: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(can_q_resp["data"]["cancelled"], true);
        assert_eq!(state.queue.counts(), (2, 1, 1));

        // 4. Verify WS disconnect (dropping ConnJobsGuard) does NOT cancel running/queued tasks
        {
            let _guard = ConnJobsGuard {
                state: Arc::clone(&state),
                jobs: Arc::clone(&jobs),
            };
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(state.queue.counts(), (2, 1, 1));

        // 5. Cancel running task req_ids[0] -> sibling req_ids[1] keeps running, req_ids[3] starts next!
        let cancel_r = json!({
            "type": "queue_cancel",
            "id": "can-r",
            "request_id": req_ids[0],
        })
        .to_string();
        handle_ws_text_message(&cancel_r, &state, &tx, &jobs);
        let _ = rx.recv().await.unwrap();

        for _ in 0..50 {
            if started_count.load(Ordering::SeqCst) >= 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(started_count.load(Ordering::SeqCst), 3);

        // 6. Release mock gate -> remaining running tasks (req_ids[1], req_ids[3]) complete!
        release_gate.store(true, Ordering::SeqCst);
        for _ in 0..100 {
            let (r, q, _h) = state.queue.counts();
            if r == 0 && q == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert_eq!(state.queue.counts(), (0, 0, 4));
        assert_eq!(state.queue.get_task(&req_ids[0]).unwrap().status(), QueueTaskStatus::Cancelled);
        assert_eq!(state.queue.get_task(&req_ids[1]).unwrap().status(), QueueTaskStatus::Completed);
        assert_eq!(state.queue.get_task(&req_ids[2]).unwrap().status(), QueueTaskStatus::Cancelled);
        assert_eq!(state.queue.get_task(&req_ids[3]).unwrap().status(), QueueTaskStatus::Completed);

        // 7. QueueGetParams restores full params including large base64 ref_image omitted from summary
        let gp_msg = json!({
            "type": "queue_get_params",
            "id": "gp-1",
            "request_id": req_ids[3],
        })
        .to_string();
        handle_ws_text_message(&gp_msg, &state, &tx, &jobs);
        let gp_resp: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(gp_resp["ok"], true);
        assert_eq!(gp_resp["data"]["params"]["prompt"], "task 3");
        assert_eq!(
            gp_resp["data"]["params"]["ref_image"],
            "data:image/png;base64,PAYLOAD_3"
        );

        // 8. AttachGenerate on completed task replays cached terminal result
        let att_msg = json!({
            "type": "attach_generate",
            "id": "att-done",
            "request_id": req_ids[1],
        })
        .to_string();
        handle_ws_text_message(&att_msg, &state, &tx, &jobs);
        let a1: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        let a2: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(a1["event"], "accepted");
        assert_eq!(a1["data"]["finished"], true);
        assert_eq!(a2["event"], "result");

        // 9. ClearHistory empties terminal history
        handle_ws_text_message(
            r#"{"type":"queue_clear_history","id":"clr-1"}"#,
            &state,
            &tx,
            &jobs,
        );
        let clr: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(clr["ok"], true);
        assert_eq!(clr["data"]["cleared_count"], 4);
        assert_eq!(state.queue.counts(), (0, 0, 0));

        // Clean shutdown
        state.shutting_down.store(true, Ordering::SeqCst);
        state.shutdown_notify.notify_waiters();
        let _ = fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn video_async_chunked_streaming_and_poster_thumb_sidecars() {
        let (state, tmp_root) = make_test_state();
        let out_dir = state.output_dir.clone().unwrap();
        let app = build_router(Arc::clone(&state));

        // Create a multi-chunk (> 2 * 64 KiB) synthetic MP4 payload with deterministic bytes
        let payload_len = FILE_STREAM_CHUNK_BYTES * 2 + 12345;
        let payload: Vec<u8> = (0..payload_len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 8)) & 0xff) as u8)
            .collect();
        let mp4_path = out_dir.join("clip.mp4");
        fs::write(&mp4_path, &payload).unwrap();

        // Persist full-res frame-0 .poster.jpg (320x180) and 160x160 .thumb.jpg sidecars immediately
        let rgb = vec![120u8; 320 * 180 * 3];
        let (poster_opt, thumb_opt) = write_video_preview_sidecars(&mp4_path, &rgb, 320, 180);
        assert!(poster_opt.is_some());
        assert!(thumb_opt.is_some());
        assert!(poster_path_for(&mp4_path).ends_with("clip.mp4.poster.jpg"));
        assert!(thumb_path_for(&mp4_path).ends_with("clip.mp4.thumb.jpg"));
        assert!(poster_path_for(&mp4_path).is_file());
        assert!(thumb_path_for(&mp4_path).is_file());

        // 1. /v1/outputs lists only clip.mp4 (excludes .poster.jpg / .thumb.jpg) with poster_url & thumb_url
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/v1/outputs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let outs: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(outs["items"].as_array().unwrap().len(), 1);
        let item = &outs["items"][0];
        let poster_url = item["poster_url"].as_str().unwrap();
        let thumb_url = item["thumb_url"].as_str().unwrap();
        assert!(poster_url.starts_with("/v1/outputs/clip.mp4?poster=1&v="));
        assert!(thumb_url.starts_with("/v1/outputs/clip.mp4?thumb=160&v="));

        // Direct GET of sidecar .poster.jpg / .thumb.jpg is hidden as 404
        for hidden in [
            "/v1/outputs/clip.mp4.poster.jpg",
            "/v1/outputs/clip.mp4.thumb.jpg",
        ] {
            let r = app
                .clone()
                .oneshot(Request::builder().uri(hidden).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::NOT_FOUND);
        }

        // 2. ?poster=1 returns full-resolution 320x180 JPEG + ETag/304 + immutable cache
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(poster_url).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "image/jpeg");
        assert!(resp.headers()[header::CACHE_CONTROL]
            .to_str()
            .unwrap()
            .contains("immutable"));
        let poster_etag = resp.headers()[header::ETAG].to_str().unwrap().to_string();
        let poster_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let poster_img = image::load_from_memory(&poster_bytes).unwrap();
        assert_eq!((poster_img.width(), poster_img.height()), (320, 180));

        let resp_304 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(poster_url)
                    .header(header::IF_NONE_MATCH, poster_etag)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_304.status(), StatusCode::NOT_MODIFIED);

        // 3. ?thumb=160 returns pre-generated 160x160 .thumb directly (even without real MP4 stream)
        let resp = app
            .clone()
            .oneshot(Request::builder().uri(thumb_url).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "image/jpeg");
        let thumb_bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let thumb_img = image::load_from_memory(&thumb_bytes).unwrap();
        assert_eq!((thumb_img.width(), thumb_img.height()), (160, 160));

        // 4. Full 200 OK async chunked stream preserves exact Content-Length & bytes
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/clip.mp4")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::ACCEPT_RANGES], "bytes");
        assert_eq!(
            resp.headers()[header::CONTENT_LENGTH],
            payload_len.to_string().as_str()
        );
        let full_body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(full_body.as_ref(), payload.as_slice());

        // 5. 206 Partial Content across chunk boundary (open-ended, closed, and suffix ranges)
        let start = FILE_STREAM_CHUNK_BYTES - 100;
        let end = FILE_STREAM_CHUNK_BYTES + 200;
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/clip.mp4")
                    .header(header::RANGE, format!("bytes={start}-{end}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            resp.headers()[header::CONTENT_RANGE],
            format!("bytes {start}-{end}/{payload_len}").as_str()
        );
        assert_eq!(
            resp.headers()[header::CONTENT_LENGTH],
            (end - start + 1).to_string().as_str()
        );
        let slice_body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(slice_body.as_ref(), &payload[start..=end]);

        // Open-ended range spanning multiple chunks
        let open_start = 1000usize;
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/clip.mp4")
                    .header(header::RANGE, format!("bytes={open_start}-"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            resp.headers()[header::CONTENT_LENGTH],
            (payload_len - open_start).to_string().as_str()
        );
        let open_body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(open_body.as_ref(), &payload[open_start..]);

        // Suffix range
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/clip.mp4")
                    .header(header::RANGE, "bytes=-512")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::PARTIAL_CONTENT);
        let suffix_body = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(suffix_body.as_ref(), &payload[payload_len - 512..]);

        // Unsatisfiable range returns 416
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/clip.mp4")
                    .header(header::RANGE, format!("bytes={}-", payload_len + 10))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::RANGE_NOT_SATISFIABLE);

        // 6. DELETE cleans up .mp4, .poster.jpg, and .thumb.jpg sidecars
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/outputs/clip.mp4")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!mp4_path.exists());
        assert!(!poster_path_for(&mp4_path).exists());
        assert!(!thumb_path_for(&mp4_path).exists());

        // 7. Nested image batch folder supports listing, meta_batch, delete_batch, and empty-dir cleanup
        let batch_dir = out_dir.join("krea2_t2i_20261230_213000_abcd");
        fs::create_dir_all(&batch_dir).unwrap();
        let (png_bytes, _) = encode_image_bytes(&vec![90u8; 64 * 64 * 3], 64, 64, "png", 1, 95, None).unwrap();
        let b1 = batch_dir.join("img_01_01.png");
        let b2 = batch_dir.join("img_01_02.png");
        fs::write(&b1, &png_bytes).unwrap();
        fs::write(&b2, &png_bytes).unwrap();

        let rel1 = "krea2_t2i_20261230_213000_abcd/img_01_01.png";
        let rel2 = "krea2_t2i_20261230_213000_abcd/img_01_02.png";
        let meta_batch_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/meta_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"filenames": [rel1, rel2], "favorite": true, "rating": 5}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(meta_batch_resp.status(), StatusCode::OK);
        let mb_json: Value = serde_json::from_slice(
            &meta_batch_resp.into_body().collect().await.unwrap().to_bytes(),
        )
        .unwrap();
        assert_eq!(mb_json["updated_count"], 2);

        // Recreating ServerState loads per-folder ratings.json directly (no rating.sqlite3 needed)
        assert!(batch_dir.join(ratings::RATINGS_FILENAME).is_file());
        assert!(!out_dir.join("rating.sqlite3").exists());
        let reloaded_state = ServerState::new(
            RecipeRegistry::with_compiled_recipes(),
            0,
            tmp_root.join("models"),
            Some(out_dir.clone()),
        )
        .unwrap();
        let reloaded_items = reloaded_state.list_outputs();
        assert_eq!(reloaded_items.len(), 2);
        assert!(reloaded_items
            .iter()
            .all(|it| it["favorite"] == true && it["rating"] == 5));

        let del_batch_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/outputs/delete_batch")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(json!({"filenames": [rel1, rel2]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_batch_resp.status(), StatusCode::OK);
        assert!(!batch_dir.exists());

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
