use crate::recipes::{LoadedRecipe, RecipeRegistry};
use crate::request::LoadRecipeRequest;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, Notify, OwnedMutexGuard, OwnedSemaphorePermit, Semaphore};

pub const MAX_PENDING_TASKS: usize = 256;
pub const MAX_HISTORY_TASKS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParallelMode {
    Auto,
    Dp,
    Pp,
}

impl ParallelMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "dp" | "data" | "data_parallel" => Ok(Self::Dp),
            "pp" | "pipeline" | "pipeline_parallel" => Ok(Self::Pp),
            other => bail!(
                "Invalid parallel mode '{other}' (expected 'auto', 'dp', or 'pp')"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dp => "dp",
            Self::Pp => "pp",
        }
    }
}

/// Parse a comma-separated CUDA device list (e.g. `"0,1"`) or fall back to a
/// single `device_id`. Deduplicates while preserving order.
pub fn parse_devices(devices_arg: Option<&str>, fallback_device: i32) -> Result<Vec<i32>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Some(raw) = devices_arg.map(str::trim).filter(|s| !s.is_empty()) {
        for part in raw.split(',') {
            let tok = part.trim();
            if tok.is_empty() {
                continue;
            }
            let id: i32 = tok
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid CUDA device ordinal '{tok}' in '{raw}'"))?;
            if id < 0 {
                bail!("CUDA device ordinal must be >= 0 (got {id})");
            }
            if seen.insert(id) {
                out.push(id);
            }
        }
        if out.is_empty() {
            bail!("--devices must specify at least one CUDA device ordinal");
        }
    } else {
        if fallback_device < 0 {
            bail!("CUDA device ordinal must be >= 0 (got {fallback_device})");
        }
        out.push(fallback_device);
    }
    Ok(out)
}

pub fn validate_devices_against_count(devices: &[i32], device_count: i32) -> Result<()> {
    if devices.is_empty() {
        bail!("At least one CUDA device is required");
    }
    if device_count <= 0 {
        bail!("No CUDA devices detected");
    }
    for &d in devices {
        if d < 0 || d >= device_count {
            bail!(
                "CUDA device {d} out of range (detected {device_count} device(s): 0..{})",
                device_count - 1
            );
        }
    }
    Ok(())
}

/// Resolve effective parallel strategy given requested mode, device list, and recipe.
pub fn resolve_parallel_mode(
    requested: ParallelMode,
    devices: &[i32],
    supports_pp: bool,
    prefer_pp_on_multi_gpu: bool,
) -> Result<ParallelMode> {
    if devices.len() <= 1 {
        return Ok(ParallelMode::Dp);
    }
    match requested {
        ParallelMode::Dp => Ok(ParallelMode::Dp),
        ParallelMode::Pp => {
            if !supports_pp {
                bail!("Requested parallel=pp, but this recipe does not support Pipeline Parallelism");
            }
            Ok(ParallelMode::Pp)
        }
        ParallelMode::Auto => {
            if supports_pp && prefer_pp_on_multi_gpu {
                Ok(ParallelMode::Pp)
            } else {
                Ok(ParallelMode::Dp)
            }
        }
    }
}

pub struct DpWorker {
    pub device_id: i32,
    pub label: String,
    pub recipe: Arc<dyn LoadedRecipe>,
    pub gate: Arc<tokio::sync::Mutex<()>>,
}

pub struct WorkerLease {
    pub device_id: i32,
    pub label: String,
    pub recipe: Arc<dyn LoadedRecipe>,
    _gate_guard: Option<OwnedMutexGuard<()>>,
    _permit: OwnedSemaphorePermit,
}

pub enum LoadedPool {
    DataParallel {
        devices: Vec<i32>,
        workers: Vec<Arc<DpWorker>>,
        permits: Arc<Semaphore>,
    },
    PipelineParallel {
        devices: Vec<i32>,
        label: String,
        recipe: Arc<dyn LoadedRecipe>,
        max_inflight: usize,
        permits: Arc<Semaphore>,
    },
}

impl LoadedPool {
    pub fn from_dp_workers(entries: Vec<(i32, Arc<dyn LoadedRecipe>)>) -> Self {
        let devices: Vec<i32> = entries.iter().map(|(d, _)| *d).collect();
        let count = entries.len().max(1);
        let workers: Vec<Arc<DpWorker>> = entries
            .into_iter()
            .map(|(device_id, recipe)| {
                Arc::new(DpWorker {
                    device_id,
                    label: format!("cuda:{device_id}"),
                    recipe,
                    gate: Arc::new(tokio::sync::Mutex::new(())),
                })
            })
            .collect();
        Self::DataParallel {
            devices,
            workers,
            permits: Arc::new(Semaphore::new(count)),
        }
    }

    pub fn from_pp(
        devices: Vec<i32>,
        recipe: Arc<dyn LoadedRecipe>,
        max_inflight: usize,
    ) -> Self {
        let max_inflight = max_inflight.max(1);
        let dev_str = devices
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("+");
        Self::PipelineParallel {
            devices,
            label: format!("PP cuda:{dev_str}"),
            recipe,
            max_inflight,
            permits: Arc::new(Semaphore::new(max_inflight)),
        }
    }

    /// Load a recipe across `devices` according to `requested_mode`.
    pub fn load(
        registry: &RecipeRegistry,
        devices: &[i32],
        requested_mode: ParallelMode,
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Self> {
        let desc = registry.get(&req.recipe)?;
        let prefer_pp = req.recipe.starts_with("minimax_h3/");
        let effective = resolve_parallel_mode(
            requested_mode,
            devices,
            desc.supports_pp(),
            prefer_pp,
        )?;
        match effective {
            ParallelMode::Pp => {
                let loaded = desc.load_pp(devices, models_dir, req, allow_absolute_paths)?;
                let max_inflight = (devices.len() * 2).max(2);
                Ok(Self::from_pp(devices.to_vec(), Arc::from(loaded), max_inflight))
            }
            ParallelMode::Dp | ParallelMode::Auto => {
                let mut entries = Vec::with_capacity(devices.len());
                for &dev_id in devices {
                    let loaded = desc.load(
                        dev_id,
                        models_dir,
                        req.clone(),
                        allow_absolute_paths,
                    )?;
                    entries.push((dev_id, Arc::from(loaded)));
                }
                Ok(Self::from_dp_workers(entries))
            }
        }
    }

    pub fn devices(&self) -> &[i32] {
        match self {
            Self::DataParallel { devices, .. } => devices,
            Self::PipelineParallel { devices, .. } => devices,
        }
    }

    pub fn parallel_mode(&self) -> ParallelMode {
        match self {
            Self::DataParallel { .. } => ParallelMode::Dp,
            Self::PipelineParallel { .. } => ParallelMode::Pp,
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            Self::DataParallel { devices, .. } if devices.len() <= 1 => "single",
            Self::DataParallel { .. } => "dp",
            Self::PipelineParallel { .. } => "pp",
        }
    }

    pub fn concurrency(&self) -> usize {
        match self {
            Self::DataParallel { workers, .. } => workers.len(),
            Self::PipelineParallel { max_inflight, .. } => *max_inflight,
        }
    }

    pub fn primary_recipe(&self) -> &Arc<dyn LoadedRecipe> {
        match self {
            Self::DataParallel { workers, .. } => &workers[0].recipe,
            Self::PipelineParallel { recipe, .. } => recipe,
        }
    }

    pub fn available_permits(&self) -> usize {
        match self {
            Self::DataParallel { permits, .. } => permits.available_permits(),
            Self::PipelineParallel { permits, .. } => permits.available_permits(),
        }
    }

    pub fn try_acquire_lease(&self) -> Option<WorkerLease> {
        match self {
            Self::DataParallel {
                workers, permits, ..
            } => {
                let permit = Arc::clone(permits).try_acquire_owned().ok()?;
                for w in workers {
                    if let Ok(guard) = Arc::clone(&w.gate).try_lock_owned() {
                        return Some(WorkerLease {
                            device_id: w.device_id,
                            label: w.label.clone(),
                            recipe: Arc::clone(&w.recipe),
                            _gate_guard: Some(guard),
                            _permit: permit,
                        });
                    }
                }
                None
            }
            Self::PipelineParallel {
                devices,
                label,
                recipe,
                permits,
                ..
            } => {
                let permit = Arc::clone(permits).try_acquire_owned().ok()?;
                Some(WorkerLease {
                    device_id: devices[0],
                    label: label.clone(),
                    recipe: Arc::clone(recipe),
                    _gate_guard: None,
                    _permit: permit,
                })
            }
        }
    }

    pub async fn acquire_lease(&self) -> Option<WorkerLease> {
        match self {
            Self::DataParallel {
                workers, permits, ..
            } => {
                let permit = Arc::clone(permits).acquire_owned().await.ok()?;
                for w in workers {
                    if let Ok(guard) = Arc::clone(&w.gate).try_lock_owned() {
                        return Some(WorkerLease {
                            device_id: w.device_id,
                            label: w.label.clone(),
                            recipe: Arc::clone(&w.recipe),
                            _gate_guard: Some(guard),
                            _permit: permit,
                        });
                    }
                }
                // Fallback if a lock is briefly releasing on another task.
                let w = &workers[0];
                let guard = Arc::clone(&w.gate).lock_owned().await;
                Some(WorkerLease {
                    device_id: w.device_id,
                    label: w.label.clone(),
                    recipe: Arc::clone(&w.recipe),
                    _gate_guard: Some(guard),
                    _permit: permit,
                })
            }
            Self::PipelineParallel {
                devices,
                label,
                recipe,
                permits,
                ..
            } => {
                let permit = Arc::clone(permits).acquire_owned().await.ok()?;
                Some(WorkerLease {
                    device_id: devices[0],
                    label: label.clone(),
                    recipe: Arc::clone(recipe),
                    _gate_guard: None,
                    _permit: permit,
                })
            }
        }
    }
}

// ============================================================================
// Persistent Server Task Queue (Queued -> Running -> Completed/Cancelled/Failed)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueTaskStatus {
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

impl QueueTaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// Stored full submission payload for execution and on-demand parameter restoration.
#[derive(Debug, Clone)]
pub struct QueuedTaskPayload {
    pub recipe: String,
    pub params: Value,
    pub return_base64: bool,
    pub save_name: Option<String>,
    pub batch_count: u32,
    pub batch_size: u32,
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Extract a schema-agnostic lightweight summary from opaque recipe `params`
/// without copying large base64 images/videos into frequent queue broadcasts.
pub fn extract_params_summary(params: &Value) -> Value {
    let mut out = serde_json::Map::new();
    let Some(obj) = params.as_object() else {
        return Value::Object(out);
    };

    if let Some(prompt) = obj.get("prompt").and_then(|v| v.as_str()) {
        let trimmed = prompt.trim();
        let preview: String = trimmed.chars().take(160).collect();
        out.insert("prompt".into(), json!(preview));
    } else if let Some(shots) = obj.get("shots").and_then(|v| v.as_array()) {
        if let Some(first_prompt) = shots
            .first()
            .and_then(|s| s.get("prompt"))
            .and_then(|v| v.as_str())
        {
            let preview: String = first_prompt.trim().chars().take(160).collect();
            out.insert("prompt".into(), json!(preview));
        }
    }

    for key in [
        "width",
        "height",
        "steps",
        "seed",
        "frames",
        "duration_sec",
        "fps",
        "upscale_factor",
        "guidance_scale",
        "cfg_scale",
    ] {
        if let Some(v) = obj.get(key) {
            if v.is_number() || v.is_string() || v.is_boolean() {
                out.insert(key.into(), v.clone());
            }
        }
    }

    if let Some(shots) = obj.get("shots").and_then(|v| v.as_array()) {
        if !shots.is_empty() {
            out.insert("shots_count".into(), json!(shots.len()));
        }
    }

    Value::Object(out)
}

struct QueueTaskMutable {
    status: QueueTaskStatus,
    stage: String,
    started_at_ms: Option<u64>,
    finished_at_ms: Option<u64>,
    worker_label: Option<String>,
    last_progress: Option<Value>,
    first_filename: Option<String>,
    output_filenames: Vec<String>,
    error: Option<String>,
    terminal: Option<(String, Value)>,
}

pub struct QueueTask {
    pub request_id: String,
    pub recipe: String,
    pub batch_count: u32,
    pub batch_size: u32,
    pub submitted_at_ms: u64,
    pub summary: Value,
    pub payload: QueuedTaskPayload,
    pub cancel: Arc<AtomicBool>,
    pub notify: Arc<Notify>,
    pub events: broadcast::Sender<(String, Value)>,
    state: StdMutex<QueueTaskMutable>,
}

impl QueueTask {
    fn new(request_id: String, payload: QueuedTaskPayload) -> Self {
        let submitted_at_ms = now_unix_ms();
        let summary = extract_params_summary(&payload.params);
        let (events, _) = broadcast::channel(128);
        Self {
            request_id,
            recipe: payload.recipe.clone(),
            batch_count: payload.batch_count,
            batch_size: payload.batch_size,
            submitted_at_ms,
            summary,
            payload,
            cancel: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
            events,
            state: StdMutex::new(QueueTaskMutable {
                status: QueueTaskStatus::Queued,
                stage: "queued".to_string(),
                started_at_ms: None,
                finished_at_ms: None,
                worker_label: None,
                last_progress: None,
                first_filename: None,
                output_filenames: Vec::new(),
                error: None,
                terminal: None,
            }),
        }
    }

    pub fn status(&self) -> QueueTaskStatus {
        self.state
            .lock()
            .map(|s| s.status)
            .unwrap_or(QueueTaskStatus::Failed)
    }

    pub fn mark_running(&self, worker_label: String) {
        if let Ok(mut st) = self.state.lock() {
            st.status = QueueTaskStatus::Running;
            st.stage = "started".to_string();
            st.started_at_ms = Some(now_unix_ms());
            st.worker_label = Some(worker_label);
        }
    }

    pub fn record_event(&self, ev_name: &str, mut payload: Value) {
        if ev_name == "accepted" {
            if let Some(obj) = payload.as_object_mut() {
                let started = self
                    .state
                    .lock()
                    .ok()
                    .and_then(|s| s.started_at_ms)
                    .unwrap_or(self.submitted_at_ms);
                obj.insert("started_at_ms".into(), json!(started));
            }
        }
        if let Ok(mut st) = self.state.lock() {
            match ev_name {
                "accepted" | "queued" | "started" => {
                    st.stage = ev_name.to_string();
                }
                "progress" => {
                    if let Some(stage) = payload.get("stage").and_then(|v| v.as_str()) {
                        st.stage = stage.to_string();
                    }
                    st.last_progress = Some(payload.clone());
                }
                "batch_completed" => {
                    if let Some(fname) = payload.get("first_filename").and_then(|v| v.as_str()) {
                        if st.first_filename.is_none() {
                            st.first_filename = Some(fname.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        let _ = self.events.send((ev_name.to_string(), payload));
    }

    pub fn mark_terminal(
        &self,
        status: QueueTaskStatus,
        ev_name: &str,
        payload: &Value,
        error: Option<String>,
    ) {
        if let Ok(mut st) = self.state.lock() {
            st.status = status;
            st.stage = status.as_str().to_string();
            st.finished_at_ms = Some(now_unix_ms());
            st.error = error;
            if status == QueueTaskStatus::Completed {
                if let Some(fname) = payload.get("filename").and_then(|v| v.as_str()) {
                    if st.first_filename.is_none() {
                        st.first_filename = Some(fname.to_string());
                    }
                }
                let mut files = Vec::new();
                if let Some(imgs) = payload.get("images").and_then(|v| v.as_array()) {
                    for it in imgs {
                        if let Some(f) = it.get("filename").and_then(|v| v.as_str()) {
                            files.push(f.to_string());
                        }
                    }
                } else if let Some(f) = payload.get("filename").and_then(|v| v.as_str()) {
                    files.push(f.to_string());
                }
                if !files.is_empty() {
                    if st.first_filename.is_none() {
                        st.first_filename = files.first().cloned();
                    }
                    st.output_filenames = files;
                }
            }
            st.terminal = Some((ev_name.to_string(), payload.clone()));
        }
    }

    pub fn emit_terminal(&self, ev_name: &str, payload: Value) {
        let _ = self.events.send((ev_name.to_string(), payload));
    }

    pub fn replay_snapshot(&self) -> (Option<(String, Value)>, Option<Value>, u64) {
        let Ok(st) = self.state.lock() else {
            return (None, None, self.submitted_at_ms);
        };
        (
            st.terminal.clone(),
            st.last_progress.clone(),
            st.started_at_ms.unwrap_or(self.submitted_at_ms),
        )
    }

    pub fn to_summary_json(&self, queue_position: Option<usize>) -> Value {
        let Ok(st) = self.state.lock() else {
            return json!({ "request_id": self.request_id, "recipe": self.recipe, "status": "failed" });
        };
        json!({
            "request_id": self.request_id,
            "recipe": self.recipe,
            "status": st.status.as_str(),
            "stage": st.stage,
            "queue_position": queue_position,
            "submitted_at_ms": self.submitted_at_ms,
            "started_at_ms": st.started_at_ms,
            "finished_at_ms": st.finished_at_ms,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "worker_label": st.worker_label,
            "summary": self.summary,
            "progress": st.last_progress,
            "first_filename": st.first_filename,
            "output_filenames": st.output_filenames,
            "error": st.error,
        })
    }

    /// Legacy `active_job` summary shape for backward compatibility in `server_info`.
    pub fn to_legacy_active_json(&self) -> Option<Value> {
        let st = self.state.lock().ok()?;
        if st.status != QueueTaskStatus::Running {
            return None;
        }
        Some(json!({
            "request_id": self.request_id,
            "recipe": self.recipe,
            "stage": st.stage,
            "started_at_ms": st.started_at_ms.unwrap_or(self.submitted_at_ms),
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "progress": st.last_progress,
            "first_batch_filename": st.first_filename,
            "worker_label": st.worker_label,
        }))
    }

    pub fn params_restore_json(&self) -> Value {
        json!({
            "request_id": self.request_id,
            "recipe": self.recipe,
            "params": self.payload.params,
            "batch_count": self.batch_count,
            "batch_size": self.batch_size,
            "save_name": self.payload.save_name,
        })
    }
}

#[derive(Default)]
struct TaskQueueInner {
    tasks: HashMap<String, Arc<QueueTask>>,
    running: Vec<String>,
    pending: VecDeque<String>,
    history: VecDeque<String>,
}

pub struct TaskQueue {
    inner: StdMutex<TaskQueueInner>,
    notify: Notify,
}

impl TaskQueue {
    pub fn new() -> Self {
        Self {
            inner: StdMutex::new(TaskQueueInner::default()),
            notify: Notify::new(),
        }
    }

    pub fn notified(&self) -> tokio::sync::futures::Notified<'_> {
        self.notify.notified()
    }

    pub fn wake(&self) {
        self.notify.notify_one();
    }

    #[cfg(test)]
    pub fn submit(
        &self,
        request_id: String,
        payload: QueuedTaskPayload,
    ) -> std::result::Result<(Arc<QueueTask>, usize), String> {
        let (task, pos, _) = self.submit_and_subscribe(request_id, payload)?;
        Ok((task, pos))
    }

    /// Atomically enqueue a task and subscribe to its event stream before the
    /// dispatcher can pop it, guaranteeing zero missed events.
    pub fn submit_and_subscribe(
        &self,
        request_id: String,
        payload: QueuedTaskPayload,
    ) -> std::result::Result<
        (Arc<QueueTask>, usize, broadcast::Receiver<(String, Value)>),
        String,
    > {
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| "Task queue lock poisoned.".to_string())?;
        if inner.pending.len() >= MAX_PENDING_TASKS {
            return Err(format!(
                "Task queue is full (max {MAX_PENDING_TASKS} queued tasks)."
            ));
        }
        let task = Arc::new(QueueTask::new(request_id.clone(), payload));
        let ev_rx = task.events.subscribe();
        let pos = inner.pending.len();
        inner.pending.push_back(request_id.clone());
        inner.tasks.insert(request_id, Arc::clone(&task));
        drop(inner);
        self.notify.notify_one();
        Ok((task, pos, ev_rx))
    }

    pub fn pop_next_pending(&self, worker_label: String) -> Option<Arc<QueueTask>> {
        let mut inner = self.inner.lock().ok()?;
        let req_id = inner.pending.pop_front()?;
        let task = inner.tasks.get(&req_id).cloned()?;
        task.mark_running(worker_label);
        inner.running.push(req_id);
        Some(task)
    }

    pub fn finish_task(
        &self,
        request_id: &str,
        status: QueueTaskStatus,
        ev_name: &str,
        payload: Value,
        error: Option<String>,
    ) -> Option<Arc<QueueTask>> {
        let mut inner = self.inner.lock().ok()?;
        inner.running.retain(|id| id != request_id);
        inner.pending.retain(|id| id != request_id);
        let task = inner.tasks.get(request_id).cloned()?;
        task.mark_terminal(status, ev_name, &payload, error);
        if !inner.history.iter().any(|id| id == request_id) {
            inner.history.push_front(request_id.to_string());
        }
        while inner.history.len() > MAX_HISTORY_TASKS {
            if let Some(evicted) = inner.history.pop_back() {
                inner.tasks.remove(&evicted);
            }
        }
        drop(inner);
        task.emit_terminal(ev_name, payload);
        self.notify.notify_one();
        Some(task)
    }

    /// Cancel a single task. Returns `(found, was_queued_immediately_removed)`.
    pub fn cancel_task(&self, request_id: &str, reason: &str) -> (bool, bool) {
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(_) => return (false, false),
        };
        if let Some(pos) = inner.pending.iter().position(|id| id == request_id) {
            inner.pending.remove(pos);
            if let Some(task) = inner.tasks.get(request_id).cloned() {
                task.cancel.store(true, Ordering::SeqCst);
                task.notify.notify_waiters();
                let payload = json!({
                    "request_id": request_id,
                    "reason": reason,
                });
                task.mark_terminal(
                    QueueTaskStatus::Cancelled,
                    "cancelled",
                    &payload,
                    Some(reason.to_string()),
                );
                inner.history.push_front(request_id.to_string());
                while inner.history.len() > MAX_HISTORY_TASKS {
                    if let Some(evicted) = inner.history.pop_back() {
                        inner.tasks.remove(&evicted);
                    }
                }
                drop(inner);
                task.emit_terminal("cancelled", payload);
                return (true, true);
            }
            return (true, true);
        }
        if inner.running.iter().any(|id| id == request_id) {
            if let Some(task) = inner.tasks.get(request_id) {
                task.cancel.store(true, Ordering::SeqCst);
                task.notify.notify_waiters();
                return (true, false);
            }
        }
        (false, false)
    }

    /// Cancel all queued and running tasks. Returns total affected count.
    pub fn cancel_all(&self, reason: &str) -> usize {
        let (pending_tasks, running_tasks): (Vec<Arc<QueueTask>>, Vec<Arc<QueueTask>>) = {
            let Ok(mut inner) = self.inner.lock() else {
                return 0;
            };
            let mut pend = Vec::new();
            while let Some(id) = inner.pending.pop_front() {
                if let Some(task) = inner.tasks.get(&id).cloned() {
                    task.cancel.store(true, Ordering::SeqCst);
                    task.notify.notify_waiters();
                    let payload = json!({
                        "request_id": id,
                        "reason": reason,
                    });
                    task.mark_terminal(
                        QueueTaskStatus::Cancelled,
                        "cancelled",
                        &payload,
                        Some(reason.to_string()),
                    );
                    inner.history.push_front(id);
                    pend.push(task);
                }
            }
            while inner.history.len() > MAX_HISTORY_TASKS {
                if let Some(evicted) = inner.history.pop_back() {
                    inner.tasks.remove(&evicted);
                }
            }
            let mut run = Vec::new();
            for id in &inner.running {
                if let Some(task) = inner.tasks.get(id).cloned() {
                    task.cancel.store(true, Ordering::SeqCst);
                    task.notify.notify_waiters();
                    run.push(task);
                }
            }
            (pend, run)
        };
        let count = pending_tasks.len() + running_tasks.len();
        for task in pending_tasks {
            task.emit_terminal(
                "cancelled",
                json!({
                    "request_id": task.request_id,
                    "reason": reason,
                }),
            );
        }
        count
    }

    /// Atomically reorder ONLY pending (queued) tasks according to `ordered_ids`.
    /// Unknown/running/finished IDs are ignored; unlisted pending IDs preserve
    /// their relative order after the listed ones.
    pub fn reorder_pending(&self, ordered_ids: &[String]) -> Vec<String> {
        let Ok(mut inner) = self.inner.lock() else {
            return Vec::new();
        };
        let pending_set: HashSet<String> = inner.pending.iter().cloned().collect();
        let mut next = VecDeque::with_capacity(inner.pending.len());
        let mut placed = HashSet::with_capacity(inner.pending.len());
        for id in ordered_ids {
            if pending_set.contains(id) && placed.insert(id.clone()) {
                next.push_back(id.clone());
            }
        }
        for id in &inner.pending {
            if placed.insert(id.clone()) {
                next.push_back(id.clone());
            }
        }
        inner.pending = next;
        inner.pending.iter().cloned().collect()
    }

    pub fn clear_history(&self) -> usize {
        let Ok(mut inner) = self.inner.lock() else {
            return 0;
        };
        let cleared = inner.history.len();
        while let Some(id) = inner.history.pop_front() {
            if !inner.running.iter().any(|r| r == &id)
                && !inner.pending.iter().any(|p| p == &id)
            {
                inner.tasks.remove(&id);
            }
        }
        cleared
    }

    pub fn get_task(&self, request_id: &str) -> Option<Arc<QueueTask>> {
        self.inner
            .lock()
            .ok()
            .and_then(|inner| inner.tasks.get(request_id).cloned())
    }

    pub fn get_params(&self, request_id: &str) -> Option<Value> {
        self.get_task(request_id).map(|t| t.params_restore_json())
    }

    pub fn pending_len(&self) -> usize {
        self.inner.lock().map(|i| i.pending.len()).unwrap_or(0)
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        self.inner
            .lock()
            .map(|i| (i.running.len(), i.pending.len(), i.history.len()))
            .unwrap_or((0, 0, 0))
    }

    pub fn first_running_legacy_json(&self) -> Option<Value> {
        let inner = self.inner.lock().ok()?;
        for id in &inner.running {
            if let Some(t) = inner.tasks.get(id) {
                if let Some(v) = t.to_legacy_active_json() {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn first_active_task(&self) -> Option<Arc<QueueTask>> {
        let inner = self.inner.lock().ok()?;
        if let Some(id) = inner.running.first() {
            return inner.tasks.get(id).cloned();
        }
        if let Some(id) = inner.pending.front() {
            return inner.tasks.get(id).cloned();
        }
        None
    }

    pub fn snapshot_json(&self) -> Value {
        let Ok(inner) = self.inner.lock() else {
            return json!({
                "running": [],
                "queued": [],
                "history": [],
                "counts": { "running": 0, "queued": 0, "history": 0 },
            });
        };
        let running: Vec<Value> = inner
            .running
            .iter()
            .filter_map(|id| inner.tasks.get(id).map(|t| t.to_summary_json(None)))
            .collect();
        let queued: Vec<Value> = inner
            .pending
            .iter()
            .enumerate()
            .filter_map(|(idx, id)| inner.tasks.get(id).map(|t| t.to_summary_json(Some(idx))))
            .collect();
        let history: Vec<Value> = inner
            .history
            .iter()
            .filter_map(|id| inner.tasks.get(id).map(|t| t.to_summary_json(None)))
            .collect();
        json!({
            "running": running,
            "queued": queued,
            "history": history,
            "counts": {
                "running": running.len(),
                "queued": queued.len(),
                "history": history.len(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_payload(prompt: &str) -> QueuedTaskPayload {
        QueuedTaskPayload {
            recipe: "krea2/t2i".to_string(),
            params: json!({
                "prompt": prompt,
                "width": 1024,
                "height": 1024,
                "steps": 8,
                "seed": 42,
                "image": "data:image/png;base64,HUGE_PAYLOAD_OMITTED_FROM_SUMMARY",
            }),
            return_base64: false,
            save_name: Some("auto".to_string()),
            batch_count: 1,
            batch_size: 1,
        }
    }

    #[test]
    fn parse_devices_deduplicates_and_validates() {
        assert_eq!(parse_devices(None, 0).unwrap(), vec![0]);
        assert_eq!(parse_devices(Some("1, 0, 1"), 0).unwrap(), vec![1, 0]);
        assert!(parse_devices(Some("-1"), 0).is_err());
        assert!(parse_devices(Some("abc"), 0).is_err());
        assert!(validate_devices_against_count(&[0, 1], 2).is_ok());
        assert!(validate_devices_against_count(&[0, 2], 2).is_err());
    }

    #[test]
    fn resolve_parallel_mode_respects_capabilities() {
        assert_eq!(
            resolve_parallel_mode(ParallelMode::Auto, &[0], true, true).unwrap(),
            ParallelMode::Dp
        );
        assert_eq!(
            resolve_parallel_mode(ParallelMode::Auto, &[0, 1], true, true).unwrap(),
            ParallelMode::Pp
        );
        assert_eq!(
            resolve_parallel_mode(ParallelMode::Auto, &[0, 1], false, true).unwrap(),
            ParallelMode::Dp
        );
        assert_eq!(
            resolve_parallel_mode(ParallelMode::Dp, &[0, 1], true, true).unwrap(),
            ParallelMode::Dp
        );
        assert!(resolve_parallel_mode(ParallelMode::Pp, &[0, 1], false, false).is_err());
    }

    #[test]
    fn task_queue_submit_reorder_cancel_and_params_restore() {
        let q = TaskQueue::new();
        let (t1, p1) = q.submit("r1".into(), sample_payload("first")).unwrap();
        let (_t2, p2) = q.submit("r2".into(), sample_payload("second")).unwrap();
        let (_t3, p3) = q.submit("r3".into(), sample_payload("third")).unwrap();
        assert_eq!((p1, p2, p3), (0, 1, 2));

        // Summary must omit huge base64 image fields while params restore preserves them.
        assert!(t1.summary.get("image").is_none());
        assert_eq!(t1.summary["prompt"], "first");
        let restored = q.get_params("r1").unwrap();
        assert_eq!(
            restored["params"]["image"],
            "data:image/png;base64,HUGE_PAYLOAD_OMITTED_FROM_SUMMARY"
        );

        // Start r1 on cuda:0 -> pending is now [r2, r3]
        let popped = q.pop_next_pending("cuda:0".into()).unwrap();
        assert_eq!(popped.request_id, "r1");
        assert_eq!(popped.status(), QueueTaskStatus::Running);

        // Reorder pending to [r3, r2]; running r1 is unaffected
        let new_order = q.reorder_pending(&["r3".into(), "r1".into(), "r2".into()]);
        assert_eq!(new_order, vec!["r3".to_string(), "r2".to_string()]);

        // Cancel queued r2 -> immediately removed to history without cancelling r1 or r3
        let (found, removed) = q.cancel_task("r2", "user cancelled");
        assert!(found && removed);
        assert!(!popped.cancel.load(Ordering::SeqCst));
        assert_eq!(q.counts(), (1, 1, 1));

        // Next popped must be r3
        let next = q.pop_next_pending("cuda:1".into()).unwrap();
        assert_eq!(next.request_id, "r3");

        // Complete r1 and clear history
        q.finish_task(
            "r1",
            QueueTaskStatus::Completed,
            "result",
            json!({ "request_id": "r1", "filename": "out.png" }),
            None,
        );
        assert_eq!(q.counts(), (1, 0, 2));
        assert_eq!(q.clear_history(), 2);
        assert_eq!(q.counts(), (1, 0, 0));
    }
}
