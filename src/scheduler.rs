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
use tokio::sync::{broadcast, Notify, OwnedSemaphorePermit, Semaphore};

pub const MAX_PENDING_TASKS: usize = 256;
pub const MAX_HISTORY_TASKS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelTopology {
    /// Data-parallel replica count (`--dp <n>`, default 1).
    pub dp: usize,
    /// Pipeline-parallel stages per replica (`--pp <m>`, default 1).
    pub pp: usize,
}

impl Default for ParallelTopology {
    fn default() -> Self {
        Self { dp: 1, pp: 1 }
    }
}

impl ParallelTopology {
    pub fn validate(self) -> Result<()> {
        if self.dp == 0 {
            bail!("--dp must be >= 1");
        }
        if self.pp == 0 {
            bail!("--pp must be >= 1");
        }
        Ok(())
    }

    pub fn world_size(self) -> usize {
        self.dp.saturating_mul(self.pp)
    }

    pub fn format_label(self) -> String {
        format!("dp={},pp={}", self.dp, self.pp)
    }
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
                "CUDA device {d} out of range (detected {device_count} visible device(s): 0..{})",
                device_count - 1
            );
        }
    }
    Ok(())
}

/// Resolve the active visible CUDA device list (`0..(dp * pp)`) from `--dp` / `--pp`
/// and `cuda_device_count()` (which respects `CUDA_VISIBLE_DEVICES`).
pub fn resolve_cli_devices(topology: ParallelTopology, device_count: i32) -> Result<Vec<i32>> {
    topology.validate()?;
    if device_count <= 0 {
        bail!("No visible CUDA devices detected (check CUDA_VISIBLE_DEVICES)");
    }
    let req_world = topology.world_size();
    if req_world > device_count as usize {
        bail!(
            "Topology ({}) requires {} GPU(s), but only {} visible CUDA device(s) detected (check CUDA_VISIBLE_DEVICES)",
            topology.format_label(),
            req_world,
            device_count
        );
    }
    let devices: Vec<i32> = (0..req_world as i32).collect();
    validate_devices_against_count(&devices, device_count)?;
    Ok(devices)
}

/// Resolve automatic `(dp, pp)` topology for a recipe across `visible_gpu_count`
/// GPUs with per-GPU capacity `min_gpu_vram_mib`:
/// - DP is the default (`dp = visible_gpu_count, pp = 1`) for all models that fit comfortably on one card.
/// - PP is the automatic fallback when `supports_pp` is true and per-GPU VRAM is below
///   `pp_fallback_vram_mib` (e.g. 20 GB RTX 3080 running 21 GB MiniMax H3 -> `dp = W/2, pp = 2`).
pub fn resolve_auto_topology(
    visible_gpu_count: usize,
    min_gpu_vram_mib: u64,
    supports_pp: bool,
    pp_fallback_vram_mib: u64,
) -> ParallelTopology {
    if visible_gpu_count <= 1 {
        return ParallelTopology { dp: 1, pp: 1 };
    }
    let needs_pp_fallback = supports_pp
        && pp_fallback_vram_mib > 0
        && min_gpu_vram_mib > 0
        && min_gpu_vram_mib < pp_fallback_vram_mib;
    if needs_pp_fallback {
        let min_pp = ((pp_fallback_vram_mib + min_gpu_vram_mib - 1) / min_gpu_vram_mib)
            .max(2) as usize;
        let pp = if min_pp >= visible_gpu_count {
            visible_gpu_count
        } else {
            (min_pp..=visible_gpu_count)
                .find(|&p| visible_gpu_count % p == 0)
                .unwrap_or(min_pp)
        };
        let dp = (visible_gpu_count / pp).max(1);
        ParallelTopology { dp, pp }
    } else {
        ParallelTopology {
            dp: visible_gpu_count,
            pp: 1,
        }
    }
}

/// Resolve dynamic load-time `(dp, pp)` given optional overrides from `LoadRecipeRequest`.
/// Both `None` -> automatic VRAM-aware decision (`resolve_auto_topology`).
/// Explicit `dp` / `pp` -> validates `dp * pp <= visible_gpu_count` and PP capability.
pub fn resolve_dynamic_load_topology(
    req_dp: Option<usize>,
    req_pp: Option<usize>,
    visible_gpu_count: usize,
    min_gpu_vram_mib: u64,
    supports_pp: bool,
    pp_fallback_vram_mib: u64,
) -> Result<ParallelTopology> {
    if visible_gpu_count == 0 {
        bail!("No visible CUDA devices detected (check CUDA_VISIBLE_DEVICES)");
    }
    let topo = match (req_dp, req_pp) {
        (None, None) => resolve_auto_topology(
            visible_gpu_count,
            min_gpu_vram_mib,
            supports_pp,
            pp_fallback_vram_mib,
        ),
        (Some(dp), Some(pp)) => ParallelTopology { dp, pp },
        (Some(dp), None) => ParallelTopology { dp, pp: 1 },
        (None, Some(pp)) => ParallelTopology { dp: 1, pp },
    };
    topo.validate()?;
    if topo.world_size() > visible_gpu_count {
        bail!(
            "Requested dp={} pp={} requires {} GPU(s), but only {} visible CUDA device(s) available",
            topo.dp,
            topo.pp,
            topo.world_size(),
            visible_gpu_count
        );
    }
    if topo.pp > 1 && !supports_pp {
        bail!(
            "Requested pp={}, but this recipe does not support Pipeline Parallelism",
            topo.pp
        );
    }
    Ok(topo)
}

/// Validate `(dp, pp)` against the configured devices and recipe capabilities.
pub fn validate_recipe_topology(
    topology: ParallelTopology,
    devices: &[i32],
    supports_pp: bool,
) -> Result<(usize, usize)> {
    topology.validate()?;
    if topology.world_size() != devices.len() {
        bail!(
            "Requested --dp {} --pp {} requires {} GPU(s), but {} device(s) configured ({:?})",
            topology.dp,
            topology.pp,
            topology.world_size(),
            devices.len(),
            devices
        );
    }
    if topology.pp > 1 && !supports_pp {
        bail!(
            "Requested --pp {}, but this recipe does not support Pipeline Parallelism",
            topology.pp
        );
    }
    Ok((topology.dp, topology.pp))
}

pub struct ReplicaGroup {
    pub devices: Vec<i32>,
    pub label: String,
    pub recipe: Arc<dyn LoadedRecipe>,
    pub max_inflight: usize,
    pub permits: Arc<Semaphore>,
}

pub struct WorkerLease {
    pub device_id: i32,
    pub devices: Vec<i32>,
    pub label: String,
    pub recipe: Arc<dyn LoadedRecipe>,
    _replica_permit: OwnedSemaphorePermit,
    _total_permit: OwnedSemaphorePermit,
}

pub struct LoadedPool {
    devices: Vec<i32>,
    dp_size: usize,
    pp_size: usize,
    replicas: Vec<Arc<ReplicaGroup>>,
    total_concurrency: usize,
    total_permits: Arc<Semaphore>,
}

impl LoadedPool {
    #[cfg(test)]
    pub fn from_dp_workers(entries: Vec<(i32, Arc<dyn LoadedRecipe>)>) -> Self {
        let devices: Vec<i32> = entries.iter().map(|(d, _)| *d).collect();
        let dp_size = entries.len().max(1);
        let replicas: Vec<Arc<ReplicaGroup>> = entries
            .into_iter()
            .map(|(device_id, recipe)| {
                Arc::new(ReplicaGroup {
                    devices: vec![device_id],
                    label: format!("cuda:{device_id}"),
                    recipe,
                    max_inflight: 1,
                    permits: Arc::new(Semaphore::new(1)),
                })
            })
            .collect();
        let total_concurrency = replicas.len().max(1);
        Self {
            devices,
            dp_size,
            pp_size: 1,
            replicas,
            total_concurrency,
            total_permits: Arc::new(Semaphore::new(total_concurrency)),
        }
    }

    pub fn from_replicas(
        devices: Vec<i32>,
        dp_size: usize,
        pp_size: usize,
        replicas: Vec<Arc<ReplicaGroup>>,
    ) -> Self {
        let total_concurrency: usize = replicas.iter().map(|r| r.max_inflight).sum::<usize>().max(1);
        Self {
            devices,
            dp_size,
            pp_size,
            replicas,
            total_concurrency,
            total_permits: Arc::new(Semaphore::new(total_concurrency)),
        }
    }

    /// Load a recipe across `devices` according to `topology` (`--dp <n> --pp <m>`).
    pub fn load(
        registry: &RecipeRegistry,
        devices: &[i32],
        topology: ParallelTopology,
        models_dir: &Path,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Self> {
        let desc = registry.get(&req.recipe)?;
        let (dp_size, pp_size) =
            validate_recipe_topology(topology, devices, desc.supports_pp())?;

        let mut replicas = Vec::with_capacity(dp_size);
        for chunk in devices.chunks_exact(pp_size) {
            if pp_size > 1 {
                let loaded =
                    desc.load_pp(chunk, models_dir, req.clone(), allow_absolute_paths)?;
                let max_inflight = (pp_size * 2).max(2);
                let dev_str = chunk
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("+");
                replicas.push(Arc::new(ReplicaGroup {
                    devices: chunk.to_vec(),
                    label: format!("PP cuda:{dev_str}"),
                    recipe: Arc::from(loaded),
                    max_inflight,
                    permits: Arc::new(Semaphore::new(max_inflight)),
                }));
            } else {
                let dev_id = chunk[0];
                let loaded =
                    desc.load(dev_id, models_dir, req.clone(), allow_absolute_paths)?;
                replicas.push(Arc::new(ReplicaGroup {
                    devices: vec![dev_id],
                    label: format!("cuda:{dev_id}"),
                    recipe: Arc::from(loaded),
                    max_inflight: 1,
                    permits: Arc::new(Semaphore::new(1)),
                }));
            }
        }
        Ok(Self::from_replicas(
            devices.to_vec(),
            dp_size,
            pp_size,
            replicas,
        ))
    }

    pub fn devices(&self) -> &[i32] {
        &self.devices
    }

    pub fn dp_size(&self) -> usize {
        self.dp_size
    }

    pub fn pp_size(&self) -> usize {
        self.pp_size
    }

    pub fn has_pp(&self) -> bool {
        self.pp_size > 1
    }

    pub fn mode_label(&self) -> String {
        match (self.dp_size, self.pp_size) {
            (1, 1) => "single".to_string(),
            (_, 1) => "dp".to_string(),
            (1, _) => "pp".to_string(),
            (dp, pp) => format!("dp{dp}xpp{pp}"),
        }
    }

    pub fn concurrency(&self) -> usize {
        self.total_concurrency
    }

    pub fn primary_recipe(&self) -> &Arc<dyn LoadedRecipe> {
        &self.replicas[0].recipe
    }

    pub fn available_permits(&self) -> usize {
        self.total_permits.available_permits()
    }

    fn pick_least_loaded_replica(&self) -> &Arc<ReplicaGroup> {
        self.replicas
            .iter()
            .max_by_key(|r| r.permits.available_permits())
            .unwrap_or(&self.replicas[0])
    }

    pub fn try_acquire_lease(&self) -> Option<WorkerLease> {
        let total_permit = Arc::clone(&self.total_permits).try_acquire_owned().ok()?;
        // Try least-loaded replica first, then scan any other replica with a free permit.
        let mut order: Vec<&Arc<ReplicaGroup>> = self.replicas.iter().collect();
        order.sort_by(|a, b| b.permits.available_permits().cmp(&a.permits.available_permits()));
        for rep in order {
            if let Ok(rep_permit) = Arc::clone(&rep.permits).try_acquire_owned() {
                return Some(WorkerLease {
                    device_id: rep.devices[0],
                    devices: rep.devices.clone(),
                    label: rep.label.clone(),
                    recipe: Arc::clone(&rep.recipe),
                    _replica_permit: rep_permit,
                    _total_permit: total_permit,
                });
            }
        }
        None
    }

    pub async fn acquire_lease(&self) -> Option<WorkerLease> {
        let total_permit = Arc::clone(&self.total_permits).acquire_owned().await.ok()?;
        // Try non-blocking acquisition on the least-loaded replica first.
        let mut order: Vec<&Arc<ReplicaGroup>> = self.replicas.iter().collect();
        order.sort_by(|a, b| b.permits.available_permits().cmp(&a.permits.available_permits()));
        for rep in &order {
            if let Ok(rep_permit) = Arc::clone(&rep.permits).try_acquire_owned() {
                return Some(WorkerLease {
                    device_id: rep.devices[0],
                    devices: rep.devices.clone(),
                    label: rep.label.clone(),
                    recipe: Arc::clone(&rep.recipe),
                    _replica_permit: rep_permit,
                    _total_permit: total_permit,
                });
            }
        }
        // Fallback if a replica permit is briefly releasing.
        let rep = self.pick_least_loaded_replica();
        let rep_permit = Arc::clone(&rep.permits).acquire_owned().await.ok()?;
        Some(WorkerLease {
            device_id: rep.devices[0],
            devices: rep.devices.clone(),
            label: rep.label.clone(),
            recipe: Arc::clone(&rep.recipe),
            _replica_permit: rep_permit,
            _total_permit: total_permit,
        })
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
    fn resolve_cli_devices_and_dp_pp_topology() {
        assert!(validate_devices_against_count(&[0, 1], 2).is_ok());
        assert!(validate_devices_against_count(&[0, 2], 2).is_err());

        // Default topology is dp=1, pp=1 -> visible cuda:0
        assert_eq!(ParallelTopology::default(), ParallelTopology { dp: 1, pp: 1 });
        assert_eq!(
            resolve_cli_devices(ParallelTopology::default(), 2).unwrap(),
            vec![0]
        );

        // Explicit --dp 2 / --pp 2 / --dp 2 --pp 2 select 0..(dp*pp)
        assert_eq!(
            resolve_cli_devices(ParallelTopology { dp: 2, pp: 1 }, 2).unwrap(),
            vec![0, 1]
        );
        assert_eq!(
            resolve_cli_devices(ParallelTopology { dp: 1, pp: 2 }, 2).unwrap(),
            vec![0, 1]
        );
        assert_eq!(
            resolve_cli_devices(ParallelTopology { dp: 2, pp: 2 }, 4).unwrap(),
            vec![0, 1, 2, 3]
        );
        // Errors on insufficient visible GPUs or zero values
        assert!(resolve_cli_devices(ParallelTopology { dp: 2, pp: 2 }, 2).is_err());
        assert!(resolve_cli_devices(ParallelTopology { dp: 0, pp: 1 }, 2).is_err());
        assert!(resolve_cli_devices(ParallelTopology { dp: 1, pp: 0 }, 2).is_err());
        assert!(resolve_cli_devices(ParallelTopology::default(), 0).is_err());

        // Recipe topology validation
        assert_eq!(
            validate_recipe_topology(ParallelTopology { dp: 1, pp: 1 }, &[0], false).unwrap(),
            (1, 1)
        );
        assert_eq!(
            validate_recipe_topology(ParallelTopology { dp: 2, pp: 1 }, &[0, 1], false).unwrap(),
            (2, 1)
        );
        assert_eq!(
            validate_recipe_topology(ParallelTopology { dp: 1, pp: 2 }, &[0, 1], true).unwrap(),
            (1, 2)
        );
        assert_eq!(
            validate_recipe_topology(ParallelTopology { dp: 2, pp: 2 }, &[0, 1, 2, 3], true)
                .unwrap(),
            (2, 2)
        );
        assert!(
            validate_recipe_topology(ParallelTopology { dp: 1, pp: 2 }, &[0, 1], false).is_err()
        );

        // VRAM-aware auto topology: DP by default, PP fallback only when VRAM < threshold
        // Small image model on 2x 20GB -> DPx2
        assert_eq!(
            resolve_auto_topology(2, 20480, false, 0),
            ParallelTopology { dp: 2, pp: 1 }
        );
        // MiniMax H3 (28 GiB threshold) on 2x 20GB -> PP-2 fallback
        assert_eq!(
            resolve_auto_topology(2, 20480, true, 28 * 1024),
            ParallelTopology { dp: 1, pp: 2 }
        );
        // MiniMax H3 on 4x 20GB -> orthogonal DP2xPP2
        assert_eq!(
            resolve_auto_topology(4, 20480, true, 28 * 1024),
            ParallelTopology { dp: 2, pp: 2 }
        );
        // MiniMax H3 on 2x 48GB (fits single card!) -> DPx2
        assert_eq!(
            resolve_auto_topology(2, 49152, true, 28 * 1024),
            ParallelTopology { dp: 2, pp: 1 }
        );
        // Dynamic load override: single GPU on 2-GPU host allowed cleanly
        assert_eq!(
            resolve_dynamic_load_topology(Some(1), Some(1), 2, 20480, true, 28 * 1024).unwrap(),
            ParallelTopology { dp: 1, pp: 1 }
        );
        // Reject PP override on non-PP recipe or exceeding visible GPUs
        assert!(resolve_dynamic_load_topology(None, Some(2), 2, 20480, false, 0).is_err());
        assert!(resolve_dynamic_load_topology(Some(2), Some(2), 2, 20480, true, 28 * 1024).is_err());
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
