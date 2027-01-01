// Wire protocol DTOs & schema contracts mirroring `src/server.rs` and `src/recipes/*`.
// Layer boundary: zero React, DOM, localStorage, or UI i18n dependencies.

export type ConnectionState = "connecting" | "online" | "offline";

export interface ConnectionSnapshot {
  state: ConnectionState;
  error: string | null;
  latencyMs: number | null;
}

export interface SelectOption {
  value: string;
  label: string;
}

export interface ResolutionPreset {
  label: string;
  tag: string;
  width: number;
  height: number;
}

export interface FieldSpec {
  key: string;
  label: string;
  group: "primary" | "sampling" | "advanced" | string;
  widget:
    | "textarea"
    | "text"
    | "integer"
    | "number"
    | "seed"
    | "boolean"
    | "select"
    | "resolution"
    | "image"
    | "image_list"
    | "video_list"
    | "audio_list"
    | "storyboard"
    | string;
  default: unknown;
  required?: boolean;
  placeholder?: string;
  description?: string;
  rows?: number;
  min?: number;
  max?: number;
  step?: number;
  options?: SelectOption[];
  width_key?: string;
  height_key?: string;
  presets?: ResolutionPreset[];
}

export interface ModelFieldSpec {
  key: string;
  label: string;
  kind: "model_file" | "lora_list" | string;
  category: string;
  required: boolean;
}

export interface LoraEntry {
  name?: string;
  path?: string;
  strength: number;
}

export interface PipelineNode {
  id: string;
  stage: string;
  title: string;
  subtitle: string;
  kind: "input" | "encoder" | "adapter" | "diffusion" | "decoder" | "output";
  precision: string;
  items?: LoraEntry[];
  details: Record<string, string>;
}

export interface PipelineEdge {
  from: string;
  to: string;
  label: string;
}

export interface PipelineSpec {
  nodes: PipelineNode[];
  edges: PipelineEdge[];
}

export interface LoadRecipePayload {
  recipe: string;
  residency: string;
  models: Record<string, unknown>;
  dp?: number;
  pp?: number;
}

export interface MditRequestDocument {
  recipe: string;
  residency?: string;
  models?: Record<string, unknown>;
  params?: Record<string, unknown>;
}

export interface RecipeEntry {
  id: string;
  family: string;
  label: string;
  description: string;
  active: boolean;
  loaded: boolean;
  supports_pp?: boolean;
  auto_dp?: number;
  auto_pp?: number;
  residency_options: string[];
  model_schema: ModelFieldSpec[];
  request_schema: FieldSpec[];
  default_load: LoadRecipePayload;
  default_params: Record<string, unknown>;
  residency: string | null;
  startup_load_ms: number | null;
  active_models: Record<string, unknown> | null;
  pipeline: PipelineSpec | null;
}

export interface ActiveJobInfo {
  request_id: string;
  recipe: string;
  stage: string;
  started_at_ms: number;
  batch_count: number;
  batch_size: number;
  progress?: GenerateProgressEvent | null;
  first_batch_filename?: string | null;
  attached_clients?: number;
}

export type QueueTaskStatus =
  | "queued"
  | "running"
  | "completed"
  | "cancelled"
  | "failed";

export interface QueueCounts {
  running: number;
  queued: number;
  history: number;
}

export interface QueueTaskParamsSummary {
  prompt?: string;
  width?: number;
  height?: number;
  steps?: number;
  seed?: number;
  frames?: number;
  duration_sec?: number;
  fps?: number;
  upscale_factor?: number;
  shots_count?: number;
  [key: string]: unknown;
}

export interface QueueTaskSummary {
  request_id: string;
  recipe: string;
  status: QueueTaskStatus;
  stage: string;
  queue_position: number | null;
  submitted_at_ms: number;
  started_at_ms: number | null;
  finished_at_ms: number | null;
  batch_count: number;
  batch_size: number;
  worker_label: string | null;
  summary: QueueTaskParamsSummary;
  progress: GenerateProgressEvent | null;
  first_filename: string | null;
  output_filenames: string[];
  error: string | null;
}

export interface QueueSnapshot {
  running: QueueTaskSummary[];
  queued: QueueTaskSummary[];
  history: QueueTaskSummary[];
  counts: QueueCounts;
}

export interface QueueProgressEvent {
  request_id: string;
  progress: GenerateProgressEvent;
}

export interface QueueSubmitResponse {
  request_id: string;
  status: QueueTaskStatus;
  queue_position: number;
  task: QueueTaskSummary;
  queue: QueueSnapshot;
}

export interface QueueCancelResponse {
  request_id: string;
  cancelled: boolean;
  queue: QueueSnapshot;
}

export interface QueueCancelAllResponse {
  cancelled_count: number;
  queue: QueueSnapshot;
}

export interface QueueReorderResponse {
  ordered_ids: string[];
  queue: QueueSnapshot;
}

export interface QueueTaskParamsResponse {
  request_id: string;
  recipe: string;
  params: Record<string, unknown>;
  batch_count: number;
  batch_size: number;
  save_name?: string | null;
}

export interface QueueClearHistoryResponse {
  cleared_count: number;
  queue: QueueSnapshot;
}

export interface ServerInfo {
  status: string;
  runtime?: string;
  device: number;
  devices?: number[];
  default_devices?: number[];
  visible_gpu_count?: number;
  gpu_vram_mib?: number;
  dp?: number | null;
  pp?: number | null;
  parallel_mode?: string;
  concurrency?: number;
  recipe: string | null;
  residency: string | null;
  startup_load_ms: number;
  loading_recipe: string | null;
  busy: boolean;
  active_requests: number;
  active_job?: ActiveJobInfo | null;
  queue_counts?: QueueCounts;
  models_dir: string;
  output_dir: string | null;
  active_models: Record<string, unknown> | null;
  pipeline: PipelineSpec | null;
  available_recipes: RecipeEntry[];
}

export interface ScannedModels {
  models_dir: string;
  categories: Record<string, string[]>;
}

export interface BatchMeta {
  id: string;
  index: number;
  size: number;
  batch_index?: number;
  batch_count?: number;
}

export interface StoryboardShotInput {
  prompt: string;
  duration_sec?: number | null;
  seed?: number | null;
}

export interface StoryboardMeta {
  role: "final" | "shot" | string;
  shot_index?: number;
  shot_count?: number;
  folder?: string;
  transition?: string;
  transition_sec?: number;
  audio_loudnorm?: boolean;
  scripts?: string[];
}

export interface OutputMeta {
  recipe?: string;
  residency?: string;
  models?: Record<string, unknown>;
  params?: Record<string, unknown>;
  batch?: BatchMeta;
  storyboard?: StoryboardMeta;
  // Backward-read tolerance for previously saved outputs
  prompt?: string;
  seed?: number;
  width?: number;
  height?: number;
  frames?: number;
  fps?: number;
  duration_sec?: number;
  audio_sample_rate?: number;
  audio_channels?: number;
  timings?: Record<string, number>;
  created_at_ms?: number;
}

export interface OutputItem {
  filename: string;
  url: string;
  thumb_url?: string;
  poster_url?: string;
  mime_type: string;
  size_bytes: number;
  width: number | null;
  height: number | null;
  frames?: number | null;
  fps?: number | null;
  duration_sec?: number | null;
  modified_ms: number;
  favorite?: boolean;
  rating?: number;
  meta: OutputMeta | null;
}

export function isVideoOutput(
  item: { mime_type?: string | null; filename?: string | null } | null | undefined,
): boolean {
  if (!item) return false;
  if (item.mime_type && item.mime_type.toLowerCase().startsWith("video/")) {
    return true;
  }
  const low = item.filename?.toLowerCase() ?? "";
  return low.endsWith(".mp4") || low.endsWith(".mkv");
}

export function videoPosterUrl(
  item: { url: string; poster_url?: string | null; modified_ms?: number | null } | null | undefined,
): string | undefined {
  if (!item) return undefined;
  if (item.poster_url) return item.poster_url;
  const sep = item.url.includes("?") ? "&" : "?";
  const v = item.modified_ms ? `&v=${item.modified_ms}` : "";
  return `${item.url}${sep}poster=1${v}`;
}

export interface OutputsListResponse {
  output_dir: string | null;
  items: OutputItem[];
}

export interface DeleteOutputResponse {
  deleted: boolean;
  filename: string;
}

export interface DeleteBatchResponse {
  deleted_count: number;
  filenames: string[];
}

export interface OutputMetaPatch {
  favorite?: boolean;
  rating?: number;
}

export interface UpdateOutputMetaResponse {
  filename: string;
  favorite: boolean;
  rating: number;
}

export interface UpdateOutputMetaBatchResponse {
  updated_count: number;
  filenames: string[];
  favorite?: boolean | null;
  rating?: number | null;
}

export interface CancelRequestResponse {
  request_id: string;
  cancelled: boolean;
}

export interface CancelAllResponse {
  cancelled_count: number;
}

export interface GenerateProgressEvent {
  request_id?: string;
  stage: string;
  step: number;
  total_steps: number;
  step_ms: number;
  progress: number;
  shot_index?: number;
  shot_count?: number;
  shot_progress?: number;
  batch_index?: number;
  batch_count?: number;
  batch_progress?: number;
  image_index?: number;
  batch_size?: number;
}

export interface GenerateBatchCompletedEvent {
  request_id: string;
  batch_index: number;
  batch_count: number;
  batch_size: number;
  batch_id?: string | null;
  filenames: string[];
  first_filename?: string | null;
}

export interface GenerateRequest {
  recipe: string;
  params: Record<string, unknown>;
  save_name?: string | null;
  return_base64?: boolean;
  batch_count?: number;
  batch_size?: number;
}

export interface GenerateResultImage {
  width: number;
  height: number;
  seed: number;
  mime_type: string;
  image_bytes: number;
  frames?: number;
  fps?: number;
  duration_sec?: number;
  batch_id?: string;
  batch_index?: number;
  image_index?: number;
  saved_path?: string;
  filename?: string;
  url?: string;
  thumb_url?: string;
  poster_url?: string;
  image_base64?: string;
}

export interface GenerateResult {
  request_id: string;
  recipe: string;
  width: number;
  height: number;
  seed: number;
  mime_type: string;
  image_bytes: number;
  frames?: number;
  fps?: number;
  duration_sec?: number;
  timings: Record<string, number>;
  saved_path?: string;
  filename?: string;
  url?: string;
  thumb_url?: string;
  poster_url?: string;
  image_base64?: string;
  batch_count?: number;
  batch_size?: number;
  total_images?: number;
  images?: GenerateResultImage[];
}

export interface GenerateAcceptedMeta {
  recipe?: string;
  batch_count?: number;
  batch_size?: number;
  started_at_ms?: number;
  attached?: boolean;
  finished?: boolean;
  first_batch_filename?: string | null;
}

export interface StreamCallbacks {
  onAccepted?: (requestId: string, meta?: GenerateAcceptedMeta) => void;
  onQueued?: (payload: { request_id: string }) => void;
  onStarted?: (payload: Record<string, unknown>) => void;
  onProgress?: (payload: GenerateProgressEvent) => void;
  onBatchCompleted?: (payload: GenerateBatchCompletedEvent) => void;
  onResult?: (payload: GenerateResult) => void;
  onCancelled?: (reason: string) => void;
  onError?: (message: string) => void;
}

export interface StreamOutcome {
  result: GenerateResult | null;
  cancelled: boolean;
  notFound?: boolean;
}

export type PromptAssistMode = "polish" | "translate";

export interface PromptAssistRequest {
  mode: PromptAssistMode;
  prompt: string;
  target_lang?: string | null;
  model?: string | null;
  max_new_tokens?: number;
  temperature?: number | null;
  seed?: number | null;
}

export interface PromptAssistStartedEvent {
  request_id: string;
  mode: string;
  model: string;
  arch: string;
  reused_resident: boolean;
}

export interface PromptAssistDeltaEvent {
  request_id: string;
  delta: string;
  generated_tokens: number;
}

export interface PromptAssistResult {
  request_id: string;
  text: string;
  arch: string;
  prompt_tokens: number;
  generated_tokens: number;
  finish_reason?: "stop" | "length" | "cancelled" | string;
  load_ms: number;
  prefill_ms: number;
  decode_ms: number;
  tokens_per_sec: number;
}

export interface PromptAssistCallbacks {
  onAccepted?: (requestId: string) => void;
  onStarted?: (payload: PromptAssistStartedEvent) => void;
  onDelta?: (payload: PromptAssistDeltaEvent) => void;
  onResult?: (payload: PromptAssistResult) => void;
  onCancelled?: (reason: string) => void;
  onError?: (message: string) => void;
}

export interface PromptAssistOutcome {
  result: PromptAssistResult | null;
  cancelled: boolean;
}
