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

export interface ServerInfo {
  status: string;
  runtime?: string;
  device: number;
  recipe: string | null;
  residency: string | null;
  startup_load_ms: number;
  loading_recipe: string | null;
  busy: boolean;
  active_requests: number;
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

export interface OutputMeta {
  recipe?: string;
  residency?: string;
  models?: Record<string, unknown>;
  params?: Record<string, unknown>;
  // Backward-read tolerance for previously saved outputs
  prompt?: string;
  seed?: number;
  timings?: Record<string, number>;
  created_at_ms?: number;
}

export interface OutputItem {
  filename: string;
  url: string;
  mime_type: string;
  size_bytes: number;
  width: number | null;
  height: number | null;
  modified_ms: number;
  meta: OutputMeta | null;
}

export interface SseProgressEvent {
  request_id?: string;
  stage: string;
  step: number;
  total_steps: number;
  step_ms: number;
  progress: number;
}

export interface GenerateResult {
  request_id: string;
  recipe: string;
  width: number;
  height: number;
  seed: number;
  mime_type: string;
  image_bytes: number;
  timings: Record<string, number>;
  saved_path?: string;
  filename?: string;
  url?: string;
}

const STORAGE_KEY = "mdit_backend_url";

export function loadSavedBackendUrl(): string {
  try {
    return (localStorage.getItem(STORAGE_KEY) || "").trim().replace(/\/+$/, "");
  } catch {
    return "";
  }
}

export function saveBackendUrl(url: string): string {
  const cleaned = url.trim().replace(/\/+$/, "");
  try {
    if (!cleaned) {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(STORAGE_KEY, cleaned);
    }
  } catch {
    // ignore
  }
  return cleaned;
}

export function resolveApiUrl(baseUrl: string, path: string): string {
  if (!baseUrl) return path;
  return `${baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
}

export async function fetchServerInfo(baseUrl: string): Promise<ServerInfo> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/recipe"), {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
  }
  return (await resp.json()) as ServerInfo;
}

export async function fetchScannedModels(baseUrl: string): Promise<ScannedModels> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/models/scan"), {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
  }
  return (await resp.json()) as ScannedModels;
}

export async function loadRecipe(
  baseUrl: string,
  payload: LoadRecipePayload,
): Promise<ServerInfo> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/recipes/load"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data as ServerInfo;
}

export async function unloadRecipe(baseUrl: string): Promise<ServerInfo> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/recipes/unload"), {
    method: "POST",
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data as ServerInfo;
}

export async function cancelRequest(baseUrl: string, requestId: string): Promise<void> {
  await fetch(
    resolveApiUrl(baseUrl, `/v1/generate/${encodeURIComponent(requestId)}/cancel`),
    { method: "POST" },
  );
}

export async function cancelAllRequests(baseUrl: string): Promise<void> {
  await fetch(resolveApiUrl(baseUrl, "/v1/cancel_all"), { method: "POST" });
}

export async function fetchOutputs(
  baseUrl: string,
): Promise<{ output_dir: string | null; items: OutputItem[] }> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/outputs"), {
    cache: "no-store",
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
  }
  return (await resp.json()) as { output_dir: string | null; items: OutputItem[] };
}

export async function deleteOutput(
  baseUrl: string,
  filename: string,
): Promise<{ deleted: boolean; filename: string }> {
  const resp = await fetch(
    resolveApiUrl(baseUrl, `/v1/outputs/${encodeURIComponent(filename)}`),
    { method: "DELETE" },
  );
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return (await resp.json()) as { deleted: boolean; filename: string };
}

export interface StreamCallbacks {
  onAccepted?: (requestId: string) => void;
  onQueued?: (payload: { request_id: string }) => void;
  onStarted?: (payload: Record<string, unknown>) => void;
  onProgress?: (payload: SseProgressEvent) => void;
  onResult?: (payload: GenerateResult) => void;
  onCancelled?: (reason: string) => void;
  onError?: (message: string) => void;
}

export async function generateStream(
  baseUrl: string,
  recipeId: string,
  params: Record<string, unknown>,
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<{ result: GenerateResult | null; cancelled: boolean }> {
  const resp = await fetch(resolveApiUrl(baseUrl, "/v1/generate"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify({
      recipe: recipeId,
      params,
      stream: true,
      save_name: "auto",
      return_base64: false,
    }),
    signal,
  });

  if (!resp.ok) {
    let errText = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.error) errText = String(data.error);
    } catch {
      // fallback
    }
    throw new Error(errText);
  }

  if (!resp.body) {
    throw new Error("服务端未返回可读的事件流。");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: GenerateResult | null = null;
  let wasCancelled = false;

  const dispatchFrame = (rawFrame: string) => {
    const lines = rawFrame.split(/\r?\n/);
    let evName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        evName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
    } catch {
      return;
    }

    if (evName === "accepted" && typeof parsed.request_id === "string") {
      callbacks.onAccepted?.(parsed.request_id);
    } else if (evName === "queued") {
      callbacks.onQueued?.(parsed as { request_id: string });
    } else if (evName === "started") {
      callbacks.onStarted?.(parsed);
    } else if (evName === "progress") {
      callbacks.onProgress?.(parsed as unknown as SseProgressEvent);
    } else if (evName === "result") {
      finalResult = parsed as unknown as GenerateResult;
      callbacks.onResult?.(finalResult);
    } else if (evName === "cancelled") {
      wasCancelled = true;
      callbacks.onCancelled?.(String(parsed.reason || "已取消"));
    } else if (evName === "error") {
      const msg = String(parsed.error || "生成失败");
      callbacks.onError?.(msg);
      throw new Error(msg);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.search(/\r?\n\r?\n/)) !== -1) {
      const frame = buffer.slice(0, idx);
      const sepMatch = buffer.slice(idx).match(/^\r?\n\r?\n/);
      buffer = buffer.slice(idx + (sepMatch ? sepMatch[0].length : 2));
      dispatchFrame(frame);
    }
  }
  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
  return { result: finalResult, cancelled: wasCancelled };
}
