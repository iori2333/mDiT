import { MditApiError } from "./errors";
import type {
  CancelAllResponse,
  CancelRequestResponse,
  ConnectionSnapshot,
  DeleteBatchResponse,
  DeleteOutputResponse,
  GenerateRequest,
  LoadRecipePayload,
  OutputMetaPatch,
  OutputsListResponse,
  PromptAssistCallbacks,
  PromptAssistOutcome,
  PromptAssistRequest,
  QueueCancelAllResponse,
  QueueCancelResponse,
  QueueClearHistoryResponse,
  QueueProgressEvent,
  QueueReorderResponse,
  QueueSnapshot,
  QueueSubmitResponse,
  QueueTaskParamsResponse,
  ScannedModels,
  ServerInfo,
  StreamCallbacks,
  StreamOutcome,
  UpdateOutputMetaBatchResponse,
  UpdateOutputMetaResponse,
} from "./types";
import {
  MditWsTransport,
  normalizeBaseUrl,
  resolveApiUrl,
  type WebSocketFactory,
} from "./ws";

export type FetchLike = (
  input: RequestInfo | URL,
  init?: RequestInit,
) => Promise<Response>;

export interface MditClientOptions {
  /** Base origin URL of the mdit server (empty string = same-origin). */
  baseUrl?: string;
  heartbeatIntervalMs?: number;
  heartbeatTimeoutMs?: number;
  reconnectBaseDelayMs?: number;
  reconnectMaxDelayMs?: number;
  webSocketFactory?: WebSocketFactory;
  fetch?: FetchLike;
}

/**
 * Unified backend interaction client:
 * - Persistent WebSocket (`/v1/ws`) for heartbeat, live state sync, RPCs,
 *   streaming generation, and cooperative cancellation.
 * - HTTP asset helpers for binary image retrieval (`GET /v1/outputs/{filename}`).
 */
export class MditClient {
  readonly baseUrl: string;
  private readonly ws: MditWsTransport;
  private readonly fetchImpl?: FetchLike;

  constructor(options: MditClientOptions = {}) {
    this.baseUrl = normalizeBaseUrl(options.baseUrl ?? "");
    this.fetchImpl = options.fetch;
    this.ws = new MditWsTransport({
      baseUrl: this.baseUrl,
      heartbeatIntervalMs: options.heartbeatIntervalMs,
      heartbeatTimeoutMs: options.heartbeatTimeoutMs,
      reconnectBaseDelayMs: options.reconnectBaseDelayMs,
      reconnectMaxDelayMs: options.reconnectMaxDelayMs,
      webSocketFactory: options.webSocketFactory,
    });
  }

  connect(): void {
    this.ws.connect();
  }

  disconnect(): void {
    this.ws.disconnect();
  }

  reconnect(): void {
    this.ws.reconnect();
  }

  pingNow(): void {
    this.ws.pingNow();
  }

  getConnectionSnapshot(): ConnectionSnapshot {
    return this.ws.getConnectionSnapshot();
  }

  onConnectionChange(cb: (snap: ConnectionSnapshot) => void): () => void {
    return this.ws.onConnectionChange(cb);
  }

  onServerInfo(cb: (info: ServerInfo) => void): () => void {
    return this.ws.onServerInfo(cb);
  }

  onOutputsChanged(cb: (res: OutputsListResponse) => void): () => void {
    return this.ws.onOutputsChanged(cb);
  }

  onQueueSnapshot(cb: (snap: QueueSnapshot) => void): () => void {
    return this.ws.onQueueSnapshot(cb);
  }

  onQueueProgress(cb: (ev: QueueProgressEvent) => void): () => void {
    return this.ws.onQueueProgress(cb);
  }

  resolveUrl(path: string): string {
    return resolveApiUrl(this.baseUrl, path);
  }

  outputUrl(filename: string): string {
    return this.resolveUrl(`/v1/outputs/${encodeURIComponent(filename)}`);
  }

  outputThumbUrl(filename: string, size = 160): string {
    return this.resolveUrl(
      `/v1/outputs/${encodeURIComponent(filename)}?thumb=${Math.round(size)}`,
    );
  }

  getServerInfo(): Promise<ServerInfo> {
    return this.ws.call<ServerInfo>("get_state");
  }

  scanModels(): Promise<ScannedModels> {
    return this.ws.call<ScannedModels>("scan_models");
  }

  loadRecipe(payload: LoadRecipePayload): Promise<ServerInfo> {
    // Loading multi-GB weights can take tens of seconds; use generous timeout.
    return this.ws.call<ServerInfo>("load_recipe", { payload }, 10 * 60_000);
  }

  unloadRecipe(): Promise<ServerInfo> {
    return this.ws.call<ServerInfo>("unload_recipe", {}, 60_000);
  }

  listOutputs(): Promise<OutputsListResponse> {
    return this.ws.call<OutputsListResponse>("list_outputs");
  }

  deleteOutput(filename: string): Promise<DeleteOutputResponse> {
    return this.ws.call<DeleteOutputResponse>("delete_output", { filename });
  }

  deleteOutputsBatch(filenames: string[]): Promise<DeleteBatchResponse> {
    return this.ws.call<DeleteBatchResponse>("delete_batch", { filenames });
  }

  updateOutputMeta(
    filename: string,
    patch: OutputMetaPatch,
  ): Promise<UpdateOutputMetaResponse> {
    return this.ws.call<UpdateOutputMetaResponse>("update_output_meta", {
      filename,
      ...patch,
    });
  }

  updateOutputsMetaBatch(
    filenames: string[],
    patch: OutputMetaPatch,
  ): Promise<UpdateOutputMetaBatchResponse> {
    return this.ws.call<UpdateOutputMetaBatchResponse>("update_output_meta_batch", {
      filenames,
      ...patch,
    });
  }

  cancelRequest(requestId: string): Promise<CancelRequestResponse> {
    return this.ws.call<CancelRequestResponse>("cancel", { request_id: requestId });
  }

  cancelAll(): Promise<CancelAllResponse> {
    return this.ws.call<CancelAllResponse>("cancel_all");
  }

  submitTask(request: GenerateRequest): Promise<QueueSubmitResponse> {
    return this.ws.call<QueueSubmitResponse>("queue_submit", {
      recipe: request.recipe,
      params: request.params,
      save_name: request.save_name ?? "auto",
      return_base64: request.return_base64 ?? false,
      batch_count: request.batch_count ?? 1,
      batch_size: request.batch_size ?? 1,
    });
  }

  listQueue(): Promise<QueueSnapshot> {
    return this.ws.call<QueueSnapshot>("queue_list");
  }

  cancelTask(requestId: string): Promise<QueueCancelResponse> {
    return this.ws.call<QueueCancelResponse>("queue_cancel", {
      request_id: requestId,
    });
  }

  cancelAllTasks(): Promise<QueueCancelAllResponse> {
    return this.ws.call<QueueCancelAllResponse>("queue_cancel_all");
  }

  reorderQueue(orderedIds: string[]): Promise<QueueReorderResponse> {
    return this.ws.call<QueueReorderResponse>("queue_reorder", {
      ordered_ids: orderedIds,
    });
  }

  getTaskParams(requestId: string): Promise<QueueTaskParamsResponse> {
    return this.ws.call<QueueTaskParamsResponse>("queue_get_params", {
      request_id: requestId,
    });
  }

  clearQueueHistory(): Promise<QueueClearHistoryResponse> {
    return this.ws.call<QueueClearHistoryResponse>("queue_clear_history");
  }

  generateStream(
    request: GenerateRequest,
    callbacks: StreamCallbacks = {},
    signal?: AbortSignal,
  ): Promise<StreamOutcome> {
    return this.ws.streamGenerate(request, callbacks, signal);
  }

  attachGenerateStream(
    requestId?: string | null,
    callbacks: StreamCallbacks = {},
    signal?: AbortSignal,
  ): Promise<StreamOutcome> {
    return this.ws.attachGenerateStream(requestId, callbacks, signal);
  }

  promptAssistStream(
    request: PromptAssistRequest,
    callbacks: PromptAssistCallbacks = {},
    signal?: AbortSignal,
  ): Promise<PromptAssistOutcome> {
    return this.ws.streamPromptAssist(request, callbacks, signal);
  }

  async fetchAssetBlob(pathOrUrl: string, signal?: AbortSignal): Promise<Blob> {
    const fn = this.fetchImpl ?? globalThis.fetch.bind(globalThis);
    const resp = await fn(this.resolveUrl(pathOrUrl), {
      cache: "no-store",
      signal,
    });
    if (!resp.ok) {
      throw new MditApiError(`HTTP ${resp.status}`, {
        code: "HTTP_ERROR",
        status: resp.status,
      });
    }
    return resp.blob();
  }
}

export function createMditClient(options: MditClientOptions = {}): MditClient {
  return new MditClient(options);
}
