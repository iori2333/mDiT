import { MditApiError } from "./errors";
import type {
  ConnectionSnapshot,
  GenerateAcceptedMeta,
  GenerateBatchCompletedEvent,
  GenerateProgressEvent,
  GenerateRequest,
  GenerateResult,
  OutputsListResponse,
  PromptAssistCallbacks,
  PromptAssistDeltaEvent,
  PromptAssistOutcome,
  PromptAssistRequest,
  PromptAssistResult,
  PromptAssistStartedEvent,
  QueueProgressEvent,
  QueueSnapshot,
  ServerInfo,
  StreamCallbacks,
  StreamOutcome,
} from "./types";

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((ev: Event) => void) | null;
  onmessage: ((ev: MessageEvent) => void) | null;
  onerror: ((ev: Event) => void) | null;
  onclose: ((ev: CloseEvent) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type WebSocketFactory = (url: string) => WebSocketLike;

export interface WsTransportOptions {
  baseUrl: string;
  heartbeatIntervalMs?: number;
  heartbeatTimeoutMs?: number;
  reconnectBaseDelayMs?: number;
  reconnectMaxDelayMs?: number;
  webSocketFactory?: WebSocketFactory;
}

interface PendingRpc {
  resolve: (data: unknown) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof globalThis.setTimeout> | null;
}

interface ActiveStream {
  callbacks: StreamCallbacks;
  resolve: (outcome: StreamOutcome) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
}

interface ActivePromptAssistStream {
  callbacks: PromptAssistCallbacks;
  resolve: (outcome: PromptAssistOutcome) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
}

const WS_CONNECTING = 0;
const WS_OPEN = 1;

export function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

export function resolveApiUrl(baseUrl: string, path: string): string {
  const cleanBase = normalizeBaseUrl(baseUrl);
  if (!cleanBase) return path;
  if (/^https?:\/\//i.test(path)) return path;
  return `${cleanBase}${path.startsWith("/") ? path : `/${path}`}`;
}

export function resolveWsUrl(baseUrl: string, path = "/v1/ws"): string {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  const cleanBase = normalizeBaseUrl(baseUrl);
  if (cleanBase) {
    if (/^wss?:\/\//i.test(cleanBase)) {
      return `${cleanBase}${cleanPath}`;
    }
    if (/^https:\/\//i.test(cleanBase)) {
      return `${cleanBase.replace(/^https:\/\//i, "wss://")}${cleanPath}`;
    }
    if (/^http:\/\//i.test(cleanBase)) {
      return `${cleanBase.replace(/^http:\/\//i, "ws://")}${cleanPath}`;
    }
    return `ws://${cleanBase}${cleanPath}`;
  }
  const loc = globalThis.location;
  if (loc && loc.host) {
    const proto = loc.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${loc.host}${cleanPath}`;
  }
  return `ws://127.0.0.1:8080${cleanPath}`;
}

/**
 * Persistent WebSocket transport for `GET /v1/ws` handling:
 * - JSON `ping` / `pong` heartbeat with RTT latency and dead-socket detection
 * - Automatic capped exponential-backoff reconnection
 * - Correlated RPC request/response multiplexing
 * - Streaming generation event dispatch & server-push broadcasts
 */
export class MditWsTransport {
  readonly baseUrl: string;
  private readonly heartbeatIntervalMs: number;
  private readonly heartbeatTimeoutMs: number;
  private readonly reconnectBaseDelayMs: number;
  private readonly reconnectMaxDelayMs: number;
  private readonly createSocket: WebSocketFactory;

  private ws: WebSocketLike | null = null;
  private disposed = true;
  private reconnectAttempt = 0;
  private reconnectTimer: ReturnType<typeof globalThis.setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof globalThis.setInterval> | null = null;
  private pongTimer: ReturnType<typeof globalThis.setTimeout> | null = null;

  private reqSeq = 0;
  private pendingRpcs = new Map<string, PendingRpc>();
  private activeStreams = new Map<string, ActiveStream>();
  private activePromptStreams = new Map<string, ActivePromptAssistStream>();

  private snapshot: ConnectionSnapshot = {
    state: "connecting",
    error: null,
    latencyMs: null,
  };

  private connListeners = new Set<(snap: ConnectionSnapshot) => void>();
  private infoListeners = new Set<(info: ServerInfo) => void>();
  private outputsListeners = new Set<(res: OutputsListResponse) => void>();
  private queueSnapshotListeners = new Set<(snap: QueueSnapshot) => void>();
  private queueProgressListeners = new Set<(ev: QueueProgressEvent) => void>();

  constructor(options: WsTransportOptions) {
    this.baseUrl = normalizeBaseUrl(options.baseUrl);
    this.heartbeatIntervalMs = options.heartbeatIntervalMs ?? 5000;
    this.heartbeatTimeoutMs = options.heartbeatTimeoutMs ?? 4000;
    this.reconnectBaseDelayMs = options.reconnectBaseDelayMs ?? 500;
    this.reconnectMaxDelayMs = options.reconnectMaxDelayMs ?? 5000;
    this.createSocket =
      options.webSocketFactory ?? ((url: string) => new WebSocket(url));
  }

  getConnectionSnapshot(): ConnectionSnapshot {
    return this.snapshot;
  }

  onConnectionChange(cb: (snap: ConnectionSnapshot) => void): () => void {
    this.connListeners.add(cb);
    return () => this.connListeners.delete(cb);
  }

  onServerInfo(cb: (info: ServerInfo) => void): () => void {
    this.infoListeners.add(cb);
    return () => this.infoListeners.delete(cb);
  }

  onOutputsChanged(cb: (res: OutputsListResponse) => void): () => void {
    this.outputsListeners.add(cb);
    return () => this.outputsListeners.delete(cb);
  }

  onQueueSnapshot(cb: (snap: QueueSnapshot) => void): () => void {
    this.queueSnapshotListeners.add(cb);
    return () => this.queueSnapshotListeners.delete(cb);
  }

  onQueueProgress(cb: (ev: QueueProgressEvent) => void): () => void {
    this.queueProgressListeners.add(cb);
    return () => this.queueProgressListeners.delete(cb);
  }

  connect(): void {
    if (!this.disposed && this.ws && (this.ws.readyState === WS_OPEN || this.ws.readyState === WS_CONNECTING)) {
      return;
    }
    this.disposed = false;
    this.clearReconnectTimer();
    this.openSocket();
  }

  reconnect(): void {
    this.disposed = false;
    this.reconnectAttempt = 0;
    this.clearReconnectTimer();
    this.teardownSocket("Reconnecting to backend...");
    this.openSocket();
  }

  disconnect(): void {
    this.disposed = true;
    this.clearReconnectTimer();
    this.teardownSocket("Client disconnected.");
  }

  pingNow(): void {
    if (this.disposed) return;
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      if (this.snapshot.state === "offline") {
        this.reconnect();
      }
      return;
    }
    this.sendPing();
  }

  call<T>(
    type: string,
    payload: Record<string, unknown> = {},
    timeoutMs = 30_000,
  ): Promise<T> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      return Promise.reject(
        new MditApiError("WebSocket is not connected to backend.", {
          code: "WS_DISCONNECTED",
        }),
      );
    }

    const id = `r${++this.reqSeq}`;
    return new Promise<T>((resolve, reject) => {
      const timer =
        timeoutMs > 0
          ? globalThis.setTimeout(() => {
              this.pendingRpcs.delete(id);
              reject(
                new MditApiError(`Request '${type}' timed out after ${timeoutMs} ms.`, {
                  code: "WS_TIMEOUT",
                }),
              );
            }, timeoutMs)
          : null;

      this.pendingRpcs.set(id, {
        resolve: resolve as (data: unknown) => void,
        reject,
        timer,
      });

      try {
        this.ws!.send(JSON.stringify({ type, id, ...payload }));
      } catch (err) {
        if (timer !== null) globalThis.clearTimeout(timer);
        this.pendingRpcs.delete(id);
        reject(
          new MditApiError(
            err instanceof Error ? err.message : "Failed to send WebSocket message.",
            { code: "WS_DISCONNECTED" },
          ),
        );
      }
    });
  }

  streamGenerate(
    request: GenerateRequest,
    callbacks: StreamCallbacks = {},
    signal?: AbortSignal,
  ): Promise<StreamOutcome> {
    return this.openGenerateStream(
      (id) => ({
        type: "generate",
        id,
        recipe: request.recipe,
        params: request.params,
        save_name: request.save_name ?? "auto",
        return_base64: request.return_base64 ?? false,
        batch_count: request.batch_count ?? 1,
        batch_size: request.batch_size ?? 1,
      }),
      callbacks,
      signal,
    );
  }

  attachGenerateStream(
    requestId?: string | null,
    callbacks: StreamCallbacks = {},
    signal?: AbortSignal,
  ): Promise<StreamOutcome> {
    return this.openGenerateStream(
      (id) => ({
        type: "attach_generate",
        id,
        ...(requestId ? { request_id: requestId } : {}),
      }),
      callbacks,
      signal,
      requestId ?? null,
    );
  }

  private openGenerateStream(
    buildMessage: (id: string) => Record<string, unknown>,
    callbacks: StreamCallbacks,
    signal?: AbortSignal,
    initialRequestId: string | null = null,
  ): Promise<StreamOutcome> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      return Promise.reject(
        new MditApiError("WebSocket is not connected to backend.", {
          code: "WS_DISCONNECTED",
        }),
      );
    }

    if (signal?.aborted) {
      return Promise.reject(new DOMException("Generation aborted.", "AbortError"));
    }

    const id = `g${++this.reqSeq}`;
    return new Promise<StreamOutcome>((resolve, reject) => {
      let acceptedRequestId: string | null = initialRequestId;

      const wrappedCallbacks: StreamCallbacks = {
        ...callbacks,
        onAccepted: (reqId, meta) => {
          acceptedRequestId = reqId;
          callbacks.onAccepted?.(reqId, meta);
        },
      };

      const onAbort = () => {
        const entry = this.activeStreams.get(id);
        if (!entry) return;
        this.activeStreams.delete(id);
        entry.cleanupAbort?.();
        if (this.ws && this.ws.readyState === WS_OPEN) {
          try {
            if (acceptedRequestId) {
              this.ws.send(
                JSON.stringify({ type: "cancel", request_id: acceptedRequestId }),
              );
            } else {
              this.ws.send(JSON.stringify({ type: "cancel_all" }));
            }
          } catch {
            // ignore send failure on abort
          }
        }
        reject(new DOMException("Generation aborted.", "AbortError"));
      };

      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }

      this.activeStreams.set(id, {
        callbacks: wrappedCallbacks,
        resolve,
        reject,
        cleanupAbort: signal
          ? () => signal.removeEventListener("abort", onAbort)
          : undefined,
      });

      try {
        this.ws!.send(JSON.stringify(buildMessage(id)));
      } catch (err) {
        const entry = this.activeStreams.get(id);
        this.activeStreams.delete(id);
        entry?.cleanupAbort?.();
        reject(
          new MditApiError(
            err instanceof Error ? err.message : "Failed to send generate request.",
            { code: "WS_DISCONNECTED" },
          ),
        );
      }
    });
  }

  streamPromptAssist(
    request: PromptAssistRequest,
    callbacks: PromptAssistCallbacks = {},
    signal?: AbortSignal,
  ): Promise<PromptAssistOutcome> {
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      return Promise.reject(
        new MditApiError("WebSocket is not connected to backend.", {
          code: "WS_DISCONNECTED",
        }),
      );
    }

    if (signal?.aborted) {
      return Promise.reject(new DOMException("Prompt assist aborted.", "AbortError"));
    }

    const id = `pa${++this.reqSeq}`;
    return new Promise<PromptAssistOutcome>((resolve, reject) => {
      let acceptedRequestId: string | null = null;

      const wrappedCallbacks: PromptAssistCallbacks = {
        ...callbacks,
        onAccepted: (reqId) => {
          acceptedRequestId = reqId;
          callbacks.onAccepted?.(reqId);
        },
      };

      const onAbort = () => {
        const entry = this.activePromptStreams.get(id);
        if (!entry) return;
        this.activePromptStreams.delete(id);
        entry.cleanupAbort?.();
        if (this.ws && this.ws.readyState === WS_OPEN) {
          try {
            if (acceptedRequestId) {
              this.ws.send(
                JSON.stringify({ type: "cancel", request_id: acceptedRequestId }),
              );
            } else {
              this.ws.send(JSON.stringify({ type: "cancel_all" }));
            }
          } catch {
            // ignore send failure on abort
          }
        }
        reject(new DOMException("Prompt assist aborted.", "AbortError"));
      };

      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }

      this.activePromptStreams.set(id, {
        callbacks: wrappedCallbacks,
        resolve,
        reject,
        cleanupAbort: signal
          ? () => signal.removeEventListener("abort", onAbort)
          : undefined,
      });

      try {
        this.ws!.send(
          JSON.stringify({
            type: "prompt_assist",
            id,
            mode: request.mode,
            prompt: request.prompt,
            target_lang: request.target_lang ?? null,
            model: request.model ?? null,
            max_new_tokens: request.max_new_tokens,
            temperature: request.temperature,
            seed: request.seed,
          }),
        );
      } catch (err) {
        const entry = this.activePromptStreams.get(id);
        this.activePromptStreams.delete(id);
        entry?.cleanupAbort?.();
        reject(
          new MditApiError(
            err instanceof Error ? err.message : "Failed to send prompt assist request.",
            { code: "WS_DISCONNECTED" },
          ),
        );
      }
    });
  }

  private emitConnection(next: ConnectionSnapshot): void {
    this.snapshot = next;
    for (const cb of this.connListeners) {
      cb(next);
    }
  }

  private clearHeartbeatTimers(): void {
    if (this.heartbeatTimer !== null) {
      globalThis.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.pongTimer !== null) {
      globalThis.clearTimeout(this.pongTimer);
      this.pongTimer = null;
    }
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      globalThis.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private rejectAllInFlight(reason: string): void {
    const err = new MditApiError(reason, { code: "WS_DISCONNECTED" });
    for (const [, pending] of this.pendingRpcs) {
      if (pending.timer !== null) globalThis.clearTimeout(pending.timer);
      pending.reject(err);
    }
    this.pendingRpcs.clear();

    for (const [, stream] of this.activeStreams) {
      stream.cleanupAbort?.();
      stream.reject(err);
    }
    this.activeStreams.clear();

    for (const [, stream] of this.activePromptStreams) {
      stream.cleanupAbort?.();
      stream.reject(err);
    }
    this.activePromptStreams.clear();
  }

  private teardownSocket(reason: string): void {
    this.clearHeartbeatTimers();
    const prev = this.ws;
    this.ws = null;
    if (prev) {
      prev.onopen = null;
      prev.onmessage = null;
      prev.onerror = null;
      prev.onclose = null;
      try {
        prev.close(1000, "client close");
      } catch {
        // ignore
      }
    }
    this.rejectAllInFlight(reason);
  }

  private sendPing(): void {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;
    if (this.pongTimer !== null) return; // ping already in-flight
    const ts = Date.now();
    try {
      this.ws.send(JSON.stringify({ type: "ping", ts }));
    } catch {
      this.handleSocketDrop("Failed to send heartbeat ping.");
      return;
    }
    this.pongTimer = globalThis.setTimeout(() => {
      this.pongTimer = null;
      this.handleSocketDrop("Backend heartbeat timed out.");
    }, this.heartbeatTimeoutMs);
  }

  private openSocket(): void {
    const url = resolveWsUrl(this.baseUrl);
    this.emitConnection({
      state: "connecting",
      error: null,
      latencyMs: null,
    });

    let ws: WebSocketLike;
    try {
      ws = this.createSocket(url);
    } catch (err) {
      this.emitConnection({
        state: "offline",
        error: err instanceof Error ? err.message : String(err),
        latencyMs: null,
      });
      this.scheduleReconnect();
      return;
    }

    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws || this.disposed) return;
      this.reconnectAttempt = 0;
      this.emitConnection({
        state: "online",
        error: null,
        latencyMs: this.snapshot.latencyMs,
      });
      this.clearHeartbeatTimers();
      this.sendPing();
      this.heartbeatTimer = globalThis.setInterval(() => {
        this.sendPing();
      }, this.heartbeatIntervalMs);
    };

    ws.onmessage = (ev) => {
      if (this.ws !== ws || this.disposed) return;
      if (typeof ev.data !== "string") return;
      this.handleIncomingMessage(ev.data);
    };

    ws.onerror = () => {
      // Browser always fires `onclose` right after `onerror`; keep handling unified in `onclose`.
    };

    ws.onclose = (ev) => {
      if (this.ws !== ws) return;
      const reason =
        ev?.reason ||
        (ev?.code && ev.code !== 1000
          ? `WebSocket closed (code ${ev.code}).`
          : "Connection to backend closed.");
      this.handleSocketDrop(reason);
    };
  }

  private handleSocketDrop(reason: string): void {
    this.teardownSocket(reason);
    if (this.disposed) return;
    this.emitConnection({
      state: "offline",
      error: reason,
      latencyMs: null,
    });
    this.scheduleReconnect();
  }

  private scheduleReconnect(): void {
    if (this.disposed) return;
    this.clearReconnectTimer();
    const delay = Math.min(
      this.reconnectMaxDelayMs,
      this.reconnectBaseDelayMs * Math.pow(2, this.reconnectAttempt),
    );
    this.reconnectAttempt = Math.min(this.reconnectAttempt + 1, 6);
    this.reconnectTimer = globalThis.setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disposed) {
        this.openSocket();
      }
    }, delay);
  }

  private handleIncomingMessage(raw: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(raw) as Record<string, unknown>;
    } catch {
      return;
    }

    const type = msg.type;
    if (type === "pong") {
      if (this.pongTimer !== null) {
        globalThis.clearTimeout(this.pongTimer);
        this.pongTimer = null;
      }
      const latencyMs =
        typeof msg.ts === "number" ? Math.max(0, Date.now() - msg.ts) : null;
      if (this.snapshot.state === "online") {
        this.emitConnection({
          state: "online",
          error: null,
          latencyMs,
        });
      }
      return;
    }

    if (type === "server_info" && msg.data) {
      const info = msg.data as ServerInfo;
      for (const cb of this.infoListeners) {
        cb(info);
      }
      return;
    }

    if (type === "outputs_changed" && msg.data) {
      const res = msg.data as OutputsListResponse;
      for (const cb of this.outputsListeners) {
        cb(res);
      }
      return;
    }

    if (type === "queue_snapshot" && msg.data) {
      const snap = msg.data as QueueSnapshot;
      for (const cb of this.queueSnapshotListeners) {
        cb(snap);
      }
      return;
    }

    if (type === "queue_progress" && msg.data) {
      const ev = msg.data as QueueProgressEvent;
      for (const cb of this.queueProgressListeners) {
        cb(ev);
      }
      return;
    }

    if (type === "response" && typeof msg.id === "string") {
      const pending = this.pendingRpcs.get(msg.id);
      if (!pending) return;
      this.pendingRpcs.delete(msg.id);
      if (pending.timer !== null) globalThis.clearTimeout(pending.timer);
      if (msg.ok) {
        pending.resolve(msg.data);
      } else {
        pending.reject(
          new MditApiError(String(msg.error || "Backend request failed"), {
            code: "REQUEST_ERROR",
            body: msg,
          }),
        );
      }
      return;
    }

    if (type === "generate_event" && typeof msg.id === "string") {
      const stream = this.activeStreams.get(msg.id);
      if (!stream) return;
      const evName = String(msg.event || "");
      const data = (msg.data ?? {}) as Record<string, unknown>;

      if (evName === "accepted" && typeof data.request_id === "string") {
        stream.callbacks.onAccepted?.(
          data.request_id,
          data as unknown as GenerateAcceptedMeta,
        );
      } else if (evName === "queued") {
        stream.callbacks.onQueued?.(data as { request_id: string });
      } else if (evName === "started") {
        stream.callbacks.onStarted?.(data);
      } else if (evName === "progress") {
        stream.callbacks.onProgress?.(data as unknown as GenerateProgressEvent);
      } else if (evName === "batch_completed") {
        stream.callbacks.onBatchCompleted?.(
          data as unknown as GenerateBatchCompletedEvent,
        );
      } else if (evName === "not_found") {
        this.activeStreams.delete(msg.id);
        stream.cleanupAbort?.();
        stream.resolve({ result: null, cancelled: false, notFound: true });
      } else if (evName === "result") {
        this.activeStreams.delete(msg.id);
        stream.cleanupAbort?.();
        const result = data as unknown as GenerateResult;
        stream.callbacks.onResult?.(result);
        stream.resolve({ result, cancelled: false });
      } else if (evName === "cancelled") {
        this.activeStreams.delete(msg.id);
        stream.cleanupAbort?.();
        stream.callbacks.onCancelled?.(String(data.reason || "Cancelled"));
        stream.resolve({ result: null, cancelled: true });
      } else if (evName === "error") {
        this.activeStreams.delete(msg.id);
        stream.cleanupAbort?.();
        const errMsg = String(data.error || "Generation failed");
        const errCode = data.code === "BUSY" ? "BUSY" : "GENERATION_ERROR";
        stream.callbacks.onError?.(errMsg);
        stream.reject(
          new MditApiError(errMsg, {
            code: errCode,
            body: data,
          }),
        );
      }
      return;
    }

    if (type === "prompt_assist_event" && typeof msg.id === "string") {
      const stream = this.activePromptStreams.get(msg.id);
      if (!stream) return;
      const evName = String(msg.event || "");
      const data = (msg.data ?? {}) as Record<string, unknown>;

      if (evName === "accepted" && typeof data.request_id === "string") {
        stream.callbacks.onAccepted?.(data.request_id);
      } else if (evName === "started") {
        stream.callbacks.onStarted?.(data as unknown as PromptAssistStartedEvent);
      } else if (evName === "delta") {
        stream.callbacks.onDelta?.(data as unknown as PromptAssistDeltaEvent);
      } else if (evName === "result") {
        this.activePromptStreams.delete(msg.id);
        stream.cleanupAbort?.();
        const result = data as unknown as PromptAssistResult;
        stream.callbacks.onResult?.(result);
        stream.resolve({ result, cancelled: false });
      } else if (evName === "cancelled") {
        this.activePromptStreams.delete(msg.id);
        stream.cleanupAbort?.();
        stream.callbacks.onCancelled?.(String(data.reason || "Cancelled"));
        stream.resolve({ result: null, cancelled: true });
      } else if (evName === "error") {
        this.activePromptStreams.delete(msg.id);
        stream.cleanupAbort?.();
        const errMsg = String(data.error || "Prompt assist failed");
        stream.callbacks.onError?.(errMsg);
        stream.reject(
          new MditApiError(errMsg, {
            code: "PROMPT_ASSIST_ERROR",
            body: data,
          }),
        );
      }
    }
  }
}
