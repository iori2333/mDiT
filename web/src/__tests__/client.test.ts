import { afterEach, describe, expect, it, vi } from "vitest";
import { loadSavedBackendUrl, saveBackendUrl } from "../backend";
import {
  MditApiError,
  createMditClient,
  resolveApiUrl,
  resolveWsUrl,
  type ConnectionSnapshot,
  type WebSocketLike,
} from "../client";
import { formatBytes, formatDurationMs } from "../imageActions";

class MockWebSocket implements WebSocketLike {
  readyState = 0; // CONNECTING
  onopen: ((ev: Event) => void) | null = null;
  onmessage: ((ev: MessageEvent) => void) | null = null;
  onerror: ((ev: Event) => void) | null = null;
  onclose: ((ev: CloseEvent) => void) | null = null;
  sent: Array<Record<string, unknown>> = [];
  closedWith: { code?: number; reason?: string } | null = null;

  constructor(public readonly url: string) {}

  send(data: string): void {
    this.sent.push(JSON.parse(data) as Record<string, unknown>);
  }

  close(code?: number, reason?: string): void {
    this.closedWith = { code, reason };
    this.readyState = 3;
    this.onclose?.({ code: code ?? 1000, reason: reason ?? "" } as CloseEvent);
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.(new Event("open"));
  }

  receive(payload: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(payload) } as MessageEvent);
  }

  drop(code = 1006, reason = "abnormal disconnect"): void {
    this.readyState = 3;
    this.onclose?.({ code, reason } as CloseEvent);
  }
}

describe("web/src/client WebSocket transport, heartbeat, and streaming", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it("normalizes backend URLs and resolves HTTP and WebSocket endpoints", () => {
    expect(resolveApiUrl("", "/v1/outputs/a.png")).toBe("/v1/outputs/a.png");
    expect(resolveApiUrl("http://127.0.0.1:8080/", "v1/outputs/a.png")).toBe(
      "http://127.0.0.1:8080/v1/outputs/a.png",
    );
    expect(resolveWsUrl("http://127.0.0.1:8080/")).toBe("ws://127.0.0.1:8080/v1/ws");
    expect(resolveWsUrl("https://gpu.example.com")).toBe("wss://gpu.example.com/v1/ws");

    expect(saveBackendUrl(" http://127.0.0.1:9000/// ")).toBe("http://127.0.0.1:9000");
    expect(loadSavedBackendUrl()).toBe("http://127.0.0.1:9000");
    expect(saveBackendUrl("")).toBe("");
    expect(loadSavedBackendUrl()).toBe("");
  });

  it("handles heartbeat ping/pong RTT, timeout disconnect, and automatic reconnection", () => {
    vi.useFakeTimers();
    const sockets: MockWebSocket[] = [];
    const client = createMditClient({
      baseUrl: "http://127.0.0.1:8080",
      heartbeatIntervalMs: 5000,
      heartbeatTimeoutMs: 2000,
      reconnectBaseDelayMs: 500,
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const snapshots: ConnectionSnapshot[] = [];
    client.onConnectionChange((s) => snapshots.push(s));
    client.connect();

    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toBe("ws://127.0.0.1:8080/v1/ws");
    expect(snapshots[snapshots.length - 1].state).toBe("connecting");

    // Socket opens -> online + immediate ping
    sockets[0].open();
    expect(snapshots[snapshots.length - 1].state).toBe("online");
    expect(sockets[0].sent[0]).toMatchObject({ type: "ping" });

    // Pong arrives after 25ms -> RTT latency updated
    const pingTs = Number(sockets[0].sent[0].ts);
    vi.advanceTimersByTime(25);
    sockets[0].receive({ type: "pong", ts: pingTs, server_time_ms: Date.now() });
    expect(snapshots[snapshots.length - 1].latencyMs).toBe(25);

    // Next heartbeat fires at +5s, server never replies -> timeout marks offline after 2s
    vi.advanceTimersByTime(5000);
    expect(sockets[0].sent.filter((m) => m.type === "ping")).toHaveLength(2);
    vi.advanceTimersByTime(2000);
    expect(snapshots[snapshots.length - 1].state).toBe("offline");
    expect(snapshots[snapshots.length - 1].error).toMatch(/heartbeat timed out/i);

    // Auto-reconnect fires after 500ms
    vi.advanceTimersByTime(500);
    expect(sockets).toHaveLength(2);
    sockets[1].open();
    expect(snapshots[snapshots.length - 1].state).toBe("online");

    client.disconnect();
  });

  it("multiplexes RPC calls, receives server_info push, and streams generate events + errors", async () => {
    const sockets: MockWebSocket[] = [];
    const client = createMditClient({
      baseUrl: "http://127.0.0.1:8080",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const pushedInfos: string[] = [];
    client.onServerInfo((info) => pushedInfos.push(info.status));
    client.connect();
    const ws = sockets[0];
    ws.open();

    // Server pushes initial state
    ws.receive({
      type: "server_info",
      data: { status: "ok", device: 0, available_recipes: [] },
    });
    expect(pushedInfos).toEqual(["ok"]);

    // RPC call + response
    const scanPromise = client.scanModels();
    const scanReq = ws.sent.find((m) => m.type === "scan_models")!;
    ws.receive({
      type: "response",
      id: scanReq.id,
      ok: true,
      data: { models_dir: "models", categories: { vae: ["vae/a.safetensors"] } },
    });
    const scan = await scanPromise;
    expect(scan.categories.vae).toEqual(["vae/a.safetensors"]);

    // Generate stream: accepted -> progress -> batch_completed -> result (with batch params)
    const accepted: string[] = [];
    const stages: string[] = [];
    const completedBatches: string[] = [];
    const genPromise = client.generateStream(
      { recipe: "krea2/t2i", params: { prompt: "test" }, batch_count: 2, batch_size: 3 },
      {
        onAccepted: (id) => accepted.push(id),
        onProgress: (ev) => stages.push(ev.stage),
        onBatchCompleted: (ev) => {
          if (ev.first_filename) completedBatches.push(ev.first_filename);
        },
      },
    );
    const genReq = ws.sent.find((m) => m.type === "generate")!;
    expect(genReq.batch_count).toBe(2);
    expect(genReq.batch_size).toBe(3);
    ws.receive({
      type: "generate_event",
      id: genReq.id,
      event: "accepted",
      data: { request_id: "req123" },
    });
    ws.receive({
      type: "generate_event",
      id: genReq.id,
      event: "progress",
      data: {
        stage: "denoise",
        step: 2,
        total_steps: 8,
        step_ms: 420,
        progress: 0.25,
        batch_index: 0,
        batch_count: 2,
        image_index: 1,
        batch_size: 3,
      },
    });
    ws.receive({
      type: "generate_event",
      id: genReq.id,
      event: "batch_completed",
      data: {
        request_id: "req123",
        batch_index: 0,
        batch_count: 2,
        batch_size: 3,
        batch_id: "req123_b0",
        filenames: ["b0_0.png", "b0_1.png", "b0_2.png"],
        first_filename: "b0_0.png",
      },
    });
    ws.receive({
      type: "generate_event",
      id: genReq.id,
      event: "result",
      data: {
        request_id: "req123",
        recipe: "krea2/t2i",
        width: 1024,
        height: 1024,
        seed: 42,
        mime_type: "image/png",
        image_bytes: 1234,
        timings: { total_ms: 2000 },
        filename: "out.png",
        url: "/v1/outputs/out.png",
        total_images: 6,
      },
    });
    const out = await genPromise;
    expect(out.cancelled).toBe(false);
    expect(accepted).toEqual(["req123"]);
    expect(stages).toEqual(["denoise"]);
    expect(completedBatches).toEqual(["b0_0.png"]);
    expect(out.result?.filename).toBe("out.png");
    expect(out.result?.total_images).toBe(6);

    // deleteOutputsBatch sends delete_batch RPC
    const delPromise = client.deleteOutputsBatch(["a.png", "b.png"]);
    const delReq = ws.sent.find((m) => m.type === "delete_batch")!;
    expect(delReq.filenames).toEqual(["a.png", "b.png"]);
    ws.receive({
      type: "response",
      id: delReq.id,
      ok: true,
      data: { deleted_count: 2, filenames: ["a.png", "b.png"] },
    });
    expect(await delPromise).toEqual({ deleted_count: 2, filenames: ["a.png", "b.png"] });

    // updateOutputMeta & updateOutputsMetaBatch send rating/favorite RPCs
    const metaPromise = client.updateOutputMeta("a.png", { favorite: true, rating: 4 });
    const metaReq = ws.sent.find((m) => m.type === "update_output_meta")!;
    expect(metaReq).toMatchObject({ filename: "a.png", favorite: true, rating: 4 });
    ws.receive({
      type: "response",
      id: metaReq.id,
      ok: true,
      data: { filename: "a.png", favorite: true, rating: 4 },
    });
    expect(await metaPromise).toEqual({ filename: "a.png", favorite: true, rating: 4 });

    const batchMetaPromise = client.updateOutputsMetaBatch(["a.png", "b.png"], {
      favorite: false,
    });
    const batchMetaReq = ws.sent.find((m) => m.type === "update_output_meta_batch")!;
    expect(batchMetaReq).toMatchObject({
      filenames: ["a.png", "b.png"],
      favorite: false,
    });
    ws.receive({
      type: "response",
      id: batchMetaReq.id,
      ok: true,
      data: {
        updated_count: 2,
        filenames: ["a.png", "b.png"],
        favorite: false,
        rating: null,
      },
    });
    expect(await batchMetaPromise).toEqual({
      updated_count: 2,
      filenames: ["a.png", "b.png"],
      favorite: false,
      rating: null,
    });

    // Backend generation error propagates full message via MditApiError
    const errPromise = client.generateStream({ recipe: "krea2/t2i", params: { prompt: "oom" } });
    const errReq = ws.sent.filter((m) => m.type === "generate")[1]!;
    ws.receive({
      type: "generate_event",
      id: errReq.id,
      event: "error",
      data: { request_id: "req124", error: "CUDA out of memory: alloc 4096 MB" },
    });
    await expect(errPromise).rejects.toMatchObject({
      name: "MditApiError",
      code: "GENERATION_ERROR",
      message: "CUDA out of memory: alloc 4096 MB",
    });

    // promptAssistStream streams deltas and resolves with final result
    const paDeltas: string[] = [];
    const paPromise = client.promptAssistStream(
      { mode: "translate", prompt: "orange cat", target_lang: "zh-CN" },
      {
        onDelta: (ev) => paDeltas.push(ev.delta),
      },
    );
    const paReq = ws.sent.find((m) => m.type === "prompt_assist")!;
    expect(paReq.mode).toBe("translate");
    expect(paReq.target_lang).toBe("zh-CN");
    expect(paReq.prompt).toBe("orange cat");
    ws.receive({
      type: "prompt_assist_event",
      id: paReq.id,
      event: "accepted",
      data: { request_id: "pa-001" },
    });
    ws.receive({
      type: "prompt_assist_event",
      id: paReq.id,
      event: "delta",
      data: { request_id: "pa-001", delta: "A fluffy ", generated_tokens: 2 },
    });
    ws.receive({
      type: "prompt_assist_event",
      id: paReq.id,
      event: "delta",
      data: { request_id: "pa-001", delta: "orange cat", generated_tokens: 4 },
    });
    ws.receive({
      type: "prompt_assist_event",
      id: paReq.id,
      event: "result",
      data: {
        request_id: "pa-001",
        text: "A fluffy orange cat",
        arch: "qwen3vl",
        prompt_tokens: 60,
        generated_tokens: 4,
        load_ms: 0,
        prefill_ms: 35,
        decode_ms: 55,
        tokens_per_sec: 72.5,
      },
    });
    const paOut = await paPromise;
    expect(paOut.cancelled).toBe(false);
    expect(paDeltas).toEqual(["A fluffy ", "orange cat"]);
    expect(paOut.result?.text).toBe("A fluffy orange cat");

    // attachGenerateStream resumes an active/finished job and handles not_found cleanly
    const attachProgress: number[] = [];
    const attachPromise = client.attachGenerateStream("req_resume", {
      onProgress: (ev) => attachProgress.push(ev.step),
    });
    const attachReq = ws.sent.find((m) => m.type === "attach_generate")!;
    expect(attachReq.request_id).toBe("req_resume");
    ws.receive({
      type: "generate_event",
      id: attachReq.id,
      event: "accepted",
      data: { request_id: "req_resume", started_at_ms: 1700000000000, attached: true },
    });
    ws.receive({
      type: "generate_event",
      id: attachReq.id,
      event: "progress",
      data: { stage: "denoise", step: 4, total_steps: 8, step_ms: 300, progress: 0.5 },
    });
    ws.receive({
      type: "generate_event",
      id: attachReq.id,
      event: "result",
      data: {
        request_id: "req_resume",
        recipe: "krea2/t2i",
        width: 1024,
        height: 1024,
        seed: 7,
        mime_type: "image/png",
        image_bytes: 512,
        timings: { total_ms: 1200 },
        filename: "resumed.png",
        url: "/v1/outputs/resumed.png",
      },
    });
    const attachOut = await attachPromise;
    expect(attachProgress).toEqual([4]);
    expect(attachOut.result?.filename).toBe("resumed.png");

    const nfPromise = client.attachGenerateStream("expired_req");
    const nfReq = ws.sent.filter((m) => m.type === "attach_generate")[1]!;
    ws.receive({
      type: "generate_event",
      id: nfReq.id,
      event: "not_found",
      data: { request_id: "expired_req" },
    });
    expect(await nfPromise).toEqual({ result: null, cancelled: false, notFound: true });

    // Abrupt server disconnect mid-generation rejects with WS_DISCONNECTED (never silent!)
    const dropPromise = client.generateStream({ recipe: "krea2/t2i", params: { prompt: "drop" } });
    ws.drop(1006, "server crashed");
    try {
      await dropPromise;
      expect.unreachable("should reject on disconnect");
    } catch (err) {
      expect(err).toBeInstanceOf(MditApiError);
      expect((err as MditApiError).code).toBe("WS_DISCONNECTED");
    }

    client.disconnect();
  });

  it("supports persistent task queue RPCs and queue push events", async () => {
    const sockets: MockWebSocket[] = [];
    const client = createMditClient({
      baseUrl: "http://127.0.0.1:8080",
      webSocketFactory: (url) => {
        const ws = new MockWebSocket(url);
        sockets.push(ws);
        return ws;
      },
    });

    const snapshots: number[] = [];
    const progressSteps: number[] = [];
    client.onQueueSnapshot((snap) => snapshots.push(snap.counts.running + snap.counts.queued));
    client.onQueueProgress((ev) => progressSteps.push(ev.progress.step));

    client.connect();
    const ws = sockets[0];
    ws.open();

    const emptySnap = {
      running: [],
      queued: [],
      history: [],
      counts: { running: 0, queued: 0, history: 0 },
    };

    // Server pushes queue_snapshot & queue_progress
    ws.receive({ type: "queue_snapshot", data: emptySnap });
    ws.receive({
      type: "queue_progress",
      data: {
        request_id: "q1",
        progress: { stage: "denoise", step: 3, total_steps: 8, step_ms: 210, progress: 0.375 },
      },
    });
    expect(snapshots).toEqual([0]);
    expect(progressSteps).toEqual([3]);

    // submitTask
    const subPromise = client.submitTask({
      recipe: "flux3_klein/t2i",
      params: { prompt: "aurora", width: 1024, height: 1024 },
      batch_count: 2,
      batch_size: 1,
    });
    const subReq = ws.sent.find((m) => m.type === "queue_submit")!;
    expect(subReq).toMatchObject({
      recipe: "flux3_klein/t2i",
      batch_count: 2,
      batch_size: 1,
    });
    ws.receive({
      type: "response",
      id: subReq.id,
      ok: true,
      data: {
        request_id: "q1",
        status: "queued",
        queue_position: 1,
        task: {
          request_id: "q1",
          recipe: "flux3_klein/t2i",
          status: "queued",
          stage: "queued",
          queue_position: 1,
          submitted_at_ms: 1000,
          started_at_ms: null,
          finished_at_ms: null,
          batch_count: 2,
          batch_size: 1,
          worker_label: null,
          summary: { prompt: "aurora", width: 1024, height: 1024 },
          progress: null,
          first_filename: null,
          output_filenames: [],
          error: null,
        },
        queue: emptySnap,
      },
    });
    const subRes = await subPromise;
    expect(subRes.request_id).toBe("q1");
    expect(subRes.queue_position).toBe(1);

    // listQueue, reorderQueue, getTaskParams, cancelTask, cancelAllTasks, clearQueueHistory
    const listPromise = client.listQueue();
    const listReq = ws.sent.find((m) => m.type === "queue_list")!;
    ws.receive({ type: "response", id: listReq.id, ok: true, data: emptySnap });
    expect((await listPromise).counts.running).toBe(0);

    const reorderPromise = client.reorderQueue(["q2", "q1"]);
    const reorderReq = ws.sent.find((m) => m.type === "queue_reorder")!;
    expect(reorderReq.ordered_ids).toEqual(["q2", "q1"]);
    ws.receive({
      type: "response",
      id: reorderReq.id,
      ok: true,
      data: { ordered_ids: ["q2", "q1"], queue: emptySnap },
    });
    expect((await reorderPromise).ordered_ids).toEqual(["q2", "q1"]);

    const paramsPromise = client.getTaskParams("q1");
    const paramsReq = ws.sent.find((m) => m.type === "queue_get_params")!;
    expect(paramsReq.request_id).toBe("q1");
    ws.receive({
      type: "response",
      id: paramsReq.id,
      ok: true,
      data: {
        request_id: "q1",
        recipe: "flux3_klein/t2i",
        params: { prompt: "aurora" },
        batch_count: 2,
        batch_size: 1,
      },
    });
    expect((await paramsPromise).params).toEqual({ prompt: "aurora" });

    const cancelPromise = client.cancelTask("q1");
    const cancelReq = ws.sent.find((m) => m.type === "queue_cancel")!;
    expect(cancelReq.request_id).toBe("q1");
    ws.receive({
      type: "response",
      id: cancelReq.id,
      ok: true,
      data: { request_id: "q1", cancelled: true, queue: emptySnap },
    });
    expect((await cancelPromise).cancelled).toBe(true);

    const cancelAllPromise = client.cancelAllTasks();
    const cancelAllReq = ws.sent.find((m) => m.type === "queue_cancel_all")!;
    ws.receive({
      type: "response",
      id: cancelAllReq.id,
      ok: true,
      data: { cancelled_count: 2, queue: emptySnap },
    });
    expect((await cancelAllPromise).cancelled_count).toBe(2);

    const clearPromise = client.clearQueueHistory();
    const clearReq = ws.sent.find((m) => m.type === "queue_clear_history")!;
    ws.receive({
      type: "response",
      id: clearReq.id,
      ok: true,
      data: { cleared_count: 3, queue: emptySnap },
    });
    expect((await clearPromise).cleared_count).toBe(3);

    client.disconnect();
  });

  it("formats byte sizes and durations", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.00 MB");
    expect(formatDurationMs(undefined)).toBe("-");
    expect(formatDurationMs(420)).toBe("420 ms");
    expect(formatDurationMs(4560)).toBe("4.56 s");
  });
});
