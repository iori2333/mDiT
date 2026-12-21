import { afterEach, describe, expect, it, vi } from "vitest";
import {
  generateStream,
  loadSavedBackendUrl,
  resolveApiUrl,
  saveBackendUrl,
} from "../api";
import { formatBytes, formatDurationMs } from "../imageActions";

function makeChunkedStream(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  let idx = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(enc.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
  });
}

describe("api helpers & SSE stream parser", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it("normalizes and resolves backend URLs", () => {
    expect(resolveApiUrl("", "/v1/recipes")).toBe("/v1/recipes");
    expect(resolveApiUrl("http://127.0.0.1:8080", "v1/recipes")).toBe(
      "http://127.0.0.1:8080/v1/recipes",
    );
    expect(saveBackendUrl(" http://127.0.0.1:9000/// ")).toBe("http://127.0.0.1:9000");
    expect(loadSavedBackendUrl()).toBe("http://127.0.0.1:9000");
    expect(saveBackendUrl("")).toBe("");
    expect(loadSavedBackendUrl()).toBe("");
  });

  it("parses fragmented SSE frames, keepalives, progress, and final result", async () => {
    const stream = makeChunkedStream([
      ": keepalive\n\nevent: accepted\ndata: {\"request_id\":\"abc123\"}\n\n",
      "event: progress\ndata: {\"stage\":\"denoise\",\"step\":1,",
      "\"total_steps\":4,\"step_ms\":500,\"progress\":0.3}\r\n\r\n",
      "event: result\ndata: {\"request_id\":\"abc123\",\"recipe\":\"krea2/t2i\",\"width\":1024,\"height\":576,\"seed\":42,\"mime_type\":\"image/png\",\"image_bytes\":1234,\"timings\":{\"total_ms\":2000},\"filename\":\"out.png\",\"url\":\"/v1/outputs/out.png\"}\n\n",
    ]);

    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    const accepted: string[] = [];
    const stages: string[] = [];
    const { result, cancelled } = await generateStream(
      "",
      "krea2/t2i",
      { prompt: "test" },
      {
        onAccepted: (id) => accepted.push(id),
        onProgress: (ev) => stages.push(ev.stage),
      },
    );

    expect(cancelled).toBe(false);
    expect(accepted).toEqual(["abc123"]);
    expect(stages).toEqual(["denoise"]);
    expect(result?.filename).toBe("out.png");
    expect(result?.seed).toBe(42);
  });

  it("handles SSE cancelled and error events cleanly", async () => {
    const cancelStream = makeChunkedStream([
      "event: accepted\ndata: {\"request_id\":\"r1\"}\n\n",
      "event: cancelled\ndata: {\"request_id\":\"r1\",\"reason\":\"user cancel\"}\n\n",
    ]);
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(cancelStream, { status: 200 }),
    );
    const reasons: string[] = [];
    const out = await generateStream("", "krea2/t2i", { prompt: "x" }, {
      onCancelled: (r) => reasons.push(r),
    });
    expect(out.cancelled).toBe(true);
    expect(out.result).toBeNull();
    expect(reasons).toEqual(["user cancel"]);

    const errStream = makeChunkedStream([
      "event: error\ndata: {\"error\":\"OOM on GPU\"}\n\n",
    ]);
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(errStream, { status: 200 }),
    );
    await expect(
      generateStream("", "krea2/t2i", { prompt: "x" }, {}),
    ).rejects.toThrow("OOM on GPU");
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
