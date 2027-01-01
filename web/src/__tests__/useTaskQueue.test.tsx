import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type {
  MditClient,
  QueueProgressEvent,
  QueueSnapshot,
  QueueTaskSummary,
  RecipeEntry,
} from "../client";
import { useTaskQueue } from "../hooks/useTaskQueue";
import { I18nProvider } from "../i18n";

const MOCK_RECIPE: RecipeEntry = {
  id: "flux3_klein/t2i",
  family: "flux3_klein",
  label: "FLUX.3 Klein T2I",
  description: "mock",
  active: true,
  loaded: true,
  residency: "all_resident",
  residency_options: ["all_resident"],
  model_schema: [],
  request_schema: [],
  default_load: { recipe: "flux3_klein/t2i", residency: "all_resident", models: {} },
  default_params: { prompt: "hi", width: 1024, height: 1024, steps: 16 },
  startup_load_ms: 100,
  active_models: {},
  pipeline: { nodes: [], edges: [] },
};

function makeTask(
  id: string,
  status: QueueTaskSummary["status"],
  extra: Partial<QueueTaskSummary> = {},
): QueueTaskSummary {
  return {
    request_id: id,
    recipe: "flux3_klein/t2i",
    status,
    stage: status,
    queue_position: status === "queued" ? 1 : null,
    submitted_at_ms: 1000,
    started_at_ms: status === "queued" ? null : 1100,
    finished_at_ms: status === "completed" || status === "failed" ? 2100 : null,
    batch_count: 1,
    batch_size: 1,
    worker_label: status === "running" ? "cuda:0" : null,
    summary: { prompt: `prompt-${id}`, width: 1024, height: 1024, steps: 16 },
    progress: null,
    first_filename: status === "completed" ? `${id}.png` : null,
    output_filenames: status === "completed" ? [`${id}.png`] : [],
    error: status === "failed" ? "CUDA OOM" : null,
    ...extra,
  };
}

function Harness({
  client,
  onTaskCompleted,
  pushToast,
}: {
  client: MditClient;
  onTaskCompleted: (task: QueueTaskSummary) => void;
  pushToast: (kind: "info" | "success" | "error", text: string) => void;
}) {
  const q = useTaskQueue({
    client,
    connectionState: "online",
    selectedRecipe: MOCK_RECIPE,
    isSelectedLoaded: true,
    currentParams: { prompt: "aurora", width: 1024, height: 1024, steps: 16 },
    batchCount: 1,
    batchSize: 1,
    onTaskCompleted,
    pushToast,
  });

  return (
    <div>
      <span data-testid="counts">
        {q.runningCount}/{q.queuedCount}/{q.historyCount}
      </span>
      <span data-testid="step">{q.primaryProgress?.step ?? 0}</span>
      <span data-testid="queued-order">
        {q.queue.queued.map((t) => t.request_id).join(",")}
      </span>
      <button type="button" onClick={() => void q.submitTask()}>
        submit
      </button>
      <button type="button" onClick={() => void q.reorderPending(["q2", "q1"])}>
        reorder
      </button>
      <button type="button" onClick={() => void q.cancelTask("q1")}>
        cancel-q1
      </button>
    </div>
  );
}

describe("useTaskQueue", () => {
  it("hydrates without replaying stale history toasts, merges live progress, and deduplicates completions", async () => {
    let snapCb: ((snap: QueueSnapshot) => void) | null = null;
    let progCb: ((ev: QueueProgressEvent) => void) | null = null;

    const initialSnap: QueueSnapshot = {
      running: [makeTask("r1", "running")],
      queued: [
        makeTask("q1", "queued", { queue_position: 1 }),
        makeTask("q2", "queued", { queue_position: 2 }),
      ],
      history: [makeTask("old_done", "completed")],
      counts: { running: 1, queued: 2, history: 1 },
    };

    const reorderedSnap: QueueSnapshot = {
      ...initialSnap,
      queued: [
        makeTask("q2", "queued", { queue_position: 1 }),
        makeTask("q1", "queued", { queue_position: 2 }),
      ],
    };

    const client = {
      onQueueSnapshot: vi.fn((cb: (snap: QueueSnapshot) => void) => {
        snapCb = cb;
        return () => {
          snapCb = null;
        };
      }),
      onQueueProgress: vi.fn((cb: (ev: QueueProgressEvent) => void) => {
        progCb = cb;
        return () => {
          progCb = null;
        };
      }),
      listQueue: vi.fn().mockResolvedValue(initialSnap),
      submitTask: vi.fn().mockResolvedValue({
        request_id: "q3",
        status: "queued",
        queue_position: 3,
        task: makeTask("q3", "queued", { queue_position: 3 }),
        queue: {
          ...initialSnap,
          queued: [...initialSnap.queued, makeTask("q3", "queued", { queue_position: 3 })],
          counts: { running: 1, queued: 3, history: 1 },
        },
      }),
      reorderQueue: vi.fn().mockResolvedValue({
        ordered_ids: ["q2", "q1"],
        queue: reorderedSnap,
      }),
      cancelTask: vi.fn().mockResolvedValue({
        request_id: "q1",
        cancelled: true,
        queue: {
          ...reorderedSnap,
          queued: [makeTask("q2", "queued", { queue_position: 1 })],
          history: [makeTask("q1", "cancelled"), ...reorderedSnap.history],
          counts: { running: 1, queued: 1, history: 2 },
        },
      }),
      cancelAllTasks: vi.fn(),
      clearQueueHistory: vi.fn(),
      getTaskParams: vi.fn(),
    } as unknown as MditClient;

    const onTaskCompleted = vi.fn();
    const pushToast = vi.fn();

    render(
      <I18nProvider initialLocale="en">
        <Harness client={client} onTaskCompleted={onTaskCompleted} pushToast={pushToast} />
      </I18nProvider>,
    );

    await waitFor(() => {
      expect(screen.getByTestId("counts")).toHaveTextContent("1/2/1");
    });

    // Initial hydration MUST NOT replay toast or onTaskCompleted for historical tasks
    expect(onTaskCompleted).not.toHaveBeenCalled();
    expect(pushToast).not.toHaveBeenCalled();

    // Live progress event merges into running task without losing queue state
    act(() => {
      progCb?.({
        request_id: "r1",
        progress: { stage: "denoise", step: 6, total_steps: 16, step_ms: 250, progress: 0.375 },
      });
    });
    expect(screen.getByTestId("step")).toHaveTextContent("6");

    // Submitting a task does not lock or overwrite running tasks and shows queued toast
    fireEvent.click(screen.getByText("submit"));
    await waitFor(() => {
      expect(screen.getByTestId("counts")).toHaveTextContent("1/3/1");
    });
    expect(pushToast).toHaveBeenCalledWith("info", "Task queued (#3)");

    // Reordering updates queued order immediately and confirms via RPC
    fireEvent.click(screen.getByText("reorder"));
    await waitFor(() => {
      expect(screen.getByTestId("queued-order")).toHaveTextContent("q2,q1");
    });

    // Cancelling q1 emits cancellation toast exactly once (not duplicated by snapshot)
    pushToast.mockClear();
    fireEvent.click(screen.getByText("cancel-q1"));
    await waitFor(() => {
      expect(screen.getByTestId("queued-order")).toHaveTextContent("q2");
    });
    expect(pushToast).toHaveBeenCalledTimes(1);
    expect(pushToast).toHaveBeenCalledWith("info", "Task cancelled");

    // When r1 transitions to completed in a subsequent push snapshot, onTaskCompleted + toast fire once
    pushToast.mockClear();
    const completedSnap: QueueSnapshot = {
      running: [],
      queued: [makeTask("q2", "queued", { queue_position: 1 })],
      history: [makeTask("r1", "completed"), makeTask("q1", "cancelled"), makeTask("old_done", "completed")],
      counts: { running: 0, queued: 1, history: 3 },
    };
    act(() => {
      snapCb?.(completedSnap);
      snapCb?.(completedSnap);
    });
    expect(onTaskCompleted).toHaveBeenCalledTimes(1);
    expect(onTaskCompleted).toHaveBeenCalledWith(expect.objectContaining({ request_id: "r1" }));
    expect(pushToast).toHaveBeenCalledTimes(1);
    expect(pushToast).toHaveBeenCalledWith("success", "Task completed");
  });
});
