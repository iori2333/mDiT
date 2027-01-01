import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ConnectionState,
  GenerateProgressEvent,
  MditClient,
  QueueSnapshot,
  QueueTaskParamsResponse,
  QueueTaskSummary,
  RecipeEntry,
} from "../client";
import { useI18n } from "../i18n";
import type { PushToast } from "./useToasts";

const EMPTY_QUEUE: QueueSnapshot = {
  running: [],
  queued: [],
  history: [],
  counts: { running: 0, queued: 0, history: 0 },
};

export interface UseTaskQueueOptions {
  client: MditClient;
  connectionState: ConnectionState;
  selectedRecipe: RecipeEntry | null;
  isSelectedLoaded: boolean;
  currentParams: Record<string, unknown>;
  batchCount: number;
  batchSize: number;
  onTaskCompleted: (task: QueueTaskSummary) => Promise<void> | void;
  pushToast: PushToast;
}

export function useTaskQueue({
  client,
  connectionState,
  selectedRecipe,
  isSelectedLoaded,
  currentParams,
  batchCount,
  batchSize,
  onTaskCompleted,
  pushToast,
}: UseTaskQueueOptions) {
  const { messages, fmt } = useI18n();
  const [queue, setQueue] = useState<QueueSnapshot>(EMPTY_QUEUE);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const hasHydratedRef = useRef(false);
  const notifiedIdsRef = useRef<Set<string>>(new Set());
  const onTaskCompletedRef = useRef(onTaskCompleted);
  onTaskCompletedRef.current = onTaskCompleted;
  const pushToastRef = useRef(pushToast);
  pushToastRef.current = pushToast;
  const messagesRef = useRef(messages);
  messagesRef.current = messages;

  const markNotified = useCallback((id: string): boolean => {
    const set = notifiedIdsRef.current;
    if (set.has(id)) return true;
    set.add(id);
    if (set.size > 160) {
      const oldest = set.values().next().value;
      if (oldest !== undefined) set.delete(oldest);
    }
    return false;
  }, []);

  const applySnapshot = useCallback(
    (incoming: QueueSnapshot) => {
      if (!hasHydratedRef.current) {
        hasHydratedRef.current = true;
        for (const item of incoming.history) {
          markNotified(item.request_id);
        }
      } else {
        for (const item of incoming.history) {
          if (markNotified(item.request_id)) continue;
          if (item.status === "completed") {
            void onTaskCompletedRef.current(item);
            pushToastRef.current("success", messagesRef.current.queue.taskCompleted);
          } else if (item.status === "failed") {
            const errMsg = item.error || messagesRef.current.queue.taskFailed;
            setSubmitError(errMsg);
            pushToastRef.current("error", errMsg);
          } else if (item.status === "cancelled") {
            pushToastRef.current("info", messagesRef.current.queue.taskCancelled);
          }
        }
      }

      setQueue((prev) => {
        if (prev.running.length === 0 || incoming.running.length === 0) {
          return incoming;
        }
        // Preserve fine-grained step progress if a coarse snapshot omits it for the same stage
        const prevById = new Map(prev.running.map((t) => [t.request_id, t]));
        let patched = false;
        const mergedRunning = incoming.running.map((t) => {
          if (t.progress) return t;
          const prevTask = prevById.get(t.request_id);
          if (prevTask?.progress && prevTask.stage === t.stage) {
            patched = true;
            return { ...t, progress: prevTask.progress };
          }
          return t;
        });
        return patched ? { ...incoming, running: mergedRunning } : incoming;
      });
    },
    [markNotified],
  );

  // Reset hydration tracking when switching backend client instances
  useEffect(() => {
    hasHydratedRef.current = false;
    notifiedIdsRef.current.clear();
    setQueue(EMPTY_QUEUE);
  }, [client]);

  // Subscribe to server-pushed queue snapshots and per-task progress events
  useEffect(() => {
    const offSnap = client.onQueueSnapshot((snap) => {
      applySnapshot(snap);
    });
    const offProg = client.onQueueProgress((ev) => {
      setQueue((prev) => {
        const idx = prev.running.findIndex((t) => t.request_id === ev.request_id);
        if (idx === -1) return prev;
        const nextRunning = prev.running.slice();
        nextRunning[idx] = {
          ...nextRunning[idx],
          stage: ev.progress.stage || nextRunning[idx].stage,
          progress: ev.progress,
        };
        return { ...prev, running: nextRunning };
      });
    });

    return () => {
      offSnap();
      offProg();
    };
  }, [applySnapshot, client]);

  // Fetch authoritative queue snapshot upon coming online / reconnecting
  useEffect(() => {
    if (connectionState !== "online") return;
    let cancelled = false;
    void client
      .listQueue()
      .then((snap) => {
        if (!cancelled) applySnapshot(snap);
      })
      .catch(() => {
        // ignore transient reconnect errors
      });
    return () => {
      cancelled = true;
    };
  }, [applySnapshot, client, connectionState]);

  const runningCount = queue.running.length;
  const queuedCount = queue.queued.length;
  const historyCount = queue.history.length;
  const hasRunning = runningCount > 0;
  const hasActive = runningCount + queuedCount > 0;

  // Tick wall-clock elapsed timer only while at least one task is running
  useEffect(() => {
    if (!hasRunning) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 250);
    return () => window.clearInterval(id);
  }, [hasRunning]);

  const primaryRunning: QueueTaskSummary | null = queue.running[0] ?? null;
  const primaryProgress: GenerateProgressEvent | null = primaryRunning?.progress ?? null;
  const activeStage: string | null =
    primaryProgress?.stage ?? primaryRunning?.stage ?? null;
  const elapsedSec =
    primaryRunning?.started_at_ms != null
      ? Math.max(0, (nowMs - primaryRunning.started_at_ms) / 1000)
      : 0;

  const submitTask = useCallback(async () => {
    if (
      !selectedRecipe ||
      !isSelectedLoaded ||
      isSubmitting ||
      connectionState !== "online"
    ) {
      return;
    }

    const isVideoStoryboardRecipe = selectedRecipe.request_schema.some(
      (f) => f.widget === "storyboard",
    );
    const safeBatchCount = isVideoStoryboardRecipe
      ? 1
      : Math.max(1, Math.min(64, Math.round(batchCount || 1)));
    const safeBatchSize = isVideoStoryboardRecipe
      ? 1
      : Math.max(1, Math.min(16, Math.round(batchSize || 1)));

    setIsSubmitting(true);
    setSubmitError(null);
    try {
      const res = await client.submitTask({
        recipe: selectedRecipe.id,
        params: currentParams,
        batch_count: safeBatchCount,
        batch_size: safeBatchSize,
      });
      applySnapshot(res.queue);
      if (res.status === "queued" && res.queue_position > 0) {
        pushToast(
          "info",
          fmt(messages.queue.taskSubmittedQueued, { pos: res.queue_position }),
        );
      } else {
        pushToast("info", messages.queue.taskSubmitted);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : messages.queue.taskFailed;
      setSubmitError(msg);
      pushToast("error", msg);
    } finally {
      setIsSubmitting(false);
    }
  }, [
    applySnapshot,
    batchCount,
    batchSize,
    client,
    connectionState,
    currentParams,
    fmt,
    isSelectedLoaded,
    isSubmitting,
    messages.queue.taskFailed,
    messages.queue.taskSubmitted,
    messages.queue.taskSubmittedQueued,
    pushToast,
    selectedRecipe,
  ]);

  const cancelTask = useCallback(
    async (requestId: string) => {
      markNotified(requestId);
      try {
        const res = await client.cancelTask(requestId);
        applySnapshot(res.queue);
        if (res.cancelled) {
          pushToast("info", messages.queue.taskCancelled);
        }
      } catch (err) {
        pushToast(
          "error",
          err instanceof Error ? err.message : messages.queue.taskFailed,
        );
      }
    },
    [applySnapshot, client, markNotified, messages.queue.taskCancelled, messages.queue.taskFailed, pushToast],
  );

  const cancelAll = useCallback(async () => {
    for (const t of queue.running) markNotified(t.request_id);
    for (const t of queue.queued) markNotified(t.request_id);
    try {
      const res = await client.cancelAllTasks();
      applySnapshot(res.queue);
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : messages.queue.taskFailed,
      );
    }
  }, [applySnapshot, client, markNotified, messages.queue.taskFailed, pushToast, queue.queued, queue.running]);

  const reorderPending = useCallback(
    async (orderedIds: string[]) => {
      setQueue((prev) => {
        const byId = new Map(prev.queued.map((t) => [t.request_id, t]));
        const nextQueued: QueueTaskSummary[] = [];
        const seen = new Set<string>();
        for (const id of orderedIds) {
          const item = byId.get(id);
          if (item && !seen.has(id)) {
            seen.add(id);
            nextQueued.push({ ...item, queue_position: nextQueued.length + 1 });
          }
        }
        for (const item of prev.queued) {
          if (!seen.has(item.request_id)) {
            nextQueued.push({ ...item, queue_position: nextQueued.length + 1 });
          }
        }
        return { ...prev, queued: nextQueued };
      });

      try {
        const res = await client.reorderQueue(orderedIds);
        applySnapshot(res.queue);
      } catch (err) {
        pushToast(
          "error",
          err instanceof Error ? err.message : messages.queue.reorderFailed,
        );
        try {
          const fresh = await client.listQueue();
          applySnapshot(fresh);
        } catch {
          // ignore
        }
      }
    },
    [applySnapshot, client, messages.queue.reorderFailed, pushToast],
  );

  const clearHistory = useCallback(async () => {
    try {
      const res = await client.clearQueueHistory();
      applySnapshot(res.queue);
      if (res.cleared_count > 0) {
        pushToast(
          "info",
          fmt(messages.queue.clearedHistory, { count: res.cleared_count }),
        );
      }
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : messages.queue.taskFailed,
      );
    }
  }, [applySnapshot, client, fmt, messages.queue.clearedHistory, messages.queue.taskFailed, pushToast]);

  const getTaskParams = useCallback(
    (requestId: string): Promise<QueueTaskParamsResponse> =>
      client.getTaskParams(requestId),
    [client],
  );

  return {
    queue,
    runningCount,
    queuedCount,
    historyCount,
    hasRunning,
    hasActive,
    primaryRunning,
    primaryProgress,
    activeStage,
    elapsedSec,
    nowMs,
    isSubmitting,
    submitError,
    setSubmitError,
    submitTask,
    cancelTask,
    cancelAll,
    reorderPending,
    clearHistory,
    getTaskParams,
  };
}
