import { useState, type DragEvent } from "react";
import type { QueueSnapshot, ServerInfo } from "../../client";
import { useI18n } from "../../i18n";
import { QUEUE_TASK_DRAG_MIME } from "../../requestValidation";
import { Badge, Button, Drawer, IconQueue, IconStop, IconTrash } from "../../ui";
import { TaskQueueItem } from "./TaskQueueItem";
import styles from "./TaskQueueDrawer.module.scss";

export interface TaskQueueDrawerProps {
  open: boolean;
  onClose: () => void;
  queue: QueueSnapshot;
  serverInfo: ServerInfo | null;
  nowMs: number;
  onCancelTask: (requestId: string) => void;
  onCancelAll: () => void;
  onReorderPending: (orderedIds: string[]) => void;
  onRestoreParams: (requestId: string) => void;
  onClearHistory: () => void;
  onViewOutput: (filename: string) => void;
}

export function TaskQueueDrawer({
  open,
  onClose,
  queue,
  serverInfo,
  nowMs,
  onCancelTask,
  onCancelAll,
  onReorderPending,
  onRestoreParams,
  onClearHistory,
  onViewOutput,
}: TaskQueueDrawerProps) {
  const { messages, fmt } = useI18n();
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [dropTarget, setDropTarget] = useState<{
    id: string;
    edge: "before" | "after";
  } | null>(null);

  const hasActive = queue.running.length > 0 || queue.queued.length > 0;
  const isEmpty = !hasActive && queue.history.length === 0;

  const modeLabel = (() => {
    const devs = serverInfo?.devices ?? (serverInfo ? [serverInfo.device] : []);
    const devText = devs.length > 0 ? `cuda:${devs.join(",")}` : "";
    const pm = serverInfo?.parallel_mode;
    if (pm && pm !== "single") {
      return `${pm.toUpperCase()} (${devText})`;
    }
    return devText;
  })();

  const subtitle =
    modeLabel && serverInfo?.concurrency
      ? fmt(messages.queue.subtitle, {
          mode: modeLabel,
          concurrency: serverInfo.concurrency,
        })
      : modeLabel || undefined;

  const moveQueued = (fromIdx: number, toIdx: number) => {
    if (
      fromIdx === toIdx ||
      fromIdx < 0 ||
      toIdx < 0 ||
      fromIdx >= queue.queued.length ||
      toIdx >= queue.queued.length
    ) {
      return;
    }
    const ids = queue.queued.map((t) => t.request_id);
    const [moved] = ids.splice(fromIdx, 1);
    ids.splice(toIdx, 0, moved);
    onReorderPending(ids);
  };

  const resolveDropEdge = (
    e: DragEvent<HTMLDivElement>,
    sourceId: string,
    targetId: string,
  ): "before" | "after" => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.height > 0 && typeof e.clientY === "number" && Number.isFinite(e.clientY) && e.clientY > 0) {
      return e.clientY <= rect.top + rect.height / 2 ? "before" : "after";
    }
    const ids = queue.queued.map((t) => t.request_id);
    return ids.indexOf(sourceId) > ids.indexOf(targetId) ? "before" : "after";
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>, targetId: string) => {
    const hasMime = Array.from(e.dataTransfer.types ?? []).includes(QUEUE_TASK_DRAG_MIME);
    if (!draggingId && !hasMime) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
    if (draggingId === targetId) {
      setDropTarget(null);
      return;
    }
    const edge = resolveDropEdge(e, draggingId ?? "", targetId);
    setDropTarget((prev) =>
      prev && prev.id === targetId && prev.edge === edge ? prev : { id: targetId, edge },
    );
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>, targetId: string) => {
    e.preventDefault();
    const sourceId = draggingId || e.dataTransfer.getData(QUEUE_TASK_DRAG_MIME);
    const edge =
      dropTarget?.id === targetId
        ? dropTarget.edge
        : resolveDropEdge(e, sourceId, targetId);
    setDraggingId(null);
    setDropTarget(null);

    if (!sourceId || sourceId === targetId) return;
    const origIds = queue.queued.map((t) => t.request_id);
    const ids = origIds.slice();
    const fromIdx = ids.indexOf(sourceId);
    const targetIdx = ids.indexOf(targetId);
    if (fromIdx === -1 || targetIdx === -1) return;

    ids.splice(fromIdx, 1);
    const nextTargetIdx = ids.indexOf(targetId);
    const insertIdx = edge === "after" ? nextTargetIdx + 1 : nextTargetIdx;
    ids.splice(insertIdx, 0, sourceId);
    if (ids.every((id, idx) => id === origIds[idx])) return;
    onReorderPending(ids);
  };

  const handleDragEnd = () => {
    setDraggingId(null);
    setDropTarget(null);
  };

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title={messages.queue.title}
      subtitle={subtitle}
      closeLabel={messages.common.close}
    >
      {!isEmpty && (
        <div className={styles.toolbar}>
          <div className={styles.toolbarCounts}>
            <Badge tone={queue.running.length > 0 ? "accent" : "neutral"} mono>
              {messages.queue.sectionRunning} {queue.running.length}
            </Badge>
            <Badge tone="neutral" mono>
              {messages.queue.sectionQueued} {queue.queued.length}
            </Badge>
          </div>
          <div className={styles.toolbarActions}>
            {hasActive && (
              <Button variant="ghostDanger" size="xs" onClick={onCancelAll}>
                <IconStop size={12} />
                <span>{messages.queue.cancelAll}</span>
              </Button>
            )}
            {queue.history.length > 0 && (
              <Button variant="ghost" size="xs" onClick={onClearHistory}>
                <IconTrash size={12} />
                <span>{messages.queue.clearHistory}</span>
              </Button>
            )}
          </div>
        </div>
      )}

      {isEmpty ? (
        <div className={styles.empty}>
          <div className={styles.emptyIcon} aria-hidden="true">
            <IconQueue size={18} />
          </div>
          <strong>{messages.queue.emptyTitle}</strong>
          <p>{messages.queue.emptyHint}</p>
        </div>
      ) : (
        <>
          {queue.running.length > 0 && (
            <section className={styles.section} aria-label={messages.queue.sectionRunning}>
              <div className={styles.sectionHead}>
                <span className={styles.sectionTitle}>
                  <i className={styles.liveDot} aria-hidden="true" />
                  {messages.queue.sectionRunning} ({queue.running.length})
                </span>
              </div>
              <div className={styles.list}>
                {queue.running.map((task) => (
                  <TaskQueueItem
                    key={task.request_id}
                    task={task}
                    nowMs={nowMs}
                    onCancel={onCancelTask}
                    onRestoreParams={onRestoreParams}
                  />
                ))}
              </div>
            </section>
          )}

          {queue.queued.length > 0 && (
            <section className={styles.section} aria-label={messages.queue.sectionQueued}>
              <div className={styles.sectionHead}>
                <span className={styles.sectionTitle}>
                  {messages.queue.sectionQueued} ({queue.queued.length})
                </span>
              </div>
              <div className={styles.list}>
                {queue.queued.map((task, idx) => (
                  <TaskQueueItem
                    key={task.request_id}
                    task={task}
                    nowMs={nowMs}
                    queuedIndex={idx}
                    queuedTotal={queue.queued.length}
                    isDragging={draggingId === task.request_id}
                    dropEdge={dropTarget?.id === task.request_id ? dropTarget.edge : null}
                    onCancel={onCancelTask}
                    onRestoreParams={onRestoreParams}
                    onMoveUp={() => moveQueued(idx, idx - 1)}
                    onMoveDown={() => moveQueued(idx, idx + 1)}
                    onDragStart={setDraggingId}
                    onDragOver={handleDragOver}
                    onDrop={handleDrop}
                    onDragEnd={handleDragEnd}
                  />
                ))}
              </div>
            </section>
          )}

          {queue.history.length > 0 && (
            <section className={styles.section} aria-label={messages.queue.sectionHistory}>
              <div className={styles.sectionHead}>
                <span className={styles.sectionTitle}>
                  {messages.queue.sectionHistory} ({queue.history.length})
                </span>
              </div>
              <div className={styles.list}>
                {queue.history.map((task) => (
                  <TaskQueueItem
                    key={task.request_id}
                    task={task}
                    nowMs={nowMs}
                    onRestoreParams={onRestoreParams}
                    onViewOutput={onViewOutput}
                  />
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </Drawer>
  );
}
