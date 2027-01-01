import type { DragEvent } from "react";
import type { QueueTaskSummary } from "../../client";
import { useI18n } from "../../i18n";
import { formatDurationMs } from "../../imageActions";
import { QUEUE_TASK_DRAG_MIME } from "../../requestValidation";
import {
  Badge,
  Button,
  IconChevronDown,
  IconChevronUp,
  IconClose,
  IconGrip,
  IconImage,
  IconReuse,
  IconStop,
  Tooltip,
  type BadgeTone,
} from "../../ui";
import styles from "./TaskQueueDrawer.module.scss";

export interface TaskQueueItemProps {
  task: QueueTaskSummary;
  nowMs: number;
  queuedIndex?: number;
  queuedTotal?: number;
  isDragging?: boolean;
  dropEdge?: "before" | "after" | null;
  onCancel?: (requestId: string) => void;
  onRestoreParams: (requestId: string) => void;
  onViewOutput?: (filename: string) => void;
  onMoveUp?: () => void;
  onMoveDown?: () => void;
  onDragStart?: (requestId: string) => void;
  onDragOver?: (e: DragEvent<HTMLDivElement>, requestId: string) => void;
  onDrop?: (e: DragEvent<HTMLDivElement>, requestId: string) => void;
  onDragEnd?: () => void;
}

function statusBadgeTone(status: QueueTaskSummary["status"]): BadgeTone {
  switch (status) {
    case "running":
      return "accent";
    case "queued":
      return "neutral";
    case "completed":
      return "ok";
    case "cancelled":
      return "warn";
    case "failed":
      return "danger";
  }
}

export function TaskQueueItem({
  task,
  nowMs,
  queuedIndex,
  queuedTotal,
  isDragging = false,
  dropEdge = null,
  onCancel,
  onRestoreParams,
  onViewOutput,
  onMoveUp,
  onMoveDown,
  onDragStart,
  onDragOver,
  onDrop,
  onDragEnd,
}: TaskQueueItemProps) {
  const { messages, fmt, stageLabel } = useI18n();

  const isRunning = task.status === "running";
  const isQueued = task.status === "queued";
  const isHistory = !isRunning && !isQueued;

  const statusLabel =
    task.status === "running"
      ? messages.queue.statusRunning
      : task.status === "queued"
        ? messages.queue.statusQueued
        : task.status === "completed"
          ? messages.queue.statusCompleted
          : task.status === "cancelled"
            ? messages.queue.statusCancelled
            : messages.queue.statusFailed;

  const promptText =
    typeof task.summary?.prompt === "string" && task.summary.prompt.trim()
      ? task.summary.prompt.trim()
      : null;

  const metaParts: string[] = [];
  if (task.summary?.width && task.summary?.height) {
    metaParts.push(`${task.summary.width}×${task.summary.height}`);
  }
  if (typeof task.summary?.steps === "number" && task.summary.steps > 0) {
    metaParts.push(`${task.summary.steps} steps`);
  }
  if (typeof task.summary?.shots_count === "number" && task.summary.shots_count > 1) {
    metaParts.push(fmt(messages.queue.shotsTag, { count: task.summary.shots_count }));
  } else if (task.batch_count > 1 || task.batch_size > 1) {
    metaParts.push(
      fmt(messages.queue.batchTag, {
        count: task.batch_count,
        size: task.batch_size,
      }),
    );
  }
  if (typeof task.summary?.seed === "number") {
    metaParts.push(`#${task.summary.seed}`);
  }

  let durationText: string | null = null;
  if (isRunning && task.started_at_ms != null) {
    const sec = Math.max(0, (nowMs - task.started_at_ms) / 1000);
    durationText = `${sec.toFixed(1)}s`;
  } else if (isHistory && task.started_at_ms != null && task.finished_at_ms != null) {
    durationText = formatDurationMs(Math.max(0, task.finished_at_ms - task.started_at_ms));
  }

  const prog = task.progress;
  const pct = Math.max(
    0,
    Math.min(100, Math.round((prog?.progress ?? (isRunning ? 0.04 : 0)) * 100)),
  );
  const stageText = stageLabel(prog?.stage || task.stage || "started");
  const isStepStage =
    prog != null &&
    (prog.stage === "denoise" || prog.stage === "refine") &&
    prog.step > 0 &&
    prog.total_steps > 0;
  const progressStat =
    isStepStage && prog
      ? `${prog.step}/${prog.total_steps} · ${(prog.step_ms / 1000).toFixed(2)}s`
      : `${pct}%`;

  const cardClass = [
    styles.card,
    isRunning ? styles.cardRunning : "",
    isQueued ? styles.cardQueued : "",
    isDragging ? styles.cardDragging : "",
    dropEdge === "before" ? styles.cardDropBefore : "",
    dropEdge === "after" ? styles.cardDropAfter : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div
      className={cardClass}
      data-testid={`queue-task-${task.request_id}`}
      draggable={isQueued}
      onDragStart={(e) => {
        if (!isQueued) return;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData(QUEUE_TASK_DRAG_MIME, task.request_id);
        onDragStart?.(task.request_id);
      }}
      onDragOver={(e) => {
        if (!isQueued) return;
        onDragOver?.(e, task.request_id);
      }}
      onDrop={(e) => {
        if (!isQueued) return;
        onDrop?.(e, task.request_id);
      }}
      onDragEnd={() => {
        if (!isQueued) return;
        onDragEnd?.();
      }}
    >
      <div className={styles.cardTop}>
        <div className={styles.cardBadges}>
          {isQueued && (
            <Tooltip content={messages.queue.dragToReorder}>
              <span className={styles.grip} aria-hidden="true">
                <IconGrip size={13} />
              </span>
            </Tooltip>
          )}
          {isQueued && task.queue_position != null && (
            <Badge tone="neutral" mono>
              {fmt(messages.queue.positionBadge, { pos: task.queue_position })}
            </Badge>
          )}
          {isRunning && task.worker_label ? (
            <Badge tone="accent" mono>
              {task.worker_label}
            </Badge>
          ) : (
            !isQueued && <Badge tone={statusBadgeTone(task.status)}>{statusLabel}</Badge>
          )}
          <span className={styles.recipeTag}>{task.recipe}</span>
        </div>

        <div className={styles.cardActions}>
          {isQueued && queuedTotal != null && queuedTotal > 1 && (
            <>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                disabled={queuedIndex === 0}
                onClick={onMoveUp}
                title={messages.queue.moveUp}
                aria-label={messages.queue.moveUp}
              >
                <IconChevronUp size={13} />
              </Button>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                disabled={queuedIndex === queuedTotal - 1}
                onClick={onMoveDown}
                title={messages.queue.moveDown}
                aria-label={messages.queue.moveDown}
              >
                <IconChevronDown size={13} />
              </Button>
            </>
          )}

          {isHistory && task.first_filename && onViewOutput && (
            <Button
              variant="ghost"
              size="xs"
              iconOnly
              onClick={() => onViewOutput(task.first_filename!)}
              title={messages.queue.viewOutput}
              aria-label={messages.queue.viewOutput}
            >
              <IconImage size={13} />
            </Button>
          )}

          <Button
            variant="ghost"
            size="xs"
            iconOnly
            onClick={() => onRestoreParams(task.request_id)}
            title={messages.queue.restoreParams}
            aria-label={messages.queue.restoreParams}
          >
            <IconReuse size={13} />
          </Button>

          {(isRunning || isQueued) && onCancel && (
            <Button
              variant="ghostDanger"
              size="xs"
              iconOnly
              onClick={() => onCancel(task.request_id)}
              title={messages.queue.cancelTask}
              aria-label={messages.queue.cancelTask}
            >
              {isRunning ? <IconStop size={12} /> : <IconClose size={13} />}
            </Button>
          )}
        </div>
      </div>

      <p className={`${styles.prompt} ${!promptText ? styles.promptEmpty : ""}`}>
        {promptText ?? messages.queue.noPrompt}
      </p>

      {(metaParts.length > 0 || durationText) && (
        <div className={styles.metaRow}>
          <div className={styles.metaPills}>
            {metaParts.map((part, idx) => (
              <span key={`${part}-${idx}`}>{part}</span>
            ))}
          </div>
          {durationText && <span className={styles.metaTime}>{durationText}</span>}
        </div>
      )}

      {isRunning && (
        <div className={styles.progressWrap}>
          <div className={styles.progressTop}>
            <span className={styles.progressStage}>
              {prog && (prog.shot_count ?? 0) > 1 && typeof prog.shot_index === "number"
                ? `${fmt(messages.composer.shotProgressPrefix, {
                    shot: prog.shot_index + 1,
                    shots: prog.shot_count ?? 1,
                  })} · ${stageText}`
                : prog && (prog.batch_count ?? 1) > 1 && typeof prog.batch_index === "number"
                  ? `${fmt(messages.composer.batchProgressPrefix, {
                      batch: prog.batch_index + 1,
                      batches: prog.batch_count ?? 1,
                    })} · ${stageText}`
                  : stageText}
            </span>
            <span className={styles.progressStat}>{progressStat}</span>
          </div>
          <div className={styles.progressTrack}>
            <div className={styles.progressFill} style={{ width: `${pct}%` }} />
          </div>
        </div>
      )}

      {task.status === "failed" && task.error && (
        <p className={styles.errorSnippet}>{task.error}</p>
      )}
    </div>
  );
}
