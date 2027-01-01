import type { GenerateProgressEvent } from "../../client";
import { useI18n } from "../../i18n";
import { Alert, Button, IconQueue, IconSpark, NumberField } from "../../ui";
import styles from "../ComposerPanel.module.scss";

export interface ComposerFooterProps {
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isSubmitting?: boolean;
  runningCount?: number;
  queuedCount?: number;
  canGenerate: boolean;
  hasRequiredFilled: boolean;
  batchCount?: number;
  batchSize?: number;
  onChangeBatchCount?: (next: number) => void;
  onChangeBatchSize?: (next: number) => void;
  progress: GenerateProgressEvent | null;
  activeStage: string | null;
  elapsedSec: number;
  generationError: string | null;
  onDismissError?: () => void;
  onSubmitTask: () => void;
  onOpenQueue?: () => void;
}

export function ComposerFooter({
  isLoaded,
  isLoadingRecipe,
  isSubmitting = false,
  runningCount = 0,
  queuedCount = 0,
  canGenerate,
  hasRequiredFilled,
  batchCount = 1,
  batchSize = 1,
  onChangeBatchCount,
  onChangeBatchSize,
  progress,
  activeStage,
  elapsedSec,
  generationError,
  onDismissError,
  onSubmitTask,
  onOpenQueue,
}: ComposerFooterProps) {
  const { messages, fmt, stageLabel } = useI18n();

  const totalImages = Math.max(1, batchCount) * Math.max(1, batchSize);
  const hasRunning = runningCount > 0;
  const hasActiveQueue = runningCount > 0 || queuedCount > 0;

  const pct = Math.max(
    0,
    Math.min(100, Math.round((progress?.progress ?? (hasRunning ? 0.05 : 0)) * 100)),
  );
  const baseStageText = activeStage ? stageLabel(activeStage) : messages.common.loading;

  const isStoryboardShot =
    hasRunning &&
    progress != null &&
    (progress.shot_count ?? 0) > 1 &&
    typeof progress.shot_index === "number" &&
    typeof progress.shot_progress === "number";

  const isMultiBatch =
    hasRunning &&
    !isStoryboardShot &&
    progress != null &&
    (progress.shot_count ?? 0) <= 1 &&
    (progress.batch_count ?? 1) > 1 &&
    typeof progress.batch_index === "number";

  const hasDualProgress = isStoryboardShot || isMultiBatch;

  const subProgressFraction = isStoryboardShot
    ? (progress?.shot_progress ?? 0)
    : isMultiBatch
      ? typeof progress?.batch_progress === "number"
        ? progress.batch_progress
        : progress && progress.total_steps > 0
          ? progress.step / progress.total_steps
          : 0
      : 0;

  const subPct = hasDualProgress
    ? Math.max(0, Math.min(100, Math.round(subProgressFraction * 100)))
    : 0;

  const overallLabel =
    isStoryboardShot && progress
      ? fmt(messages.composer.storyboardOverall, {
          shot: (progress.shot_index ?? 0) + 1,
          shots: progress.shot_count ?? 1,
        })
      : isMultiBatch && progress
        ? fmt(messages.composer.batchOverall, {
            batch: (progress.batch_index ?? 0) + 1,
            batches: progress.batch_count ?? 1,
          })
        : baseStageText;

  const isStepStage =
    (progress?.stage === "denoise" || progress?.stage === "refine") &&
    progress.step > 0 &&
    progress.total_steps > 0;

  const subInternalStat =
    isStepStage && progress
      ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
      : `${subPct}%`;

  const submitLabel = !isLoaded
    ? messages.composer.loadFirst
    : isSubmitting
      ? messages.composer.submittingTask
      : totalImages > 1
        ? fmt(messages.composer.submitBatch, { total: totalImages })
        : messages.composer.submitTask;

  return (
    <div className={styles.footer}>
      {generationError && (
        <Alert
          tone="error"
          title={messages.composer.generationErrorTitle}
          onDismiss={onDismissError}
          dismissLabel={messages.common.close}
          scrollable
        >
          <p className={styles.errorText}>{generationError}</p>
        </Alert>
      )}

      {onChangeBatchCount && onChangeBatchSize && (
        <div className={styles.batchBar}>
          <div className={styles.batchGrid}>
            <div className={styles.batchField}>
              <label htmlFor="mdit-batch-count" className={styles.batchLabel}>
                {messages.composer.batchCount}
              </label>
              <NumberField
                id="mdit-batch-count"
                ariaLabel={messages.composer.batchCount}
                value={batchCount}
                defaultValue={1}
                min={1}
                max={64}
                step={1}
                integer
                onChange={onChangeBatchCount}
              />
            </div>
            <div className={styles.batchField}>
              <label htmlFor="mdit-batch-size" className={styles.batchLabel}>
                {messages.composer.batchSize}
              </label>
              <NumberField
                id="mdit-batch-size"
                ariaLabel={messages.composer.batchSize}
                value={batchSize}
                defaultValue={1}
                min={1}
                max={16}
                step={1}
                integer
                onChange={onChangeBatchSize}
              />
            </div>
          </div>
        </div>
      )}

      {hasActiveQueue && (
        <div
          className={styles.queueStrip}
          role={onOpenQueue ? "button" : undefined}
          tabIndex={onOpenQueue ? 0 : undefined}
          onClick={onOpenQueue}
          onKeyDown={(e) => {
            if (onOpenQueue && (e.key === "Enter" || e.key === " ")) {
              e.preventDefault();
              onOpenQueue();
            }
          }}
        >
          <div className={styles.queueStripHead}>
            <span className={styles.queueStripMeta}>
              <i className={styles.queueStripDot} aria-hidden="true" />
              {fmt(messages.composer.activeQueueHint, {
                running: runningCount,
                queued: queuedCount,
              })}
            </span>
            {onOpenQueue && (
              <span className={styles.queueStripLink}>
                <IconQueue size={12} />
                <span>{messages.composer.viewQueue}</span>
              </span>
            )}
          </div>

          {hasRunning && (
            <div className={styles.progressBox}>
              {hasDualProgress && progress ? (
                <>
                  <div className={styles.progressTop}>
                    <span className={styles.progressStage}>{overallLabel}</span>
                    <span className={styles.progressStat}>
                      {`${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
                    </span>
                  </div>
                  <div className={styles.progressTrack}>
                    <div className={styles.progressFill} style={{ width: `${pct}%` }} />
                  </div>
                  <div className={styles.subProgress} data-testid="sub-item-progress">
                    <div className={styles.subProgressTop}>
                      <span className={styles.subProgressStage}>{baseStageText}</span>
                      <span className={styles.progressStat}>{subInternalStat}</span>
                    </div>
                    <div className={styles.subProgressTrack}>
                      <div
                        className={styles.subProgressFill}
                        style={{ width: `${subPct}%` }}
                      />
                    </div>
                  </div>
                </>
              ) : (
                <>
                  <div className={styles.progressTop}>
                    <span className={styles.progressStage}>{baseStageText}</span>
                    <span className={styles.progressStat}>
                      {isStepStage && progress
                        ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
                        : `${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
                    </span>
                  </div>
                  <div className={styles.progressTrack}>
                    <div className={styles.progressFill} style={{ width: `${pct}%` }} />
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      )}

      <Button
        variant="primary"
        size="lg"
        fullWidth
        disabled={
          !canGenerate ||
          !isLoaded ||
          isLoadingRecipe ||
          isSubmitting ||
          !hasRequiredFilled
        }
        onClick={onSubmitTask}
      >
        <IconSpark size={15} />
        <span>{submitLabel}</span>
        {isLoaded && !isSubmitting && <kbd className={styles.kbd}>Ctrl↵</kbd>}
      </Button>
    </div>
  );
}
