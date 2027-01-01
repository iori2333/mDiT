import { useState } from "react";
import type { GenerateProgressEvent, OutputItem, RecipeEntry } from "../client";
import { useI18n } from "../i18n";
import {
  Button,
  Collapsible,
  DockPanel,
  IconSliders,
  ResizeHandle,
  ScrollArea,
} from "../ui";
import { ComposerFooter } from "./composer/ComposerFooter";
import { SchemaField } from "./composer/SchemaField";
import styles from "./ComposerPanel.module.scss";

export interface ComposerPanelProps {
  open?: boolean;
  recipe: RecipeEntry | null;
  params: Record<string, unknown>;
  onChangeParams: (next: Record<string, unknown>) => void;
  baseUrl?: string;
  outputs?: OutputItem[];
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isSubmitting?: boolean;
  runningCount?: number;
  queuedCount?: number;
  canGenerate: boolean;
  batchCount?: number;
  batchSize?: number;
  onChangeBatchCount?: (next: number) => void;
  onChangeBatchSize?: (next: number) => void;
  progress: GenerateProgressEvent | null;
  activeStage: string | null;
  elapsedSec: number;
  generationError?: string | null;
  onDismissError?: () => void;
  onSubmitTask: () => void;
  onOpenQueue?: () => void;
  isPolishingPrompt?: boolean;
  polishingField?: string | null;
  onPolishPrompt?: (fieldKey: string, currentText: string) => void;
  onCancelPolishPrompt?: () => void;
  canUndoPolishPrompt?: (fieldKey: string) => boolean;
  onUndoPolishPrompt?: (fieldKey: string) => void;
  onOpenRecipeConfig: () => void;
  width?: number;
  minWidth?: number;
  maxWidth?: number;
  onResizeWidth?: (nextWidth: number) => void;
  onResetWidth?: () => void;
}

export function ComposerPanel({
  open = true,
  recipe,
  params,
  onChangeParams,
  baseUrl = "",
  outputs = [],
  isLoaded,
  isLoadingRecipe,
  isSubmitting = false,
  runningCount = 0,
  queuedCount = 0,
  canGenerate,
  batchCount = 1,
  batchSize = 1,
  onChangeBatchCount,
  onChangeBatchSize,
  progress,
  activeStage,
  elapsedSec,
  generationError = null,
  onDismissError,
  onSubmitTask,
  onOpenQueue,
  isPolishingPrompt = false,
  polishingField = null,
  onPolishPrompt,
  onCancelPolishPrompt,
  canUndoPolishPrompt,
  onUndoPolishPrompt,
  onOpenRecipeConfig,
  width,
  minWidth = 268,
  maxWidth = 560,
  onResizeWidth,
  onResetWidth,
}: ComposerPanelProps) {
  const { messages, fmt } = useI18n();
  const [negOpen, setNegOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [isResizing, setIsResizing] = useState(false);

  const recipeId = recipe?.id ?? "";
  const schema = recipe?.request_schema ?? [];
  const storyboardField = schema.find((f) => f.widget === "storyboard");
  const storyboardShots =
    storyboardField && Array.isArray(params[storyboardField.key])
      ? (params[storyboardField.key] as Array<{ prompt?: unknown }>)
      : [];
  const isStoryboardActive = storyboardShots.length > 0;

  const primaryFields = schema.filter(
    (f) => f.group === "primary" && !(isStoryboardActive && f.key === "prompt"),
  );
  const samplingFields = schema.filter(
    (f) => f.group === "sampling" && !(isStoryboardActive && f.key === "duration_sec"),
  );
  const advancedFields = schema.filter((f) => f.group === "advanced");

  const setField = (key: string, value: unknown) => {
    onChangeParams({ ...params, [key]: value });
  };
  const patchParams = (patch: Record<string, unknown>) => {
    onChangeParams({ ...params, ...patch });
  };

  const hasRequiredFilled = schema.every((f) => {
    if (f.widget === "storyboard" && isStoryboardActive) {
      return storyboardShots.every(
        (s) => typeof s?.prompt === "string" && s.prompt.trim().length > 0,
      );
    }
    if (!f.required) return true;
    if (isStoryboardActive && (f.key === "prompt" || f.key === "duration_sec")) {
      return true;
    }
    if (f.widget === "resolution") {
      return Number(params[f.width_key || "width"]) > 0 && Number(params[f.height_key || "height"]) > 0;
    }
    const v = params[f.key];
    if (
      f.widget === "image_list" ||
      f.widget === "video_list" ||
      f.widget === "audio_list"
    ) {
      const list = Array.isArray(v)
        ? v.filter((x) => typeof x === "string" && x.trim().length > 0)
        : [];
      return list.length >= (f.min ?? 1);
    }
    if (typeof v === "string") return v.trim().length > 0;
    return v !== undefined && v !== null;
  });

  const canQuickGenerate =
    canGenerate && isLoaded && !isSubmitting && !isPolishingPrompt && hasRequiredFilled;
  const canPolishPrompt = canGenerate && runningCount === 0 && !isLoadingRecipe;
  const panelWidth = width ?? 344;

  const renderFields = (fields: typeof schema) =>
    fields.map((field) => (
      <SchemaField
        key={field.key}
        field={field}
        recipeId={recipeId}
        params={params}
        baseUrl={baseUrl}
        outputs={outputs}
        negOpen={negOpen}
        onSetNegOpen={setNegOpen}
        canQuickGenerate={canQuickGenerate}
        onGenerate={onSubmitTask}
        canPolishPrompt={canPolishPrompt}
        isPolishingPrompt={isPolishingPrompt}
        polishingField={polishingField}
        onPolishPrompt={onPolishPrompt}
        onCancelPolishPrompt={onCancelPolishPrompt}
        canUndoPolishPrompt={canUndoPolishPrompt}
        onUndoPolishPrompt={onUndoPolishPrompt}
        onChangeField={setField}
        onPatchParams={patchParams}
      />
    ));

  return (
    <DockPanel
      side="left"
      open={open}
      width={panelWidth}
      disableTransition={isResizing}
      ariaLabel={recipe ? recipe.id : "Composer"}
      className={isResizing ? styles.resizing : ""}
      innerClassName={styles.panel}
    >
      <ScrollArea className={styles.scroll} contentClassName={styles.scrollContent}>
        {!recipe ? (
          <div className={styles.empty}>{messages.composer.connectPrompt}</div>
        ) : (
          <>
            {!isLoaded && (
              <div className={styles.unloadedCard}>
                <div className={styles.unloadedText}>
                  <strong>
                    {fmt(messages.composer.notLoadedTitle, { recipe: recipe.id })}
                  </strong>
                  <span>{messages.composer.notLoadedDesc}</span>
                </div>
                <Button
                  variant="primary"
                  size="sm"
                  fullWidth
                  disabled={isLoadingRecipe}
                  onClick={onOpenRecipeConfig}
                >
                  {isLoadingRecipe
                    ? messages.header.loadingRecipe
                    : messages.composer.configureAndLoad}
                </Button>
              </div>
            )}

            {renderFields(primaryFields)}

            {samplingFields.length > 0 && (
              <div className={styles.grid2}>{renderFields(samplingFields)}</div>
            )}

            {advancedFields.length > 0 && (
              <Collapsible
                open={advancedOpen}
                onToggle={() => setAdvancedOpen((v) => !v)}
                title={messages.composer.advancedSection}
                icon={<IconSliders size={13} />}
                badge={advancedFields.length}
              >
                <div className={styles.grid2}>{renderFields(advancedFields)}</div>
              </Collapsible>
            )}
          </>
        )}
      </ScrollArea>

      <ComposerFooter
        isLoaded={isLoaded}
        isLoadingRecipe={isLoadingRecipe}
        isSubmitting={isSubmitting}
        runningCount={runningCount}
        queuedCount={queuedCount}
        canGenerate={canGenerate && !isPolishingPrompt}
        hasRequiredFilled={hasRequiredFilled}
        batchCount={storyboardField ? 1 : batchCount}
        batchSize={storyboardField ? 1 : batchSize}
        onChangeBatchCount={storyboardField ? undefined : onChangeBatchCount}
        onChangeBatchSize={storyboardField ? undefined : onChangeBatchSize}
        progress={progress}
        activeStage={activeStage}
        elapsedSec={elapsedSec}
        generationError={generationError}
        onDismissError={onDismissError}
        onSubmitTask={onSubmitTask}
        onOpenQueue={onOpenQueue}
      />

      {onResizeWidth && (
        <ResizeHandle
          value={panelWidth}
          min={minWidth}
          max={maxWidth}
          label={messages.composer.resizeHandle}
          onResize={onResizeWidth}
          onReset={onResetWidth}
          onResizingChange={setIsResizing}
        />
      )}
    </DockPanel>
  );
}
