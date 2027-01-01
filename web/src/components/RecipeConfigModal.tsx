import { useEffect, useRef, useState } from "react";
import type { LoadRecipePayload, RecipeEntry, ScannedModels } from "../client";
import { useI18n } from "../i18n";
import {
  isExternalFileDrag,
  isInPageDrag,
  isJsonRequestFile,
  isPotentialJsonFileDrag,
} from "../requestValidation";
import {
  Alert,
  Badge,
  Button,
  Dialog,
  IconRefresh,
  IconUpload,
  ScrollArea,
  SegmentedControl,
} from "../ui";
import { ModelSlotList } from "./recipeConfig/ModelSlotList";
import { RecipeBrowser } from "./recipeConfig/RecipeBrowser";
import styles from "./RecipeConfigModal.module.scss";

export interface RecipeConfigModalProps {
  open?: boolean;
  recipes: RecipeEntry[];
  activeRecipeId: string;
  loadedRecipeId: string | null;
  visibleGpuCount?: number;
  scanned: ScannedModels | null;
  draftsByRecipe: Record<string, LoadRecipePayload>;
  isLoading: boolean;
  isGenerating: boolean;
  importErrors: string[];
  importSuccess: string | null;
  onUpdateDraft: (recipeId: string, draft: LoadRecipePayload) => void;
  onClearImportFeedback: () => void;
  onRefreshScan: () => void;
  onLoad: (payload: LoadRecipePayload) => Promise<void>;
  onUnload: () => Promise<void>;
  onImportRequestJson: () => void;
  onDropJsonFile: (file: File) => Promise<void>;
  onClose: () => void;
}

export function RecipeConfigModal({
  open = true,
  recipes,
  activeRecipeId,
  loadedRecipeId,
  visibleGpuCount = 1,
  scanned,
  draftsByRecipe,
  isLoading,
  isGenerating,
  importErrors,
  importSuccess,
  onUpdateDraft,
  onClearImportFeedback,
  onRefreshScan,
  onLoad,
  onUnload,
  onImportRequestJson,
  onDropJsonFile,
  onClose,
}: RecipeConfigModalProps) {
  const { messages, fmt, recipeLabel, recipeDescription, residencyLabel, residencyHint } =
    useI18n();

  const [browsingId, setBrowsingId] = useState<string>(
    () => activeRecipeId || recipes[0]?.id || "",
  );
  const [dragOver, setDragOver] = useState(false);
  const detailViewportRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (open && activeRecipeId && recipes.some((r) => r.id === activeRecipeId)) {
      setBrowsingId(activeRecipeId);
    }
  }, [open, activeRecipeId, recipes]);

  useEffect(() => {
    if (detailViewportRef.current) detailViewportRef.current.scrollTop = 0;
  }, [browsingId]);

  const selectedRecipe = recipes.find((r) => r.id === browsingId) ?? recipes[0] ?? null;
  if (!selectedRecipe) return null;

  const currentDraft: LoadRecipePayload =
    draftsByRecipe[selectedRecipe.id] ?? selectedRecipe.default_load;
  const residency = currentDraft.residency;
  const models = currentDraft.models || {};
  const hasMultiGpu = visibleGpuCount > 1;
  const supportsPp = Boolean(selectedRecipe.supports_pp);
  const autoDp = selectedRecipe.auto_dp ?? (hasMultiGpu ? visibleGpuCount : 1);
  const autoPp = selectedRecipe.auto_pp ?? 1;

  const formatTopoTag = (dp: number, pp: number): string => {
    if (dp <= 1 && pp <= 1) return messages.configModal.parallelSingle;
    if (pp <= 1) return `DP×${dp}`;
    if (dp <= 1) return `PP×${pp}`;
    return `DP${dp}×PP${pp}`;
  };

  const parallelChoice: string = (() => {
    const d = currentDraft.dp;
    const p = currentDraft.pp;
    if (d == null && p == null) return "auto";
    if (d === 1 && p === 1) return "single";
    if ((p ?? 1) === 1 && (d ?? visibleGpuCount) === visibleGpuCount) return "dp";
    if (supportsPp && (d ?? 1) === 1 && (p ?? visibleGpuCount) === visibleGpuCount) return "pp";
    if (
      supportsPp &&
      visibleGpuCount >= 4 &&
      visibleGpuCount % 2 === 0 &&
      d === visibleGpuCount / 2 &&
      p === 2
    ) {
      return "dp_pp";
    }
    return "auto";
  })();

  const parallelOptions = [
    {
      value: "auto",
      label: `${messages.configModal.parallelAuto} (${formatTopoTag(autoDp, autoPp)})`,
    },
    { value: "dp", label: `DP×${visibleGpuCount}` },
    ...(supportsPp
      ? [
          ...(visibleGpuCount >= 4 && visibleGpuCount % 2 === 0
            ? [{ value: "dp_pp", label: `DP${visibleGpuCount / 2}×PP2` }]
            : []),
          { value: "pp", label: `PP×${visibleGpuCount}` },
        ]
      : []),
    { value: "single", label: messages.configModal.parallelSingle },
  ];

  const parallelHint =
    parallelChoice === "single"
      ? messages.configModal.parallelHintSingle
      : parallelChoice === "dp"
        ? messages.configModal.parallelHintDp
        : parallelChoice === "pp" || parallelChoice === "dp_pp"
          ? messages.configModal.parallelHintPp
          : autoPp > 1
            ? messages.configModal.parallelHintAutoPp
            : messages.configModal.parallelHintAutoDp;

  const updateDraft = (patch: Partial<LoadRecipePayload>) => {
    onUpdateDraft(selectedRecipe.id, { ...currentDraft, recipe: selectedRecipe.id, ...patch });
  };

  const selectParallelChoice = (choice: string) => {
    if (choice === "auto") {
      updateDraft({ dp: undefined, pp: undefined });
    } else if (choice === "single") {
      updateDraft({ dp: 1, pp: 1 });
    } else if (choice === "dp") {
      updateDraft({ dp: visibleGpuCount, pp: 1 });
    } else if (choice === "pp") {
      updateDraft({ dp: 1, pp: visibleGpuCount });
    } else if (choice === "dp_pp") {
      updateDraft({ dp: Math.max(1, Math.floor(visibleGpuCount / 2)), pp: 2 });
    }
  };

  const isSelectedLoaded = loadedRecipeId === selectedRecipe.id;
  const hasAnyLoaded = Boolean(loadedRecipeId);
  const residencyOptions = selectedRecipe.residency_options.map((opt) => ({
    value: opt,
    label: residencyLabel(opt),
    title: residencyHint(opt),
  }));

  const primaryActionText = isLoading
    ? messages.configModal.loadingWeights
    : isSelectedLoaded
      ? messages.configModal.reloadAndApply
      : hasAnyLoaded
        ? messages.configModal.switchAndLoad
        : messages.configModal.loadNow;

  return (
    <Dialog
      open={open}
      size="lg"
      flushBody
      title={messages.configModal.modalTitle}
      subtitle={messages.configModal.modalSubtitle}
      closeLabel={messages.common.close}
      onClose={onClose}
      onDragOver={(e) => {
        if (!isExternalFileDrag(e.dataTransfer)) return;
        e.preventDefault();
        e.stopPropagation();
        if (isPotentialJsonFileDrag(e.dataTransfer)) {
          e.dataTransfer.dropEffect = "copy";
          if (!dragOver) setDragOver(true);
        } else {
          e.dataTransfer.dropEffect = "none";
          if (dragOver) setDragOver(false);
        }
      }}
      onDragLeave={(e) => {
        const related = e.relatedTarget as Node | null;
        if (!related || !e.currentTarget.contains(related)) setDragOver(false);
      }}
      onDrop={(e) => {
        setDragOver(false);
        if (isInPageDrag(e.dataTransfer)) return;
        const files = Array.from(e.dataTransfer.files ?? []);
        if (files.length === 0) return;
        e.preventDefault();
        e.stopPropagation();
        const jsonFile = files.find(isJsonRequestFile);
        if (jsonFile) void onDropJsonFile(jsonFile);
      }}
      footer={
        <>
          <div>
            {hasAnyLoaded && (
              <Button
                variant="ghostDanger"
                size="sm"
                disabled={isLoading}
                onClick={() => void onUnload()}
              >
                {messages.configModal.unload}
              </Button>
            )}
          </div>
          <div className={styles.footActions}>
            <Button variant="ghost" size="sm" onClick={onClose} disabled={isLoading}>
              {messages.common.cancel}
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={isLoading}
              onClick={() =>
                void onLoad({
                  recipe: selectedRecipe.id,
                  residency,
                  models,
                  ...(hasMultiGpu && parallelChoice !== "auto"
                    ? { dp: currentDraft.dp, pp: currentDraft.pp }
                    : {}),
                })
              }
            >
              {primaryActionText}
            </Button>
          </div>
        </>
      }
    >
      <div className={styles.split}>
        <RecipeBrowser
          recipes={recipes}
          selectedId={selectedRecipe.id}
          loadedRecipeId={loadedRecipeId}
          onSelect={setBrowsingId}
        />

        <ScrollArea
          viewportRef={detailViewportRef}
          className={styles.detail}
          contentClassName={styles.detailContent}
        >
          <div className={styles.detailBody}>
            <div className={styles.detailHead}>
              <div className={styles.detailTitleRow}>
                <h3 className={styles.detailTitle}>{recipeLabel(selectedRecipe)}</h3>
                {isSelectedLoaded ? (
                  <Badge tone="ok">{messages.configModal.currentlyLoaded}</Badge>
                ) : (
                  <Badge tone="neutral" mono>
                    {selectedRecipe.id}
                  </Badge>
                )}
              </div>
              <p className={styles.detailDesc}>{recipeDescription(selectedRecipe)}</p>
            </div>

            <div
              className={`${styles.dropzone} ${dragOver ? styles.dragOver : ""}`}
              onClick={onImportRequestJson}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onImportRequestJson();
                }
              }}
            >
              <div className={styles.dropIcon}>
                <IconUpload size={14} />
              </div>
              <div className={styles.dropText}>
                <strong>
                  {dragOver ? messages.configModal.dropActive : messages.configModal.dropTitle}
                </strong>
                <span>{messages.configModal.dropHint}</span>
              </div>
            </div>

            {importErrors.length > 0 && (
              <Alert
                tone="error"
                title={fmt(messages.configModal.validationFailed, {
                  count: importErrors.length,
                })}
                action={
                  <Button variant="ghostDanger" size="xs" onClick={onClearImportFeedback}>
                    {messages.common.clear}
                  </Button>
                }
              >
                <ul>
                  {importErrors.map((err, i) => (
                    <li key={i}>{err}</li>
                  ))}
                </ul>
              </Alert>
            )}

            {importSuccess && importErrors.length === 0 && (
              <Alert
                tone="success"
                inline
                action={
                  <Button variant="ghost" size="xs" onClick={onClearImportFeedback}>
                    {messages.common.close}
                  </Button>
                }
              >
                <span>{importSuccess}</span>
              </Alert>
            )}

            {isGenerating && (
              <Alert tone="warn">{messages.configModal.generatingWarning}</Alert>
            )}

            <div className={styles.field}>
              <div className={styles.fieldHead}>
                <span className={styles.label}>{messages.configModal.residencyLabel}</span>
                <Button
                  variant="ghost"
                  size="xs"
                  iconOnly
                  onClick={onRefreshScan}
                  title={`${messages.configModal.rescanModels}${
                    scanned?.models_dir ? ` (${scanned.models_dir})` : ""
                  }`}
                  aria-label={messages.configModal.rescanModels}
                >
                  <IconRefresh size={13} />
                </Button>
              </div>
              <SegmentedControl
                fullWidth
                value={residency}
                options={residencyOptions}
                ariaLabel={messages.configModal.residencyLabel}
                onChange={(nextResidency) => updateDraft({ residency: nextResidency })}
              />
              {residencyHint(residency) && (
                <span className={styles.residencyHint}>{residencyHint(residency)}</span>
              )}
            </div>

            {hasMultiGpu && (
              <div className={styles.field}>
                <div className={styles.fieldHead}>
                  <span className={styles.label}>{messages.configModal.parallelLabel}</span>
                  <Badge tone="neutral" mono>
                    {visibleGpuCount} GPU
                  </Badge>
                </div>
                <SegmentedControl
                  fullWidth
                  value={parallelChoice}
                  options={parallelOptions}
                  ariaLabel={messages.configModal.parallelLabel}
                  onChange={selectParallelChoice}
                />
                <span className={styles.residencyHint}>{parallelHint}</span>
              </div>
            )}

            <ModelSlotList
              recipeId={selectedRecipe.id}
              schema={selectedRecipe.model_schema}
              models={models}
              scanned={scanned}
              onChangeSlot={(key, value) => updateDraft({ models: { ...models, [key]: value } })}
            />
          </div>
        </ScrollArea>
      </div>
    </Dialog>
  );
}
