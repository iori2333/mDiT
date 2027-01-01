import { useCallback, useEffect, useRef, useState } from "react";
import type {
  LoadRecipePayload,
  OutputItem,
  OutputMetaPatch,
  QueueTaskSummary,
} from "./client";
import { CanvasStage } from "./components/CanvasStage";
import { ComposerPanel } from "./components/ComposerPanel";
import { HeaderBar } from "./components/HeaderBar";
import { Lightbox, type FlipRect } from "./components/Lightbox";
import { TaskQueueDrawer } from "./components/queue/TaskQueueDrawer";
import { RecipeConfigModal } from "./components/RecipeConfigModal";
import { WorkflowDrawer } from "./components/WorkflowDrawer";
import { mergeRecipeParamsWithSaved } from "./draftStorage";
import { usePromptAssist } from "./hooks/usePromptAssist";
import { useRequestJsonIO } from "./hooks/useRequestJsonIO";
import { useStudioBackend } from "./hooks/useStudioBackend";
import { useTaskQueue } from "./hooks/useTaskQueue";
import { useToasts } from "./hooks/useToasts";
import { useI18n } from "./i18n";
import { copyImageToClipboard, saveImageAs } from "./imageActions";
import { buildReusePlan } from "./outputMeta";
import {
  isExternalFileDrag,
  isInPageDrag,
  isJsonRequestFile,
  isPotentialJsonFileDrag,
} from "./requestValidation";
import { ToastStack } from "./ui";
import styles from "./App.module.scss";

const COMPOSER_WIDTH_KEY = "mdit_composer_width";
const DEFAULT_COMPOSER_WIDTH = 344;
const MIN_COMPOSER_WIDTH = 268;
const MAX_COMPOSER_WIDTH = 560;

function loadSavedComposerWidth(): number {
  try {
    const raw = Number(localStorage.getItem(COMPOSER_WIDTH_KEY));
    if (Number.isFinite(raw) && raw >= MIN_COMPOSER_WIDTH && raw <= MAX_COMPOSER_WIDTH) {
      return Math.round(raw);
    }
  } catch {
    // ignore
  }
  return DEFAULT_COMPOSER_WIDTH;
}

export function App() {
  const { locale, messages, fmt } = useI18n();
  const { toasts, pushToast } = useToasts();
  const studio = useStudioBackend();

  const [composerOpen, setComposerOpen] = useState(true);
  const [composerWidth, setComposerWidth] = useState<number>(loadSavedComposerWidth);
  const [viewportWidth, setViewportWidth] = useState<number>(() =>
    typeof window !== "undefined" ? window.innerWidth : 1440,
  );
  const [queueOpen, setQueueOpen] = useState(false);
  const [workflowOpen, setWorkflowOpen] = useState(false);
  const [configModalOpen, setConfigModalOpen] = useState(false);
  const [isLoadingRecipe, setIsLoadingRecipe] = useState(false);
  const [globalDragOver, setGlobalDragOver] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [lightboxMounted, setLightboxMounted] = useState(false);
  const [galleryExpanded, setGalleryExpanded] = useState(false);
  const [pendingAfterLightbox, setPendingAfterLightbox] = useState<{
    openComposer: boolean;
    openConfig: boolean;
  } | null>(null);

  const importInputRef = useRef<HTMLInputElement>(null);
  const canvasImageRef = useRef<HTMLImageElement | HTMLVideoElement | null>(null);
  const galleryAnchorGetterRef = useRef<((filename: string) => FlipRect | null) | null>(null);

  const handleTaskCompleted = useCallback(
    async (task: QueueTaskSummary) => {
      const targetFilename = task.first_filename ?? task.output_filenames?.[0];
      if (targetFilename) studio.setSelectedFilename(targetFilename);
      await studio.loadOutputs(targetFilename);
    },
    [studio.loadOutputs, studio.setSelectedFilename],
  );

  const taskQueue = useTaskQueue({
    client: studio.client,
    connectionState: studio.connectionState,
    selectedRecipe: studio.selectedRecipe,
    isSelectedLoaded: studio.isSelectedLoaded,
    currentParams: studio.currentParams,
    batchCount: studio.batchCount,
    batchSize: studio.batchSize,
    onTaskCompleted: handleTaskCompleted,
    pushToast,
  });

  const openConfigModal = useCallback(() => setConfigModalOpen(true), []);

  const handleUpdatePromptField = useCallback(
    (recipeId: string, fieldKey: string, value: string) => {
      studio.setParamsByRecipe((prev) => ({
        ...prev,
        [recipeId]: {
          ...(prev[recipeId] ?? {}),
          [fieldKey]: value,
        },
      }));
    },
    [studio.setParamsByRecipe],
  );

  const promptAssist = usePromptAssist({
    client: studio.client,
    connectionState: studio.connectionState,
    selectedRecipe: studio.selectedRecipe,
    onUpdateField: handleUpdatePromptField,
    pushToast,
  });

  const jsonIO = useRequestJsonIO({
    serverInfo: studio.serverInfo,
    scannedModels: studio.scannedModels,
    selectedRecipe: studio.selectedRecipe,
    selectedRecipeId: studio.selectedRecipeId,
    currentLoadDraft: studio.currentLoadDraft,
    currentParams: studio.currentParams,
    isGenerating: taskQueue.hasActive,
    interruptGeneration: taskQueue.cancelAll,
    setSelectedRecipeId: studio.setSelectedRecipeId,
    setParamsByRecipe: studio.setParamsByRecipe,
    setLoadDraftByRecipe: studio.setLoadDraftByRecipe,
    openConfigModal,
    pushToast,
  });

  useEffect(() => {
    const onResize = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const maxComposerWidth = Math.max(
    MIN_COMPOSER_WIDTH,
    Math.min(MAX_COMPOSER_WIDTH, Math.floor(viewportWidth * 0.55)),
  );
  const effectiveComposerWidth = Math.max(
    MIN_COMPOSER_WIDTH,
    Math.min(maxComposerWidth, composerWidth),
  );

  const handleResizeComposer = useCallback((nextWidth: number) => {
    setComposerWidth(nextWidth);
    try {
      localStorage.setItem(COMPOSER_WIDTH_KEY, String(nextWidth));
    } catch {
      // ignore
    }
  }, []);

  const handleResetComposerWidth = useCallback(() => {
    setComposerWidth(DEFAULT_COMPOSER_WIDTH);
    try {
      localStorage.removeItem(COMPOSER_WIDTH_KEY);
    } catch {
      // ignore
    }
  }, []);

  const handleSelectOutput = useCallback(
    (item: OutputItem) => studio.setSelectedFilename(item.filename),
    [studio.setSelectedFilename],
  );

  const handleRefreshOutputs = useCallback(() => {
    void studio.loadOutputs();
  }, [studio.loadOutputs]);

  const openRecipeConfig = useCallback(() => {
    void studio.refreshModelsScan();
    setConfigModalOpen(true);
  }, [studio.refreshModelsScan]);

  useEffect(() => {
    if (!pendingAfterLightbox || lightboxOpen || lightboxMounted) return;
    const pending = pendingAfterLightbox;
    setPendingAfterLightbox(null);
    if (pending.openComposer) setComposerOpen(true);
    if (pending.openConfig) {
      jsonIO.clearImportFeedback();
      openRecipeConfig();
    }
  }, [
    pendingAfterLightbox,
    lightboxOpen,
    lightboxMounted,
    jsonIO.clearImportFeedback,
    openRecipeConfig,
  ]);

  const handleLoadRecipe = async (payload: LoadRecipePayload) => {
    setIsLoadingRecipe(true);
    taskQueue.setSubmitError(null);
    if (taskQueue.hasActive) {
      pushToast("info", messages.toasts.switchingRecipe);
      await taskQueue.cancelAll();
    }
    try {
      const info = await studio.client.loadRecipe(payload);
      studio.setSelectedRecipeId(payload.recipe);
      studio.setLoadDraftByRecipe((prev) => ({ ...prev, [payload.recipe]: payload }));
      studio.hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast(
        "success",
        fmt(messages.toasts.loadedRecipe, {
          recipe: payload.recipe,
          sec: (info.startup_load_ms / 1000).toFixed(2),
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.loadFailed);
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleUnloadRecipe = async () => {
    setIsLoadingRecipe(true);
    taskQueue.setSubmitError(null);
    if (taskQueue.hasActive) await taskQueue.cancelAll();
    try {
      const info = await studio.client.unloadRecipe();
      studio.hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast("info", messages.toasts.unloadedRecipe);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.unloadFailed);
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleRestoreTaskParams = async (requestId: string) => {
    try {
      const res = await taskQueue.getTaskParams(requestId);
      const recipes = studio.serverInfo?.available_recipes ?? [];
      const targetRecipe = recipes.find((r) => r.id === res.recipe) ?? null;
      const mergedParams = targetRecipe
        ? mergeRecipeParamsWithSaved(targetRecipe, res.params)
        : res.params;

      studio.setSelectedRecipeId(res.recipe);
      studio.setParamsByRecipe((prev) => ({
        ...prev,
        [res.recipe]: mergedParams,
      }));
      studio.setBatchCount(Math.max(1, Math.min(64, res.batch_count || 1)));
      studio.setBatchSize(Math.max(1, Math.min(16, res.batch_size || 1)));
      setComposerOpen(true);
      setQueueOpen(false);

      if (studio.serverInfo?.recipe !== res.recipe) {
        pushToast(
          "info",
          fmt(messages.queue.paramsRestoredDifferentRecipe, { recipe: res.recipe }),
        );
        jsonIO.clearImportFeedback();
        openRecipeConfig();
      } else {
        pushToast("info", messages.queue.paramsRestored);
      }
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : messages.queue.paramsRestoreFailed,
      );
    }
  };

  const handleViewTaskOutput = (filename: string) => {
    studio.setSelectedFilename(filename);
    void studio.loadOutputs(filename);
    setQueueOpen(false);
  };

  const handleCopy = async (item: OutputItem) => {
    try {
      await copyImageToClipboard(studio.client, item.url, locale);
      pushToast("success", messages.toasts.copiedImage);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.copyFailed);
    }
  };

  const handleSaveAs = async (item: OutputItem) => {
    try {
      const status = await saveImageAs(
        studio.client,
        item.url,
        item.filename,
        item.mime_type,
        locale,
      );
      if (status === "saved") {
        pushToast("success", fmt(messages.toasts.savedImage, { filename: item.filename }));
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.saveFailed);
    }
  };

  const handleDelete = async (item: OutputItem) => {
    try {
      await studio.client.deleteOutput(item.filename);
      studio.setOutputs((prev) => {
        const idx = prev.findIndex((x) => x.filename === item.filename);
        const nextList = prev.filter((x) => x.filename !== item.filename);
        if (studio.selectedFilename === item.filename) {
          const fallback = nextList[idx] ?? nextList[idx - 1] ?? null;
          studio.setSelectedFilename(fallback ? fallback.filename : null);
          if (!fallback) setLightboxOpen(false);
        }
        return nextList;
      });
      pushToast("info", fmt(messages.toasts.deletedImage, { filename: item.filename }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.deleteFailed);
    }
  };

  const handleDeleteBatch = async (batchItems: OutputItem[]) => {
    if (batchItems.length === 0) return;
    const targetNames = new Set(batchItems.map((x) => x.filename));
    try {
      const res = await studio.client.deleteOutputsBatch(Array.from(targetNames));
      studio.setOutputs((prev) => {
        const firstIdx = prev.findIndex((x) => targetNames.has(x.filename));
        const nextList = prev.filter((x) => !targetNames.has(x.filename));
        if (studio.selectedFilename && targetNames.has(studio.selectedFilename)) {
          const fallback = nextList[firstIdx] ?? nextList[firstIdx - 1] ?? null;
          studio.setSelectedFilename(fallback ? fallback.filename : null);
          if (!fallback) setLightboxOpen(false);
        }
        return nextList;
      });
      pushToast(
        "info",
        fmt(messages.toasts.deletedBatch, {
          count: res.deleted_count || batchItems.length,
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.deleteFailed);
    }
  };

  const handleUpdateOutputMeta = useCallback(
    async (filename: string, patch: OutputMetaPatch) => {
      studio.setOutputs((prev) =>
        prev.map((it) =>
          it.filename === filename
            ? {
                ...it,
                favorite: patch.favorite !== undefined ? patch.favorite : it.favorite,
                rating: patch.rating !== undefined ? patch.rating : it.rating,
              }
            : it,
        ),
      );
      try {
        const res = await studio.client.updateOutputMeta(filename, patch);
        studio.setOutputs((prev) =>
          prev.map((it) =>
            it.filename === res.filename
              ? { ...it, favorite: res.favorite, rating: res.rating }
              : it,
          ),
        );
      } catch (err) {
        void studio.loadOutputs();
        pushToast(
          "error",
          err instanceof Error ? err.message : messages.gallery.updateMetaFailed,
        );
      }
    },
    [messages.gallery.updateMetaFailed, pushToast, studio],
  );

  const handleUpdateOutputsMetaBatch = useCallback(
    async (filenames: string[], patch: OutputMetaPatch) => {
      if (filenames.length === 0) return;
      const targetSet = new Set(filenames);
      studio.setOutputs((prev) =>
        prev.map((it) =>
          targetSet.has(it.filename)
            ? {
                ...it,
                favorite: patch.favorite !== undefined ? patch.favorite : it.favorite,
                rating: patch.rating !== undefined ? patch.rating : it.rating,
              }
            : it,
        ),
      );
      try {
        const res = await studio.client.updateOutputsMetaBatch(filenames, patch);
        const updatedSet = new Set(res.filenames);
        studio.setOutputs((prev) =>
          prev.map((it) =>
            updatedSet.has(it.filename)
              ? {
                  ...it,
                  favorite:
                    typeof res.favorite === "boolean" ? res.favorite : it.favorite,
                  rating: typeof res.rating === "number" ? res.rating : it.rating,
                }
              : it,
          ),
        );
        if (patch.favorite !== undefined) {
          pushToast(
            "info",
            fmt(
              patch.favorite
                ? messages.gallery.updatedFavoriteBatch
                : messages.gallery.updatedUnfavoriteBatch,
              { count: res.updated_count || filenames.length },
            ),
          );
        }
      } catch (err) {
        void studio.loadOutputs();
        pushToast(
          "error",
          err instanceof Error ? err.message : messages.gallery.updateMetaFailed,
        );
      }
    },
    [
      fmt,
      messages.gallery.updateMetaFailed,
      messages.gallery.updatedFavoriteBatch,
      messages.gallery.updatedUnfavoriteBatch,
      pushToast,
      studio,
    ],
  );

  const handleReuseParams = (item: OutputItem) => {
    const plan = buildReusePlan(
      item.meta,
      studio.serverInfo?.available_recipes ?? [],
      studio.selectedRecipeId,
      studio.serverInfo?.recipe ?? null,
      studio.loadDraftByRecipe,
    );
    if (!plan) return;

    studio.setSelectedRecipeId(plan.recipe.id);
    studio.setParamsByRecipe((prev) => ({
      ...prev,
      [plan.recipe.id]: plan.params,
    }));
    studio.setLoadDraftByRecipe((prev) => ({
      ...prev,
      [plan.recipe.id]: plan.loadDraft,
    }));
    if (lightboxOpen || lightboxMounted) {
      if (plan.needsRecipeLoad) void studio.refreshModelsScan();
      setPendingAfterLightbox({
        openComposer: !composerOpen,
        openConfig: plan.needsRecipeLoad,
      });
      setLightboxOpen(false);
    } else {
      setComposerOpen(true);
      if (plan.needsRecipeLoad) {
        jsonIO.clearImportFeedback();
        openRecipeConfig();
      }
    }
    pushToast("info", fmt(messages.toasts.reusedParams, { filename: item.filename }));
  };

  const handleCopyText = (label: string, text: string) => {
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard
        .writeText(text)
        .then(() => pushToast("success", fmt(messages.toasts.copiedItem, { label })))
        .catch(() => pushToast("error", fmt(messages.toasts.copyItemFailed, { label })));
    } else {
      pushToast("error", messages.toasts.clipboardUnsupported);
    }
  };

  return (
    <div
      className={styles.shell}
      onDragOver={(e) => {
        if (configModalOpen || !isExternalFileDrag(e.dataTransfer)) return;
        e.preventDefault();
        if (isPotentialJsonFileDrag(e.dataTransfer)) {
          e.dataTransfer.dropEffect = "copy";
          if (!globalDragOver) setGlobalDragOver(true);
        } else {
          e.dataTransfer.dropEffect = "none";
          if (globalDragOver) setGlobalDragOver(false);
        }
      }}
      onDragLeave={(e) => {
        if (configModalOpen) return;
        const related = e.relatedTarget as Node | null;
        if (!related || !e.currentTarget.contains(related)) setGlobalDragOver(false);
      }}
      onDrop={(e) => {
        if (configModalOpen) return;
        setGlobalDragOver(false);
        if (isInPageDrag(e.dataTransfer)) return;
        const files = Array.from(e.dataTransfer.files ?? []);
        if (files.length === 0) return;
        e.preventDefault();
        const jsonFile = files.find(isJsonRequestFile);
        if (jsonFile) void jsonIO.importJsonFile(jsonFile);
      }}
    >
      {globalDragOver && !configModalOpen && (
        <div className={styles.dropOverlay} aria-hidden="true">
          <div className={styles.dropBox}>
            <strong>{messages.toasts.dropOverlayTitle}</strong>
            <span>{messages.toasts.dropOverlaySubtitle}</span>
          </div>
        </div>
      )}

      <input
        ref={importInputRef}
        type="file"
        accept=".json,application/json"
        className={styles.hiddenInput}
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) void jsonIO.importJsonFile(file);
        }}
      />

      <HeaderBar
        serverInfo={studio.serverInfo}
        selectedRecipeId={studio.selectedRecipeId}
        onOpenRecipeConfig={openRecipeConfig}
        isLoadingRecipe={isLoadingRecipe || Boolean(studio.serverInfo?.loading_recipe)}
        composerOpen={composerOpen}
        onToggleComposer={() => setComposerOpen((v) => !v)}
        queueOpen={queueOpen}
        onToggleQueue={() => {
          setQueueOpen((v) => {
            const next = !v;
            if (next) setWorkflowOpen(false);
            return next;
          });
        }}
        runningCount={taskQueue.runningCount}
        queuedCount={taskQueue.queuedCount}
        primaryProgress={taskQueue.primaryProgress?.progress ?? null}
        workflowOpen={workflowOpen}
        onToggleWorkflow={() => {
          setWorkflowOpen((v) => {
            const next = !v;
            if (next) setQueueOpen(false);
            return next;
          });
        }}
        onImportRequestJson={() => importInputRef.current?.click()}
        onExportRequestJson={jsonIO.exportJson}
        backendUrl={studio.backendUrl}
        onChangeBackendUrl={studio.changeBackendUrl}
        connectionState={studio.connectionState}
        connectionError={studio.connectionError}
        heartbeatLatencyMs={studio.heartbeatLatencyMs}
        onReconnect={() => studio.client.reconnect()}
      />

      <main className={styles.workspace}>
        <ComposerPanel
          open={composerOpen}
          recipe={studio.selectedRecipe}
          params={studio.currentParams}
          onChangeParams={(next) => {
            if (!studio.selectedRecipe) return;
            studio.setParamsByRecipe((prev) => ({
              ...prev,
              [studio.selectedRecipe!.id]: next,
            }));
          }}
          baseUrl={studio.backendUrl}
          outputs={studio.outputs}
          isLoaded={studio.isSelectedLoaded}
          isLoadingRecipe={isLoadingRecipe}
          isSubmitting={taskQueue.isSubmitting}
          runningCount={taskQueue.runningCount}
          queuedCount={taskQueue.queuedCount}
          canGenerate={studio.connectionState === "online"}
          batchCount={studio.batchCount}
          batchSize={studio.batchSize}
          onChangeBatchCount={studio.setBatchCount}
          onChangeBatchSize={studio.setBatchSize}
          progress={taskQueue.primaryProgress}
          activeStage={taskQueue.activeStage}
          elapsedSec={taskQueue.elapsedSec}
          generationError={taskQueue.submitError}
          onDismissError={() => taskQueue.setSubmitError(null)}
          onSubmitTask={() => void taskQueue.submitTask()}
          onOpenQueue={() => {
            setWorkflowOpen(false);
            setQueueOpen(true);
          }}
          isPolishingPrompt={promptAssist.isPolishing}
          polishingField={promptAssist.polishingField}
          onPolishPrompt={(fieldKey, text) => void promptAssist.polish(fieldKey, text)}
          onCancelPolishPrompt={promptAssist.cancel}
          canUndoPolishPrompt={promptAssist.canUndo}
          onUndoPolishPrompt={promptAssist.undo}
          onOpenRecipeConfig={openRecipeConfig}
          width={effectiveComposerWidth}
          minWidth={MIN_COMPOSER_WIDTH}
          maxWidth={maxComposerWidth}
          onResizeWidth={handleResizeComposer}
          onResetWidth={handleResetComposerWidth}
        />

        <CanvasStage
          baseUrl={studio.backendUrl}
          items={studio.outputs}
          selected={studio.selectedItem}
          client={studio.client}
          canTranslate={
            studio.connectionState === "online" &&
            !taskQueue.hasRunning &&
            !promptAssist.isPolishing
          }
          onToast={pushToast}
          isGenerating={taskQueue.hasRunning}
          hideImage={lightboxOpen || lightboxMounted}
          galleryExpanded={galleryExpanded}
          imageRef={canvasImageRef}
          galleryAnchorGetterRef={galleryAnchorGetterRef}
          onSetGalleryExpanded={setGalleryExpanded}
          onSelect={handleSelectOutput}
          onRefresh={handleRefreshOutputs}
          onZoom={() => {
            if (!studio.selectedItem) return;
            setPendingAfterLightbox(null);
            setLightboxOpen(true);
          }}
          onZoomItem={(item) => {
            studio.setSelectedFilename(item.filename);
            setPendingAfterLightbox(null);
            setLightboxOpen(true);
          }}
          onCopy={(item) => void handleCopy(item)}
          onSaveAs={(item) => void handleSaveAs(item)}
          onDelete={handleDelete}
          onDeleteBatch={handleDeleteBatch}
          onUpdateOutputMeta={handleUpdateOutputMeta}
          onUpdateOutputsMetaBatch={handleUpdateOutputsMetaBatch}
          onReuseParams={handleReuseParams}
          onCopyText={handleCopyText}
        />
      </main>

      <TaskQueueDrawer
        open={queueOpen}
        onClose={() => setQueueOpen(false)}
        queue={taskQueue.queue}
        serverInfo={studio.serverInfo}
        nowMs={taskQueue.nowMs}
        onCancelTask={(id) => void taskQueue.cancelTask(id)}
        onCancelAll={() => void taskQueue.cancelAll()}
        onReorderPending={(ids) => void taskQueue.reorderPending(ids)}
        onRestoreParams={(id) => void handleRestoreTaskParams(id)}
        onClearHistory={() => void taskQueue.clearHistory()}
        onViewOutput={handleViewTaskOutput}
      />

      <WorkflowDrawer
        open={workflowOpen}
        onClose={() => setWorkflowOpen(false)}
        recipe={studio.selectedRecipe}
        params={studio.currentParams}
        activeStage={taskQueue.activeStage}
        isGenerating={taskQueue.hasRunning}
        progress={taskQueue.primaryProgress}
        lastTimings={studio.selectedItem?.meta?.timings ?? null}
        onOpenRecipeConfig={openRecipeConfig}
      />

      {(studio.serverInfo?.available_recipes.length ?? 0) > 0 && (
        <RecipeConfigModal
          open={configModalOpen}
          recipes={studio.serverInfo!.available_recipes}
          activeRecipeId={studio.selectedRecipeId}
          loadedRecipeId={studio.serverInfo?.recipe ?? null}
          visibleGpuCount={studio.serverInfo?.visible_gpu_count ?? studio.serverInfo?.default_devices?.length ?? 1}
          scanned={studio.scannedModels}
          draftsByRecipe={studio.loadDraftByRecipe}
          isLoading={isLoadingRecipe}
          isGenerating={taskQueue.hasActive}
          importErrors={jsonIO.importErrors}
          importSuccess={jsonIO.importSuccess}
          onUpdateDraft={(recipeId, draft) =>
            studio.setLoadDraftByRecipe((prev) => ({ ...prev, [recipeId]: draft }))
          }
          onClearImportFeedback={jsonIO.clearImportFeedback}
          onRefreshScan={() => void studio.refreshModelsScan()}
          onLoad={handleLoadRecipe}
          onUnload={handleUnloadRecipe}
          onImportRequestJson={() => importInputRef.current?.click()}
          onDropJsonFile={jsonIO.importJsonFile}
          onClose={() => {
            jsonIO.clearImportFeedback();
            setConfigModalOpen(false);
          }}
        />
      )}

      <Lightbox
        open={lightboxOpen && Boolean(studio.selectedItem)}
        baseUrl={studio.backendUrl}
        items={studio.outputs}
        current={studio.selectedItem}
        client={studio.client}
        canTranslate={
          studio.connectionState === "online" &&
          !taskQueue.hasRunning &&
          !promptAssist.isPolishing
        }
        onToast={pushToast}
        getAnchorRect={(item) => {
          if (galleryExpanded) {
            return galleryAnchorGetterRef.current?.(item.filename) ?? null;
          }
          return canvasImageRef.current?.getBoundingClientRect() ?? null;
        }}
        onMountedChange={setLightboxMounted}
        onSelect={(item) => studio.setSelectedFilename(item.filename)}
        onClose={() => setLightboxOpen(false)}
        onCopy={(item) => void handleCopy(item)}
        onSaveAs={(item) => void handleSaveAs(item)}
        onDelete={handleDelete}
        onUpdateOutputMeta={handleUpdateOutputMeta}
        onReuseParams={handleReuseParams}
        onCopyText={handleCopyText}
      />

      <ToastStack items={toasts} />
    </div>
  );
}
