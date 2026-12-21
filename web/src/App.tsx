import { useCallback, useEffect, useRef, useState } from "react";
import type {
  LoadRecipePayload,
  MditRequestDocument,
  OutputItem,
  RecipeEntry,
  ScannedModels,
  ServerInfo,
  SseProgressEvent,
} from "./api";
import {
  cancelAllRequests,
  cancelRequest,
  deleteOutput,
  fetchOutputs,
  fetchScannedModels,
  fetchServerInfo,
  generateStream,
  loadRecipe,
  loadSavedBackendUrl,
  resolveApiUrl,
  saveBackendUrl,
  unloadRecipe,
} from "./api";
import { HeaderBar, type ViewMode } from "./components/HeaderBar";
import { Lightbox } from "./components/Lightbox";
import { OutputStage } from "./components/OutputStage";
import { ParamPanel } from "./components/ParamPanel";
import { RecipeConfigModal } from "./components/RecipeConfigModal";
import { WorkflowPreview } from "./components/WorkflowPreview";
import { copyImageToClipboard, saveImageAs } from "./imageActions";

interface Toast {
  id: number;
  kind: "info" | "success" | "error";
  text: string;
}

export function App() {
  const [backendUrl, setBackendUrl] = useState<string>(() => loadSavedBackendUrl());
  const [connectionState, setConnectionState] = useState<
    "connecting" | "online" | "offline"
  >("connecting");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [serverInfo, setServerInfo] = useState<ServerInfo | null>(null);
  const [scannedModels, setScannedModels] = useState<ScannedModels | null>(null);

  const [selectedRecipeId, setSelectedRecipeId] = useState<string>("");
  const [paramsByRecipe, setParamsByRecipe] = useState<
    Record<string, Record<string, unknown>>
  >({});
  const [loadDraftByRecipe, setLoadDraftByRecipe] = useState<
    Record<string, LoadRecipePayload>
  >({});

  const [configModalOpen, setConfigModalOpen] = useState(false);
  const [isLoadingRecipe, setIsLoadingRecipe] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("output");

  const [outputs, setOutputs] = useState<OutputItem[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);

  const [isGenerating, setIsGenerating] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [progress, setProgress] = useState<SseProgressEvent | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [lastTimings, setLastTimings] = useState<Record<string, number> | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);

  const [toasts, setToasts] = useState<Toast[]>([]);
  const toastSeq = useRef(0);

  const pushToast = useCallback((kind: Toast["kind"], text: string) => {
    const id = ++toastSeq.current;
    setToasts((prev) => [...prev, { id, kind, text }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3800);
  }, []);

  const hydrateFromServerInfo = useCallback((info: ServerInfo) => {
    setServerInfo(info);
    setSelectedRecipeId((prev) => {
      if (info.recipe) return info.recipe;
      if (prev && info.available_recipes.some((r) => r.id === prev)) return prev;
      return info.available_recipes[0]?.id ?? "";
    });
    setParamsByRecipe((prev) => {
      const next = { ...prev };
      for (const r of info.available_recipes) {
        if (!next[r.id]) {
          next[r.id] = structuredClone(r.default_params || {});
        }
      }
      return next;
    });
    setLoadDraftByRecipe((prev) => {
      const next = { ...prev };
      for (const r of info.available_recipes) {
        if (r.loaded && r.active_models) {
          next[r.id] = {
            recipe: r.id,
            residency: r.residency || r.default_load.residency,
            models: structuredClone(r.active_models),
          };
        } else if (!next[r.id]) {
          next[r.id] = structuredClone(r.default_load);
        }
      }
      return next;
    });
  }, []);

  const loadOutputs = useCallback(
    async (url: string, selectFilename?: string) => {
      try {
        const res = await fetchOutputs(url);
        setOutputs(res.items);
        if (selectFilename) {
          setSelectedFilename(selectFilename);
        } else {
          setSelectedFilename((prev) => {
            if (prev && res.items.some((i) => i.filename === prev)) return prev;
            return res.items[0]?.filename ?? null;
          });
        }
      } catch (err) {
        console.error(err);
      }
    },
    [],
  );

  const refreshModelsScan = useCallback(async (url: string) => {
    try {
      const scan = await fetchScannedModels(url);
      setScannedModels(scan);
    } catch (err) {
      console.error(err);
    }
  }, []);

  const connect = useCallback(
    async (url: string) => {
      setConnectionState("connecting");
      setConnectionError(null);
      try {
        const info = await fetchServerInfo(url);
        hydrateFromServerInfo(info);
        setConnectionState("online");
        await Promise.all([loadOutputs(url), refreshModelsScan(url)]);
      } catch (err) {
        setConnectionState("offline");
        setConnectionError(err instanceof Error ? err.message : String(err));
      }
    },
    [hydrateFromServerInfo, loadOutputs, refreshModelsScan],
  );

  useEffect(() => {
    void connect(backendUrl);
  }, [backendUrl, connect]);

  useEffect(() => {
    if (!isGenerating) return;
    const startedAt = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - startedAt) / 1000);
    }, 150);
    return () => window.clearInterval(id);
  }, [isGenerating]);

  const selectedRecipe: RecipeEntry | null =
    serverInfo?.available_recipes.find((r) => r.id === selectedRecipeId) ??
    serverInfo?.available_recipes[0] ??
    null;

  const isSelectedLoaded = Boolean(
    selectedRecipe && serverInfo?.recipe === selectedRecipe.id,
  );

  const currentParams: Record<string, unknown> = selectedRecipe
    ? paramsByRecipe[selectedRecipe.id] ?? selectedRecipe.default_params ?? {}
    : {};

  const currentLoadDraft: LoadRecipePayload | null = selectedRecipe
    ? loadDraftByRecipe[selectedRecipe.id] ?? selectedRecipe.default_load
    : null;

  const selectedItem =
    outputs.find((item) => item.filename === selectedFilename) ?? outputs[0] ?? null;

  const handleChangeBackendUrl = (next: string) => {
    const cleaned = saveBackendUrl(next);
    setBackendUrl(cleaned);
  };

  const interruptActiveGeneration = useCallback(async () => {
    if (!isGenerating) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) {
        await cancelRequest(backendUrl, activeRequestId);
      } else {
        await cancelAllRequests(backendUrl);
      }
    } catch {
      // ignore network error; abort stream below
    }
    abortRef.current?.abort();
  }, [activeRequestId, backendUrl, isGenerating]);

  const handleSelectRecipe = async (nextId: string) => {
    if (nextId === selectedRecipeId) return;
    if (isGenerating) {
      pushToast("info", "切换 Recipe，正在中断当前生成请求...");
      await interruptActiveGeneration();
    }
    setSelectedRecipeId(nextId);
    if (serverInfo?.recipe !== nextId) {
      void refreshModelsScan(backendUrl);
      setConfigModalOpen(true);
    }
  };

  const handleLoadRecipe = async (payload: LoadRecipePayload) => {
    setIsLoadingRecipe(true);
    if (isGenerating) {
      await interruptActiveGeneration();
    }
    try {
      const info = await loadRecipe(backendUrl, payload);
      setLoadDraftByRecipe((prev) => ({ ...prev, [payload.recipe]: payload }));
      hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast(
        "success",
        `已加载 ${payload.recipe} (${(info.startup_load_ms / 1000).toFixed(2)}s)`,
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "加载 Recipe 失败");
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleUnloadRecipe = async () => {
    setIsLoadingRecipe(true);
    if (isGenerating) {
      await interruptActiveGeneration();
    }
    try {
      const info = await unloadRecipe(backendUrl);
      hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast("info", "已卸载当前 Recipe 并释放显存");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "卸载失败");
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleGenerate = async () => {
    if (!selectedRecipe || !isSelectedLoaded || isGenerating || connectionState !== "online") {
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setIsGenerating(true);
    setIsCancelling(false);
    setActiveRequestId(null);
    setActiveStage("accepted");
    setProgress(null);

    try {
      const { result, cancelled } = await generateStream(
        backendUrl,
        selectedRecipe.id,
        currentParams,
        {
          onAccepted: (reqId) => setActiveRequestId(reqId),
          onQueued: () => setActiveStage("queued"),
          onStarted: () => setActiveStage("started"),
          onProgress: (ev) => {
            setActiveStage(ev.stage);
            setProgress(ev);
          },
          onCancelled: () => {
            pushToast("info", "已安全中断当前生成任务");
          },
        },
        controller.signal,
      );

      if (result && !cancelled) {
        setLastTimings(result.timings);
        await loadOutputs(backendUrl, result.filename);
        const totalSec = ((result.timings.total_ms ?? 0) / 1000).toFixed(2);
        pushToast("success", `生成完成 (${result.width}×${result.height} · ${totalSec}s)`);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        pushToast("info", "已取消当前生成请求");
      } else {
        pushToast("error", err instanceof Error ? err.message : "生成失败");
      }
    } finally {
      abortRef.current = null;
      setIsGenerating(false);
      setIsCancelling(false);
      setActiveRequestId(null);
      setActiveStage(null);
    }
  };

  const handleCancelGenerate = async () => {
    if (!isGenerating || isCancelling) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) {
        await cancelRequest(backendUrl, activeRequestId);
      } else {
        await cancelAllRequests(backendUrl);
      }
    } catch {
      abortRef.current?.abort();
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const doc = JSON.parse(text) as MditRequestDocument;
      if (!doc || typeof doc.recipe !== "string" || !doc.recipe.trim()) {
        throw new Error("无效的 mdit Request JSON：缺少 'recipe' 字段");
      }
      const match = serverInfo?.available_recipes.find((r) => r.id === doc.recipe);
      if (!match) {
        throw new Error(`当前二进制未注册 Recipe '${doc.recipe}'`);
      }

      if (isGenerating && doc.recipe !== selectedRecipeId) {
        await interruptActiveGeneration();
      }
      setSelectedRecipeId(doc.recipe);

      if (doc.params && typeof doc.params === "object") {
        setParamsByRecipe((prev) => ({
          ...prev,
          [doc.recipe]: {
            ...structuredClone(match.default_params || {}),
            ...structuredClone(doc.params || {}),
          },
        }));
      }

      if (doc.models && typeof doc.models === "object") {
        setLoadDraftByRecipe((prev) => ({
          ...prev,
          [doc.recipe]: {
            recipe: doc.recipe,
            residency: doc.residency || match.default_load.residency,
            models: structuredClone(doc.models || {}),
          },
        }));
        setConfigModalOpen(true);
        pushToast("success", `已导入 ${file.name}（点击「加载」即可应用模型配置）`);
      } else {
        pushToast("success", `已导入请求参数：${file.name}`);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "导入 Request JSON 失败");
    }
  };

  const handleExportRequestJson = () => {
    if (!selectedRecipe) return;
    const loadCfg = currentLoadDraft ?? selectedRecipe.default_load;
    const doc: MditRequestDocument = {
      recipe: selectedRecipe.id,
      residency: loadCfg.residency,
      models: loadCfg.models,
      params: currentParams,
    };
    const blob = new Blob([JSON.stringify(doc, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${selectedRecipe.id.replace("/", "_")}_request.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    pushToast("success", "已导出标准 mdit Request JSON");
  };

  const handleCopy = async (item: OutputItem) => {
    try {
      await copyImageToClipboard(resolveApiUrl(backendUrl, item.url));
      pushToast("success", `已复制图像到剪贴板：${item.filename}`);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "复制失败");
    }
  };

  const handleSaveAs = async (item: OutputItem) => {
    try {
      const status = await saveImageAs(
        resolveApiUrl(backendUrl, item.url),
        item.filename,
        item.mime_type,
      );
      if (status === "saved") {
        pushToast("success", `已保存：${item.filename}`);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "另存为失败");
    }
  };

  const handleDelete = async (item: OutputItem) => {
    try {
      await deleteOutput(backendUrl, item.filename);
      setOutputs((prev) => {
        const idx = prev.findIndex((x) => x.filename === item.filename);
        const nextList = prev.filter((x) => x.filename !== item.filename);
        if (selectedFilename === item.filename) {
          const fallback = nextList[idx] ?? nextList[idx - 1] ?? null;
          setSelectedFilename(fallback ? fallback.filename : null);
          if (!fallback) setLightboxOpen(false);
        }
        return nextList;
      });
      pushToast("info", `已删除：${item.filename}`);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "删除失败");
    }
  };

  const handleReuseParams = (item: OutputItem) => {
    const m = item.meta;
    if (!m?.params) return;
    const targetId = m.recipe || selectedRecipeId;
    const match = serverInfo?.available_recipes.find((r) => r.id === targetId);
    if (match) {
      setSelectedRecipeId(match.id);
      setParamsByRecipe((prev) => ({
        ...prev,
        [match.id]: {
          ...structuredClone(match.default_params || {}),
          ...structuredClone(m.params || {}),
        },
      }));
      pushToast("info", `已回填 ${match.id} 参数：${item.filename}`);
    }
  };

  return (
    <div className="app-shell">
      <input
        ref={importInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: "none" }}
        onChange={(e) => void handleImportFile(e)}
      />

      <HeaderBar
        serverInfo={serverInfo}
        selectedRecipeId={selectedRecipeId}
        onSelectRecipe={(id) => void handleSelectRecipe(id)}
        onOpenRecipeConfig={() => {
          void refreshModelsScan(backendUrl);
          setConfigModalOpen(true);
        }}
        isLoadingRecipe={isLoadingRecipe || Boolean(serverInfo?.loading_recipe)}
        viewMode={viewMode}
        onChangeViewMode={setViewMode}
        backendUrl={backendUrl}
        onChangeBackendUrl={handleChangeBackendUrl}
        connectionState={connectionState}
        connectionError={connectionError}
        onReconnect={() => void connect(backendUrl)}
      />

      <main className={`workspace workspace--${viewMode}`}>
        <ParamPanel
          recipe={selectedRecipe}
          params={currentParams}
          onChangeParams={(next) => {
            if (!selectedRecipe) return;
            setParamsByRecipe((prev) => ({ ...prev, [selectedRecipe.id]: next }));
          }}
          isLoaded={isSelectedLoaded}
          isLoadingRecipe={isLoadingRecipe}
          isGenerating={isGenerating}
          isCancelling={isCancelling}
          canGenerate={connectionState === "online"}
          progress={progress}
          activeStage={activeStage}
          elapsedSec={elapsedSec}
          onGenerate={() => void handleGenerate()}
          onCancel={() => void handleCancelGenerate()}
          onOpenRecipeConfig={() => {
            void refreshModelsScan(backendUrl);
            setConfigModalOpen(true);
          }}
          onImportRequestJson={() => importInputRef.current?.click()}
          onExportRequestJson={handleExportRequestJson}
        />

        <div className="workspace__stage">
          {viewMode === "workflow" && (
            <WorkflowPreview
              recipe={selectedRecipe}
              params={currentParams}
              activeStage={activeStage}
              isGenerating={isGenerating}
              progress={progress}
              lastTimings={lastTimings ?? selectedItem?.meta?.timings ?? null}
              onOpenRecipeConfig={() => {
                void refreshModelsScan(backendUrl);
                setConfigModalOpen(true);
              }}
            />
          )}

          {viewMode === "output" && (
            <OutputStage
              baseUrl={backendUrl}
              items={outputs}
              selected={selectedItem}
              onSelect={(item) => setSelectedFilename(item.filename)}
              onRefresh={() => void loadOutputs(backendUrl)}
              onZoom={() => selectedItem && setLightboxOpen(true)}
              onCopy={(item) => void handleCopy(item)}
              onSaveAs={(item) => void handleSaveAs(item)}
              onDelete={handleDelete}
              onReuseParams={handleReuseParams}
              isGenerating={isGenerating}
            />
          )}

          {viewMode === "split" && (
            <div className="split-grid">
              <OutputStage
                baseUrl={backendUrl}
                items={outputs}
                selected={selectedItem}
                onSelect={(item) => setSelectedFilename(item.filename)}
                onRefresh={() => void loadOutputs(backendUrl)}
                onZoom={() => selectedItem && setLightboxOpen(true)}
                onCopy={(item) => void handleCopy(item)}
                onSaveAs={(item) => void handleSaveAs(item)}
                onDelete={handleDelete}
                onReuseParams={handleReuseParams}
                isGenerating={isGenerating}
              />
              <WorkflowPreview
                recipe={selectedRecipe}
                params={currentParams}
                activeStage={activeStage}
                isGenerating={isGenerating}
                progress={progress}
                lastTimings={lastTimings ?? selectedItem?.meta?.timings ?? null}
                onOpenRecipeConfig={() => {
                  void refreshModelsScan(backendUrl);
                  setConfigModalOpen(true);
                }}
                compact
              />
            </div>
          )}
        </div>
      </main>

      {configModalOpen && selectedRecipe && currentLoadDraft && (
        <RecipeConfigModal
          recipe={selectedRecipe}
          scanned={scannedModels}
          initialLoad={currentLoadDraft}
          isLoading={isLoadingRecipe}
          isGenerating={isGenerating}
          onRefreshScan={() => void refreshModelsScan(backendUrl)}
          onLoad={handleLoadRecipe}
          onUnload={handleUnloadRecipe}
          onImportRequestJson={() => importInputRef.current?.click()}
          onClose={() => setConfigModalOpen(false)}
        />
      )}

      {lightboxOpen && selectedItem && (
        <Lightbox
          baseUrl={backendUrl}
          items={outputs}
          current={selectedItem}
          onSelect={(item) => setSelectedFilename(item.filename)}
          onClose={() => setLightboxOpen(false)}
          onCopy={(item) => void handleCopy(item)}
          onSaveAs={(item) => void handleSaveAs(item)}
          onDelete={handleDelete}
        />
      )}

      {toasts.length > 0 && (
        <div className="toast-stack" aria-live="polite">
          {toasts.map((t) => (
            <div key={t.id} className={`toast toast--${t.kind}`}>
              {t.text}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
