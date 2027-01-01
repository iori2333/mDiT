import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { loadSavedBackendUrl, saveBackendUrl } from "../backend";
import {
  createMditClient,
  type ConnectionState,
  type LoadRecipePayload,
  type MditClient,
  type OutputItem,
  type RecipeEntry,
  type ScannedModels,
  type ServerInfo,
} from "../client";
import {
  loadStudioDraft,
  mergeRecipeParamsWithSaved,
  saveStudioDraft,
} from "../draftStorage";

export function useStudioBackend() {
  const initialDraft = useRef(loadStudioDraft());
  const [backendUrl, setBackendUrl] = useState<string>(() => loadSavedBackendUrl());
  const client = useMemo<MditClient>(
    () => createMditClient({ baseUrl: backendUrl }),
    [backendUrl],
  );

  const [connectionState, setConnectionState] = useState<ConnectionState>("connecting");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [heartbeatLatencyMs, setHeartbeatLatencyMs] = useState<number | null>(null);
  const [serverInfo, setServerInfo] = useState<ServerInfo | null>(null);
  const [scannedModels, setScannedModels] = useState<ScannedModels | null>(null);

  const [selectedRecipeId, setSelectedRecipeId] = useState<string>(
    () => initialDraft.current.selectedRecipeId ?? "",
  );
  const [paramsByRecipe, setParamsByRecipe] = useState<
    Record<string, Record<string, unknown>>
  >(() => initialDraft.current.paramsByRecipe ?? {});
  const [batchCount, setBatchCount] = useState<number>(
    () => initialDraft.current.batchCount ?? 1,
  );
  const [batchSize, setBatchSize] = useState<number>(
    () => initialDraft.current.batchSize ?? 1,
  );
  const [loadDraftByRecipe, setLoadDraftByRecipe] = useState<
    Record<string, LoadRecipePayload>
  >({});

  const [outputs, setOutputs] = useState<OutputItem[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string | null>(null);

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
        next[r.id] = mergeRecipeParamsWithSaved(r, prev[r.id]);
      }
      return next;
    });
    setLoadDraftByRecipe((prev) => {
      const next = { ...prev };
      for (const r of info.available_recipes) {
        if (r.loaded && r.active_models) {
          const prevDraft = prev[r.id];
          const isAutoMatch =
            prevDraft &&
            prevDraft.dp === undefined &&
            prevDraft.pp === undefined &&
            (info.dp == null || info.dp === r.auto_dp) &&
            (info.pp == null || info.pp === r.auto_pp);
          next[r.id] = {
            recipe: r.id,
            residency: r.residency || r.default_load.residency,
            models: structuredClone(r.active_models),
            ...(isAutoMatch
              ? {}
              : {
                  dp: info.dp ?? prevDraft?.dp,
                  pp: info.pp ?? prevDraft?.pp,
                }),
          };
        } else if (!next[r.id]) {
          next[r.id] = structuredClone(r.default_load);
        }
      }
      return next;
    });
  }, []);

  const applyOutputs = useCallback((items: OutputItem[], selectFilename?: string) => {
    setOutputs(items);
    if (selectFilename) {
      setSelectedFilename(selectFilename);
    } else {
      setSelectedFilename((prev) => {
        if (prev && items.some((i) => i.filename === prev)) return prev;
        return items[0]?.filename ?? null;
      });
    }
  }, []);

  const loadOutputs = useCallback(
    async (selectFilename?: string) => {
      try {
        const res = await client.listOutputs();
        applyOutputs(res.items, selectFilename);
      } catch (err) {
        console.error(err);
      }
    },
    [applyOutputs, client],
  );

  const refreshModelsScan = useCallback(async () => {
    try {
      const scan = await client.scanModels();
      setScannedModels(scan);
    } catch (err) {
      console.error(err);
    }
  }, [client]);

  useEffect(() => {
    let prevState: ConnectionState | null = null;

    const offConn = client.onConnectionChange((snap) => {
      setConnectionState(snap.state);
      setConnectionError(snap.error);
      setHeartbeatLatencyMs(snap.latencyMs);
      if (snap.state === "online" && prevState !== "online") {
        void Promise.all([loadOutputs(), refreshModelsScan()]);
      }
      prevState = snap.state;
    });
    const offInfo = client.onServerInfo(hydrateFromServerInfo);
    const offOutputs = client.onOutputsChanged((res) => applyOutputs(res.items));

    const onVisibility = () => {
      if (document.visibilityState === "visible") client.pingNow();
    };
    const onOnline = () => client.pingNow();

    document.addEventListener("visibilitychange", onVisibility);
    window.addEventListener("online", onOnline);
    client.connect();

    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("online", onOnline);
      offConn();
      offInfo();
      offOutputs();
      client.disconnect();
    };
  }, [applyOutputs, client, hydrateFromServerInfo, loadOutputs, refreshModelsScan]);

  const selectedRecipe: RecipeEntry | null =
    serverInfo?.available_recipes.find((r) => r.id === selectedRecipeId) ??
    serverInfo?.available_recipes[0] ??
    null;

  const isSelectedLoaded = Boolean(selectedRecipe && serverInfo?.recipe === selectedRecipe.id);
  const currentParams: Record<string, unknown> = selectedRecipe
    ? paramsByRecipe[selectedRecipe.id] ?? selectedRecipe.default_params ?? {}
    : {};
  const currentLoadDraft: LoadRecipePayload | null = selectedRecipe
    ? loadDraftByRecipe[selectedRecipe.id] ?? selectedRecipe.default_load
    : null;
  const selectedItem =
    outputs.find((item) => item.filename === selectedFilename) ?? outputs[0] ?? null;

  const latestDraftRef = useRef({
    selectedRecipeId,
    paramsByRecipe,
    batchCount,
    batchSize,
  });
  latestDraftRef.current = {
    selectedRecipeId,
    paramsByRecipe,
    batchCount,
    batchSize,
  };

  // Debounce-save composer draft (recipe selection, params, batch config) to localStorage,
  // and flush synchronously on pagehide/beforeunload so immediate refresh never loses edits.
  useEffect(() => {
    if (!selectedRecipeId && Object.keys(paramsByRecipe).length === 0) return;
    const id = window.setTimeout(() => {
      saveStudioDraft(latestDraftRef.current);
    }, 100);
    return () => window.clearTimeout(id);
  }, [batchCount, batchSize, paramsByRecipe, selectedRecipeId]);

  useEffect(() => {
    const flush = () => {
      const cur = latestDraftRef.current;
      if (!cur.selectedRecipeId && Object.keys(cur.paramsByRecipe).length === 0) return;
      saveStudioDraft(cur);
    };
    window.addEventListener("beforeunload", flush);
    window.addEventListener("pagehide", flush);
    return () => {
      window.removeEventListener("beforeunload", flush);
      window.removeEventListener("pagehide", flush);
    };
  }, []);

  const changeBackendUrl = (next: string) => setBackendUrl(saveBackendUrl(next));

  return {
    backendUrl,
    changeBackendUrl,
    client,
    connectionState,
    connectionError,
    heartbeatLatencyMs,
    serverInfo,
    scannedModels,
    selectedRecipeId,
    setSelectedRecipeId,
    selectedRecipe,
    isSelectedLoaded,
    paramsByRecipe,
    setParamsByRecipe,
    batchCount,
    setBatchCount,
    batchSize,
    setBatchSize,
    currentParams,
    loadDraftByRecipe,
    setLoadDraftByRecipe,
    currentLoadDraft,
    outputs,
    setOutputs,
    selectedFilename,
    setSelectedFilename,
    selectedItem,
    hydrateFromServerInfo,
    loadOutputs,
    refreshModelsScan,
  };
}
