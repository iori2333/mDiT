import { useEffect, useRef, useState } from "react";
import type { RecipeEntry, ServerInfo } from "../api";
import { IconImage, IconRefresh, IconSliders, IconSplit, IconWorkflow } from "./Icons";

export type ViewMode = "output" | "workflow" | "split";

interface HeaderBarProps {
  serverInfo: ServerInfo | null;
  selectedRecipeId: string;
  onSelectRecipe: (id: string) => void;
  onOpenRecipeConfig: () => void;
  isLoadingRecipe: boolean;
  viewMode: ViewMode;
  onChangeViewMode: (mode: ViewMode) => void;
  backendUrl: string;
  onChangeBackendUrl: (url: string) => void;
  connectionState: "connecting" | "online" | "offline";
  connectionError: string | null;
  onReconnect: () => void;
}

export function HeaderBar({
  serverInfo,
  selectedRecipeId,
  onSelectRecipe,
  onOpenRecipeConfig,
  isLoadingRecipe,
  viewMode,
  onChangeViewMode,
  backendUrl,
  onChangeBackendUrl,
  connectionState,
  connectionError,
  onReconnect,
}: HeaderBarProps) {
  const [connOpen, setConnOpen] = useState(false);
  const [draftUrl, setDraftUrl] = useState(backendUrl);
  const popoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setDraftUrl(backendUrl);
  }, [backendUrl]);

  useEffect(() => {
    if (!connOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setConnOpen(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, [connOpen]);

  const recipes: RecipeEntry[] = serverInfo?.available_recipes ?? [];
  const selectedRecipe =
    recipes.find((r) => r.id === selectedRecipeId) ?? recipes[0] ?? null;
  const loadedId = serverInfo?.recipe ?? null;
  const isSelectedLoaded = Boolean(selectedRecipe && selectedRecipe.id === loadedId);

  const displayBackend = backendUrl || window.location.origin;

  const handleApplyUrl = () => {
    onChangeBackendUrl(draftUrl);
    setConnOpen(false);
  };

  const handleResetLocal = () => {
    setDraftUrl("");
    onChangeBackendUrl("");
    setConnOpen(false);
  };

  return (
    <header className="topbar">
      <div className="topbar__left">
        <div className="brand">
          <span className="brand__mark" aria-hidden="true">
            m
          </span>
          <div className="brand__text">
            <span className="brand__name">mdit</span>
            <span className="brand__tag">SM120 Studio</span>
          </div>
        </div>

        <div className="topbar__divider" />

        <div className="recipe-picker">
          <label className="recipe-picker__label" htmlFor="recipe-select">
            Recipe
          </label>
          <select
            id="recipe-select"
            className="recipe-picker__select"
            value={selectedRecipeId}
            onChange={(e) => onSelectRecipe(e.target.value)}
            disabled={recipes.length === 0 || isLoadingRecipe}
          >
            {recipes.length === 0 ? (
              <option value="">等待连接后端...</option>
            ) : (
              recipes.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id} — {r.label}
                  {r.loaded ? " [已加载]" : ""}
                </option>
              ))
            )}
          </select>

          <button
            type="button"
            className={`btn btn--xs ${isSelectedLoaded ? "btn--ghost" : "btn--primary"}`}
            disabled={!selectedRecipe || isLoadingRecipe || connectionState !== "online"}
            onClick={onOpenRecipeConfig}
          >
            <IconSliders className="icon" />
            <span>
              {isLoadingRecipe
                ? "加载中..."
                : isSelectedLoaded
                  ? `模型配置 (${selectedRecipe?.residency ?? ""})`
                  : "配置并加载"}
            </span>
          </button>
        </div>
      </div>

      <div className="topbar__center">
        <div className="view-switch" role="tablist" aria-label="视图切换">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "output"}
            className={`view-switch__btn ${viewMode === "output" ? "is-active" : ""}`}
            onClick={() => onChangeViewMode("output")}
          >
            <IconImage className="icon" />
            <span>输出结果</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "split"}
            className={`view-switch__btn ${viewMode === "split" ? "is-active" : ""}`}
            onClick={() => onChangeViewMode("split")}
          >
            <IconSplit className="icon" />
            <span>分屏</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === "workflow"}
            className={`view-switch__btn ${viewMode === "workflow" ? "is-active" : ""}`}
            onClick={() => onChangeViewMode("workflow")}
          >
            <IconWorkflow className="icon" />
            <span>工作流预览</span>
          </button>
        </div>
      </div>

      <div className="topbar__right" ref={popoverRef}>
        <button
          type="button"
          className={`conn-pill conn-pill--${connectionState}`}
          onClick={() => setConnOpen((v) => !v)}
          title={connectionError || `后端地址: ${displayBackend}`}
        >
          <span className="conn-pill__dot" />
          <span className="conn-pill__label">
            {connectionState === "online"
              ? backendUrl
                ? "自定义后端"
                : `本地后端 · cuda:${serverInfo?.device ?? 0}`
              : connectionState === "connecting"
                ? "连接中..."
                : "后端离线"}
          </span>
        </button>

        {connOpen && (
          <div className="conn-popover">
            <div className="conn-popover__head">
              <strong>后端连接配置</strong>
              <span className={`badge badge--${connectionState}`}>
                {connectionState === "online"
                  ? "在线"
                  : connectionState === "connecting"
                    ? "连接中"
                    : "离线"}
              </span>
            </div>
            <p className="conn-popover__hint">
              默认直接连接当前本地 <code>mdit serve</code> 实例（留空即可）。
            </p>
            <label className="field__label" htmlFor="backend-url-input">
              后端地址
            </label>
            <input
              id="backend-url-input"
              className="input"
              type="text"
              placeholder={window.location.origin}
              value={draftUrl}
              onChange={(e) => setDraftUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") handleApplyUrl();
              }}
            />
            {connectionError && (
              <div className="conn-popover__err">{connectionError}</div>
            )}
            {serverInfo && (
              <div className="conn-popover__meta">
                <div>
                  <span>当前地址</span>
                  <code>{displayBackend}</code>
                </div>
                <div>
                  <span>已加载 Recipe</span>
                  <code>{serverInfo.recipe || "未加载"}</code>
                </div>
                <div>
                  <span>模型目录</span>
                  <code title={serverInfo.models_dir}>{serverInfo.models_dir}</code>
                </div>
                <div>
                  <span>输出目录</span>
                  <code title={serverInfo.output_dir || ""}>
                    {serverInfo.output_dir || "未启用"}
                  </code>
                </div>
              </div>
            )}
            <div className="conn-popover__actions">
              <button type="button" className="btn btn--ghost" onClick={handleResetLocal}>
                恢复本地默认
              </button>
              <button type="button" className="btn btn--ghost" onClick={onReconnect}>
                <IconRefresh className="icon" />
                重连
              </button>
              <button type="button" className="btn btn--primary" onClick={handleApplyUrl}>
                应用
              </button>
            </div>
          </div>
        )}
      </div>
    </header>
  );
}
