import { useEffect, useRef, useState } from "react";
import type { LoraEntry, OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { formatBytes, formatDurationMs } from "../imageActions";
import {
  IconChevronLeft,
  IconChevronRight,
  IconClose,
  IconCopy,
  IconInfo,
  IconReuse,
  IconSave,
  IconTrash,
  IconZoomIn,
  IconZoomOut,
} from "./Icons";

interface LightboxProps {
  baseUrl: string;
  items: OutputItem[];
  current: OutputItem;
  onSelect: (item: OutputItem) => void;
  onClose: () => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
}

const MIN_SCALE = 0.25;
const MAX_SCALE = 5.0;

const TIMING_LABELS: Record<string, string> = {
  total_ms: "推理总耗时",
  load_text_ms: "文本编码器加载",
  encode_text_ms: "文本编码",
  load_dit_ms: "DiT + LoRA 加载",
  prepare_cond_ms: "条件预处理",
  graph_capture_ms: "CUDA Graph 捕获",
  denoise_ms: "扩散去噪",
  load_vae_ms: "VAE 加载",
  vae_decode_ms: "VAE 解码",
  image_encode_ms: "图像编码",
};

function shortPathName(p: string): string {
  const parts = p.replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || p;
}

function formatParamValue(v: unknown): string {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return String(v);
  if (typeof v === "string") return v;
  return JSON.stringify(v);
}

function formatTimestamp(ms: number | undefined): string {
  if (!ms) return "-";
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return "-";
  return d.toLocaleString();
}

export function Lightbox({
  baseUrl,
  items,
  current,
  onSelect,
  onClose,
  onCopy,
  onSaveAs,
  onDelete,
  onReuseParams,
  onCopyText,
}: LightboxProps) {
  const [scale, setScale] = useState<number>(1);
  const [fitMode, setFitMode] = useState<boolean>(true);
  const [offset, setOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [infoOpen, setInfoOpen] = useState(true);
  const dragStart = useRef<{ x: number; y: number; ox: number; oy: number }>({
    x: 0,
    y: 0,
    ox: 0,
    oy: 0,
  });
  const viewportRef = useRef<HTMLDivElement>(null);

  const currentIdx = items.findIndex((it) => it.filename === current.filename);
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx >= 0 && currentIdx < items.length - 1;

  const resetToFit = () => {
    setFitMode(true);
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const setNativeOneToOne = () => {
    setFitMode(false);
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const computeFitScale = (): number => {
    const vp = viewportRef.current;
    if (!vp || !current.width || !current.height) return 1;
    const pad = 48;
    const sw = (vp.clientWidth - pad) / current.width;
    const sh = (vp.clientHeight - pad) / current.height;
    return Math.min(1, sw, sh);
  };

  const zoomBy = (factor: number) => {
    setFitMode(false);
    setScale((prev) => {
      const base = fitMode ? computeFitScale() : prev;
      return Math.max(MIN_SCALE, Math.min(MAX_SCALE, Number((base * factor).toFixed(3))));
    });
  };

  useEffect(() => {
    resetToFit();
    setConfirmDelete(false);
  }, [current.filename]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft" && hasPrev) {
        onSelect(items[currentIdx - 1]);
      } else if (e.key === "ArrowRight" && hasNext) {
        onSelect(items[currentIdx + 1]);
      } else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        zoomBy(1.25);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        zoomBy(0.8);
      } else if (e.key === "0") {
        e.preventDefault();
        resetToFit();
      } else if (e.key === "1") {
        e.preventDefault();
        setNativeOneToOne();
      } else if (e.key === "i" || e.key === "I") {
        e.preventDefault();
        setInfoOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    zoomBy(factor);
  };

  const handlePointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || fitMode) return;
    setDragging(true);
    dragStart.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent) => {
    if (!dragging) return;
    setOffset({
      x: dragStart.current.ox + (e.clientX - dragStart.current.x),
      y: dragStart.current.oy + (e.clientY - dragStart.current.y),
    });
  };

  const handlePointerUp = () => {
    setDragging(false);
  };

  const handleDelete = async () => {
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }
    await onDelete(current);
    setConfirmDelete(false);
  };

  const imgUrl = resolveApiUrl(baseUrl, current.url);
  const displayZoomPct = fitMode ? "适应" : `${Math.round(scale * 100)}%`;

  const meta = current.meta;
  const metaParams = meta?.params ?? null;
  const promptText =
    (typeof metaParams?.prompt === "string" ? metaParams.prompt : undefined) ??
    meta?.prompt ??
    "";
  const negPromptText =
    typeof metaParams?.negative_prompt === "string" ? metaParams.negative_prompt : "";

  const scalarParams = metaParams
    ? Object.entries(metaParams).filter(
        ([k]) => k !== "prompt" && k !== "negative_prompt",
      )
    : [];

  const modelEntries = meta?.models ? Object.entries(meta.models) : [];
  const timingEntries = meta?.timings
    ? Object.entries(meta.timings).filter(([, v]) => typeof v === "number" && v > 0.01)
    : [];

  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);
  const exportableRequestJson =
    meta && meta.recipe
      ? JSON.stringify(
          {
            recipe: meta.recipe,
            residency: meta.residency,
            models: meta.models,
            params: meta.params,
          },
          null,
          2,
        )
      : null;

  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label="图像放大预览">
      <div className="lightbox__bar">
        <div className="lightbox__title">
          <strong>{current.filename}</strong>
          <span>
            {current.width && current.height ? `${current.width}×${current.height}` : ""}
            {" · "}
            {formatBytes(current.size_bytes)}
            {meta?.recipe && ` · ${meta.recipe}`}
            {meta?.timings?.total_ms !== undefined &&
              ` · ${formatDurationMs(meta.timings.total_ms)}`}
          </span>
        </div>

        <div className="lightbox__controls">
          <div className="zoom-group">
            <button type="button" className="icon-btn" onClick={() => zoomBy(0.8)} title="缩小 (-)">
              <IconZoomOut className="icon" />
            </button>
            <span className="zoom-group__val">{displayZoomPct}</span>
            <button type="button" className="icon-btn" onClick={() => zoomBy(1.25)} title="放大 (+)">
              <IconZoomIn className="icon" />
            </button>
            <button
              type="button"
              className={`btn btn--xs ${fitMode ? "btn--primary" : "btn--ghost"}`}
              onClick={resetToFit}
              title="适应窗口 (0)"
            >
              适应
            </button>
            <button
              type="button"
              className={`btn btn--xs ${!fitMode && Math.abs(scale - 1) < 0.01 ? "btn--primary" : "btn--ghost"}`}
              onClick={setNativeOneToOne}
              title="1:1 原始像素 (1)"
            >
              1:1
            </button>
          </div>

          <div className="lightbox__sep" />

          <button
            type="button"
            className={`btn btn--xs ${infoOpen ? "btn--primary" : "btn--ghost"}`}
            onClick={() => setInfoOpen((v) => !v)}
            title="展开/收起生成元信息 (I)"
          >
            <IconInfo className="icon" />
            <span>元信息</span>
          </button>

          <button
            type="button"
            className="btn btn--ghost"
            onClick={() => onCopy(current)}
            title="复制到剪贴板"
          >
            <IconCopy className="icon" />
            <span>复制</span>
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={() => onSaveAs(current)}
            title="另存为"
          >
            <IconSave className="icon" />
            <span>另存为</span>
          </button>
          <button
            type="button"
            className={`btn ${confirmDelete ? "btn--danger" : "btn--ghost-danger"}`}
            onClick={handleDelete}
            onMouseLeave={() => setConfirmDelete(false)}
          >
            <IconTrash className="icon" />
            <span>{confirmDelete ? "确认删除?" : "删除"}</span>
          </button>

          <button type="button" className="icon-btn" onClick={onClose} title="关闭 (Esc)">
            <IconClose className="icon" />
          </button>
        </div>
      </div>

      <div className="lightbox__body">
        <div
          ref={viewportRef}
          className={`lightbox__viewport ${fitMode ? "is-fit" : "is-zoomed"} ${dragging ? "is-dragging" : ""}`}
          onWheel={handleWheel}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onDoubleClick={() => (fitMode ? setNativeOneToOne() : resetToFit())}
        >
          <img
            src={imgUrl}
            alt={current.filename}
            draggable={false}
            className="lightbox__img"
            style={
              fitMode
                ? undefined
                : {
                    transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})`,
                  }
            }
          />

          {hasPrev && (
            <button
              type="button"
              className="lightbox__nav lightbox__nav--prev"
              onClick={(e) => {
                e.stopPropagation();
                onSelect(items[currentIdx - 1]);
              }}
              title="上一张 (←)"
            >
              <IconChevronLeft className="icon" />
            </button>
          )}

          {hasNext && (
            <button
              type="button"
              className="lightbox__nav lightbox__nav--next"
              onClick={(e) => {
                e.stopPropagation();
                onSelect(items[currentIdx + 1]);
              }}
              title="下一张 (→)"
            >
              <IconChevronRight className="icon" />
            </button>
          )}
        </div>

        {infoOpen && (
          <aside className="lightbox__side" aria-label="图像生成元信息">
            <div className="lightbox__side-scroll">
              <div className="meta-section">
                <div className="meta-section__head">
                  <span>文件与 Recipe</span>
                  {meta?.recipe && <span className="pill pill--accent">{meta.recipe}</span>}
                </div>
                <div className="meta-grid">
                  <div className="meta-kv">
                    <span>分辨率</span>
                    <code>
                      {current.width && current.height
                        ? `${current.width} × ${current.height}`
                        : "-"}
                    </code>
                  </div>
                  <div className="meta-kv">
                    <span>体积 / 格式</span>
                    <code>
                      {formatBytes(current.size_bytes)} ·{" "}
                      {current.mime_type.replace("image/", "").toUpperCase()}
                    </code>
                  </div>
                  {meta?.residency && (
                    <div className="meta-kv">
                      <span>Residency</span>
                      <code>{meta.residency}</code>
                    </div>
                  )}
                  <div className="meta-kv">
                    <span>生成时间</span>
                    <code>{formatTimestamp(meta?.created_at_ms ?? current.modified_ms)}</code>
                  </div>
                </div>
              </div>

              {!meta ? (
                <div className="meta-empty">
                  该图像文件未包含内嵌的 mdit 生成元信息（可能是早期生成的图像或外部文件）。
                </div>
              ) : (
                <>
                  {promptText && (
                    <div className="meta-section">
                      <div className="meta-section__head">
                        <span>正向提示词 (Prompt)</span>
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => onCopyText("正向提示词", promptText)}
                        >
                          复制
                        </button>
                      </div>
                      <div className="meta-prompt">{promptText}</div>
                    </div>
                  )}

                  {negPromptText && (
                    <div className="meta-section">
                      <div className="meta-section__head">
                        <span>负向提示词 (Negative)</span>
                        <button
                          type="button"
                          className="link-btn"
                          onClick={() => onCopyText("负向提示词", negPromptText)}
                        >
                          复制
                        </button>
                      </div>
                      <div className="meta-prompt meta-prompt--neg">{negPromptText}</div>
                    </div>
                  )}

                  {scalarParams.length > 0 && (
                    <div className="meta-section">
                      <div className="meta-section__head">
                        <span>生成参数 ({scalarParams.length})</span>
                      </div>
                      <div className="meta-grid">
                        {scalarParams.map(([k, v]) => (
                          <div key={k} className="meta-kv">
                            <span>{k}</span>
                            <code title={formatParamValue(v)}>{formatParamValue(v)}</code>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {modelEntries.length > 0 && (
                    <div className="meta-section">
                      <div className="meta-section__head">
                        <span>模型与权重配置</span>
                      </div>
                      <div className="meta-models">
                        {modelEntries.map(([k, v]) => {
                          if (Array.isArray(v)) {
                            const loras = v as LoraEntry[];
                            return (
                              <div key={k} className="meta-lora-block">
                                <span className="meta-lora-block__label">
                                  {k} ({loras.length})
                                </span>
                                {loras.length === 0 ? (
                                  <code className="meta-muted">无</code>
                                ) : (
                                  <div className="meta-lora-list">
                                    {loras.map((l, idx) => {
                                      const raw = l.path || l.name || "";
                                      return (
                                        <div key={idx} className="meta-lora-row">
                                          <code title={raw}>{shortPathName(raw)}</code>
                                          <span>{Number(l.strength).toFixed(2)}</span>
                                        </div>
                                      );
                                    })}
                                  </div>
                                )}
                              </div>
                            );
                          }
                          const raw = String(v ?? "");
                          return (
                            <div key={k} className="meta-kv meta-kv--full">
                              <span>{k}</span>
                              <code title={raw}>{shortPathName(raw) || "-"}</code>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {timingEntries.length > 0 && (
                    <div className="meta-section">
                      <div className="meta-section__head">
                        <span>阶段耗时</span>
                      </div>
                      <div className="meta-grid">
                        {timingEntries.map(([k, v]) => (
                          <div key={k} className="meta-kv">
                            <span>{TIMING_LABELS[k] || k}</span>
                            <code>{formatDurationMs(v)}</code>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>

            {(canReuse || exportableRequestJson) && (
              <div className="lightbox__side-foot">
                {canReuse && (
                  <button
                    type="button"
                    className="btn btn--primary btn--xs"
                    onClick={() => {
                      onReuseParams(current);
                      onClose();
                    }}
                  >
                    <IconReuse className="icon" />
                    <span>复用参数</span>
                  </button>
                )}
                {exportableRequestJson && (
                  <button
                    type="button"
                    className="btn btn--ghost btn--xs"
                    onClick={() => onCopyText("Request JSON", exportableRequestJson)}
                  >
                    <IconCopy className="icon" />
                    <span>复制 Request JSON</span>
                  </button>
                )}
              </div>
            )}
          </aside>
        )}
      </div>

      <div className="lightbox__foot">
        <span>
          滚轮缩放 · 双击切换适应/1:1 · 放大后拖拽平移 · I 切换元信息 · ←/→ 切换图像 · Esc 关闭
        </span>
        <span>
          {currentIdx + 1} / {items.length}
        </span>
      </div>
    </div>
  );
}
