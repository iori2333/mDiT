import { useEffect, useRef, useState } from "react";
import type { OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { formatBytes, formatDurationMs } from "../imageActions";
import {
  IconChevronLeft,
  IconChevronRight,
  IconClose,
  IconCopy,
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
}

const MIN_SCALE = 0.25;
const MAX_SCALE = 5.0;

export function Lightbox({
  baseUrl,
  items,
  current,
  onSelect,
  onClose,
  onCopy,
  onSaveAs,
  onDelete,
}: LightboxProps) {
  const [scale, setScale] = useState<number>(1);
  const [fitMode, setFitMode] = useState<boolean>(true);
  const [offset, setOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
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

  const zoomBy = (factor: number) => {
    setFitMode(false);
    setScale((prev) => {
      const base = fitMode ? computeFitScale() : prev;
      return Math.max(MIN_SCALE, Math.min(MAX_SCALE, Number((base * factor).toFixed(3))));
    });
  };

  const computeFitScale = (): number => {
    const vp = viewportRef.current;
    if (!vp || !current.width || !current.height) return 1;
    const pad = 48;
    const sw = (vp.clientWidth - pad) / current.width;
    const sh = (vp.clientHeight - pad) / current.height;
    return Math.min(1, sw, sh);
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

  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label="图像放大预览">
      <div className="lightbox__bar">
        <div className="lightbox__title">
          <strong>{current.filename}</strong>
          <span>
            {current.width && current.height ? `${current.width}×${current.height}` : ""}
            {" · "}
            {formatBytes(current.size_bytes)}
            {current.meta?.timings?.total_ms !== undefined &&
              ` · ${formatDurationMs(current.meta.timings.total_ms)}`}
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

      <div className="lightbox__foot">
        <span>
          滚轮缩放 · 双击切换适应/1:1 · 放大后拖拽平移 · ←/→ 切换图像 · Esc 关闭
        </span>
        <span>
          {currentIdx + 1} / {items.length}
        </span>
      </div>
    </div>
  );
}
