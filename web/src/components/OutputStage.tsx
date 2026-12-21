import { useState } from "react";
import type { OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { formatBytes, formatDurationMs } from "../imageActions";
import {
  IconCopy,
  IconRefresh,
  IconReuse,
  IconSave,
  IconTrash,
  IconZoomIn,
} from "./Icons";

interface OutputStageProps {
  baseUrl: string;
  items: OutputItem[];
  selected: OutputItem | null;
  onSelect: (item: OutputItem) => void;
  onRefresh: () => void;
  onZoom: () => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  isGenerating: boolean;
}

export function OutputStage({
  baseUrl,
  items,
  selected,
  onSelect,
  onRefresh,
  onZoom,
  onCopy,
  onSaveAs,
  onDelete,
  onReuseParams,
  isGenerating,
}: OutputStageProps) {
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);

  const selectedUrl = selected ? resolveApiUrl(baseUrl, selected.url) : null;
  const metaParams = selected?.meta?.params;
  const metaPrompt =
    (typeof metaParams?.prompt === "string" ? metaParams.prompt : undefined) ??
    selected?.meta?.prompt;
  const metaSeed =
    (metaParams?.seed !== undefined && metaParams?.seed !== null
      ? Number(metaParams.seed)
      : undefined) ?? selected?.meta?.seed;
  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);

  const handleDeleteClick = async () => {
    if (!selected) return;
    if (confirmDelete !== selected.filename) {
      setConfirmDelete(selected.filename);
      return;
    }
    setDeleting(true);
    try {
      await onDelete(selected);
      setConfirmDelete(null);
    } finally {
      setDeleting(false);
    }
  };

  return (
    <section className="output-stage">
      <div className="stage-toolbar">
        <div className="stage-toolbar__info">
          {selected ? (
            <>
              <strong className="stage-toolbar__name" title={selected.filename}>
                {selected.filename}
              </strong>
              <span className="stage-toolbar__meta">
                {selected.width && selected.height
                  ? `${selected.width}×${selected.height}`
                  : "未知尺寸"}
                {" · "}
                {formatBytes(selected.size_bytes)}
                {selected.meta?.recipe && ` · ${selected.meta.recipe}`}
                {metaSeed !== undefined && ` · Seed ${metaSeed}`}
                {selected.meta?.timings?.total_ms !== undefined &&
                  ` · ${formatDurationMs(selected.meta.timings.total_ms)}`}
              </span>
            </>
          ) : (
            <span className="stage-toolbar__meta">暂无选中的输出图像</span>
          )}
        </div>

        <div className="stage-toolbar__actions">
          <button
            type="button"
            className="btn btn--ghost"
            disabled={!selected}
            onClick={onZoom}
            title="放大预览 (滚轮缩放 / 拖拽 / 1:1 像素)"
          >
            <IconZoomIn className="icon" />
            <span>放大预览</span>
          </button>

          <button
            type="button"
            className="btn btn--ghost"
            disabled={!selected}
            onClick={() => selected && onCopy(selected)}
            title="复制图像到系统剪贴板"
          >
            <IconCopy className="icon" />
            <span>复制</span>
          </button>

          <button
            type="button"
            className="btn btn--ghost"
            disabled={!selected}
            onClick={() => selected && onSaveAs(selected)}
            title="另存图像到本地路径"
          >
            <IconSave className="icon" />
            <span>另存为</span>
          </button>

          {selected && canReuse && (
            <button
              type="button"
              className="btn btn--ghost"
              onClick={() => onReuseParams(selected)}
              title="将此图的请求参数回填到参数面板"
            >
              <IconReuse className="icon" />
              <span>复用参数</span>
            </button>
          )}

          <button
            type="button"
            className={`btn ${
              selected && confirmDelete === selected.filename
                ? "btn--danger"
                : "btn--ghost-danger"
            }`}
            disabled={!selected || deleting}
            onClick={handleDeleteClick}
            onMouseLeave={() => {
              if (confirmDelete) setConfirmDelete(null);
            }}
            title="删除该输出文件"
          >
            <IconTrash className="icon" />
            <span>
              {selected && confirmDelete === selected.filename
                ? "确认删除?"
                : "删除"}
            </span>
          </button>
        </div>
      </div>

      <div className="stage-canvas">
        {selected && selectedUrl ? (
          <div className="stage-frame" onClick={onZoom} title="点击进入放大预览">
            <img
              key={selected.filename}
              src={selectedUrl}
              alt={selected.filename}
              className="stage-image"
              draggable={false}
            />
            <span className="stage-frame__hint">点击放大预览</span>
          </div>
        ) : (
          <div className="stage-empty">
            <p>{isGenerating ? "正在生成图像..." : "选择并加载 Recipe 后即可开始生成"}</p>
            <span>生成的图像会自动保存在输出目录并出现在下方画廊中</span>
          </div>
        )}
      </div>

      {metaPrompt && (
        <div className="stage-caption" title={metaPrompt}>
          <span className="stage-caption__label">Prompt</span>
          <p>{metaPrompt}</p>
        </div>
      )}

      <div className="gallery-bar">
        <div className="gallery-bar__head">
          <span>输出历史 ({items.length})</span>
          <button
            type="button"
            className="icon-btn icon-btn--sm"
            onClick={onRefresh}
            title="刷新输出目录"
          >
            <IconRefresh className="icon" />
          </button>
        </div>

        <div className="gallery-strip">
          {items.length === 0 ? (
            <div className="gallery-empty">输出目录暂无图片</div>
          ) : (
            items.map((item) => {
              const active = selected?.filename === item.filename;
              return (
                <button
                  key={item.filename}
                  type="button"
                  className={`thumb ${active ? "is-active" : ""}`}
                  onClick={() => {
                    setConfirmDelete(null);
                    onSelect(item);
                  }}
                  title={`${item.filename}${item.width && item.height ? ` (${item.width}×${item.height})` : ""}`}
                >
                  <img
                    src={resolveApiUrl(baseUrl, item.url)}
                    alt={item.filename}
                    loading="lazy"
                    decoding="async"
                  />
                  <span className="thumb__label">
                    {item.width && item.height ? `${item.width}×${item.height}` : item.filename}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </section>
  );
}
