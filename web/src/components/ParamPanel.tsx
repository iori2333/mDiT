import { useState } from "react";
import type { FieldSpec, OutputItem, RecipeEntry, SseProgressEvent } from "../api";
import { resolveApiUrl } from "../api";
import { IconDice, IconSliders, IconSpark, IconSwap } from "./Icons";

export const STAGE_LABELS: Record<string, string> = {
  accepted: "请求已接收",
  queued: "排队等待 GPU",
  started: "初始化推理",
  vae_encode: "VAE 编码",
  text_encode: "文本编码",
  prepare_cond: "预处理条件特征",
  denoise: "扩散去噪",
  vae_decode: "VAE 解码",
  image_encode: "编码并保存图像",
};

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("读取图像失败"));
    reader.readAsDataURL(file);
  });
}

function previewSrcForImageSpec(spec: string, baseUrl: string): string | null {
  const s = spec.trim();
  if (!s) return null;
  if (s.startsWith("data:image/")) return s;
  if (s.startsWith("output:")) {
    const fname = s.slice("output:".length).trim();
    if (!fname) return null;
    return resolveApiUrl(baseUrl, `/v1/outputs/${encodeURIComponent(fname)}`);
  }
  return null;
}

function labelForImageSpec(spec: string): string {
  const s = spec.trim();
  if (s.startsWith("data:image/")) return "本地上传图像";
  if (s.startsWith("output:")) return s.slice("output:".length);
  return s;
}

function alignTo16(v: number): number {
  return Math.max(256, Math.min(4096, Math.round(v / 16) * 16));
}

function probeImageDimensions(src: string): Promise<{ width: number; height: number } | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        resolve({ width: img.naturalWidth, height: img.naturalHeight });
      } else {
        resolve(null);
      }
    };
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

interface ParamPanelProps {
  recipe: RecipeEntry | null;
  params: Record<string, unknown>;
  onChangeParams: (next: Record<string, unknown>) => void;
  baseUrl?: string;
  outputs?: OutputItem[];
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isGenerating: boolean;
  isCancelling: boolean;
  canGenerate: boolean;
  progress: SseProgressEvent | null;
  activeStage: string | null;
  elapsedSec: number;
  onGenerate: () => void;
  onCancel: () => void;
  onOpenRecipeConfig: () => void;
  onImportRequestJson: () => void;
  onExportRequestJson: () => void;
}

export function ParamPanel({
  recipe,
  params,
  onChangeParams,
  baseUrl = "",
  outputs = [],
  isLoaded,
  isLoadingRecipe,
  isGenerating,
  isCancelling,
  canGenerate,
  progress,
  activeStage,
  elapsedSec,
  onGenerate,
  onCancel,
  onOpenRecipeConfig,
  onImportRequestJson,
  onExportRequestJson,
}: ParamPanelProps) {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const setField = (key: string, value: unknown) => {
    onChangeParams({ ...params, [key]: value });
  };

  const schema = recipe?.request_schema ?? [];
  const primaryFields = schema.filter((f) => f.group === "primary");
  const samplingFields = schema.filter((f) => f.group === "sampling");
  const advancedFields = schema.filter((f) => f.group === "advanced");

  const hasRequiredFilled = schema.every((f) => {
    if (!f.required) return true;
    if (f.widget === "resolution") {
      const wk = f.width_key || "width";
      const hk = f.height_key || "height";
      return Number(params[wk]) > 0 && Number(params[hk]) > 0;
    }
    const v = params[f.key];
    if (f.widget === "image_list") {
      const list = Array.isArray(v)
        ? v.filter((x) => typeof x === "string" && x.trim().length > 0)
        : [];
      return list.length >= (f.min ?? 1);
    }
    if (typeof v === "string") return v.trim().length > 0;
    return v !== undefined && v !== null;
  });

  const renderField = (field: FieldSpec) => {
    const val = params[field.key] ?? field.default;

    if (field.widget === "image" || field.widget === "image_list") {
      const isMulti = field.widget === "image_list";
      const maxCount = isMulti ? Math.max(1, Number(field.max ?? 10)) : 1;
      const items: string[] = isMulti
        ? Array.isArray(val)
          ? val.filter((x): x is string => typeof x === "string" && x.trim().length > 0)
          : []
        : typeof val === "string" && val.trim().length > 0
          ? [val]
          : [];

      const commitItems = (next: string[]) => {
        if (isMulti) {
          setField(field.key, next.slice(0, maxCount));
        } else {
          setField(field.key, next[0] ?? "");
        }
      };

      const addFiles = async (fileList: FileList | File[]) => {
        const files = Array.from(fileList).filter((f) => f.type.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(f.name));
        if (files.length === 0) return;
        const urls = await Promise.all(files.map(readFileAsDataUrl));
        if (isMulti) {
          commitItems([...items, ...urls]);
        } else {
          commitItems([urls[0]]);
        }
      };

      const applyImageSize = async (spec: string) => {
        const wk = field.width_key;
        const hk = field.height_key;
        if (!wk || !hk) return;
        const src = previewSrcForImageSpec(spec, baseUrl);
        if (!src) return;
        const dims = await probeImageDimensions(src);
        if (dims) {
          onChangeParams({
            ...params,
            [wk]: alignTo16(dims.width),
            [hk]: alignTo16(dims.height),
          });
        }
      };

      return (
        <div key={field.key} className="panel-section img-field">
          <div className="panel-section__head">
            <label className="field__label" htmlFor={`f-${field.key}`}>
              {field.label}
            </label>
            {field.description && <span className="hint-tag">{field.description}</span>}
          </div>

          {items.length > 0 && (
            <div className={`img-thumb-grid ${isMulti ? "img-thumb-grid--multi" : ""}`}>
              {items.map((spec, idx) => {
                const src = previewSrcForImageSpec(spec, baseUrl);
                return (
                  <div key={`${idx}-${spec.slice(0, 24)}`} className="img-thumb-card">
                    {src ? (
                      <img src={src} alt={labelForImageSpec(spec)} className="img-thumb-card__img" />
                    ) : (
                      <div className="img-thumb-card__placeholder">{labelForImageSpec(spec)}</div>
                    )}
                    {isMulti && (
                      <span className="img-thumb-card__badge">{`<ref_image_${idx}>`}</span>
                    )}
                    <div className="img-thumb-card__bar">
                      {field.width_key && field.height_key && src && (
                        <button
                          type="button"
                          className="btn btn--ghost btn--xs"
                          onClick={() => void applyImageSize(spec)}
                          title="将输出分辨率匹配到此参考图尺寸（按 16 对齐）"
                        >
                          匹配尺寸
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn--ghost btn--xs"
                        onClick={() => commitItems(items.filter((_, i) => i !== idx))}
                        aria-label={`移除图像 ${idx + 1}`}
                      >
                        移除
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {(isMulti ? items.length < maxCount : true) && (
            <div
              className="img-dropzone"
              onDragOver={(e) => {
                e.preventDefault();
                e.stopPropagation();
              }}
              onDrop={(e) => {
                e.preventDefault();
                e.stopPropagation();
                if (e.dataTransfer.files?.length) {
                  void addFiles(e.dataTransfer.files);
                }
              }}
            >
              <label className="img-dropzone__label" htmlFor={`f-${field.key}`}>
                <span>
                  {items.length === 0
                    ? field.placeholder || "点击或拖拽上传图像 (PNG / JPEG / WebP)"
                    : isMulti
                      ? `+ 添加参考图 (${items.length}/${maxCount})`
                      : "点击或拖拽替换输入图"}
                </span>
                <input
                  id={`f-${field.key}`}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  multiple={isMulti}
                  style={{ display: "none" }}
                  onChange={(e) => {
                    if (e.target.files?.length) {
                      void addFiles(e.target.files);
                    }
                    e.target.value = "";
                  }}
                />
              </label>

              {outputs.length > 0 && (
                <select
                  className="input img-dropzone__gallery"
                  aria-label="从生成图库选择"
                  value=""
                  onChange={(e) => {
                    const fname = e.target.value;
                    if (!fname) return;
                    const ref = `output:${fname}`;
                    if (isMulti) {
                      commitItems([...items, ref]);
                    } else {
                      commitItems([ref]);
                    }
                  }}
                >
                  <option value="">或从右侧输出图库选取...</option>
                  {outputs.slice(0, 30).map((o) => (
                    <option key={o.filename} value={o.filename}>
                      {o.filename}
                      {o.width && o.height ? ` (${o.width}×${o.height})` : ""}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}
        </div>
      );
    }

    if (field.widget === "textarea") {
      return (
        <div key={field.key} className="panel-section">
          <div className="panel-section__head">
            <label className="field__label" htmlFor={`f-${field.key}`}>
              {field.label}
            </label>
            {field.description && <span className="hint-tag">{field.description}</span>}
          </div>
          <textarea
            id={`f-${field.key}`}
            className="textarea"
            rows={field.rows ?? 3}
            placeholder={field.placeholder || ""}
            value={typeof val === "string" ? val : ""}
            onChange={(e) => setField(field.key, e.target.value)}
            onKeyDown={(e) => {
              if (
                (e.ctrlKey || e.metaKey) &&
                e.key === "Enter" &&
                canGenerate &&
                isLoaded &&
                !isGenerating &&
                hasRequiredFilled
              ) {
                e.preventDefault();
                onGenerate();
              }
            }}
          />
        </div>
      );
    }

    if (field.widget === "text") {
      return (
        <div key={field.key} className="panel-section">
          <label className="field__label" htmlFor={`f-${field.key}`}>
            {field.label}
          </label>
          <input
            id={`f-${field.key}`}
            type="text"
            className="input"
            placeholder={field.placeholder || ""}
            value={typeof val === "string" ? val : ""}
            onChange={(e) => setField(field.key, e.target.value)}
          />
        </div>
      );
    }

    if (field.widget === "resolution") {
      const wk = field.width_key || "width";
      const hk = field.height_key || "height";
      const w = Number(params[wk] ?? 1024);
      const h = Number(params[hk] ?? 1024);
      const step = field.step ?? 16;
      const min = field.min ?? 64;
      const max = field.max ?? 8192;
      const presets = field.presets ?? [];

      return (
        <div key={field.key} className="panel-section">
          <div className="panel-section__head">
            <span className="field__label">{field.label}</span>
            <span className="mono-dim">{((w * h) / 1_000_000).toFixed(2)} MP</span>
          </div>
          {presets.length > 0 && (
            <div className="preset-row">
              {presets.map((p) => {
                const active = w === p.width && h === p.height;
                return (
                  <button
                    key={p.label}
                    type="button"
                    className={`preset-btn ${active ? "is-active" : ""}`}
                    onClick={() => onChangeParams({ ...params, [wk]: p.width, [hk]: p.height })}
                    title={`${p.width}×${p.height}`}
                  >
                    <span>{p.label}</span>
                    <small>{p.tag}</small>
                  </button>
                );
              })}
            </div>
          )}
          <div className="wh-row">
            <div className="num-field">
              <label htmlFor={`f-${wk}`}>宽</label>
              <input
                id={`f-${wk}`}
                type="number"
                className="input input--mono"
                step={step}
                min={min}
                max={max}
                value={w}
                onChange={(e) =>
                  setField(wk, Math.max(step, Number(e.target.value) || step))
                }
              />
            </div>
            <button
              type="button"
              className="icon-btn"
              onClick={() => onChangeParams({ ...params, [wk]: h, [hk]: w })}
              title="交换宽高"
              aria-label="交换宽高"
            >
              <IconSwap className="icon" />
            </button>
            <div className="num-field">
              <label htmlFor={`f-${hk}`}>高</label>
              <input
                id={`f-${hk}`}
                type="number"
                className="input input--mono"
                step={step}
                min={min}
                max={max}
                value={h}
                onChange={(e) =>
                  setField(hk, Math.max(step, Number(e.target.value) || step))
                }
              />
            </div>
          </div>
        </div>
      );
    }

    if (field.widget === "seed") {
      const strVal = val === null || val === undefined ? "" : String(val);
      return (
        <div key={field.key} className="seed-row">
          <div className="num-field seed-row__input">
            <label htmlFor={`f-${field.key}`}>{field.label}</label>
            <input
              id={`f-${field.key}`}
              type="text"
              inputMode="numeric"
              className="input input--mono"
              placeholder={field.placeholder || "随机种子"}
              value={strVal}
              onChange={(e) => {
                const cleaned = e.target.value.replace(/[^\d]/g, "");
                setField(field.key, cleaned === "" ? null : Number(cleaned));
              }}
            />
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setField(field.key, Math.floor(Math.random() * 2_000_000_000))}
            title="生成固定随机种子"
          >
            <IconDice className="icon" />
          </button>
          {strVal !== "" && (
            <button
              type="button"
              className="btn btn--ghost btn--xs"
              onClick={() => setField(field.key, null)}
              title="清空以每次随机"
            >
              随机
            </button>
          )}
        </div>
      );
    }

    if (field.widget === "boolean") {
      const checked = Boolean(val);
      return (
        <label key={field.key} className="toggle-field" title={field.description || ""}>
          <span>{field.label}</span>
          <input
            type="checkbox"
            checked={checked}
            onChange={(e) => setField(field.key, e.target.checked)}
          />
          <span className="toggle-track" aria-hidden="true" />
        </label>
      );
    }

    if (field.widget === "select") {
      return (
        <div key={field.key} className="num-field" title={field.description || ""}>
          <label htmlFor={`f-${field.key}`}>{field.label}</label>
          <select
            id={`f-${field.key}`}
            className="input"
            value={String(val ?? "")}
            onChange={(e) => setField(field.key, e.target.value)}
          >
            {(field.options ?? []).map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      );
    }

    // Default: "integer" | "number"
    const isInt = field.widget === "integer";
    return (
      <div key={field.key} className="num-field" title={field.description || ""}>
        <label htmlFor={`f-${field.key}`}>{field.label}</label>
        <input
          id={`f-${field.key}`}
          type="number"
          className="input input--mono"
          min={field.min}
          max={field.max}
          step={field.step ?? (isInt ? 1 : 0.05)}
          value={val === null || val === undefined ? "" : Number(val)}
          onChange={(e) => {
            const raw = e.target.value;
            if (raw === "") {
              setField(field.key, field.default);
              return;
            }
            const parsed = isInt ? parseInt(raw, 10) : parseFloat(raw);
            if (!Number.isNaN(parsed)) setField(field.key, parsed);
          }}
        />
      </div>
    );
  };

  const pct = Math.max(
    0,
    Math.min(100, Math.round((progress?.progress ?? (isGenerating ? 0.04 : 0)) * 100)),
  );
  const stageText = activeStage ? STAGE_LABELS[activeStage] || activeStage : "准备中";

  const samplingScalar = samplingFields.filter((f) => f.widget !== "seed");
  const samplingFull = samplingFields.filter((f) => f.widget === "seed");

  return (
    <aside className="param-panel">
      <div className="param-panel__bar">
        <span className="param-panel__title">
          {recipe ? `${recipe.id} 参数` : "请求参数"}
        </span>
        <div className="param-panel__bar-actions">
          <button
            type="button"
            className="link-btn"
            onClick={onImportRequestJson}
            title="导入 mdit Request JSON（自动绑定 recipe、模型与全部参数）"
          >
            导入 JSON
          </button>
          <button
            type="button"
            className="link-btn"
            onClick={onExportRequestJson}
            disabled={!recipe}
            title="将当前配置导出为标准 mdit Request JSON"
          >
            导出 JSON
          </button>
        </div>
      </div>

      <div className="param-panel__scroll">
        {!recipe ? (
          <div className="panel-empty">连接本地 mdit 后端后自动加载 Recipe 请求结构。</div>
        ) : (
          <>
            {!isLoaded && (
              <div className="unloaded-banner">
                <div>
                  <strong>尚未加载 {recipe.id}</strong>
                  <span>请先选择权重并加载模型，或直接导入 Request JSON。</span>
                </div>
                <button
                  type="button"
                  className="btn btn--primary btn--xs"
                  disabled={isLoadingRecipe}
                  onClick={onOpenRecipeConfig}
                >
                  {isLoadingRecipe ? "加载中..." : "去加载"}
                </button>
              </div>
            )}

            {primaryFields.map(renderField)}

            {samplingFields.length > 0 && (
              <section className="panel-section">
                {samplingScalar.length > 0 && (
                  <div className="grid-auto">{samplingScalar.map(renderField)}</div>
                )}
                {samplingFull.map(renderField)}
              </section>
            )}

            {advancedFields.length > 0 && (
              <section className="panel-section panel-section--collapsible">
                <button
                  type="button"
                  className="collapse-trigger"
                  onClick={() => setAdvancedOpen((v) => !v)}
                  aria-expanded={advancedOpen}
                >
                  <span className="collapse-trigger__left">
                    <IconSliders className="icon" />
                    <span>高级参数 ({advancedFields.length})</span>
                  </span>
                  <span className="mono-dim">{advancedOpen ? "收起" : "展开"}</span>
                </button>
                {advancedOpen && (
                  <div className="advanced-body">
                    <div className="grid-2">{advancedFields.map(renderField)}</div>
                  </div>
                )}
              </section>
            )}
          </>
        )}
      </div>

      <div className="param-panel__footer">
        {isGenerating && (
          <div className="progress-card">
            <div className="progress-card__top">
              <span className="progress-card__stage">
                {isCancelling ? "正在中断推理..." : stageText}
              </span>
              <span className="progress-card__stat">
                {progress?.stage === "denoise" && progress.total_steps > 0
                  ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s/it`
                  : `${pct}%`}
              </span>
            </div>
            <div className="progress-bar">
              <div className="progress-bar__fill" style={{ width: `${pct}%` }} />
            </div>
            <div className="progress-card__bottom">
              <span>已耗时 {elapsedSec.toFixed(1)} s</span>
              <button
                type="button"
                className="link-btn link-btn--danger"
                disabled={isCancelling}
                onClick={onCancel}
              >
                {isCancelling ? "取消中..." : "取消生成"}
              </button>
            </div>
          </div>
        )}

        {isGenerating ? (
          <button
            type="button"
            className="btn btn--danger btn--cta-cancel"
            disabled={isCancelling}
            onClick={onCancel}
          >
            {isCancelling ? "正在安全中断 GPU 推理..." : "取消当前生成"}
          </button>
        ) : (
          <button
            type="button"
            className="btn btn--cta"
            disabled={!canGenerate || !isLoaded || isLoadingRecipe || !hasRequiredFilled}
            onClick={onGenerate}
          >
            <IconSpark className="icon" />
            <span>{!isLoaded ? "请先加载 Recipe" : "开始生成"}</span>
            {isLoaded && <kbd>Ctrl+↵</kbd>}
          </button>
        )}
      </div>
    </aside>
  );
}
