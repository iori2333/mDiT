import { useEffect, useState } from "react";
import type {
  LoadRecipePayload,
  LoraEntry,
  ModelFieldSpec,
  RecipeEntry,
  ScannedModels,
} from "../api";
import { IconClose, IconRefresh, IconTrash } from "./Icons";

interface RecipeConfigModalProps {
  recipe: RecipeEntry;
  scanned: ScannedModels | null;
  initialLoad: LoadRecipePayload;
  isLoading: boolean;
  isGenerating: boolean;
  importErrors: string[];
  importSuccess: string | null;
  onClearImportFeedback: () => void;
  onRefreshScan: () => void;
  onLoad: (payload: LoadRecipePayload) => Promise<void>;
  onUnload: () => Promise<void>;
  onImportRequestJson: () => void;
  onDropJsonFile: (file: File) => Promise<void>;
  onClose: () => void;
}

export function RecipeConfigModal({
  recipe,
  scanned,
  initialLoad,
  isLoading,
  isGenerating,
  importErrors,
  importSuccess,
  onClearImportFeedback,
  onRefreshScan,
  onLoad,
  onUnload,
  onImportRequestJson,
  onDropJsonFile,
  onClose,
}: RecipeConfigModalProps) {
  const [residency, setResidency] = useState<string>(initialLoad.residency);
  const [models, setModels] = useState<Record<string, unknown>>(() =>
    structuredClone(initialLoad.models || {}),
  );
  const [dragOver, setDragOver] = useState(false);

  useEffect(() => {
    setResidency(initialLoad.residency);
    setModels(structuredClone(initialLoad.models || {}));
  }, [initialLoad, recipe.id]);

  const setModelField = (key: string, value: unknown) => {
    setModels((prev) => ({ ...prev, [key]: value }));
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (!dragOver) setDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const related = e.relatedTarget as Node | null;
    if (!related || !e.currentTarget.contains(related)) {
      setDragOver(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void onDropJsonFile(file);
    }
  };

  const renderField = (slot: ModelFieldSpec) => {
    const candidates = scanned?.categories?.[slot.category] ?? [];

    if (slot.kind === "lora_list") {
      const list = Array.isArray(models[slot.key])
        ? (models[slot.key] as LoraEntry[])
        : [];
      const addLora = () => {
        const nextPath = candidates[0] || "";
        setModelField(slot.key, [...list, { path: nextPath, strength: 0.5 }]);
      };
      const updateItem = (idx: number, patch: Partial<LoraEntry>) => {
        const next = list.map((it, i) => (i === idx ? { ...it, ...patch } : it));
        setModelField(slot.key, next);
      };
      const removeItem = (idx: number) => {
        setModelField(
          slot.key,
          list.filter((_, i) => i !== idx),
        );
      };

      return (
        <div key={slot.key} className="modal-field">
          <div className="modal-field__head">
            <span className="field__label">
              {slot.label} ({list.length})
            </span>
            <button type="button" className="btn btn--ghost btn--xs" onClick={addLora}>
              + 添加 LoRA
            </button>
          </div>
          {list.length === 0 ? (
            <div className="modal-empty">未挂载 LoRA（可点击右上角添加或拖入 Request JSON）</div>
          ) : (
            <div className="lora-editor">
              {list.map((item, idx) => (
                <div key={idx} className="lora-editor__row">
                  <select
                    className="input input--mono"
                    value={item.path || ""}
                    onChange={(e) => updateItem(idx, { path: e.target.value })}
                  >
                    {item.path && !candidates.includes(item.path) && (
                      <option value={item.path}>{item.path}</option>
                    )}
                    <option value="">-- 选择 LoRA --</option>
                    {candidates.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                  <input
                    type="number"
                    className="input input--mono lora-editor__strength"
                    step={0.05}
                    min={-2}
                    max={2}
                    value={item.strength}
                    onChange={(e) =>
                      updateItem(idx, { strength: Number(e.target.value) || 0 })
                    }
                    title="LoRA 强度"
                  />
                  <button
                    type="button"
                    className="icon-btn icon-btn--sm"
                    onClick={() => removeItem(idx)}
                    title="移除"
                  >
                    <IconTrash className="icon" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      );
    }

    const currentVal = typeof models[slot.key] === "string" ? (models[slot.key] as string) : "";
    return (
      <div key={slot.key} className="modal-field">
        <label className="field__label" htmlFor={`model-slot-${slot.key}`}>
          {slot.label}
          {slot.required ? " *" : ""}
        </label>
        <select
          id={`model-slot-${slot.key}`}
          className="input input--mono"
          value={currentVal}
          onChange={(e) => setModelField(slot.key, e.target.value)}
        >
          {currentVal && !candidates.includes(currentVal) && (
            <option value={currentVal}>{currentVal}</option>
          )}
          <option value="">-- 选择权重文件 --</option>
          {candidates.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </div>
    );
  };

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="配置并加载 Recipe"
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <div className="modal-card">
        <div className="modal-card__head">
          <div>
            <h3>加载 Recipe：{recipe.id}</h3>
            <p>{recipe.description}</p>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} title="关闭">
            <IconClose className="icon" />
          </button>
        </div>

        <div className="modal-card__body">
          <div
            className={`dropzone ${dragOver ? "is-dragover" : ""}`}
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
            <strong>
              {dragOver
                ? "松开鼠标以解析并校验 Request JSON"
                : "将 mdit Request JSON 拖入此处，或点击选择文件"}
            </strong>
            <span>自动识别绑定的 Recipe、模型权重、LoRA 与全部请求参数，并对非法字段报错</span>
          </div>

          {importErrors.length > 0 && (
            <div className="modal-error" role="alert">
              <div className="modal-error__head">
                <strong>JSON 校验失败（{importErrors.length} 项错误）</strong>
                <button
                  type="button"
                  className="link-btn link-btn--danger"
                  onClick={onClearImportFeedback}
                >
                  清除
                </button>
              </div>
              <ul>
                {importErrors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}

          {importSuccess && importErrors.length === 0 && (
            <div className="modal-success">
              <span>{importSuccess}</span>
              <button
                type="button"
                className="link-btn"
                onClick={onClearImportFeedback}
              >
                收起
              </button>
            </div>
          )}

          {isGenerating && (
            <div className="modal-warn">
              当前有正在执行的生成任务；点击「加载 / 切换」将会先安全中断所有活跃请求，释放显存后再加载新配置。
            </div>
          )}

          <div className="modal-field">
            <div className="modal-field__head">
              <label className="field__label" htmlFor="residency-select">
                显存驻留策略 (Residency)
              </label>
              <div className="modal-field__tools">
                <button
                  type="button"
                  className="icon-btn icon-btn--sm"
                  onClick={onRefreshScan}
                  title={`重新扫描模型目录 ${scanned?.models_dir ?? ""}`}
                >
                  <IconRefresh className="icon" />
                </button>
              </div>
            </div>
            <select
              id="residency-select"
              className="input input--mono"
              value={residency}
              onChange={(e) => setResidency(e.target.value)}
            >
              {recipe.residency_options.map((opt) => (
                <option key={opt} value={opt}>
                  {opt}
                </option>
              ))}
            </select>
          </div>

          {recipe.model_schema.map(renderField)}
        </div>

        <div className="modal-card__foot">
          <div>
            {recipe.loaded && (
              <button
                type="button"
                className="btn btn--ghost-danger"
                disabled={isLoading}
                onClick={() => void onUnload()}
              >
                卸载并释放显存
              </button>
            )}
          </div>
          <div className="modal-card__actions">
            <button type="button" className="btn btn--ghost" onClick={onClose} disabled={isLoading}>
              取消
            </button>
            <button
              type="button"
              className="btn btn--primary"
              disabled={isLoading}
              onClick={() =>
                void onLoad({
                  recipe: recipe.id,
                  residency,
                  models,
                })
              }
            >
              {isLoading ? "正在加载权重..." : recipe.loaded ? "重新加载 / 应用" : "加载此 Recipe"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
