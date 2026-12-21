import { useMemo, useState } from "react";
import type { PipelineNode, RecipeEntry, SseProgressEvent } from "../api";
import { formatDurationMs } from "../imageActions";

interface WorkflowPreviewProps {
  recipe: RecipeEntry | null;
  params: Record<string, unknown>;
  activeStage: string | null;
  isGenerating: boolean;
  progress: SseProgressEvent | null;
  lastTimings: Record<string, number> | null;
  onOpenRecipeConfig: () => void;
  compact?: boolean;
}

const STAGE_ORDER = ["started", "text_encode", "denoise", "vae_decode", "image_encode"];

function getStageTiming(
  nodeId: string,
  timings: Record<string, number> | null,
): string | null {
  if (!timings) return null;
  if (nodeId === "text_encoder") {
    const t = (timings.load_text_ms ?? 0) + (timings.encode_text_ms ?? 0);
    return t > 0 ? formatDurationMs(t) : null;
  }
  if (nodeId === "dit") {
    return timings.denoise_ms !== undefined ? formatDurationMs(timings.denoise_ms) : null;
  }
  if (nodeId === "vae") {
    return timings.vae_decode_ms !== undefined ? formatDurationMs(timings.vae_decode_ms) : null;
  }
  if (nodeId === "output") {
    return timings.image_encode_ms !== undefined
      ? formatDurationMs(timings.image_encode_ms)
      : null;
  }
  return null;
}

export function WorkflowPreview({
  recipe,
  params,
  activeStage,
  isGenerating,
  progress,
  lastTimings,
  onOpenRecipeConfig,
  compact = false,
}: WorkflowPreviewProps) {
  const [selectedNodeId, setSelectedNodeId] = useState<string>("dit");

  const nodes = recipe?.pipeline?.nodes ?? [];
  const nodeMap = useMemo(() => {
    const map = new Map<string, PipelineNode>();
    for (const n of nodes) map.set(n.id, n);
    return map;
  }, [nodes]);

  const selectedNode = nodeMap.get(selectedNodeId) ?? nodes[0] ?? null;

  const normalizedStage = activeStage === "prepare_cond" ? "denoise" : activeStage;
  const activeOrderIdx = normalizedStage ? STAGE_ORDER.indexOf(normalizedStage) : -1;

  const getNodeState = (node: PipelineNode): "idle" | "running" | "done" => {
    if (node.id === "loras") {
      return (node.items?.length ?? 0) > 0 ? "done" : "idle";
    }
    if (!isGenerating) {
      if (lastTimings && getStageTiming(node.id, lastTimings)) return "done";
      return "idle";
    }
    const idx = STAGE_ORDER.indexOf(node.stage);
    if (idx === -1 || activeOrderIdx === -1) return "idle";
    if (idx === activeOrderIdx) return "running";
    if (idx < activeOrderIdx) return "done";
    return "idle";
  };

  if (!recipe || !recipe.pipeline) {
    return (
      <section className="workflow-pane workflow-pane--empty">
        <p>
          {recipe
            ? `尚未加载 ${recipe.id}，加载模型权重后将展示完整静态管线拓扑。`
            : "连接本地 mdit 后端后将在此展示静态推理管线结构。"}
        </p>
        {recipe && (
          <button
            type="button"
            className="btn btn--primary"
            onClick={onOpenRecipeConfig}
          >
            配置并加载 {recipe.id}
          </button>
        )}
      </section>
    );
  }

  const promptNode = nodeMap.get("prompt");
  const teNode = nodeMap.get("text_encoder");
  const loraNode = nodeMap.get("loras");
  const ditNode = nodeMap.get("dit");
  const vaeNode = nodeMap.get("vae");
  const outNode = nodeMap.get("output");

  const summaryParts: string[] = [recipe.label];
  if (params.width && params.height) summaryParts.push(`${params.width}×${params.height}`);
  if (params.steps) summaryParts.push(`${params.steps} steps`);
  if (recipe.residency) summaryParts.push(recipe.residency);

  const renderCard = (node: PipelineNode | undefined) => {
    if (!node) return null;
    const state = getNodeState(node);
    const timing = getStageTiming(node.id, lastTimings);
    const isSelected = selectedNode?.id === node.id;
    const stepBadge =
      state === "running" &&
      node.id === "dit" &&
      progress?.stage === "denoise" &&
      progress.total_steps > 0
        ? `Step ${progress.step}/${progress.total_steps}`
        : null;

    return (
      <button
        type="button"
        className={`wf-node wf-node--${node.kind} is-${state} ${isSelected ? "is-selected" : ""}`}
        onClick={() => setSelectedNodeId(node.id)}
      >
        <div className="wf-node__top">
          <span className="wf-node__kind">{node.precision}</span>
          {stepBadge ? (
            <span className="wf-node__badge wf-node__badge--live">{stepBadge}</span>
          ) : timing ? (
            <span className="wf-node__badge">{timing}</span>
          ) : (
            <span className={`wf-node__dot is-${state}`} />
          )}
        </div>
        <div className="wf-node__title">{node.title}</div>
        <div className="wf-node__sub" title={node.subtitle}>
          {node.subtitle}
        </div>
      </button>
    );
  };

  return (
    <section className={`workflow-pane ${compact ? "workflow-pane--compact" : ""}`}>
      <div className="workflow-pane__head">
        <div>
          <h2>静态工作流预览</h2>
          <p>{summaryParts.join(" · ")}</p>
        </div>
        <div className="workflow-pane__legend">
          <span className="legend-item">
            <i className="dot is-running" /> 运行中
          </span>
          <span className="legend-item">
            <i className="dot is-done" /> 已就绪 / 完成
          </span>
        </div>
      </div>

      <div className="wf-canvas">
        <div className="wf-main-row">
          {renderCard(promptNode)}
          <div className="wf-edge" aria-hidden="true">
            <span>token_ids</span>
          </div>
          {renderCard(teNode)}
          <div className="wf-edge" aria-hidden="true">
            <span>context 7680d</span>
          </div>
          <div className="wf-dit-column">
            {renderCard(ditNode)}
            {loraNode && (
              <div className="wf-lora-branch">
                <div className="wf-lora-connector" aria-hidden="true">
                  <span>K-loop 融合</span>
                </div>
                {renderCard(loraNode)}
              </div>
            )}
          </div>
          <div className="wf-edge" aria-hidden="true">
            <span>latents 16ch</span>
          </div>
          {renderCard(vaeNode)}
          <div className="wf-edge" aria-hidden="true">
            <span>RGB8</span>
          </div>
          {renderCard(outNode)}
        </div>
      </div>

      {selectedNode && (
        <div className="wf-inspector">
          <div className="wf-inspector__head">
            <div>
              <span className="wf-inspector__kicker">节点详情</span>
              <h3>{selectedNode.title}</h3>
            </div>
            <span className="pill pill--accent">{selectedNode.precision}</span>
          </div>

          <div className="wf-inspector__grid">
            {Object.entries(selectedNode.details).map(([k, v]) => (
              <div key={k} className="wf-kv">
                <span>{k}</span>
                <code>{v}</code>
              </div>
            ))}
          </div>

          {selectedNode.id === "loras" && (
            <div className="wf-lora-list">
              {(selectedNode.items ?? []).length === 0 ? (
                <div className="wf-empty-note">当前 Recipe 未挂载 LoRA。</div>
              ) : (
                (selectedNode.items ?? []).map((lora, idx) => {
                  const display = lora.name || lora.path || "";
                  return (
                    <div key={`${display}-${idx}`} className="wf-lora-item">
                      <span className="wf-lora-item__idx">#{idx + 1}</span>
                      <code className="wf-lora-item__name" title={display}>
                        {display}
                      </code>
                      <div className="wf-lora-item__bar">
                        <div
                          style={{
                            width: `${Math.min(100, Math.abs(lora.strength) * 100)}%`,
                          }}
                        />
                      </div>
                      <span className="wf-lora-item__val">
                        {lora.strength.toFixed(2)}
                      </span>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
