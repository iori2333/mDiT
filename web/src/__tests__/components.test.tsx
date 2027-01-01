import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import {
  flattenBatchNavOrder,
  groupOutputsIntoBatches,
} from "../batchGroups";
import { buildReusePlan } from "../outputMeta";
import type { OutputItem, QueueSnapshot, RecipeEntry, ScannedModels } from "../client";
import { CanvasStage } from "../components/CanvasStage";
import { ComposerPanel } from "../components/ComposerPanel";
import { computeVisibleThumbRange, GalleryStrip } from "../components/GalleryStrip";
import { HeaderBar } from "../components/HeaderBar";
import {
  computeFlipStateFromRects,
  computeFlipTransformFromRects,
  Lightbox,
} from "../components/Lightbox";
import { TaskQueueDrawer } from "../components/queue/TaskQueueDrawer";
import { RecipeConfigModal } from "../components/RecipeConfigModal";
import { WorkflowDrawer } from "../components/WorkflowDrawer";
import { I18nProvider, type Locale } from "../i18n";
import { isInPageDrag, QUEUE_TASK_DRAG_MIME } from "../requestValidation";
import { ThemeProvider } from "../theme";
import { Button, Dialog, DropdownMenu, ScrollArea } from "../ui";

function wrap(ui: ReactNode, locale: Locale = "en") {
  return render(
    <ThemeProvider>
      <I18nProvider initialLocale={locale}>{ui}</I18nProvider>
    </ThemeProvider>,
  );
}

const CUSTOM_RECIPE: RecipeEntry = {
  id: "custom/i2i_demo",
  family: "custom",
  label: "Custom I2I Recipe",
  description: "Synthetic recipe verifying zero hardcoded fields",
  active: true,
  loaded: true,
  residency_options: ["dit_resident", "stage_partitioned"],
  model_schema: [
    { key: "dit", label: "Backbone", kind: "model_file", category: "diffusion_models", required: true },
    { key: "loras", label: "LoRAs", kind: "lora_list", category: "loras", required: false },
  ],
  request_schema: [
    { key: "reference_images", label: "Reference Images", group: "primary", widget: "image_list", default: [], required: true, min: 1, max: 4 },
    { key: "instruction", label: "Edit Instruction", group: "primary", widget: "textarea", default: "", required: true },
    { key: "denoise_strength", label: "Denoise Strength", group: "sampling", widget: "number", default: 0.65, min: 0, max: 1, step: 0.05 },
    { key: "seed", label: "Seed", group: "sampling", widget: "seed", default: null },
    { key: "tiling_mode", label: "Tiled Mode", group: "advanced", widget: "boolean", default: true },
  ],
  default_load: {
    recipe: "custom/i2i_demo",
    residency: "dit_resident",
    models: { dit: "diffusion_models/custom.safetensors", loras: [] },
  },
  default_params: {
    reference_images: ["output:demo.png"],
    instruction: "make it snow",
    denoise_strength: 0.65,
    seed: null,
    tiling_mode: true,
  },
  residency: "dit_resident",
  startup_load_ms: 1200,
  active_models: { dit: "diffusion_models/custom.safetensors", loras: [] },
  pipeline: {
    nodes: [
      {
        id: "ref_images",
        stage: "vae_encode",
        title: "Custom VAE Encode",
        subtitle: "vae.safetensors",
        kind: "encoder",
        precision: "BF16",
        details: { Channels: "128" },
      },
      {
        id: "dit",
        stage: "denoise",
        title: "Custom DiT",
        subtitle: "custom.safetensors",
        kind: "diffusion",
        precision: "INT8 ConvRot",
        details: { Layers: "42" },
      },
    ],
    edges: [{ from: "ref_images", to: "dit", label: "ref_latents [128ch]" }],
  },
};

const SCANNED: ScannedModels = {
  models_dir: "models",
  categories: {
    diffusion_models: ["diffusion_models/custom.safetensors"],
    loras: ["loras/snow_lora.safetensors"],
  },
};

describe("Modular Studio UI components & i18n", () => {
  it("ComposerPanel renders arbitrary recipe schemas, keeps Submit Task unlocked while running, and opens queue", () => {
    const onSubmitTask = vi.fn();
    const onOpenQueue = vi.fn();
    const onChangeParams = vi.fn();

    const { rerender } = wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={onChangeParams}
        isLoaded={true}
        isLoadingRecipe={false}
        runningCount={0}
        queuedCount={0}
        canGenerate={true}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onSubmitTask={onSubmitTask}
        onOpenQueue={onOpenQueue}
        onOpenRecipeConfig={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByLabelText("Edit Instruction")).toHaveValue("make it snow");
    expect(screen.getByLabelText("Denoise Strength")).toHaveValue(0.65);
    expect(document.querySelectorAll('input[type="range"]').length).toBe(0);

    fireEvent.click(screen.getByText("Advanced"));
    expect(screen.getByText("Tiled Mode")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Submit Task"));
    expect(onSubmitTask).toHaveBeenCalledTimes(1);

    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <ComposerPanel
            recipe={CUSTOM_RECIPE}
            params={{ ...CUSTOM_RECIPE.default_params }}
            onChangeParams={onChangeParams}
            isLoaded={true}
            isLoadingRecipe={false}
            runningCount={1}
            queuedCount={2}
            canGenerate={true}
            progress={{ stage: "denoise", step: 2, total_steps: 8, step_ms: 1200, progress: 0.3 }}
            activeStage="denoise"
            elapsedSec={3.4}
            onSubmitTask={onSubmitTask}
            onOpenQueue={onOpenQueue}
            onOpenRecipeConfig={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );

    // Submit Task remains unlocked even while tasks are actively running & queued
    fireEvent.click(screen.getByText("Submit Task"));
    expect(onSubmitTask).toHaveBeenCalledTimes(2);

    // Active queue status strip opens queue drawer on click
    expect(screen.getByText("1 running · 2 queued")).toBeInTheDocument();
    fireEvent.click(screen.getByText("View Queue"));
    expect(onOpenQueue).toHaveBeenCalledTimes(1);
  });

  it("ComposerPanel renders dual progress bars for storyboard shots and multi-batch generation", () => {
    const { rerender } = wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={vi.fn()}
        isLoaded={true}
        isLoadingRecipe={false}
        runningCount={1}
        queuedCount={0}
        canGenerate={true}
        progress={{
          stage: "refine",
          step: 2,
          total_steps: 4,
          step_ms: 14500,
          progress: 0.28,
          shot_index: 1,
          shot_count: 6,
          shot_progress: 0.68,
          batch_index: 1,
          batch_count: 6,
          batch_size: 1,
        }}
        activeStage="refine"
        elapsedSec={215.3}
        onSubmitTask={vi.fn()}
        onOpenQueue={vi.fn()}
        onOpenRecipeConfig={vi.fn()}
      />,
      "zh-CN",
    );

    expect(screen.getByText("总进度 · 分镜 2/6")).toBeInTheDocument();
    expect(screen.getByText("28% · 已耗时 215.3s")).toBeInTheDocument();
    let sub = screen.getByTestId("sub-item-progress");
    expect(sub).toHaveTextContent("高分辨率精修");
    expect(sub).toHaveTextContent("2/4 · 14.50s");

    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="zh-CN">
          <ComposerPanel
            recipe={CUSTOM_RECIPE}
            params={{ ...CUSTOM_RECIPE.default_params }}
            onChangeParams={vi.fn()}
            isLoaded={true}
            isLoadingRecipe={false}
            runningCount={1}
            queuedCount={0}
            canGenerate={true}
            progress={{
              stage: "denoise",
              step: 5,
              total_steps: 8,
              step_ms: 620,
              progress: 0.41,
              batch_index: 1,
              batch_count: 4,
              batch_progress: 0.64,
              batch_size: 2,
            }}
            activeStage="denoise"
            elapsedSec={18.2}
            onSubmitTask={vi.fn()}
            onOpenQueue={vi.fn()}
            onOpenRecipeConfig={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );

    expect(screen.getByText("总进度 · 第 2/4 批")).toBeInTheDocument();
    expect(screen.getByText("41% · 已耗时 18.2s")).toBeInTheDocument();
    sub = screen.getByTestId("sub-item-progress");
    expect(sub).toHaveTextContent("扩散去噪");
    expect(sub).toHaveTextContent("5/8 · 0.62s");
  });

  it("ComposerPanel supports dragging, keyboard nudge, and double-click width reset", () => {
    const onResizeWidth = vi.fn();
    const onResetWidth = vi.fn();

    wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={vi.fn()}
        isLoaded={true}
        isLoadingRecipe={false}
        runningCount={0}
        queuedCount={0}
        canGenerate={true}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onSubmitTask={vi.fn()}
        onOpenQueue={vi.fn()}
        onOpenRecipeConfig={vi.fn()}
        width={344}
        minWidth={268}
        maxWidth={560}
        onResizeWidth={onResizeWidth}
        onResetWidth={onResetWidth}
      />,
      "en",
    );

    const sep = screen.getByRole("separator");
    fireEvent.mouseDown(sep, { button: 0, clientX: 344 });
    fireEvent.mouseMove(window, { clientX: 430 });
    fireEvent.mouseUp(window);
    expect(onResizeWidth).toHaveBeenCalledWith(430);

    fireEvent.keyDown(sep, { key: "ArrowRight" });
    expect(onResizeWidth).toHaveBeenCalledWith(360);

    fireEvent.doubleClick(sep);
    expect(onResetWidth).toHaveBeenCalledTimes(1);
  });

  it("RecipeConfigModal unifies recipe browsing, dynamic model slots, JSON drop, and LoRA editing", () => {
    const SECOND_RECIPE: RecipeEntry = {
      ...CUSTOM_RECIPE,
      id: "other/t2i_fast",
      family: "other",
      label: "Other Fast T2I",
      description: "Second workflow without LoRA slot",
      active: false,
      loaded: false,
      model_schema: [
        { key: "text_encoder", label: "Custom Text Encoder", kind: "model_file", category: "diffusion_models", required: true },
      ],
      default_load: {
        recipe: "other/t2i_fast",
        residency: "stage_partitioned",
        models: { text_encoder: "diffusion_models/custom.safetensors" },
      },
    };

    const onDropJsonFile = vi.fn().mockResolvedValue(undefined);
    const onLoad = vi.fn().mockResolvedValue(undefined);
    const drafts: Record<string, typeof CUSTOM_RECIPE.default_load> = {
      [CUSTOM_RECIPE.id]: structuredClone(CUSTOM_RECIPE.default_load),
      [SECOND_RECIPE.id]: structuredClone(SECOND_RECIPE.default_load),
    };

    const { rerender } = wrap(
      <RecipeConfigModal
        recipes={[CUSTOM_RECIPE, SECOND_RECIPE]}
        activeRecipeId={CUSTOM_RECIPE.id}
        loadedRecipeId={CUSTOM_RECIPE.id}
        scanned={SCANNED}
        draftsByRecipe={drafts}
        isLoading={false}
        isGenerating={false}
        importErrors={["params.height must be a multiple of 16"]}
        importSuccess={null}
        onUpdateDraft={(id, d) => {
          drafts[id] = d;
          rerender(
            <ThemeProvider>
              <I18nProvider initialLocale="en">
                <RecipeConfigModal
                  recipes={[CUSTOM_RECIPE, SECOND_RECIPE]}
                  activeRecipeId={CUSTOM_RECIPE.id}
                  loadedRecipeId={CUSTOM_RECIPE.id}
                  scanned={SCANNED}
                  draftsByRecipe={{ ...drafts }}
                  isLoading={false}
                  isGenerating={false}
                  importErrors={["params.height must be a multiple of 16"]}
                  importSuccess={null}
                  onUpdateDraft={(rid, rd) => {
                    drafts[rid] = rd;
                  }}
                  onClearImportFeedback={vi.fn()}
                  onRefreshScan={vi.fn()}
                  onLoad={onLoad}
                  onUnload={vi.fn().mockResolvedValue(undefined)}
                  onImportRequestJson={vi.fn()}
                  onDropJsonFile={onDropJsonFile}
                  onClose={vi.fn()}
                />
              </I18nProvider>
            </ThemeProvider>,
          );
        }}
        onClearImportFeedback={vi.fn()}
        onRefreshScan={vi.fn()}
        onLoad={onLoad}
        onUnload={vi.fn().mockResolvedValue(undefined)}
        onImportRequestJson={vi.fn()}
        onDropJsonFile={onDropJsonFile}
        onClose={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByRole("alert")).toHaveTextContent("params.height must be a multiple of 16");
    expect(document.querySelectorAll("select").length).toBe(0);

    // Switch to second recipe in left pane -> right pane dynamically adapts!
    fireEvent.click(screen.getByText("Other Fast T2I"));
    expect(screen.getByText("Second workflow without LoRA slot")).toBeInTheDocument();
    expect(screen.getByText("Switch & Load")).toBeInTheDocument();

    // Switch back to first recipe, drop JSON, add LoRA, and submit
    fireEvent.click(screen.getByText("Custom I2I Recipe"));
    const file = new File(['{"recipe":"custom/i2i_demo"}'], "req.json", {
      type: "application/json",
    });
    const pngFile = new File([new Uint8Array([137, 80, 78, 71])], "history.png", {
      type: "image/png",
    });
    const dialog = screen.getByRole("dialog");
    // Dropping a PNG or an in-page dragged image must NOT trigger JSON import
    fireEvent.drop(dialog, { dataTransfer: { files: [pngFile] } });
    expect(onDropJsonFile).not.toHaveBeenCalled();

    fireEvent.drop(dialog, { dataTransfer: { files: [file] } });
    expect(onDropJsonFile).toHaveBeenCalledWith(file);

    fireEvent.click(screen.getByText("Add LoRA"));
    fireEvent.click(screen.getByText("Reload & Apply"));
    expect(onLoad).toHaveBeenCalledWith(
      expect.objectContaining({
        recipe: "custom/i2i_demo",
        models: expect.objectContaining({
          loras: [{ path: "loras/snow_lora.safetensors", strength: 0.5 }],
        }),
      }),
    );

    // Multi-GPU dynamic load-time parallelism selector (Auto / DP / PP / 1 GPU)
    const onLoadMulti = vi.fn().mockResolvedValue(undefined);
    const ppRecipe: RecipeEntry = {
      ...CUSTOM_RECIPE,
      supports_pp: true,
      auto_dp: 1,
      auto_pp: 2,
    };
    const multiDrafts: Record<string, typeof CUSTOM_RECIPE.default_load> = {
      [ppRecipe.id]: structuredClone(ppRecipe.default_load),
    };
    const multiView = wrap(
      <RecipeConfigModal
        recipes={[ppRecipe]}
        activeRecipeId={ppRecipe.id}
        loadedRecipeId={null}
        visibleGpuCount={2}
        scanned={SCANNED}
        draftsByRecipe={multiDrafts}
        isLoading={false}
        isGenerating={false}
        importErrors={[]}
        importSuccess={null}
        onUpdateDraft={(id, d) => {
          multiDrafts[id] = d;
          multiView.rerender(
            <ThemeProvider>
              <I18nProvider initialLocale="en">
                <RecipeConfigModal
                  recipes={[ppRecipe]}
                  activeRecipeId={ppRecipe.id}
                  loadedRecipeId={null}
                  visibleGpuCount={2}
                  scanned={SCANNED}
                  draftsByRecipe={{ ...multiDrafts }}
                  isLoading={false}
                  isGenerating={false}
                  importErrors={[]}
                  importSuccess={null}
                  onUpdateDraft={vi.fn()}
                  onClearImportFeedback={vi.fn()}
                  onRefreshScan={vi.fn()}
                  onLoad={onLoadMulti}
                  onUnload={vi.fn().mockResolvedValue(undefined)}
                  onImportRequestJson={vi.fn()}
                  onDropJsonFile={vi.fn().mockResolvedValue(undefined)}
                  onClose={vi.fn()}
                />
              </I18nProvider>
            </ThemeProvider>,
          );
        }}
        onClearImportFeedback={vi.fn()}
        onRefreshScan={vi.fn()}
        onLoad={onLoadMulti}
        onUnload={vi.fn().mockResolvedValue(undefined)}
        onImportRequestJson={vi.fn()}
        onDropJsonFile={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />,
      "en",
    );
    expect(within(multiView.baseElement).getByText("Auto (PP×2)")).toBeInTheDocument();
    fireEvent.click(within(multiView.baseElement).getByText("DP×2"));
    fireEvent.click(within(multiView.baseElement).getByText("Load Recipe"));
    expect(onLoadMulti).toHaveBeenCalledWith(
      expect.objectContaining({
        recipe: ppRecipe.id,
        dp: 2,
        pp: 1,
      }),
    );
  });

  it("WorkflowDrawer renders schema-driven pipeline nodes and real edge labels", () => {
    wrap(
      <WorkflowDrawer
        open={true}
        onClose={vi.fn()}
        recipe={CUSTOM_RECIPE}
        params={{ width: 1024, height: 1024, steps: 25 }}
        activeStage="denoise"
        isGenerating={true}
        progress={{ stage: "denoise", step: 5, total_steps: 25, step_ms: 600, progress: 0.2 }}
        lastTimings={null}
        onOpenRecipeConfig={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByText("Custom VAE Encode")).toBeInTheDocument();
    expect(screen.getByText("ref_latents [128ch]")).toBeInTheDocument();
    expect(screen.getByText("5/25")).toBeInTheDocument();
  });

  it("TaskQueueDrawer supports running/queued/history sections, reorder, drag isolation, cancel, and restore", () => {
    const now = 1_700_000_010_000;
    const queue: QueueSnapshot = {
      running: [
        {
          request_id: "run_1",
          recipe: "minimax_h3/t2v",
          status: "running",
          stage: "denoise",
          queue_position: null,
          submitted_at_ms: now - 8000,
          started_at_ms: now - 5200,
          finished_at_ms: null,
          batch_count: 1,
          batch_size: 1,
          worker_label: "PP cuda:0+1",
          summary: { prompt: "Neon rain over Tokyo alley", width: 1280, height: 720, steps: 8, seed: 42 },
          progress: { stage: "denoise", step: 4, total_steps: 8, step_ms: 2100, progress: 0.5 },
          first_filename: null,
          output_filenames: [],
          error: null,
        },
      ],
      queued: [
        {
          request_id: "q_1",
          recipe: "flux3_klein/t2i",
          status: "queued",
          stage: "queued",
          queue_position: 1,
          submitted_at_ms: now - 3000,
          started_at_ms: null,
          finished_at_ms: null,
          batch_count: 2,
          batch_size: 1,
          worker_label: null,
          summary: { prompt: "First queued prompt", width: 1024, height: 1024, steps: 16 },
          progress: null,
          first_filename: null,
          output_filenames: [],
          error: null,
        },
        {
          request_id: "q_2",
          recipe: "flux3_klein/t2i",
          status: "queued",
          stage: "queued",
          queue_position: 2,
          submitted_at_ms: now - 2000,
          started_at_ms: null,
          finished_at_ms: null,
          batch_count: 1,
          batch_size: 1,
          worker_label: null,
          summary: { prompt: "Second queued prompt", width: 1024, height: 1024, steps: 16 },
          progress: null,
          first_filename: null,
          output_filenames: [],
          error: null,
        },
      ],
      history: [
        {
          request_id: "done_1",
          recipe: "krea2/t2i",
          status: "completed",
          stage: "completed",
          queue_position: null,
          submitted_at_ms: now - 20000,
          started_at_ms: now - 19000,
          finished_at_ms: now - 15000,
          batch_count: 1,
          batch_size: 1,
          worker_label: "cuda:0",
          summary: { prompt: "Completed alpine sunset", width: 1024, height: 1024 },
          progress: null,
          first_filename: "alpine_01.png",
          output_filenames: ["alpine_01.png"],
          error: null,
        },
      ],
      counts: { running: 1, queued: 2, history: 1 },
    };

    const onCancelTask = vi.fn();
    const onCancelAll = vi.fn();
    const onReorderPending = vi.fn();
    const onRestoreParams = vi.fn();
    const onClearHistory = vi.fn();
    const onViewOutput = vi.fn();

    wrap(
      <TaskQueueDrawer
        open={true}
        onClose={vi.fn()}
        queue={queue}
        serverInfo={{
          status: "ok",
          device: 0,
          devices: [0, 1],
          parallel_mode: "pp",
          concurrency: 4,
          recipe: "minimax_h3/t2v",
          residency: "dit_resident",
          startup_load_ms: 1000,
          loading_recipe: null,
          busy: true,
          active_requests: 1,
          models_dir: "models",
          output_dir: "output",
          active_models: {},
          pipeline: null,
          available_recipes: [],
        }}
        nowMs={now}
        onCancelTask={onCancelTask}
        onCancelAll={onCancelAll}
        onReorderPending={onReorderPending}
        onRestoreParams={onRestoreParams}
        onClearHistory={onClearHistory}
        onViewOutput={onViewOutput}
      />,
      "en",
    );

    // Running, queued, and history items render with worker label & progress
    expect(screen.getByText("PP cuda:0+1")).toBeInTheDocument();
    expect(screen.getByText("4/8 · 2.10s")).toBeInTheDocument();
    expect(screen.getByText("First queued prompt")).toBeInTheDocument();
    expect(screen.getByText("Completed alpine sunset")).toBeInTheDocument();

    // Move second queued task up -> reorderPending(["q_2", "q_1"])
    const q2Card = screen.getByTestId("queue-task-q_2");
    fireEvent.click(within(q2Card).getByLabelText("Move up"));
    expect(onReorderPending).toHaveBeenCalledWith(["q_2", "q_1"]);

    // Drag start sets isolated QUEUE_TASK_DRAG_MIME so global Request JSON drop ignores it
    const store: Record<string, string> = {};
    const dt = {
      effectAllowed: "",
      dropEffect: "",
      types: [QUEUE_TASK_DRAG_MIME],
      setData: (type: string, val: string) => {
        store[type] = val;
      },
      getData: (type: string) => store[type] ?? "",
    };
    fireEvent.dragStart(q2Card, { dataTransfer: dt });
    expect(store[QUEUE_TASK_DRAG_MIME]).toBe("q_2");
    expect(isInPageDrag(dt as unknown as DataTransfer)).toBe(true);

    const q1Card = screen.getByTestId("queue-task-q_1");
    vi.spyOn(q1Card, "getBoundingClientRect").mockReturnValue({
      top: 100,
      bottom: 180,
      left: 0,
      right: 360,
      width: 360,
      height: 80,
      x: 0,
      y: 100,
      toJSON: () => ({}),
    });
    onReorderPending.mockClear();
    fireEvent.dragOver(q1Card, { dataTransfer: dt, clientY: 110 });
    fireEvent.drop(q1Card, { dataTransfer: dt });
    expect(onReorderPending).toHaveBeenCalledTimes(1);
    expect(onReorderPending).toHaveBeenLastCalledWith(["q_2", "q_1"]);

    // Cancel running task, restore params, view output, cancel all, clear history
    const runCard = screen.getByTestId("queue-task-run_1");
    fireEvent.click(within(runCard).getByLabelText("Cancel task"));
    expect(onCancelTask).toHaveBeenCalledWith("run_1");

    const doneCard = screen.getByTestId("queue-task-done_1");
    fireEvent.click(within(doneCard).getByLabelText("Restore parameters"));
    expect(onRestoreParams).toHaveBeenCalledWith("done_1");
    fireEvent.click(within(doneCard).getByLabelText("View output"));
    expect(onViewOutput).toHaveBeenCalledWith("alpine_01.png");

    fireEvent.click(screen.getByText("Cancel All"));
    expect(onCancelAll).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByText("Clear History"));
    expect(onClearHistory).toHaveBeenCalledTimes(1);
  });

  it("HeaderBar switches locale between en and zh-CN and cycles theme", () => {
    wrap(
      <HeaderBar
        serverInfo={{
          status: "ok",
          device: 0,
          recipe: CUSTOM_RECIPE.id,
          residency: "dit_resident",
          startup_load_ms: 1200,
          loading_recipe: null,
          busy: false,
          active_requests: 0,
          models_dir: "models",
          output_dir: "output",
          active_models: CUSTOM_RECIPE.active_models,
          pipeline: CUSTOM_RECIPE.pipeline,
          available_recipes: [CUSTOM_RECIPE],
        }}
        selectedRecipeId={CUSTOM_RECIPE.id}
        onOpenRecipeConfig={vi.fn()}
        isLoadingRecipe={false}
        composerOpen={true}
        onToggleComposer={vi.fn()}
        queueOpen={false}
        onToggleQueue={vi.fn()}
        runningCount={1}
        queuedCount={2}
        primaryProgress={0.5}
        workflowOpen={false}
        onToggleWorkflow={vi.fn()}
        onImportRequestJson={vi.fn()}
        onExportRequestJson={vi.fn()}
        backendUrl=""
        onChangeBackendUrl={vi.fn()}
        connectionState="online"
        connectionError={null}
        onReconnect={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByText("Pipeline")).toBeInTheDocument();
    expect(screen.getByText("Queue")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Language"));
    expect(screen.getByText("管线")).toBeInTheDocument();
    expect(screen.getByText("队列")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("外观主题"));
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
  });

  it("Lightbox displays localized inspector, toggles with I, copies JSON, reuses, and guards delete", async () => {
    const item: OutputItem = {
      filename: "krea2_t2i_test.png",
      url: "/v1/outputs/krea2_t2i_test.png",
      mime_type: "image/png",
      size_bytes: 2 * 1024 * 1024,
      width: 3840,
      height: 2160,
      modified_ms: Date.now(),
      meta: {
        recipe: "krea2/t2i",
        residency: "dit_resident",
        models: {
          dit: "diffusion_models/krea2_turbo_nvfp4.safetensors",
          loras: [{ path: "loras/style.safetensors", strength: 0.4 }],
        },
        params: {
          prompt: "Alpine observatory at sunset",
          negative_prompt: "watermark",
          steps: 8,
          seed: 234882,
          cfg_scale: 1.0,
        },
        timings: {
          denoise_ms: 80980,
          total_ms: 84700,
        },
      },
    };

    const onReuseParams = vi.fn();
    const onCopyText = vi.fn();
    const onDelete = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    wrap(
      <Lightbox
        baseUrl=""
        items={[item]}
        current={item}
        onSelect={vi.fn()}
        onClose={onClose}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={onDelete}
        onReuseParams={onReuseParams}
        onCopyText={onCopyText}
      />,
      "zh-CN",
    );

    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "open");
    expect(screen.getByText("Alpine observatory at sunset")).toBeInTheDocument();
    expect(screen.getByText("234882")).toBeInTheDocument();
    expect(screen.getByText("style.safetensors")).toBeInTheDocument();
    expect(screen.getByText("84.70 s")).toBeInTheDocument();

    fireEvent.click(screen.getByText("复制 Request JSON"));
    expect(onCopyText).toHaveBeenCalledWith(
      "Request JSON",
      expect.stringContaining('"recipe": "krea2/t2i"'),
    );

    fireEvent.keyDown(window, { key: "i" });
    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "closed");
    expect(screen.getByLabelText("信息")).toHaveAttribute("aria-hidden", "true");
    fireEvent.keyDown(window, { key: "i" });
    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "open");
    expect(screen.getByLabelText("信息")).toHaveAttribute("aria-hidden", "false");

    fireEvent.click(screen.getByText("复用参数"));
    expect(onReuseParams).toHaveBeenCalledWith(item);
    expect(onClose).toHaveBeenCalled();

    fireEvent.click(screen.getByText("删除"));
    expect(onDelete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("确认删除?"));
    await waitFor(() => expect(onDelete).toHaveBeenCalledWith(item));
  });

  it("Lightbox computes exact FLIP transform from actual baseRect and resets zoom on reopen", () => {
    // 1. Exact center & scale mapping even when baseRect is oversized / off-center (e.g. 4K zoomed)
    const transform = computeFlipTransformFromRects(
      { left: -400, top: -300, width: 3840, height: 2160 },
      { left: 420, top: 180, width: 960, height: 540 },
    );
    // base center = (-400 + 1920, -300 + 1080) = (1520, 780)
    // anchor center = (420 + 480, 180 + 270) = (900, 450)
    // dx = -620, dy = -330, scale = 960 / 3840 = 0.25
    expect(transform).toBe("translate3d(-620.00px, -330.00px, 0) scale(0.25000)");

    // 2. Zooming in, closing, and reopening the same image always resets back to Fit mode
    vi.useFakeTimers();
    try {
      const item: OutputItem = {
        filename: "fit_reset.png",
        url: "/v1/outputs/fit_reset.png",
        mime_type: "image/png",
        size_bytes: 1024,
        width: 2048,
        height: 2048,
        modified_ms: Date.now(),
        meta: null,
      };
      const { rerender } = wrap(
        <Lightbox
          open={true}
          baseUrl=""
          items={[item]}
          current={item}
          onSelect={vi.fn()}
          onClose={vi.fn()}
          onCopy={vi.fn()}
          onSaveAs={vi.fn()}
          onDelete={vi.fn().mockResolvedValue(undefined)}
          onReuseParams={vi.fn()}
          onCopyText={vi.fn()}
        />,
        "en",
      );

      fireEvent.click(screen.getByText("1:1"));
      expect(screen.getByText("100%")).toBeInTheDocument();

      // Zooming in/out from Fit uses actual fit scale instead of jumping through 100%
      fireEvent.click(screen.getByText("Fit"));
      const lbImg = screen.getByAltText("fit_reset.png") as HTMLImageElement;
      vi.spyOn(lbImg, "getBoundingClientRect").mockReturnValue({
        left: 200,
        top: 100,
        right: 712,
        bottom: 612,
        width: 512,
        height: 512,
        x: 200,
        y: 100,
        toJSON: () => ({}),
      });
      Object.defineProperty(lbImg, "offsetWidth", { value: 2048, configurable: true });
      fireEvent.click(screen.getByLabelText("Zoom in (+)"));
      // Fit width 512 / natural 2048 = 0.25 -> 0.25 * 1.25 = 31% (NOT 125%!)
      expect(screen.getByText("31%")).toBeInTheDocument();
      expect(lbImg.style.transform).toContain("scale(0.3125)");

      // Return to Fit and zoom out -> 0.25 * 0.8 = 20%
      fireEvent.click(screen.getByText("Fit"));
      fireEvent.click(screen.getByLabelText("Zoom out (-)"));
      expect(screen.getByText("20%")).toBeInTheDocument();
      expect(lbImg.style.transform).toContain("scale(0.2)");

      // Close and wait for unmount
      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Lightbox
              open={false}
              baseUrl=""
              items={[item]}
              current={item}
              onSelect={vi.fn()}
              onClose={vi.fn()}
              onCopy={vi.fn()}
              onSaveAs={vi.fn()}
              onDelete={vi.fn().mockResolvedValue(undefined)}
              onReuseParams={vi.fn()}
              onCopyText={vi.fn()}
            />
          </I18nProvider>
        </ThemeProvider>,
      );
      act(() => {
        vi.advanceTimersByTime(400);
      });

      // Reopen same item -> must be back in Fit mode, not stuck at 100%
      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Lightbox
              open={true}
              baseUrl=""
              items={[item]}
              current={item}
              onSelect={vi.fn()}
              onClose={vi.fn()}
              onCopy={vi.fn()}
              onSaveAs={vi.fn()}
              onDelete={vi.fn().mockResolvedValue(undefined)}
              onReuseParams={vi.fn()}
              onCopyText={vi.fn()}
            />
          </I18nProvider>
        </ThemeProvider>,
      );
      expect(screen.queryByText("100%")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("Lightbox prev/next buttons work in zoomed (non-fit) mode and WAAPI drives open/close FLIP", () => {
    const item1: OutputItem = {
      filename: "first.png",
      url: "/v1/outputs/first.png",
      mime_type: "image/png",
      size_bytes: 1024,
      width: 2048,
      height: 2048,
      modified_ms: Date.now(),
      meta: null,
    };
    const item2: OutputItem = {
      ...item1,
      filename: "second.png",
      url: "/v1/outputs/second.png",
    };

    const onSelect = vi.fn();
    const animateCalls: Keyframe[][] = [];
    const origAnimate = HTMLElement.prototype.animate;
    HTMLElement.prototype.animate = vi.fn(function (keyframes: Keyframe[] | PropertyIndexedKeyframes | null) {
      if (Array.isArray(keyframes)) animateCalls.push(keyframes);
      return {
        cancel: vi.fn(),
        onfinish: null,
        oncancel: null,
      } as unknown as Animation;
    }) as typeof HTMLElement.prototype.animate;

    try {
      const { rerender } = wrap(
        <Lightbox
          open={true}
          baseUrl=""
          items={[item1, item2]}
          current={item1}
          getAnchorRect={() =>
            ({
              left: 300,
              top: 120,
              right: 700,
              bottom: 520,
              width: 400,
              height: 400,
              x: 300,
              y: 120,
              toJSON: () => ({}),
            }) as DOMRect
          }
          onSelect={onSelect}
          onClose={vi.fn()}
          onCopy={vi.fn()}
          onSaveAs={vi.fn()}
          onDelete={vi.fn().mockResolvedValue(undefined)}
          onReuseParams={vi.fn()}
          onCopyText={vi.fn()}
        />,
        "en",
      );

      // Open FLIP ran via WAAPI
      expect(animateCalls.length).toBeGreaterThanOrEqual(1);

      // Enter 1:1 (non-fit) zoomed mode
      fireEvent.click(screen.getByText("1:1"));
      expect(screen.getByText("100%")).toBeInTheDocument();

      // Clicking Next while zoomed MUST NOT be swallowed by viewport pointer capture
      const nextBtn = screen.getByLabelText("Next (Right)");
      const lbImg = screen.getByAltText("first.png");
      const viewportEl = lbImg.closest("[class*='viewport']") as HTMLDivElement;
      const captureSpy = vi.fn();
      viewportEl.setPointerCapture = captureSpy;
      fireEvent.pointerDown(nextBtn, { button: 0, pointerId: 1 });
      fireEvent.pointerUp(nextBtn, { button: 0, pointerId: 1 });
      fireEvent.click(nextBtn);
      expect(captureSpy).not.toHaveBeenCalled();
      expect(onSelect).toHaveBeenCalledWith(item2);
      // Switching images immediately resets back to Fit mode
      expect(screen.queryByText("100%")).toBeNull();

      // Double-clicking blank area does NOT zoom; double-clicking image toggles 1:1
      fireEvent.doubleClick(viewportEl);
      expect(screen.queryByText("100%")).toBeNull();
      fireEvent.doubleClick(lbImg);
      expect(screen.getByText("100%")).toBeInTheDocument();

      // Dragging only starts when pointerDown is on the image itself, not on blank space
      fireEvent(viewportEl, new MouseEvent("pointerdown", { bubbles: true, button: 0 }));
      expect(captureSpy).not.toHaveBeenCalled();
      fireEvent(lbImg, new MouseEvent("pointerdown", { bubbles: true, button: 0 }));
      expect(captureSpy).toHaveBeenCalledTimes(1);
      fireEvent(viewportEl, new MouseEvent("pointerup", { bubbles: true, button: 0 }));

      // Clicking inside the image does NOT close, while clicking blank area closes
      const onCloseSpy = vi.fn();
      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Lightbox
              open={true}
              baseUrl=""
              items={[item1, item2]}
              current={item1}
              onSelect={onSelect}
              onClose={onCloseSpy}
              onCopy={vi.fn()}
              onSaveAs={vi.fn()}
              onDelete={vi.fn().mockResolvedValue(undefined)}
              onReuseParams={vi.fn()}
              onCopyText={vi.fn()}
            />
          </I18nProvider>
        </ThemeProvider>,
      );
      fireEvent.pointerDown(screen.getByAltText("first.png"), { button: 0 });
      fireEvent.click(screen.getByAltText("first.png"));
      expect(onCloseSpy).not.toHaveBeenCalled();
      fireEvent.pointerDown(viewportEl, { button: 0 });
      fireEvent.click(viewportEl);
      expect(onCloseSpy).toHaveBeenCalledTimes(1);

      // Close runs reverse FLIP via WAAPI
      const beforeClose = animateCalls.length;
      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Lightbox
              open={false}
              baseUrl=""
              items={[item1, item2]}
              current={item1}
              onSelect={onSelect}
              onClose={vi.fn()}
              onCopy={vi.fn()}
              onSaveAs={vi.fn()}
              onDelete={vi.fn().mockResolvedValue(undefined)}
              onReuseParams={vi.fn()}
              onCopyText={vi.fn()}
            />
          </I18nProvider>
        </ThemeProvider>,
      );
      expect(animateCalls.length).toBeGreaterThan(beforeClose);
    } finally {
      HTMLElement.prototype.animate = origAnimate;
    }
  });

  it("Button uses custom Tooltip instead of native title attribute and hides on click", () => {
    vi.useFakeTimers();
    try {
      wrap(<Button title="Custom hint">Action</Button>, "en");
      const btn = screen.getByText("Action").closest("button")!;
      // Native browser title attribute must NOT be emitted
      expect(btn.getAttribute("title")).toBeNull();

      fireEvent.mouseEnter(btn);
      act(() => {
        vi.advanceTimersByTime(300);
      });
      expect(screen.getByRole("tooltip")).toHaveTextContent("Custom hint");

      // Clicking dismisses the tooltip immediately
      fireEvent.pointerDown(btn);
      expect(screen.getByRole("tooltip")).toHaveAttribute("data-state", "closed");
      act(() => {
        vi.advanceTimersByTime(200);
      });
      expect(screen.queryByRole("tooltip")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("ScrollArea renders zero-footprint overlay scrollbar, supports thumb drag, wheel-to-horizontal, and auto-hides", () => {
    vi.useFakeTimers();
    try {
      let vpEl: HTMLDivElement | null = null;
      const { container } = wrap(
        <ScrollArea
          autoHideDelay={400}
          viewportRef={(el) => {
            vpEl = el;
          }}
        >
          <div style={{ height: 1000 }}>Tall content</div>
        </ScrollArea>,
        "en",
      );

      expect(vpEl).not.toBeNull();
      // Initially zero overflow in jsdom -> no track rendered
      expect(container.querySelector('[data-scrollbar="vertical"]')).toBeNull();

      // Simulate overflow geometry
      Object.defineProperty(vpEl!, "clientHeight", { value: 200, configurable: true });
      Object.defineProperty(vpEl!, "scrollHeight", { value: 1000, configurable: true });
      vpEl!.scrollTop = 100;

      fireEvent.scroll(vpEl!);
      const track = container.querySelector('[data-scrollbar="vertical"]') as HTMLElement;
      const thumb = container.querySelector('[data-scrollbar-thumb="vertical"]') as HTMLElement;
      expect(track).not.toBeNull();
      expect(track.getAttribute("data-visible")).toBe("true");

      // Hovering track pauses auto-hide
      fireEvent.mouseEnter(track);
      act(() => {
        vi.advanceTimersByTime(600);
      });
      expect(track.getAttribute("data-visible")).toBe("true");

      // Dragging thumb updates scrollTop
      Object.defineProperty(track, "clientHeight", { value: 194, configurable: true });
      fireEvent.mouseDown(thumb, { button: 0, clientY: 20 });
      fireEvent.mouseMove(window, { clientY: 120 });
      fireEvent.mouseUp(window);
      expect(vpEl!.scrollTop).toBeGreaterThan(100);

      // Leaving track resumes auto-hide
      fireEvent.mouseLeave(track);
      act(() => {
        vi.advanceTimersByTime(450);
      });
      expect(track.getAttribute("data-visible")).toBe("false");

      // Horizontal wheel translation
      let hVp: HTMLDivElement | null = null;
      wrap(
        <ScrollArea
          orientation="horizontal"
          viewportRef={(el) => {
            hVp = el;
          }}
        >
          <div>Wide strip</div>
        </ScrollArea>,
        "en",
      );
      Object.defineProperty(hVp!, "clientWidth", { value: 300, configurable: true });
      Object.defineProperty(hVp!, "scrollWidth", { value: 900, configurable: true });
      hVp!.scrollLeft = 0;
      fireEvent.wheel(hVp!, { deltaY: 80, deltaX: 0 });
      expect(hVp!.scrollLeft).toBe(80);
    } finally {
      vi.useRealTimers();
    }
  });

  it("Dialog animates out symmetrically before unmounting, and DropdownMenu matches trigger direction", () => {
    vi.useFakeTimers();
    try {
      const { rerender } = wrap(
        <Dialog open={true} title="Test Modal" onClose={vi.fn()}>
          <div>Body</div>
        </Dialog>,
        "en",
      );

      expect(screen.getByRole("dialog")).toHaveAttribute("data-state", "open");

      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Dialog open={false} title="Test Modal" onClose={vi.fn()}>
              <div>Body</div>
            </Dialog>
          </I18nProvider>
        </ThemeProvider>,
      );

      // Still mounted during exit animation with data-state="closed"
      expect(screen.getByRole("dialog")).toHaveAttribute("data-state", "closed");
      act(() => {
        vi.advanceTimersByTime(340);
      });
      expect(screen.queryByRole("dialog")).toBeNull();

      // DropdownMenu opens downward ("bottom") when below trigger and animates out on close
      wrap(
        <DropdownMenu
          entries={[{ kind: "item", id: "a", label: "Item A", onSelect: vi.fn() }]}
          trigger={({ onClick }) => (
            <button type="button" onClick={onClick}>
              Open Menu
            </button>
          )}
        />,
        "en",
      );

      fireEvent.click(screen.getByText("Open Menu"));
      const menu = screen.getByRole("menu");
      expect(menu).toHaveAttribute("data-side", "bottom");
      expect(menu).toHaveAttribute("data-state", "open");

      fireEvent.click(screen.getByText("Item A"));
      expect(screen.getByRole("menu")).toHaveAttribute("data-state", "closed");
      act(() => {
        vi.advanceTimersByTime(240);
      });
      expect(screen.queryByRole("menu")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("GalleryStrip virtualizes large history, uses thumb_url, and triggers gallery expansion from its header button", () => {
    expect(computeVisibleThumbRange(0, 680, 200)).toEqual({ start: 0, end: 14 });
    expect(computeVisibleThumbRange(3400, 680, 200)).toEqual({ start: 45, end: 64 });

    const items: OutputItem[] = Array.from({ length: 120 }, (_, i) => ({
      filename: `img_${String(i).padStart(3, "0")}.png`,
      url: `/v1/outputs/img_${String(i).padStart(3, "0")}.png`,
      thumb_url: `/v1/outputs/img_${String(i).padStart(3, "0")}.png?thumb=160&v=${1000 + i}`,
      mime_type: "image/png",
      size_bytes: 12_000_000,
      width: 3840,
      height: 2160,
      modified_ms: 1000 + i,
      meta: null,
    }));

    const onSelect = vi.fn();
    const onExpandGallery = vi.fn();
    const { container } = wrap(
      <GalleryStrip
        baseUrl=""
        items={items}
        selected={items[0]}
        onSelect={onSelect}
        onRefresh={vi.fn()}
        onExpandGallery={onExpandGallery}
      />,
      "en",
    );

    // Virtualized: renders only a small slice of the 120 items
    const initialImgs = Array.from(container.querySelectorAll("img"));
    expect(initialImgs.length).toBeGreaterThan(0);
    expect(initialImgs.length).toBeLessThan(30);
    // Uses lightweight thumbnail URL instead of full-resolution URL
    expect(initialImgs[0].getAttribute("src")).toBe(
      "/v1/outputs/img_000.png?thumb=160&v=1000",
    );

    // Scrolling shifts the rendered window instead of mounting all 120 images
    const vp = initialImgs[0].closest("[class*='viewport']") as HTMLDivElement;
    Object.defineProperty(vp, "clientWidth", { value: 680, configurable: true });
    Object.defineProperty(vp, "scrollWidth", { value: 120 * 68 + 28, configurable: true });
    vp.scrollLeft = 68 * 50;
    fireEvent.scroll(vp);

    const scrolledImgs = Array.from(container.querySelectorAll("img"));
    expect(scrolledImgs.length).toBeLessThan(30);
    expect(scrolledImgs.some((img) => img.alt === "img_050.png")).toBe(true);
    expect(scrolledImgs.some((img) => img.alt === "img_000.png")).toBe(false);

    // Clicking the Gallery header button opens the expanded gallery directly
    const expandBtn = screen.getByRole("button", { name: /Gallery/i });
    fireEvent.click(expandBtn);
    expect(onExpandGallery).toHaveBeenCalledTimes(1);
  });

  it("Batch grouping renders batch cards in History, right-side BatchRail switching, batch-first Lightbox nav, and Composer batch controls", async () => {
    const mkItem = (
      filename: string,
      modified_ms: number,
      batch?: { id: string; index: number; size: number },
    ): OutputItem => ({
      filename,
      url: `/v1/outputs/${filename}`,
      thumb_url: `/v1/outputs/${filename}?thumb=160&v=${modified_ms}`,
      mime_type: "image/png",
      size_bytes: 1024,
      width: 1024,
      height: 1024,
      modified_ms,
      meta: batch ? { batch, params: { prompt: "batch prompt", seed: 100 + batch.index } } : null,
    });

    // Backend returns newest-first; batch A has 3 items (stored out-of-order by mtime), B is single, C has 2 items
    const a2 = mkItem("a_2.png", 5003, { id: "batchA", index: 2, size: 3 });
    const a0 = mkItem("a_0.png", 5001, { id: "batchA", index: 0, size: 3 });
    const a1 = mkItem("a_1.png", 5002, { id: "batchA", index: 1, size: 3 });
    const singleB = mkItem("b_single.png", 4000);
    const c1 = mkItem("c_1.png", 3002, { id: "batchC", index: 1, size: 2 });
    const c0 = mkItem("c_0.png", 3001, { id: "batchC", index: 0, size: 2 });
    const rawItems = [a2, a1, a0, singleB, c1, c0];

    const groups = groupOutputsIntoBatches(rawItems);
    expect(groups).toHaveLength(3);
    expect(groups[0].isBatch).toBe(true);
    expect(groups[0].items.map((x) => x.filename)).toEqual(["a_0.png", "a_1.png", "a_2.png"]);
    expect(groups[1].isBatch).toBe(false);
    expect(groups[2].items.map((x) => x.filename)).toEqual(["c_0.png", "c_1.png"]);

    // Flattened Lightbox navigation order: batch A internal first -> single B -> batch C internal
    expect(flattenBatchNavOrder(groups).map((x) => x.filename)).toEqual([
      "a_0.png",
      "a_1.png",
      "a_2.png",
      "b_single.png",
      "c_0.png",
      "c_1.png",
    ]);

    // CanvasStage shows right-side BatchRail when viewing a batch, supports up/down switching & keyboard arrows
    const onSelect = vi.fn();
    const onDeleteBatch = vi.fn().mockResolvedValue(undefined);
    const { rerender } = wrap(
      <CanvasStage
        baseUrl=""
        items={rawItems}
        selected={a0}
        isGenerating={false}
        onSelect={onSelect}
        onRefresh={vi.fn()}
        onZoom={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onDeleteBatch={onDeleteBatch}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );

    const rail = screen.getByTestId("batch-rail");
    expect(rail).toHaveAttribute("data-hidden", "false");
    expect(rail.querySelectorAll("img")).toHaveLength(3);
    expect(rail).not.toHaveTextContent("1/3");

    // While Lightbox is open/animating (hideImage=true), BatchRail fades out so
    // the reverse-FLIP image never snaps from above the rail to below it.
    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <CanvasStage
            baseUrl=""
            items={rawItems}
            selected={a0}
            isGenerating={false}
            hideImage={true}
            onSelect={onSelect}
            onRefresh={vi.fn()}
            onZoom={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onDeleteBatch={onDeleteBatch}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );
    expect(screen.getByTestId("batch-rail")).toHaveAttribute("data-hidden", "true");
    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <CanvasStage
            baseUrl=""
            items={rawItems}
            selected={a0}
            isGenerating={false}
            hideImage={false}
            onSelect={onSelect}
            onRefresh={vi.fn()}
            onZoom={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onDeleteBatch={onDeleteBatch}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );
    expect(screen.getByTestId("batch-rail")).toHaveAttribute("data-hidden", "false");
    // Top info pill still shows batch position 1/3, and History strip header shows 3 groups (6 total images)
    expect(screen.getByText(/1\/3/)).toBeInTheDocument();
    expect(screen.getByText("3 (6)")).toBeInTheDocument();

    // Click Down button -> switches to a_1.png
    fireEvent.click(screen.getByLabelText("Next in batch (↓)"));
    expect(onSelect).toHaveBeenCalledWith(a1);

    // ArrowDown keyboard shortcut also steps inside batch
    onSelect.mockClear();
    fireEvent.keyDown(window, { key: "ArrowDown" });
    expect(onSelect).toHaveBeenCalledWith(a1);

    // Overflow menu exposes "Delete batch (3)" with 2-step confirm
    fireEvent.click(screen.getByLabelText("More actions"));
    fireEvent.click(screen.getByText("Delete batch (3)"));
    expect(onDeleteBatch).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Confirm delete 3?"));
    await waitFor(() => expect(onDeleteBatch).toHaveBeenCalledWith([a0, a1, a2]));

    // Selecting standalone image hides BatchRail
    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <CanvasStage
            baseUrl=""
            items={rawItems}
            selected={singleB}
            isGenerating={false}
            onSelect={onSelect}
            onRefresh={vi.fn()}
            onZoom={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onDeleteBatch={onDeleteBatch}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );
    expect(screen.queryByTestId("batch-rail")).toBeNull();

    // Lightbox left/right navigates inside batch first, then crosses to adjacent single/batch
    const lbSelect = vi.fn();
    const lbRender = wrap(
      <Lightbox
        open={true}
        baseUrl=""
        items={rawItems}
        current={a1}
        onSelect={lbSelect}
        onClose={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );
    expect(screen.getByText("Batch 2/3 · 2 / 6")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(lbSelect).toHaveBeenLastCalledWith(a2);

    // At end of batch A (a2), ArrowRight crosses into singleB
    lbRender.rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <Lightbox
            open={true}
            baseUrl=""
            items={rawItems}
            current={a2}
            onSelect={lbSelect}
            onClose={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );
    fireEvent.keyDown(window, { key: "ArrowRight" });
    expect(lbSelect).toHaveBeenLastCalledWith(singleB);

    // ComposerPanel renders batch count & batch size controls with total image badge
    const onBatchCount = vi.fn();
    const onBatchSize = vi.fn();
    wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={vi.fn()}
        isLoaded={true}
        isLoadingRecipe={false}
        runningCount={0}
        queuedCount={0}
        canGenerate={true}
        batchCount={2}
        batchSize={3}
        onChangeBatchCount={onBatchCount}
        onChangeBatchSize={onBatchSize}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onSubmitTask={vi.fn()}
        onOpenQueue={vi.fn()}
        onOpenRecipeConfig={vi.fn()}
      />,
      "en",
    );
    expect(screen.getByLabelText("Batches")).toHaveValue(2);
    expect(screen.getByLabelText("Batch size")).toHaveValue(3);
    expect(screen.getByText("Submit Batch (6)")).toBeInTheDocument();
  });

  it("buildReusePlan populates recipe models/residency/params and flags modal load when unloaded or mismatched", () => {
    const OTHER_RECIPE: RecipeEntry = {
      ...CUSTOM_RECIPE,
      id: "other/t2i",
      default_load: {
        recipe: "other/t2i",
        residency: "stage_partitioned",
        models: { dit: "diffusion_models/default.safetensors", loras: [] },
      },
      default_params: { prompt: "", steps: 8, width: 1024, height: 1024 },
    };
    const recipes = [CUSTOM_RECIPE, OTHER_RECIPE];
    const imageMeta = {
      recipe: "other/t2i",
      residency: "dit_resident",
      models: {
        dit: "diffusion_models/from_image.safetensors",
        loras: [{ path: "loras/snow_lora.safetensors", strength: 0.75 }],
      },
      params: { prompt: "reused sunset", steps: 16, width: 1280, height: 768, seed: 777 },
    };

    const planUnloaded = buildReusePlan(imageMeta, recipes, CUSTOM_RECIPE.id, null, {});
    expect(planUnloaded).not.toBeNull();
    expect(planUnloaded!.needsRecipeLoad).toBe(true);
    expect(planUnloaded!.recipe.id).toBe("other/t2i");
    expect(planUnloaded!.loadDraft.residency).toBe("dit_resident");
    expect(planUnloaded!.loadDraft.models).toEqual({
      dit: "diffusion_models/from_image.safetensors",
      loras: [{ path: "loras/snow_lora.safetensors", strength: 0.75 }],
    });
    expect(planUnloaded!.params).toMatchObject({
      prompt: "reused sunset",
      steps: 16,
      width: 1280,
      height: 768,
      seed: 777,
    });

    const planMismatch = buildReusePlan(
      imageMeta,
      recipes,
      CUSTOM_RECIPE.id,
      CUSTOM_RECIPE.id,
      {},
    );
    expect(planMismatch!.needsRecipeLoad).toBe(true);

    const planMatched = buildReusePlan(imageMeta, recipes, "other/t2i", "other/t2i", {});
    expect(planMatched!.needsRecipeLoad).toBe(false);
  });

  it("CanvasStage & Lightbox support single-image rating/favorite and expanded GalleryGrid batch actions", async () => {
    const items: OutputItem[] = [
      {
        filename: "sunset.png",
        url: "/v1/outputs/sunset.png",
        thumb_url: "/v1/outputs/sunset.png?thumb=160&v=2000",
        mime_type: "image/png",
        size_bytes: 2048,
        width: 1024,
        height: 1024,
        modified_ms: 2000,
        favorite: true,
        rating: 4,
        meta: {
          recipe: "krea2/t2i",
          residency: "dit_resident",
          models: {
            dit: "diffusion_models/krea2_turbo.safetensors",
            loras: [{ path: "loras/detail.safetensors", strength: 0.6 }],
          },
          params: {
            prompt: "sunset ocean secret prompt",
            negative_prompt: "blurry",
            steps: 8,
            seed: 424242,
          },
          timings: { total_ms: 1520, denoise_ms: 1100 },
        },
      },
      {
        filename: "forest.png",
        url: "/v1/outputs/forest.png",
        thumb_url: "/v1/outputs/forest.png?thumb=160&v=1000",
        mime_type: "image/png",
        size_bytes: 2048,
        width: 2048,
        height: 1024,
        modified_ms: 1000,
        favorite: false,
        rating: 2,
        meta: { recipe: "flux3_klein/t2i", params: { prompt: "misty forest" } },
      },
    ];

    const onUpdateMeta = vi.fn().mockResolvedValue(undefined);
    const onUpdateMetaBatch = vi.fn().mockResolvedValue(undefined);
    const onDeleteBatch = vi.fn().mockResolvedValue(undefined);
    const onSetGalleryExpanded = vi.fn();

    const { rerender } = wrap(
      <CanvasStage
        baseUrl=""
        items={items}
        selected={items[0]}
        isGenerating={false}
        galleryExpanded={false}
        onSetGalleryExpanded={onSetGalleryExpanded}
        onSelect={vi.fn()}
        onRefresh={vi.fn()}
        onZoom={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onDeleteBatch={onDeleteBatch}
        onUpdateOutputMeta={onUpdateMeta}
        onUpdateOutputsMetaBatch={onUpdateMetaBatch}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );

    // Top filename pill shows only filename (and batch index if in batch), NOT resolution/timing
    const infoPill = screen.getByTestId("stage-info-pill");
    expect(infoPill).toHaveTextContent("sunset.png");
    expect(infoPill).not.toHaveTextContent("1024×1024");
    expect(infoPill).not.toHaveTextContent("1.52 s");

    // Clicking filename pill opens popover reusing Inspector content (including prompts & params)
    fireEvent.click(infoPill);
    expect(infoPill).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("krea2/t2i")).toBeInTheDocument();
    expect(screen.getByText("1024 × 1024")).toBeInTheDocument();
    expect(screen.getByText("424242")).toBeInTheDocument();
    expect(screen.getByText("detail.safetensors")).toBeInTheDocument();
    expect(screen.getByText("1.52 s")).toBeInTheDocument();
    expect(screen.getByText("sunset ocean secret prompt")).toBeInTheDocument();
    expect(screen.getByText("blurry")).toBeInTheDocument();
    fireEvent.click(infoPill);
    expect(infoPill).toHaveAttribute("aria-expanded", "false");

    // Preview bar shows rating & favorite controls and fires update callback
    fireEvent.click(screen.getByLabelText("Rate 5 out of 5"));
    expect(onUpdateMeta).toHaveBeenCalledWith("sunset.png", { rating: 5 });

    fireEvent.click(screen.getByLabelText("Remove from favorites"));
    expect(onUpdateMeta).toHaveBeenCalledWith("sunset.png", { favorite: false });

    // Clicking expand gallery header button notifies parent
    fireEvent.click(screen.getByTestId("expand-gallery-btn"));
    expect(onSetGalleryExpanded).toHaveBeenCalledWith(true);

    // Expanded GalleryGrid renders matrix cards, supports multi-select batch favorite & delete
    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <CanvasStage
            baseUrl=""
            items={items}
            selected={items[0]}
            isGenerating={false}
            galleryExpanded={true}
            onSetGalleryExpanded={onSetGalleryExpanded}
            onSelect={vi.fn()}
            onRefresh={vi.fn()}
            onZoom={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onDeleteBatch={onDeleteBatch}
            onUpdateOutputMeta={onUpdateMeta}
            onUpdateOutputsMetaBatch={onUpdateMetaBatch}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );

    expect(screen.getByTestId("gallery-sheet")).toHaveAttribute("data-state", "open");
    expect(screen.getByTestId("gallery-grid")).toBeInTheDocument();
    expect(screen.getAllByAltText("sunset.png").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByAltText("forest.png").length).toBeGreaterThanOrEqual(1);

    // Enter select mode, select all, batch favorite, and batch delete (2-step confirm)
    fireEvent.click(screen.getByText("Select"));
    fireEvent.click(screen.getByText("Select all"));
    expect(screen.getByText("2 selected")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Favorite"));
    await waitFor(() =>
      expect(onUpdateMetaBatch).toHaveBeenCalledWith(
        ["sunset.png", "forest.png"],
        { favorite: true },
      ),
    );

    fireEvent.click(screen.getByText("Delete (2)"));
    expect(onDeleteBatch).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Confirm delete 2?"));
    await waitFor(() => expect(onDeleteBatch).toHaveBeenCalledWith(items));

    // Closing expanded gallery animates out symmetrically before unmounting
    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <CanvasStage
            baseUrl=""
            items={items}
            selected={items[0]}
            isGenerating={false}
            galleryExpanded={false}
            onSetGalleryExpanded={onSetGalleryExpanded}
            onSelect={vi.fn()}
            onRefresh={vi.fn()}
            onZoom={vi.fn()}
            onCopy={vi.fn()}
            onSaveAs={vi.fn()}
            onDelete={vi.fn().mockResolvedValue(undefined)}
            onDeleteBatch={onDeleteBatch}
            onUpdateOutputMeta={onUpdateMeta}
            onUpdateOutputsMetaBatch={onUpdateMetaBatch}
            onReuseParams={vi.fn()}
            onCopyText={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );
    const closingSheet = screen.getByTestId("gallery-sheet");
    expect(closingSheet).toHaveAttribute("data-state", "closed");
    fireEvent.animationEnd(closingSheet);
    expect(screen.queryByTestId("gallery-sheet")).toBeNull();

    // Lightbox inspector also exposes rating & favorite controls
    onUpdateMeta.mockClear();
    wrap(
      <Lightbox
        open={true}
        baseUrl=""
        items={items}
        current={items[1]}
        onSelect={vi.fn()}
        onClose={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onUpdateOutputMeta={onUpdateMeta}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );

    const lbStars = screen.getAllByLabelText("Rate 3 out of 5");
    fireEvent.click(lbStars[lbStars.length - 1]);
    expect(onUpdateMeta).toHaveBeenCalledWith("forest.png", { rating: 3 });
  });

  it("GalleryGrid merges batches into stacked cards and expands/collapses them dynamically on click", () => {
    const batchItems: OutputItem[] = [
      {
        filename: "batch_0.png",
        url: "/v1/outputs/batch_0.png",
        thumb_url: "/v1/outputs/batch_0.png?thumb=160&v=3000",
        mime_type: "image/png",
        size_bytes: 1024,
        width: 1024,
        height: 1024,
        modified_ms: 3000,
        meta: {
          recipe: "krea2/t2i",
          batch: { id: "grp1", index: 0, size: 2 },
        },
      },
      {
        filename: "batch_1.png",
        url: "/v1/outputs/batch_1.png",
        thumb_url: "/v1/outputs/batch_1.png?thumb=160&v=3000",
        mime_type: "image/png",
        size_bytes: 1024,
        width: 1024,
        height: 1024,
        modified_ms: 3000,
        meta: {
          recipe: "krea2/t2i",
          batch: { id: "grp1", index: 1, size: 2 },
        },
      },
    ];

    const onSelect = vi.fn();
    const onSetGalleryExpanded = vi.fn();
    wrap(
      <CanvasStage
        baseUrl=""
        items={batchItems}
        selected={batchItems[0]}
        isGenerating={false}
        galleryExpanded={true}
        onSetGalleryExpanded={onSetGalleryExpanded}
        onSelect={onSelect}
        onRefresh={vi.fn()}
        onZoom={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onDeleteBatch={vi.fn().mockResolvedValue(undefined)}
        onUpdateOutputMeta={vi.fn().mockResolvedValue(undefined)}
        onUpdateOutputsMetaBatch={vi.fn().mockResolvedValue(undefined)}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );

    // Initially merged into a single batch stack card; batch_1 is hidden inside gallery-grid
    const grid = within(screen.getByTestId("gallery-grid"));
    const stackCard = grid.getByTestId("gallery-batch-card-grp1");
    expect(stackCard).toBeInTheDocument();
    expect(grid.queryByAltText("batch_1.png")).toBeNull();

    // Clicking the stack card dynamically expands it: original slot becomes a blurred
    // pseudo collapse card followed by each individual image card
    fireEvent.click(stackCard);
    expect(onSetGalleryExpanded).not.toHaveBeenCalled();
    expect(grid.queryByTestId("gallery-batch-card-grp1")).toBeNull();
    const collapseCard = grid.getByTestId("gallery-batch-collapse-grp1");
    expect(collapseCard).toBeInTheDocument();
    expect(grid.getByAltText("batch_0.png")).toBeInTheDocument();
    expect(grid.getByAltText("batch_1.png")).toBeInTheDocument();

    // Clicking a single expanded card opens Lightbox directly without closing gallery
    const onZoomItem = vi.fn();
    const galleryAnchorGetterRef: {
      current: ((filename: string) => import("../components/Lightbox").FlipRect | null) | null;
    } = { current: null };

    // Re-verify cover-crop FLIP computation for square gallery cards -> non-square lightbox
    const coverFlip = computeFlipStateFromRects(
      { left: 100, top: 100, width: 1280, height: 720 },
      { left: 40, top: 60, width: 200, height: 200, fit: "cover", borderRadius: 10 },
    );
    expect(coverFlip).not.toBeNull();
    expect(coverFlip!.transform).toContain("scale(0.27778)");
    expect(coverFlip!.clipPath).toContain("inset(0.000% 21.875% 0.000% 21.875%");
    expect(coverFlip!.fullClipPath).toBe("inset(0% 0% 0% 0% round 8px 8px 8px 8px)");

    const onSetExpanded2 = vi.fn();
    wrap(
      <CanvasStage
        baseUrl=""
        items={[batchItems[0]]}
        selected={batchItems[0]}
        isGenerating={false}
        galleryExpanded={true}
        galleryAnchorGetterRef={galleryAnchorGetterRef}
        onSetGalleryExpanded={onSetExpanded2}
        onSelect={vi.fn()}
        onRefresh={vi.fn()}
        onZoom={vi.fn()}
        onZoomItem={onZoomItem}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onDeleteBatch={vi.fn().mockResolvedValue(undefined)}
        onUpdateOutputMeta={vi.fn().mockResolvedValue(undefined)}
        onUpdateOutputsMetaBatch={vi.fn().mockResolvedValue(undefined)}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );
    const grids = screen.getAllByTestId("gallery-grid");
    const lastGrid = within(grids[grids.length - 1]);
    fireEvent.click(lastGrid.getByAltText("batch_0.png"));
    expect(onZoomItem).toHaveBeenCalledWith(batchItems[0]);
    expect(onSetExpanded2).not.toHaveBeenCalled();

    // Clicking the pseudo collapse card folds the batch back into the single stack card
    fireEvent.click(collapseCard);
    expect(grid.getByTestId("gallery-batch-card-grp1")).toBeInTheDocument();
    expect(grid.queryByTestId("gallery-batch-collapse-grp1")).toBeNull();
    expect(grid.queryByAltText("batch_1.png")).toBeNull();
  });

  it("GalleryGrid automatically scrolls to the currently selected image on open", () => {
    const items: OutputItem[] = Array.from({ length: 6 }, (_, i) => ({
      filename: `photo_${i}.png`,
      url: `/v1/outputs/photo_${i}.png`,
      mime_type: "image/png",
      size_bytes: 1024,
      width: 1024,
      height: 1024,
      modified_ms: 10_000 - i * 100,
      meta: null,
    }));

    const scrollIntoViewMock = vi.fn();
    const origScrollIntoView = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = scrollIntoViewMock;

    try {
      wrap(
        <CanvasStage
          baseUrl=""
          items={items}
          selected={items[4]}
          isGenerating={false}
          galleryExpanded={true}
          onSetGalleryExpanded={vi.fn()}
          onSelect={vi.fn()}
          onRefresh={vi.fn()}
          onZoom={vi.fn()}
          onCopy={vi.fn()}
          onSaveAs={vi.fn()}
          onDelete={vi.fn().mockResolvedValue(undefined)}
          onDeleteBatch={vi.fn().mockResolvedValue(undefined)}
          onUpdateOutputMeta={vi.fn().mockResolvedValue(undefined)}
          onUpdateOutputsMetaBatch={vi.fn().mockResolvedValue(undefined)}
          onReuseParams={vi.fn()}
          onCopyText={vi.fn()}
        />,
        "en",
      );

      expect(scrollIntoViewMock).toHaveBeenCalledTimes(1);
      expect(scrollIntoViewMock).toHaveBeenCalledWith({
        block: "center",
        inline: "nearest",
      });
    } finally {
      Element.prototype.scrollIntoView = origScrollIntoView;
    }
  });

  it("Video players use full-resolution poster_url (not square thumb_url) on main stage and lightbox", () => {
    const videoItem: OutputItem = {
      filename: "reimu_spring_daily_720p/final.mp4",
      url: "/v1/outputs/reimu_spring_daily_720p/final.mp4",
      thumb_url: "/v1/outputs/reimu_spring_daily_720p/final.mp4?thumb=160&v=5000",
      poster_url: "/v1/outputs/reimu_spring_daily_720p/final.mp4?poster=1&v=5000",
      mime_type: "video/mp4",
      size_bytes: 20_000_000,
      width: 1280,
      height: 720,
      duration_sec: 29.25,
      modified_ms: 5000,
      meta: null,
    };

    const { container } = wrap(
      <CanvasStage
        baseUrl=""
        items={[videoItem]}
        selected={videoItem}
        isGenerating={false}
        onSelect={vi.fn()}
        onRefresh={vi.fn()}
        onZoom={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );
    const stageVideo = container.querySelector("video");
    expect(stageVideo).not.toBeNull();
    expect(stageVideo?.getAttribute("poster")).toBe(
      "/v1/outputs/reimu_spring_daily_720p/final.mp4?poster=1&v=5000",
    );
    expect(stageVideo?.getAttribute("preload")).toBe("metadata");

    // Fallback when poster_url is omitted still uses ?poster=1 (never thumb_url)
    const legacyVideo: OutputItem = { ...videoItem, poster_url: undefined };
    wrap(
      <Lightbox
        open={true}
        baseUrl=""
        items={[legacyVideo]}
        current={legacyVideo}
        onSelect={vi.fn()}
        onClose={vi.fn()}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={vi.fn().mockResolvedValue(undefined)}
        onReuseParams={vi.fn()}
        onCopyText={vi.fn()}
      />,
      "en",
    );
    const videos = document.body.querySelectorAll("video");
    const lbVideo = videos[videos.length - 1];
    expect(lbVideo?.getAttribute("poster")).toBe(
      "/v1/outputs/reimu_spring_daily_720p/final.mp4?poster=1&v=5000",
    );
  });
});
