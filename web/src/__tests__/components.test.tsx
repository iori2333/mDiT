import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { OutputItem, RecipeEntry, ScannedModels } from "../api";
import { Lightbox } from "../components/Lightbox";
import { ParamPanel } from "../components/ParamPanel";
import { RecipeConfigModal } from "../components/RecipeConfigModal";

const CUSTOM_RECIPE: RecipeEntry = {
  id: "custom/i2i_demo",
  family: "custom",
  label: "Custom I2I Recipe",
  description: "Synthetic recipe verifying zero hardcoded fields",
  active: true,
  loaded: true,
  residency_options: ["dit_resident", "stage_partitioned"],
  model_schema: [
    { key: "dit", label: "主模型", kind: "model_file", category: "diffusion_models", required: true },
    { key: "loras", label: "LoRA 列表", kind: "lora_list", category: "loras", required: false },
  ],
  request_schema: [
    { key: "reference_images", label: "参考图像", group: "primary", widget: "image_list", default: [], required: true, min: 1, max: 4 },
    { key: "instruction", label: "编辑指令", group: "primary", widget: "textarea", default: "", required: true },
    { key: "denoise_strength", label: "重绘强度", group: "sampling", widget: "number", default: 0.65, min: 0, max: 1, step: 0.05 },
    { key: "seed", label: "随机种子", group: "sampling", widget: "seed", default: null },
    { key: "tiling_mode", label: "分块开关", group: "advanced", widget: "boolean", default: true },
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
  pipeline: null,
};

const SCANNED: ScannedModels = {
  models_dir: "models",
  categories: {
    diffusion_models: ["diffusion_models/custom.safetensors"],
    loras: ["loras/snow_lora.safetensors"],
  },
};

describe("Schema-driven UI components", () => {
  it("ParamPanel renders arbitrary recipe request_schema and cancel flow", () => {
    const onCancel = vi.fn();
    const onChangeParams = vi.fn();

    const { rerender } = render(
      <ParamPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={onChangeParams}
        isLoaded={true}
        isLoadingRecipe={false}
        isGenerating={false}
        isCancelling={false}
        canGenerate={true}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onGenerate={vi.fn()}
        onCancel={onCancel}
        onOpenRecipeConfig={vi.fn()}
        onImportRequestJson={vi.fn()}
        onExportRequestJson={vi.fn()}
      />,
    );

    // Custom schema fields rendered dynamically without any hardcoding
    expect(screen.getByLabelText("编辑指令")).toHaveValue("make it snow");
    expect(screen.getByLabelText("重绘强度")).toHaveValue(0.65);

    // Expand advanced group and verify custom boolean toggle
    fireEvent.click(screen.getByText(/高级参数/));
    expect(screen.getByText("分块开关")).toBeInTheDocument();

    // Switch to generating state and click cancel
    rerender(
      <ParamPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={onChangeParams}
        isLoaded={true}
        isLoadingRecipe={false}
        isGenerating={true}
        isCancelling={false}
        canGenerate={true}
        progress={{ stage: "denoise", step: 2, total_steps: 8, step_ms: 1200, progress: 0.3 }}
        activeStage="denoise"
        elapsedSec={3.4}
        onGenerate={vi.fn()}
        onCancel={onCancel}
        onOpenRecipeConfig={vi.fn()}
        onImportRequestJson={vi.fn()}
        onExportRequestJson={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByText("取消当前生成"));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("RecipeConfigModal handles JSON drop, validation errors, and LoRA editing", async () => {
    const onDropJsonFile = vi.fn().mockResolvedValue(undefined);
    const onLoad = vi.fn().mockResolvedValue(undefined);

    render(
      <RecipeConfigModal
        recipe={CUSTOM_RECIPE}
        scanned={SCANNED}
        initialLoad={CUSTOM_RECIPE.default_load}
        isLoading={false}
        isGenerating={false}
        importErrors={["params.height 必须为 16 的倍数"]}
        importSuccess={null}
        onClearImportFeedback={vi.fn()}
        onRefreshScan={vi.fn()}
        onLoad={onLoad}
        onUnload={vi.fn().mockResolvedValue(undefined)}
        onImportRequestJson={vi.fn()}
        onDropJsonFile={onDropJsonFile}
        onClose={vi.fn()}
      />,
    );

    // Validation error list is displayed prominently
    expect(screen.getByRole("alert")).toHaveTextContent("params.height 必须为 16 的倍数");

    // Drag and drop a JSON file onto the modal dialog
    const file = new File(['{"recipe":"custom/i2i_demo"}'], "req.json", {
      type: "application/json",
    });
    const dialog = screen.getByRole("dialog");
    fireEvent.drop(dialog, { dataTransfer: { files: [file] } });
    expect(onDropJsonFile).toHaveBeenCalledWith(file);

    // Add a LoRA and submit load
    fireEvent.click(screen.getByText("+ 添加 LoRA"));
    fireEvent.click(screen.getByText("重新加载 / 应用"));
    expect(onLoad).toHaveBeenCalledWith(
      expect.objectContaining({
        recipe: "custom/i2i_demo",
        models: expect.objectContaining({
          loras: [{ path: "loras/snow_lora.safetensors", strength: 0.5 }],
        }),
      }),
    );
  });

  it("Lightbox displays embedded metadata drawer, supports toggle, copy, reuse, and 2-click delete", async () => {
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
          loras: [{ path: "loras/wlop.safetensors", strength: 0.4 }],
        },
        params: {
          prompt: "夕阳下的高山天文台",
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

    render(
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
    );

    // Metadata side drawer is visible by default with prompt, params, models, LoRA, timings
    expect(screen.getByLabelText("图像生成元信息")).toBeInTheDocument();
    expect(screen.getByText("夕阳下的高山天文台")).toBeInTheDocument();
    expect(screen.getByText("234882")).toBeInTheDocument();
    expect(screen.getByText("wlop.safetensors")).toBeInTheDocument();
    expect(screen.getByText("84.70 s")).toBeInTheDocument();

    // Copy Request JSON
    fireEvent.click(screen.getByText("复制 Request JSON"));
    expect(onCopyText).toHaveBeenCalledWith("Request JSON", expect.stringContaining('"recipe": "krea2/t2i"'));

    // Toggle drawer closed via keyboard `I`
    fireEvent.keyDown(window, { key: "i" });
    expect(screen.queryByLabelText("图像生成元信息")).not.toBeInTheDocument();
    fireEvent.keyDown(window, { key: "i" });
    expect(screen.getByLabelText("图像生成元信息")).toBeInTheDocument();

    // Reuse params invokes callback and closes lightbox
    fireEvent.click(screen.getByText("复用参数"));
    expect(onReuseParams).toHaveBeenCalledWith(item);
    expect(onClose).toHaveBeenCalled();

    // Delete requires two clicks (confirmation guard)
    fireEvent.click(screen.getByText("删除"));
    expect(onDelete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("确认删除?"));
    await waitFor(() => expect(onDelete).toHaveBeenCalledWith(item));
  });
});
