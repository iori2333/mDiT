import { describe, expect, it } from "vitest";
import type { RecipeEntry, ScannedModels } from "../api";
import { validateRequestJsonText } from "../requestValidation";

const SAMPLE_RECIPES: RecipeEntry[] = [
  {
    id: "krea2/t2i",
    family: "krea2",
    label: "Krea 2 · Text-to-Image",
    description: "Test descriptor",
    active: false,
    loaded: false,
    residency_options: ["dit_resident", "all_resident", "stage_partitioned"],
    model_schema: [
      { key: "text_encoder", label: "TE", kind: "model_file", category: "text_encoders", required: true },
      { key: "dit", label: "DiT", kind: "model_file", category: "diffusion_models", required: true },
      { key: "vae", label: "VAE", kind: "model_file", category: "vae", required: true },
      { key: "loras", label: "LoRAs", kind: "lora_list", category: "loras", required: false },
    ],
    request_schema: [
      { key: "prompt", label: "Prompt", group: "primary", widget: "textarea", default: "", required: true },
      { key: "negative_prompt", label: "Neg", group: "primary", widget: "textarea", default: "", required: false },
      {
        key: "resolution",
        label: "Resolution",
        group: "primary",
        widget: "resolution",
        default: { width: 3840, height: 2160 },
        required: true,
        min: 256,
        max: 4096,
        step: 16,
        width_key: "width",
        height_key: "height",
      },
      { key: "steps", label: "Steps", group: "sampling", widget: "integer", default: 8, required: true, min: 1, max: 60 },
      { key: "cfg_scale", label: "CFG", group: "sampling", widget: "number", default: 1.0, min: 0.5, max: 15.0 },
      { key: "shift", label: "Shift", group: "sampling", widget: "number", default: 1.15, min: 0.1, max: 5.0 },
      { key: "seed", label: "Seed", group: "sampling", widget: "seed", default: null },
      {
        key: "image_format",
        label: "Format",
        group: "advanced",
        widget: "select",
        default: "png",
        options: [
          { value: "png", label: "PNG" },
          { value: "jpeg", label: "JPEG" },
          { value: "webp", label: "WebP" },
        ],
      },
      { key: "use_cuda_graph", label: "CUDA Graph", group: "advanced", widget: "boolean", default: true },
    ],
    default_load: {
      recipe: "krea2/t2i",
      residency: "dit_resident",
      models: {
        text_encoder: "text_encoders/te.safetensors",
        dit: "diffusion_models/dit.safetensors",
        vae: "vae/vae.safetensors",
        loras: [],
      },
    },
    default_params: {
      prompt: "",
      negative_prompt: "",
      width: 3840,
      height: 2160,
      steps: 8,
      cfg_scale: 1.0,
      shift: 1.15,
      seed: null,
      image_format: "png",
      use_cuda_graph: true,
    },
    residency: null,
    startup_load_ms: null,
    active_models: null,
    pipeline: null,
  },
];

const SCANNED: ScannedModels = {
  models_dir: "models",
  categories: {
    text_encoders: ["text_encoders/te.safetensors"],
    diffusion_models: ["diffusion_models/dit.safetensors"],
    vae: ["vae/vae.safetensors"],
    loras: ["loras/style_a.safetensors"],
  },
};

describe("validateRequestJsonText", () => {
  it("accepts a valid request JSON and normalizes fields", () => {
    const res = validateRequestJsonText(
      JSON.stringify({
        recipe: "krea2/t2i",
        residency: "dit_resident",
        models: {
          text_encoder: "text_encoders/te.safetensors",
          dit: "diffusion_models/dit.safetensors",
          vae: "vae/vae.safetensors",
          loras: [{ path: "loras\\style_a.safetensors", strength: 0.45 }],
        },
        params: {
          prompt: "alpine observatory",
          width: 1920,
          height: 1088,
          steps: 8,
          seed: 42,
          cfg_scale: 1.0,
          use_cuda_graph: true,
          image_format: "png",
        },
      }),
      SAMPLE_RECIPES,
      SCANNED,
    );
    expect(res.ok).toBe(true);
    expect(res.errors).toEqual([]);
    expect(res.recipe?.id).toBe("krea2/t2i");
    expect(res.loadPayload?.models.loras).toEqual([
      { path: "loras/style_a.safetensors", strength: 0.45 },
    ]);
    expect(res.params?.width).toBe(1920);
  });

  it("rejects empty text, syntax errors, and non-object roots", () => {
    expect(validateRequestJsonText("   ", SAMPLE_RECIPES, SCANNED).ok).toBe(false);
    const syn = validateRequestJsonText("{broken", SAMPLE_RECIPES, SCANNED);
    expect(syn.ok).toBe(false);
    expect(syn.errors[0]).toMatch(/JSON 语法/);

    const arr = validateRequestJsonText("[1,2,3]", SAMPLE_RECIPES, SCANNED);
    expect(arr.ok).toBe(false);
    expect(arr.errors[0]).toMatch(/根节点/);
  });

  it("detects legacy ComfyUI workflow JSON explicitly", () => {
    const res = validateRequestJsonText(
      JSON.stringify({ nodes: [{ id: 1, type: "KSampler" }], links: [] }),
      SAMPLE_RECIPES,
      SCANNED,
    );
    expect(res.ok).toBe(false);
    expect(res.errors[0]).toMatch(/ComfyUI/);
  });

  it("rejects unregistered recipe and collects all field errors", () => {
    const unknown = validateRequestJsonText(
      JSON.stringify({ recipe: "flux/unknown" }),
      SAMPLE_RECIPES,
      SCANNED,
    );
    expect(unknown.ok).toBe(false);
    expect(unknown.errors[0]).toMatch(/未注册/);

    const bad = validateRequestJsonText(
      JSON.stringify({
        recipe: "krea2/t2i",
        residency: "invalid_mode",
        models: {
          dit: "diffusion_models/missing.safetensors",
          unknown_slot: "foo",
          loras: [{ path: "../evil.safetensors", strength: "bad" }],
        },
        params: {
          prompt: "  ",
          height: 1080,
          steps: 999,
          seed: -5,
          image_format: "bmp",
          use_cuda_graph: "yes",
          extra_bogus: 1,
        },
      }),
      SAMPLE_RECIPES,
      SCANNED,
    );
    expect(bad.ok).toBe(false);
    expect(bad.errors.length).toBeGreaterThanOrEqual(9);
    expect(bad.errors.some((e) => e.includes("16 的倍数"))).toBe(true);
    expect(bad.errors.some((e) => e.includes("extra_bogus"))).toBe(true);
  });
});
