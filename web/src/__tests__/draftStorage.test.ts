import { afterEach, describe, expect, it } from "vitest";
import {
  loadStudioDraft,
  mergeRecipeParamsWithSaved,
  sanitizeParamsForStorage,
  saveStudioDraft,
} from "../draftStorage";

describe("draftStorage", () => {
  afterEach(() => {
    localStorage.clear();
  });

  it("persists studio draft params while stripping large inline data URLs", () => {
    const clean = sanitizeParamsForStorage({
      prompt: "alpine observatory",
      steps: 16,
      input_image: "data:image/png;base64,AAAA",
      reference_images: [
        "output:saved_ref.png",
        "data:image/jpeg;base64,BBBB",
      ],
    });
    expect(clean).toEqual({
      prompt: "alpine observatory",
      steps: 16,
      reference_images: ["output:saved_ref.png"],
    });

    saveStudioDraft({
      selectedRecipeId: "flux3_klein/t2i",
      batchCount: 3,
      batchSize: 2,
      paramsByRecipe: {
        "flux3_klein/t2i": {
          prompt: "cyberpunk street",
          steps: 16,
          input_image: "data:image/png;base64,CCCC",
        },
      },
    });

    expect(loadStudioDraft()).toEqual({
      selectedRecipeId: "flux3_klein/t2i",
      batchCount: 3,
      batchSize: 2,
      paramsByRecipe: {
        "flux3_klein/t2i": {
          prompt: "cyberpunk street",
          steps: 16,
        },
      },
    });
  });

  it("preserves composite resolution width/height and default_params keys during recipe hydration", () => {
    const merged = mergeRecipeParamsWithSaved(
      {
        default_params: {
          prompt: "",
          width: 1024,
          height: 1024,
          steps: 8,
          cfg_scale: 1.0,
          seed: null,
          use_cuda_graph: true,
        },
        request_schema: [
          {
            key: "prompt",
            label: "Prompt",
            group: "primary",
            widget: "textarea",
            default: "",
          },
          {
            key: "resolution",
            label: "Resolution",
            group: "primary",
            widget: "resolution",
            default: null,
            width_key: "width",
            height_key: "height",
          },
          {
            key: "steps",
            label: "Steps",
            group: "sampling",
            widget: "integer",
            default: 8,
          },
        ],
      },
      {
        prompt: "saved prompt",
        width: 3840,
        height: 2160,
        steps: 20,
        cfg_scale: 3.5,
        seed: 12345,
        use_cuda_graph: false,
        obsolete_removed_key: "drop-me",
      },
    );
    expect(merged).toEqual({
      prompt: "saved prompt",
      width: 3840,
      height: 2160,
      steps: 20,
      cfg_scale: 3.5,
      seed: 12345,
      use_cuda_graph: false,
    });
  });
});
