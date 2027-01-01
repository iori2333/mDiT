import type { RecipeEntry } from "./client";

const DRAFT_STORAGE_KEY = "mdit_studio_draft_v1";

export interface StudioDraft {
  selectedRecipeId?: string;
  paramsByRecipe?: Record<string, Record<string, unknown>>;
  batchCount?: number;
  batchSize?: number;
}

/**
 * Merges saved draft params onto a recipe's defaults while allowing every key
 * declared in `default_params`, `request_schema[*].key`, and composite axis
 * keys (`width_key`, `height_key` for resolution/image widgets).
 */
export function mergeRecipeParamsWithSaved(
  recipe: Pick<RecipeEntry, "default_params" | "request_schema">,
  saved: Record<string, unknown> | undefined,
): Record<string, unknown> {
  const defaults = structuredClone(recipe.default_params || {});
  if (!saved) return defaults;

  const allowed = new Set<string>(Object.keys(defaults));
  for (const field of recipe.request_schema) {
    allowed.add(field.key);
    if (field.width_key) allowed.add(field.width_key);
    if (field.height_key) allowed.add(field.height_key);
  }

  const merged: Record<string, unknown> = { ...defaults };
  for (const [k, v] of Object.entries(saved)) {
    if (allowed.size === 0 || allowed.has(k)) {
      merged[k] = v;
    }
  }
  return merged;
}

function isInlineDataUrl(value: unknown): boolean {
  return typeof value === "string" && /^data:/i.test(value.trim());
}

/**
 * Strips large inline base64 `data:` image URLs so `localStorage` never hits
 * quota limits while keeping text prompts, numeric parameters, and `output:...`
 * image references intact.
 */
export function sanitizeParamsForStorage(
  params: Record<string, unknown>,
): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(params)) {
    if (isInlineDataUrl(val)) {
      continue;
    }
    if (Array.isArray(val)) {
      const filtered = val.filter((item) => !isInlineDataUrl(item));
      out[key] = filtered;
      continue;
    }
    out[key] = val;
  }
  return out;
}

export function loadStudioDraft(): StudioDraft {
  try {
    const raw = localStorage.getItem(DRAFT_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    const obj = parsed as Record<string, unknown>;
    const draft: StudioDraft = {};

    if (typeof obj.selectedRecipeId === "string" && obj.selectedRecipeId.trim()) {
      draft.selectedRecipeId = obj.selectedRecipeId;
    }
    if (
      typeof obj.batchCount === "number" &&
      Number.isFinite(obj.batchCount) &&
      obj.batchCount >= 1
    ) {
      draft.batchCount = Math.max(1, Math.min(64, Math.round(obj.batchCount)));
    }
    if (
      typeof obj.batchSize === "number" &&
      Number.isFinite(obj.batchSize) &&
      obj.batchSize >= 1
    ) {
      draft.batchSize = Math.max(1, Math.min(16, Math.round(obj.batchSize)));
    }
    if (
      obj.paramsByRecipe &&
      typeof obj.paramsByRecipe === "object" &&
      !Array.isArray(obj.paramsByRecipe)
    ) {
      const cleanByRecipe: Record<string, Record<string, unknown>> = {};
      for (const [recipeId, rawParams] of Object.entries(
        obj.paramsByRecipe as Record<string, unknown>,
      )) {
        if (rawParams && typeof rawParams === "object" && !Array.isArray(rawParams)) {
          cleanByRecipe[recipeId] = sanitizeParamsForStorage(
            rawParams as Record<string, unknown>,
          );
        }
      }
      draft.paramsByRecipe = cleanByRecipe;
    }
    return draft;
  } catch {
    return {};
  }
}

export function saveStudioDraft(draft: StudioDraft): void {
  try {
    const cleanByRecipe: Record<string, Record<string, unknown>> = {};
    if (draft.paramsByRecipe) {
      for (const [recipeId, params] of Object.entries(draft.paramsByRecipe)) {
        cleanByRecipe[recipeId] = sanitizeParamsForStorage(params);
      }
    }
    const payload: StudioDraft = {
      selectedRecipeId: draft.selectedRecipeId,
      paramsByRecipe: cleanByRecipe,
      batchCount: draft.batchCount,
      batchSize: draft.batchSize,
    };
    localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(payload));
  } catch {
    // ignore storage quota / private-browsing errors
  }
}
