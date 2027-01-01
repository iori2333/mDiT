import {
  validateRequestDocument,
  type LoadRecipePayload,
  type RecipeEntry,
  type ScannedModels,
  type ValidationIssue,
} from "./client";
import { formatMessage, getMessages, type Locale } from "./i18n";

export interface ValidationOutcome {
  ok: boolean;
  errors: string[];
  recipe?: RecipeEntry;
  loadPayload?: LoadRecipePayload;
  params?: Record<string, unknown>;
}

function formatValidationIssue(issue: ValidationIssue, locale: Locale): string {
  const m = getMessages(locale);
  const template = m.validation[issue.code];
  if (!template) return issue.message;
  const params =
    issue.code === "unregisteredRecipe" && issue.params?.available === "none"
      ? { ...issue.params, available: m.common.none }
      : issue.params;
  return formatMessage(template, params);
}

export function isJsonRequestFile(file: Pick<File, "name" | "type">): boolean {
  const name = (file.name || "").trim().toLowerCase();
  const type = (file.type || "").trim().toLowerCase();
  if (type.startsWith("image/") || type.startsWith("video/") || type.startsWith("audio/")) {
    return false;
  }
  return name.endsWith(".json") || type === "application/json" || type === "text/json";
}

export const QUEUE_TASK_DRAG_MIME = "application/x-mdit-queue-task";

export function isInPageDrag(dt: DataTransfer | null | undefined): boolean {
  if (!dt) return false;
  const types = Array.from(dt.types ?? []);
  return (
    types.includes("text/uri-list") ||
    types.includes("text/html") ||
    types.includes(QUEUE_TASK_DRAG_MIME)
  );
}

export function isExternalFileDrag(dt: DataTransfer | null | undefined): boolean {
  if (!dt || isInPageDrag(dt)) return false;
  const types = Array.from(dt.types ?? []);
  return types.includes("Files");
}

export function isPotentialJsonFileDrag(dt: DataTransfer | null | undefined): boolean {
  if (!isExternalFileDrag(dt)) return false;
  const items = dt!.items ? Array.from(dt!.items) : [];
  if (items.length > 0) {
    const fileItems = items.filter((it) => it.kind === "file");
    if (fileItems.length === 0) return false;
    return fileItems.some((it) => {
      const t = (it.type || "").trim().toLowerCase();
      // Some OSes leave item.type empty for .json during dragover, whereas images carry image/*.
      return t === "" || t === "application/json" || t === "text/json";
    });
  }
  return true;
}

/**
 * UI localization adapter over `@client`'s pure schema validator `validateRequestDocument`.
 */
export function validateRequestJsonText(
  rawText: string,
  recipes: RecipeEntry[],
  scanned: ScannedModels | null,
  locale: Locale = "en",
): ValidationOutcome {
  const result = validateRequestDocument(rawText, recipes, scanned);
  return {
    ok: result.ok,
    errors: result.issues.map((issue) => formatValidationIssue(issue, locale)),
    recipe: result.recipe,
    loadPayload: result.loadPayload,
    params: result.params,
  };
}
