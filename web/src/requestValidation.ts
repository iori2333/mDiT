import type {
  FieldSpec,
  LoadRecipePayload,
  MditRequestDocument,
  ModelFieldSpec,
  RecipeEntry,
  ScannedModels,
} from "./api";

export interface ValidationOutcome {
  ok: boolean;
  errors: string[];
  recipe?: RecipeEntry;
  loadPayload?: LoadRecipePayload;
  params?: Record<string, unknown>;
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function normalizeRelPath(raw: string): string {
  return raw.trim().replace(/\\/g, "/");
}

function matchesScanned(
  rawPath: string,
  category: string,
  candidates: string[],
): boolean {
  const norm = normalizeRelPath(rawPath);
  if (candidates.includes(norm)) return true;
  if (candidates.includes(`${category}/${norm}`)) return true;
  return false;
}

function validateModelSlot(
  slot: ModelFieldSpec,
  val: unknown,
  scanned: ScannedModels | null,
  errors: string[],
): unknown {
  const candidates = scanned?.categories?.[slot.category] ?? null;

  if (slot.kind === "lora_list") {
    if (val === undefined || val === null) {
      return [];
    }
    if (!Array.isArray(val)) {
      errors.push(`models.${slot.key} 必须为数组`);
      return [];
    }
    const normalized: Array<{ path: string; strength: number }> = [];
    val.forEach((entry, idx) => {
      if (!isPlainObject(entry)) {
        errors.push(`models.${slot.key}[${idx}] 必须为对象（包含 path 与 strength）`);
        return;
      }
      const p = entry.path;
      const s = entry.strength ?? 1.0;
      if (typeof p !== "string" || !p.trim()) {
        errors.push(`models.${slot.key}[${idx}].path 必须为非空字符串`);
        return;
      }
      if (p.includes("..")) {
        errors.push(`models.${slot.key}[${idx}].path 含非法路径片段 ".."`);
        return;
      }
      if (typeof s !== "number" || !Number.isFinite(s)) {
        errors.push(`models.${slot.key}[${idx}].strength 必须为有效数字`);
        return;
      }
      const normPath = normalizeRelPath(p);
      if (candidates && candidates.length > 0 && !matchesScanned(normPath, slot.category, candidates)) {
        errors.push(`models.${slot.key}[${idx}] 未在本地模型目录中找到文件：${normPath}`);
      }
      normalized.push({ path: normPath, strength: s });
    });
    return normalized;
  }

  // "model_file"
  if (val === undefined || val === null || val === "") {
    if (slot.required) {
      errors.push(`缺少必填模型字段 models.${slot.key}（${slot.label}）`);
    }
    return "";
  }
  if (typeof val !== "string") {
    errors.push(`models.${slot.key} 必须为字符串路径`);
    return "";
  }
  if (val.includes("..")) {
    errors.push(`models.${slot.key} 含非法路径片段 ".."`);
    return "";
  }
  const norm = normalizeRelPath(val);
  if (candidates && candidates.length > 0 && !matchesScanned(norm, slot.category, candidates)) {
    errors.push(`models.${slot.key} 未在本地模型目录中找到文件：${norm}`);
  }
  return norm;
}

function validateParamField(
  field: FieldSpec,
  rawParams: Record<string, unknown>,
  errors: string[],
): void {
  if (field.widget === "resolution") {
    const wk = field.width_key || "width";
    const hk = field.height_key || "height";
    const step = field.step ?? 16;
    const min = field.min ?? 16;
    const max = field.max ?? 8192;

    for (const [axisKey, axisLabel] of [
      [wk, "宽"],
      [hk, "高"],
    ] as const) {
      const v = rawParams[axisKey];
      if (v === undefined) continue;
      if (typeof v !== "number" || !Number.isInteger(v)) {
        errors.push(`params.${axisKey}（${axisLabel}）必须为整数`);
        continue;
      }
      if (v < min || v > max) {
        errors.push(`params.${axisKey} 超出范围 [${min}, ${max}]：${v}`);
      } else if (step > 0 && v % step !== 0) {
        errors.push(`params.${axisKey} 必须为 ${step} 的倍数（当前为 ${v}）`);
      }
    }
    return;
  }

  const v = rawParams[field.key];
  if (v === undefined) {
    if (field.required) {
      errors.push(`缺少必填参数 params.${field.key}（${field.label}）`);
    }
    return;
  }

  if (field.widget === "textarea" || field.widget === "text" || field.widget === "image") {
    if (typeof v !== "string") {
      errors.push(`params.${field.key} 必须为字符串`);
    } else if (field.required && !v.trim()) {
      errors.push(`params.${field.key} 不能为空`);
    }
    return;
  }

  if (field.widget === "image_list") {
    if (!Array.isArray(v)) {
      errors.push(`params.${field.key} 必须为图像数组`);
      return;
    }
    const validItems = v.filter((x) => typeof x === "string" && x.trim().length > 0);
    if (validItems.length !== v.length) {
      errors.push(`params.${field.key} 中每一项必须为非空图像字符串`);
    }
    const minCount = field.min ?? (field.required ? 1 : 0);
    if (validItems.length < minCount) {
      errors.push(`params.${field.key} 至少需要 ${minCount} 张图像`);
    }
    if (field.max !== undefined && validItems.length > field.max) {
      errors.push(`params.${field.key} 最多支持 ${field.max} 张图像`);
    }
    return;
  }

  if (field.widget === "seed") {
    if (v === null) return;
    if (typeof v !== "number" || !Number.isInteger(v) || v < 0) {
      errors.push(`params.${field.key} 必须为非负整数或 null`);
    }
    return;
  }

  if (field.widget === "integer") {
    if (typeof v !== "number" || !Number.isInteger(v)) {
      errors.push(`params.${field.key} 必须为整数`);
      return;
    }
    if (field.min !== undefined && v < field.min) {
      errors.push(`params.${field.key} 不能小于 ${field.min}（当前 ${v}）`);
    }
    if (field.max !== undefined && v > field.max) {
      errors.push(`params.${field.key} 不能大于 ${field.max}（当前 ${v}）`);
    }
    return;
  }

  if (field.widget === "number") {
    if (typeof v !== "number" || !Number.isFinite(v)) {
      errors.push(`params.${field.key} 必须为有效数字`);
      return;
    }
    if (field.min !== undefined && v < field.min) {
      errors.push(`params.${field.key} 不能小于 ${field.min}（当前 ${v}）`);
    }
    if (field.max !== undefined && v > field.max) {
      errors.push(`params.${field.key} 不能大于 ${field.max}（当前 ${v}）`);
    }
    return;
  }

  if (field.widget === "boolean") {
    if (typeof v !== "boolean") {
      errors.push(`params.${field.key} 必须为布尔值（true / false）`);
    }
    return;
  }

  if (field.widget === "select") {
    if (typeof v !== "string") {
      errors.push(`params.${field.key} 必须为字符串`);
      return;
    }
    const allowed = (field.options ?? []).map((o) => o.value);
    if (allowed.length > 0 && !allowed.includes(v)) {
      errors.push(
        `params.${field.key} 取值非法 "${v}"（允许：${allowed.join(", ")}）`,
      );
    }
  }
}

export function validateRequestJsonText(
  rawText: string,
  recipes: RecipeEntry[],
  scanned: ScannedModels | null,
): ValidationOutcome {
  if (!rawText.trim()) {
    return { ok: false, errors: ["文件内容为空，无法解析 JSON。"] };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, errors: [`JSON 语法解析失败：${msg}`] };
  }

  if (!isPlainObject(parsed)) {
    return { ok: false, errors: ["JSON 根节点必须是一个对象（{ ... }）。"] };
  }

  const doc = parsed as unknown as MditRequestDocument & Record<string, unknown>;
  const errors: string[] = [];

  // Detect legacy ComfyUI workflow JSON and give a helpful explicit error.
  if (Array.isArray(doc.nodes) && !doc.recipe) {
    return {
      ok: false,
      errors: [
        "检测到旧版 ComfyUI Workflow JSON（包含 nodes 数组且缺少 recipe 字段）。已不再兼容 ComfyUI 格式，请使用标准 mdit Request JSON。",
      ],
    };
  }

  if (typeof doc.recipe !== "string" || !doc.recipe.trim()) {
    return {
      ok: false,
      errors: ["缺少必填字符串字段 'recipe'（例如 \"krea2/t2i\"）。"],
    };
  }

  const recipe = recipes.find((r) => r.id === doc.recipe);
  if (!recipe) {
    const avail = recipes.map((r) => r.id).join(", ") || "无";
    return {
      ok: false,
      errors: [
        `未注册的 Recipe '${doc.recipe}'（当前二进制已注册：${avail}）。`,
      ],
    };
  }

  // Validate residency
  let residency = recipe.default_load.residency;
  if (doc.residency !== undefined) {
    if (typeof doc.residency !== "string") {
      errors.push("'residency' 必须为字符串。");
    } else if (!recipe.residency_options.includes(doc.residency)) {
      errors.push(
        `不支持的 residency '${doc.residency}'（可选：${recipe.residency_options.join(", ")}）。`,
      );
    } else {
      residency = doc.residency;
    }
  }

  // Validate models against recipe.model_schema
  const normalizedModels: Record<string, unknown> = structuredClone(
    recipe.default_load.models || {},
  );
  if (doc.models !== undefined) {
    if (!isPlainObject(doc.models)) {
      errors.push("'models' 必须为 JSON 对象。");
    } else {
      const knownModelKeys = new Set(recipe.model_schema.map((s) => s.key));
      for (const k of Object.keys(doc.models)) {
        if (!knownModelKeys.has(k)) {
          errors.push(`models 中包含 '${recipe.id}' 未定义的字段 '${k}'。`);
        }
      }
      for (const slot of recipe.model_schema) {
        if (slot.key in doc.models) {
          normalizedModels[slot.key] = validateModelSlot(
            slot,
            doc.models[slot.key],
            scanned,
            errors,
          );
        } else if (slot.required && !normalizedModels[slot.key]) {
          errors.push(`缺少必填模型字段 models.${slot.key}（${slot.label}）。`);
        }
      }
    }
  }

  // Validate params against recipe.request_schema
  const mergedParams: Record<string, unknown> = structuredClone(
    recipe.default_params || {},
  );
  if (doc.params !== undefined) {
    if (!isPlainObject(doc.params)) {
      errors.push("'params' 必须为 JSON 对象。");
    } else {
      const knownParamKeys = new Set<string>();
      for (const f of recipe.request_schema) {
        if (f.widget === "resolution") {
          knownParamKeys.add(f.width_key || "width");
          knownParamKeys.add(f.height_key || "height");
        } else {
          knownParamKeys.add(f.key);
        }
      }
      // Allow optional encoding knobs (png_compress / jpeg_quality) if present
      knownParamKeys.add("png_compress");
      knownParamKeys.add("jpeg_quality");

      for (const k of Object.keys(doc.params)) {
        if (!knownParamKeys.has(k)) {
          errors.push(`params 中包含 '${recipe.id}' 未声明的字段 '${k}'。`);
        }
      }
      for (const field of recipe.request_schema) {
        validateParamField(field, doc.params, errors);
      }
      Object.assign(mergedParams, structuredClone(doc.params));
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    errors: [],
    recipe,
    loadPayload: {
      recipe: recipe.id,
      residency,
      models: normalizedModels,
    },
    params: mergedParams,
  };
}
