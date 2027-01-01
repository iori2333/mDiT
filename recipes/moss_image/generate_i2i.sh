#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../_common.sh
source "${SCRIPT_DIR}/../_common.sh"

mdit_resolve_bin "${REPO_ROOT}"

REQUEST_FILE="${REQUEST_FILE:-${SCRIPT_DIR}/request_i2i.json}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
RESIDENCY="${RESIDENCY:-stage_partitioned}"
OUTPUT="${OUTPUT:-${REPO_ROOT}/output/moss_image_i2i.png}"
DP="${DP:-}"
PP="${PP:-}"

# Comma-separated or single image path(s) (1-4 images in edit mode), e.g. REF_IMAGES=a.png or REF_IMAGES="a.png,b.png"
REF_IMAGES="${REF_IMAGES:-${INPUT_IMAGE:-}}"
MODE="${MODE:-}"
PROMPT="${PROMPT:-}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-}"
WIDTH="${WIDTH:-}"
HEIGHT="${HEIGHT:-}"
STEPS="${STEPS:-}"
DENOISE="${DENOISE:-}"
CFG_SCALE="${CFG_SCALE:-}"
SHIFT="${SHIFT:-}"
SAMPLER="${SAMPLER:-}"
SCHEDULER="${SCHEDULER:-}"
SLG_LAYER="${SLG_LAYER:-}"
SLG_START_PERCENT="${SLG_START_PERCENT:-}"
SLG_END_PERCENT="${SLG_END_PERCENT:-}"
REF_MEGAPIXELS="${REF_MEGAPIXELS:-}"
SEED="${SEED:-}"
VAE_TILE_SIZE="${VAE_TILE_SIZE:-}"
VAE_TILE_OVERLAP="${VAE_TILE_OVERLAP:-}"
USE_CUDA_GRAPH="${USE_CUDA_GRAPH:-}"

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

if [[ "${DRY_RUN}" == "0" && "${REQUEST_FILE}" == "${SCRIPT_DIR}/request_i2i.json" ]]; then
  if [[ -z "${REF_IMAGES}" ]]; then
    echo "error: REF_IMAGES (or INPUT_IMAGE) is required (e.g. REF_IMAGES=path/to/src.png $0)." >&2
    exit 1
  fi
  if [[ "${MODE:-edit}" == "sdedit" ]]; then
    if ! MODELS_DIR="${MODELS_DIR}" "${SCRIPT_DIR}/download.sh" --check >/dev/null; then
      echo "error: required weights for moss_image/i2i (sdedit) are missing in '${MODELS_DIR}'." >&2
      echo "       Run: MODELS_DIR=${MODELS_DIR} ./recipes/moss_image/download.sh" >&2
      exit 1
    fi
  else
    if ! MODELS_DIR="${MODELS_DIR}" "${SCRIPT_DIR}/download.sh" --with-edit-lora --check >/dev/null; then
      echo "error: required weights (including edit LoRA) for moss_image/i2i are missing in '${MODELS_DIR}'." >&2
      echo "       Run: MODELS_DIR=${MODELS_DIR} ./recipes/moss_image/download.sh --with-edit-lora" >&2
      echo "       (Or pass MODE=sdedit DENOISE=0.7 for zero-LoRA SDEdit repaint.)" >&2
      exit 1
    fi
  fi
fi

CMD=(
  "${MDIT_BIN}" generate
  --request "${REQUEST_FILE}"
  --models-dir "${MODELS_DIR}"
  --output "${OUTPUT}"
)

[[ -n "${DP}" ]] && CMD+=(--dp "${DP}")
[[ -n "${PP}" ]] && CMD+=(--pp "${PP}")

[[ -n "${RESIDENCY}" ]] && CMD+=(--residency "${RESIDENCY}")
if [[ -n "${REF_IMAGES}" ]]; then
  IFS=',' read -r -a _refs <<< "${REF_IMAGES}"
  _json_refs="["
  for i in "${!_refs[@]}"; do
    _item="${_refs[$i]}"
    _esc="${_item//\\/\\\\}"
    _esc="${_esc//\"/\\\"}"
    [[ "$i" -gt 0 ]] && _json_refs+=","
    _json_refs+="\"${_esc}\""
  done
  _json_refs+="]"
  CMD+=(--set "reference_images=${_json_refs}")
fi
[[ -n "${MODE}" ]] && CMD+=(--set "mode=${MODE}")
[[ -n "${PROMPT}" ]] && CMD+=(--set "prompt=${PROMPT}")
[[ -n "${NEGATIVE_PROMPT}" ]] && CMD+=(--set "negative_prompt=${NEGATIVE_PROMPT}")
[[ -n "${WIDTH}" ]] && CMD+=(--set "width=${WIDTH}")
[[ -n "${HEIGHT}" ]] && CMD+=(--set "height=${HEIGHT}")
[[ -n "${STEPS}" ]] && CMD+=(--set "steps=${STEPS}")
[[ -n "${DENOISE}" ]] && CMD+=(--set "denoise=${DENOISE}")
[[ -n "${CFG_SCALE}" ]] && CMD+=(--set "cfg_scale=${CFG_SCALE}")
[[ -n "${SHIFT}" ]] && CMD+=(--set "shift=${SHIFT}")
[[ -n "${SAMPLER}" ]] && CMD+=(--set "sampler=${SAMPLER}")
[[ -n "${SCHEDULER}" ]] && CMD+=(--set "scheduler=${SCHEDULER}")
[[ -n "${SLG_LAYER}" ]] && CMD+=(--set "slg_layer=${SLG_LAYER}")
[[ -n "${SLG_START_PERCENT}" ]] && CMD+=(--set "slg_start_percent=${SLG_START_PERCENT}")
[[ -n "${SLG_END_PERCENT}" ]] && CMD+=(--set "slg_end_percent=${SLG_END_PERCENT}")
[[ -n "${REF_MEGAPIXELS}" ]] && CMD+=(--set "ref_megapixels=${REF_MEGAPIXELS}")
[[ -n "${SEED}" ]] && CMD+=(--set "seed=${SEED}")
[[ -n "${VAE_TILE_SIZE}" ]] && CMD+=(--set "vae_tile_size=${VAE_TILE_SIZE}")
[[ -n "${VAE_TILE_OVERLAP}" ]] && CMD+=(--set "vae_tile_overlap=${VAE_TILE_OVERLAP}")
[[ -n "${USE_CUDA_GRAPH}" ]] && CMD+=(--set "use_cuda_graph=${USE_CUDA_GRAPH}")

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
