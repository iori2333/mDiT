#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../_common.sh
source "${SCRIPT_DIR}/../_common.sh"

mdit_resolve_bin "${REPO_ROOT}"

REQUEST_FILE="${REQUEST_FILE:-${SCRIPT_DIR}/request_t2v.json}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
RESIDENCY="${RESIDENCY:-stage_partitioned}"
OUTPUT="${OUTPUT:-${REPO_ROOT}/output/minimax_h3_t2v.mp4}"
DP="${DP:-}"
PP="${PP:-}"

PROMPT="${PROMPT:-}"
WIDTH="${WIDTH:-}"
HEIGHT="${HEIGHT:-}"
FRAMES="${FRAMES:-}"
STEPS="${STEPS:-}"
SEED="${SEED:-}"
SHIFT_VIDEO="${SHIFT_VIDEO:-}"
SHIFT_AUDIO="${SHIFT_AUDIO:-}"

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

if [[ "${DRY_RUN}" == "0" && "${REQUEST_FILE}" == "${SCRIPT_DIR}/request_t2v.json" ]]; then
  if ! MODELS_DIR="${MODELS_DIR}" "${SCRIPT_DIR}/download.sh" --check >/dev/null; then
    echo "error: required weights for minimax_h3/t2v are missing in '${MODELS_DIR}'." >&2
    echo "       Run: MODELS_DIR=${MODELS_DIR} ./recipes/minimax_h3/download.sh" >&2
    exit 1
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
[[ -n "${PROMPT}" ]] && CMD+=(--set "prompt=${PROMPT}")
[[ -n "${WIDTH}" ]] && CMD+=(--set "width=${WIDTH}")
[[ -n "${HEIGHT}" ]] && CMD+=(--set "height=${HEIGHT}")
[[ -n "${FRAMES}" ]] && CMD+=(--set "frames=${FRAMES}")
[[ -n "${STEPS}" ]] && CMD+=(--set "steps=${STEPS}")
[[ -n "${SEED}" ]] && CMD+=(--set "seed=${SEED}")
[[ -n "${SHIFT_VIDEO}" ]] && CMD+=(--set "shift_video=${SHIFT_VIDEO}")
[[ -n "${SHIFT_AUDIO}" ]] && CMD+=(--set "shift_audio=${SHIFT_AUDIO}")

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
