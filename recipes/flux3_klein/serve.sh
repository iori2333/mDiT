#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../_common.sh
source "${SCRIPT_DIR}/../_common.sh"

mdit_resolve_bin "${REPO_ROOT}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
DEVICE="${DEVICE:-0}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/output}"
RESIDENCY="${RESIDENCY:-dit_resident}"
PRELOAD="${PRELOAD:-1}"
PRELOAD_REQUEST="${PRELOAD_REQUEST:-${SCRIPT_DIR}/request.json}"
case "${PRELOAD}" in
  0|off|none|false)
    PRELOAD_REQUEST=""
    ;;
esac
OPEN_UI="${OPEN_UI:-0}"

DRY_RUN=0
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    EXTRA_ARGS+=("${arg}")
  fi
done

if [[ "${DRY_RUN}" == "0" && -n "${PRELOAD_REQUEST}" && "${PRELOAD_REQUEST}" == "${SCRIPT_DIR}/request.json" ]]; then
  if ! MODELS_DIR="${MODELS_DIR}" "${SCRIPT_DIR}/download.sh" --check >/dev/null; then
    echo "error: required weights for flux3_klein/t2i are missing in '${MODELS_DIR}'." >&2
    echo "       Run: MODELS_DIR=${MODELS_DIR} ./recipes/flux3_klein/download.sh" >&2
    exit 1
  fi
fi

CMD=(
  "${MDIT_BIN}" serve
  --host "${HOST}"
  --port "${PORT}"
  --device "${DEVICE}"
  --models-dir "${MODELS_DIR}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ -n "${PRELOAD_REQUEST}" ]]; then
  CMD+=(--preload-request "${PRELOAD_REQUEST}")
  [[ -n "${RESIDENCY}" ]] && CMD+=(--residency "${RESIDENCY}")
fi
[[ "${OPEN_UI}" == "1" ]] && CMD+=(--open)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

exec "${CMD[@]}"
