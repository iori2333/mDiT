#!/usr/bin/env bash
# Shared helper library for mdit recipe scripts (sourced, not executed directly).

mdit_resolve_bin() {
  local repo_root="$1"
  if [[ -z "${MDIT_BIN:-}" ]]; then
    local cand
    for cand in \
      "${repo_root}/target/release/mdit" \
      "${repo_root}/target/debug/mdit"; do
      if [[ -x "${cand}" ]]; then
        MDIT_BIN="${cand}"
        break
      fi
    done
  fi
  if [[ -z "${MDIT_BIN:-}" || ! -x "${MDIT_BIN}" ]]; then
    if command -v mdit >/dev/null 2>&1; then
      MDIT_BIN="$(command -v mdit)"
    else
      echo "error: mdit executable not found (checked target/release/mdit, target/debug/mdit, and PATH; build with 'cargo build --release')" >&2
      return 1
    fi
  fi
  export MDIT_BIN
}

# Find an existing non-empty file matching any candidate relative path under models_dir.
mdit_find_existing_model() {
  local models_dir="$1"
  shift
  local rel
  for rel in "$@"; do
    if [[ -n "${rel}" && -s "${models_dir}/${rel}" ]]; then
      printf '%s\n' "${rel}"
      return 0
    fi
  done
  return 1
}

# Download a single file from Hugging Face Hub into ${MODELS_DIR}/${local_rel}.
# Usage:
#   mdit_fetch_hf_file <repo_id> <remote_path> <local_rel> <gated:0|1> [legacy_alias_rel...]
# Honors:
#   MODELS_DIR, HF_ENDPOINT, HF_TOKEN, DOWNLOAD_TOOL (auto|hf|curl),
#   DRY_RUN (0|1), CHECK_ONLY (0|1), FORCE_DOWNLOAD (0|1)
mdit_fetch_hf_file() {
  local repo="$1"
  local remote="$2"
  local local_rel="$3"
  local gated="$4"
  shift 4
  local aliases=("$@")

  local dest="${MODELS_DIR}/${local_rel}"

  if [[ "${FORCE_DOWNLOAD:-0}" != "1" ]]; then
    local existing=""
    if existing="$(mdit_find_existing_model "${MODELS_DIR}" "${local_rel}" "${aliases[@]}")"; then
      if [[ "${existing}" == "${local_rel}" ]]; then
        echo "[ok]      ${MODELS_DIR}/${existing}"
      else
        echo "[ok]      ${MODELS_DIR}/${existing} (existing alias for ${local_rel})"
      fi
      return 0
    fi
  fi

  if [[ "${CHECK_ONLY:-0}" == "1" ]]; then
    echo "[missing] ${dest}  <- ${repo}:${remote}" >&2
    MISSING_COUNT=$(( ${MISSING_COUNT:-0} + 1 ))
    return 0
  fi

  local tool="${DOWNLOAD_TOOL:-auto}"
  if [[ "${tool}" == "auto" ]]; then
    if command -v hf >/dev/null 2>&1; then
      tool="hf"
    elif command -v curl >/dev/null 2>&1; then
      tool="curl"
    else
      echo "error: neither 'hf' (Hugging Face CLI) nor 'curl' was found in PATH." >&2
      echo "       Install hf CLI: curl -LsSf https://hf.co/cli/install.sh | bash -s" >&2
      return 1
    fi
  fi

  if [[ "${tool}" == "hf" ]]; then
    local hf_cmd=(hf download "${repo}" "${remote}" --local-dir "${MODELS_DIR}")
    if [[ "${FORCE_DOWNLOAD:-0}" == "1" ]]; then
      hf_cmd+=(--force-download)
    fi
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      printf '[dry-run] '
      printf '%q ' "${hf_cmd[@]}"
      printf '\n'
      return 0
    fi

    mkdir -p "${MODELS_DIR}"
    echo "[fetch]   ${repo}:${remote} -> ${dest}"
    if ! "${hf_cmd[@]}"; then
      mdit_print_download_error_hint "${repo}" "${gated}"
      return 1
    fi
    if [[ "${remote}" != "${local_rel}" && -f "${MODELS_DIR}/${remote}" ]]; then
      mkdir -p "$(dirname -- "${dest}")"
      mv -f "${MODELS_DIR}/${remote}" "${dest}"
    fi
  elif [[ "${tool}" == "curl" ]]; then
    local url="${HF_ENDPOINT%/}/${repo}/resolve/main/${remote}"
    local curl_cmd=(curl -fL -C -)
    if [[ -n "${HF_TOKEN:-}" ]]; then
      curl_cmd+=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    curl_cmd+=("${url}" -o "${dest}.part")

    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      printf '[dry-run] curl -fL -C - '
      if [[ -n "${HF_TOKEN:-}" ]]; then
        printf '%q %q ' "-H" "Authorization: Bearer <HF_TOKEN>"
      fi
      printf '%q -o %q && mv %q %q\n' "${url}" "${dest}.part" "${dest}.part" "${dest}"
      return 0
    fi

    mkdir -p "$(dirname -- "${dest}")"
    echo "[fetch]   ${url} -> ${dest}"
    if ! "${curl_cmd[@]}"; then
      mdit_print_download_error_hint "${repo}" "${gated}"
      return 1
    fi
    mv -f "${dest}.part" "${dest}"
  else
    echo "error: unsupported DOWNLOAD_TOOL='${tool}' (expected auto, hf, or curl)" >&2
    return 1
  fi

  echo "[done]    ${dest}"
}

mdit_print_download_error_hint() {
  local repo="$1"
  local gated="$2"
  echo "error: failed to download from '${repo}'." >&2
  if [[ "${gated}" == "1" ]]; then
    echo "hint: '${repo}' is a gated Hugging Face repository:" >&2
    echo "  1. Accept the license at https://huggingface.co/${repo}" >&2
    echo "  2. Authenticate via 'hf auth login' or 'export HF_TOKEN=hf_...'" >&2
    echo "  3. Re-run this download script." >&2
  else
    echo "hint: verify network access or set HF_ENDPOINT (e.g. https://hf-mirror.com)." >&2
  fi
}
