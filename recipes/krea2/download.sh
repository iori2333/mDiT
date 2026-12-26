#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../_common.sh
source "${SCRIPT_DIR}/../_common.sh"

MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_ENDPOINT
DOWNLOAD_TOOL="${DOWNLOAD_TOOL:-auto}"
DRY_RUN=0
CHECK_ONLY=0
FORCE_DOWNLOAD=0
MISSING_COUNT=0

usage() {
  cat <<'EOF'
Usage: ./recipes/krea2/download.sh [OPTIONS] [MODELS_DIR]

Download official shared weights for Krea 2 (`krea2/t2i` and `krea2/i2i`) from Comfy-Org/Krea-2:
  - text_encoders/qwen3vl_4b_fp8_scaled.safetensors   (~5.24 GB, shared with flux3_klein)
  - diffusion_models/krea2_turbo_nvfp4.safetensors    (~7.67 GB)
  - vae/qwen_image_vae.safetensors                    (~254 MB, encoder + decoder)

Options:
  --models-dir DIR   Target models root directory (default: ./models)
  --check            Verify whether required weights exist without downloading
  --dry-run          Print download commands without executing
  --force            Re-download files even if they already exist
  -h, --help         Show this help message

Environment overrides:
  MODELS_DIR         Target models root directory
  HF_ENDPOINT        Hugging Face endpoint (default: https://huggingface.co)
  HF_TOKEN           Optional Hugging Face access token
  DOWNLOAD_TOOL      auto (default: hf CLI, fallback curl) | hf | curl
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)
      MODELS_DIR="$2"
      shift 2
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --force)
      FORCE_DOWNLOAD=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      MODELS_DIR="$1"
      shift
      ;;
  esac
done

echo "[krea2] models_dir=${MODELS_DIR}"

mdit_fetch_hf_file \
  "Comfy-Org/Krea-2" \
  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors" \
  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors" \
  0

mdit_fetch_hf_file \
  "Comfy-Org/Krea-2" \
  "diffusion_models/krea2_turbo_nvfp4.safetensors" \
  "diffusion_models/krea2_turbo_nvfp4.safetensors" \
  0

mdit_fetch_hf_file \
  "Comfy-Org/Krea-2" \
  "vae/qwen_image_vae.safetensors" \
  "vae/qwen_image_vae.safetensors" \
  0

if [[ "${CHECK_ONLY}" == "1" ]]; then
  if [[ "${MISSING_COUNT}" -gt 0 ]]; then
    echo "[krea2] ${MISSING_COUNT} required weight file(s) missing. Run ./recipes/krea2/download.sh" >&2
    exit 1
  fi
  echo "[krea2] all required weights present."
  exit 0
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  echo "[krea2] weights ready in ${MODELS_DIR}"
fi
