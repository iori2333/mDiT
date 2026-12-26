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
Usage: ./recipes/flux3_klein/download.sh [OPTIONS] [MODELS_DIR]

Download official shared weights for FLUX.3 Klein (`flux3_klein/t2i` and `flux3_klein/i2i`):
  - text_encoders/qwen3vl_4b_fp8_scaled.safetensors       (~5.24 GB, Comfy-Org/Qwen3-VL)
  - diffusion_models/flux3-image-klein-nvfp4.safetensors  (~5.28 GB, black-forest-labs/flux-3-image-klein-comfy)
  - vae/flux2-vae.safetensors                             (~336 MB,  black-forest-labs/flux-3-image-klein-comfy, encoder + decoder)

Note:
  `black-forest-labs/flux-3-image-klein-comfy` is a gated Hugging Face repository.
  Accept its license on Hugging Face and authenticate via `hf auth login` (or `HF_TOKEN`)
  before downloading. Existing legacy filenames (`flux3_image_klein_nvfp4.safetensors`,
  `flux2_vae_full.safetensors`) are recognized automatically and skipped.

Options:
  --models-dir DIR   Target models root directory (default: ./models)
  --check            Verify whether required weights exist without downloading
  --dry-run          Print download commands without executing
  --force            Re-download files even if they already exist
  -h, --help         Show this help message

Environment overrides:
  MODELS_DIR         Target models root directory
  HF_ENDPOINT        Hugging Face endpoint (default: https://huggingface.co)
  HF_TOKEN           Hugging Face access token (required for gated BFL repo unless logged in)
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

echo "[flux3_klein] models_dir=${MODELS_DIR}"

mdit_fetch_hf_file \
  "Comfy-Org/Qwen3-VL" \
  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors" \
  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors" \
  0

mdit_fetch_hf_file \
  "black-forest-labs/flux-3-image-klein-comfy" \
  "diffusion_models/flux3-image-klein-nvfp4.safetensors" \
  "diffusion_models/flux3-image-klein-nvfp4.safetensors" \
  1 \
  "diffusion_models/flux3_image_klein_nvfp4.safetensors"

mdit_fetch_hf_file \
  "black-forest-labs/flux-3-image-klein-comfy" \
  "vae/flux2-vae.safetensors" \
  "vae/flux2-vae.safetensors" \
  1 \
  "vae/flux2_vae_full.safetensors"

if [[ "${CHECK_ONLY}" == "1" ]]; then
  if [[ "${MISSING_COUNT}" -gt 0 ]]; then
    echo "[flux3_klein] ${MISSING_COUNT} required weight file(s) missing. Run ./recipes/flux3_klein/download.sh" >&2
    exit 1
  fi
  echo "[flux3_klein] all required weights present."
  exit 0
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  echo "[flux3_klein] weights ready in ${MODELS_DIR}"
fi
