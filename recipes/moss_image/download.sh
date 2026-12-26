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

# Variant defaults aligned with official Comfy-Org/MOSS-Image workflows
DIT_VARIANT="${DIT_VARIANT:-sft_int8_convrot}"
TE_VARIANT="${TE_VARIANT:-w4a8_gptq}"
VAE_VARIANT="${VAE_VARIANT:-full}"
WITH_EDIT_LORA="${WITH_EDIT_LORA:-0}"
WITH_CONTROL_LORA="${WITH_CONTROL_LORA:-0}"

DRY_RUN=0
CHECK_ONLY=0
FORCE_DOWNLOAD=0
MISSING_COUNT=0

usage() {
  cat <<'EOF'
Usage: ./recipes/moss_image/download.sh [OPTIONS] [MODELS_DIR]

Download official weights for MOSS-Image from Comfy-Org/MOSS-Image (public, Apache-2.0):

Default files:
  - diffusion_models/moss_image_sft_int8_convrot.safetensors  (~5.4 GB, int8_tensorwise + convrot)
  - text_encoders/qwen3.5_9b_w4a8_gptq.safetensors            (~7.3 GB, asym_w4a8_int8 + convrot)
  - vae/flux2-vae.safetensors                                 (~336 MB, shared with flux3_klein)

Options:
  --models-dir DIR         Target models root directory (default: ./models)
  --dit VARIANT            sft_int8_convrot (default) | sft_bf16 | base_int8_convrot | base_bf16
  --text-encoder VARIANT   w4a8_gptq (default) | int8_convrot | bf16
  --vae VARIANT            full (default, 512ch shared with flux3_klein) | small (384ch) | both
  --with-edit-lora         Also download loras/moss_image_edit_lora_rank_64_bf16.safetensors (~297 MB)
  --with-control-lora      Also download loras/moss_image_color_depth_control.safetensors (~313 MB)
  --all-loras              Download both optional LoRAs
  --check                  Verify whether selected weights exist without downloading
  --dry-run                Print download commands without executing
  --force                  Re-download files even if they already exist
  -h, --help               Show this help message

Environment overrides:
  MODELS_DIR               Target models root directory
  DIT_VARIANT              Same as --dit
  TE_VARIANT               Same as --text-encoder
  VAE_VARIANT              Same as --vae
  WITH_EDIT_LORA           1 to include edit LoRA
  WITH_CONTROL_LORA        1 to include color/depth control LoRA
  HF_ENDPOINT              Hugging Face endpoint (default: https://huggingface.co)
  HF_TOKEN                 Optional Hugging Face access token
  DOWNLOAD_TOOL            auto (default: hf CLI, fallback curl) | hf | curl
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)
      MODELS_DIR="$2"
      shift 2
      ;;
    --dit)
      DIT_VARIANT="$2"
      shift 2
      ;;
    --text-encoder|--te)
      TE_VARIANT="$2"
      shift 2
      ;;
    --vae)
      VAE_VARIANT="$2"
      shift 2
      ;;
    --with-edit-lora)
      WITH_EDIT_LORA=1
      shift
      ;;
    --with-control-lora)
      WITH_CONTROL_LORA=1
      shift
      ;;
    --all-loras)
      WITH_EDIT_LORA=1
      WITH_CONTROL_LORA=1
      shift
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

case "${DIT_VARIANT}" in
  sft_int8_convrot)
    DIT_FILE="diffusion_models/moss_image_sft_int8_convrot.safetensors"
    ;;
  sft_bf16)
    DIT_FILE="diffusion_models/moss_image_sft_bf16.safetensors"
    ;;
  base_int8_convrot)
    DIT_FILE="diffusion_models/moss_image_base_int8_convrot.safetensors"
    ;;
  base_bf16)
    DIT_FILE="diffusion_models/moss_image_base_bf16.safetensors"
    ;;
  *)
    echo "error: unsupported --dit '${DIT_VARIANT}' (expected sft_int8_convrot|sft_bf16|base_int8_convrot|base_bf16)" >&2
    exit 2
    ;;
esac

case "${TE_VARIANT}" in
  w4a8_gptq)
    TE_FILE="text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"
    ;;
  int8_convrot)
    TE_FILE="text_encoders/qwen3.5_9b_int8_convrot.safetensors"
    ;;
  bf16)
    TE_FILE="text_encoders/qwen3.5_9b_bf16.safetensors"
    ;;
  *)
    echo "error: unsupported --text-encoder '${TE_VARIANT}' (expected w4a8_gptq|int8_convrot|bf16)" >&2
    exit 2
    ;;
esac

case "${VAE_VARIANT}" in
  full|small|both) ;;
  *)
    echo "error: unsupported --vae '${VAE_VARIANT}' (expected full|small|both)" >&2
    exit 2
    ;;
esac

REPO_ID="Comfy-Org/MOSS-Image"
echo "[moss_image] models_dir=${MODELS_DIR} dit=${DIT_VARIANT} te=${TE_VARIANT} vae=${VAE_VARIANT}"

mdit_fetch_hf_file "${REPO_ID}" "${TE_FILE}" "${TE_FILE}" 0
mdit_fetch_hf_file "${REPO_ID}" "${DIT_FILE}" "${DIT_FILE}" 0

if [[ "${VAE_VARIANT}" == "full" || "${VAE_VARIANT}" == "both" ]]; then
  mdit_fetch_hf_file \
    "${REPO_ID}" \
    "vae/flux2-vae.safetensors" \
    "vae/flux2-vae.safetensors" \
    0 \
    "vae/flux2_vae_full.safetensors"
fi

if [[ "${VAE_VARIANT}" == "small" || "${VAE_VARIANT}" == "both" ]]; then
  mdit_fetch_hf_file \
    "${REPO_ID}" \
    "vae/flux2-vae_small.safetensors" \
    "vae/flux2-vae_small.safetensors" \
    0
fi

if [[ "${WITH_EDIT_LORA}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${REPO_ID}" \
    "loras/moss_image_edit_lora_rank_64_bf16.safetensors" \
    "loras/moss_image_edit_lora_rank_64_bf16.safetensors" \
    0
fi

if [[ "${WITH_CONTROL_LORA}" == "1" ]]; then
  mdit_fetch_hf_file \
    "${REPO_ID}" \
    "loras/moss_image_color_depth_control.safetensors" \
    "loras/moss_image_color_depth_control.safetensors" \
    0
fi

if [[ "${CHECK_ONLY}" == "1" ]]; then
  if [[ "${MISSING_COUNT}" -gt 0 ]]; then
    echo "[moss_image] ${MISSING_COUNT} required weight file(s) missing. Run ./recipes/moss_image/download.sh" >&2
    exit 1
  fi
  echo "[moss_image] all selected weights present."
  exit 0
fi

if [[ "${DRY_RUN}" == "0" ]]; then
  echo "[moss_image] weights ready in ${MODELS_DIR}"
fi
