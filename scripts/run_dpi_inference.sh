#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH="${1:-${REPO_ROOT}/configs/vit_cls.yaml}"
MODEL_NAME="${2:-ViT3D}"
INPUT_MODE="${3:-image}"
CENTER="${4:-SITE_A}"

python "${REPO_ROOT}/src/image_model/test_GBM.py" "${CONFIG_PATH}" \
  --model_training=scratch \
  --model_name="${MODEL_NAME}" \
  --input_mode="${INPUT_MODE}" \
  --center="${CENTER}" \
  --gpu=0 \
  --vis_batch_size=1
