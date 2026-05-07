#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TRAIN_CSV="${1:-}"
TEST_CSV="${2:-}"
OUTPUT_DIR="${3:-analysis_output}"

if [[ -z "${TRAIN_CSV}" || -z "${TEST_CSV}" ]]; then
  echo "usage: $0 <train_csv> <test_csv> <output_dir>"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

python "${REPO_ROOT}/src/analysis/run_survshap_analysis.py" \
  --train-csv "${TRAIN_CSV}" \
  --test-csv "${TEST_CSV}" \
  --output-dir "${OUTPUT_DIR}" \
  --model rsf \
  --dpi-column ViT3D_scratch
