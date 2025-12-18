#!/usr/bin/env bash
# ADL HW2 — run.sh
# Perform text generation & evaluation on testing file.
# Usage (TA format):
#   bash run.sh Qwen/Qwen3-4B adapter_checkpoint/ dataset/public_test.json outputs/

set -euo pipefail

BASE_MODEL_PATH="$1"
PEFT_PATH="$2"
INPUT_JSON="$3"
OUTPUT_JSON="$4"

echo "[INFO] Running inference..."
python3 src/inference.py \
  --base_model_path "${BASE_MODEL_PATH}" \
  --peft_path "${PEFT_PATH}" \
  --test_data_path "${INPUT_JSON}"

# Move output file to TA-specified path
CKPT_NAME=$(basename "${PEFT_PATH}")
FINAL_OUTPUT="outputs/r14922040_predictions.json"

if [[ -f "${FINAL_OUTPUT}" ]]; then
  cp "${FINAL_OUTPUT}" "${OUTPUT_JSON}"
  echo "[OK] Copied output to ${OUTPUT_JSON}"
else
  echo "[ERROR] Output file not found at ${FINAL_OUTPUT}"
  exit 1
fi
