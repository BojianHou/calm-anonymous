#!/usr/bin/env bash
# Evaluate a trained checkpoint on MCQA (the four-way multiple-choice benchmark
# aggregating MMLU, MedMCQA, OpenBookQA, ARC-Challenge — see paper §B).
#
# Reports accuracy, conf-ECE, and cw-ECE.
#
# Usage:
#   bash scripts/eval_mcqa.sh <ckpt_dir> <base_model_path>

set -euo pipefail
CKPT_DIR=$1
BASE_MODEL=$2

python eval/inference_mcqa.py \
  --adapter_path "$CKPT_DIR" \
  --base_model "$BASE_MODEL" \
  --data_path data/mcqa_test.json \
  --output_dir "${CKPT_DIR}/inference"
