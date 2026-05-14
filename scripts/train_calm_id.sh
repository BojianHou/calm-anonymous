#!/usr/bin/env bash
# Train CALM (ours) in the ID setting (train and eval on MCQA).
# Reproduces the CALM (Ours) row of Table 2 in the paper.
#
# Usage:
#   bash scripts/train_calm_id.sh <model_key>

set -euo pipefail
MODEL=${1:-vicuna}

case "$MODEL" in
  llama)   MODEL_PATH=allenai/Llama-3.1-Tulu-3-8B;          LOW_LR=0.01; UP_LR=1e-5 ;;
  mistral) MODEL_PATH=princeton-nlp/Mistral-7B-Base-SFT-DPO;LOW_LR=0.01; UP_LR=1e-6 ;;
  olmo)    MODEL_PATH=allenai/OLMo-2-1124-7B-DPO;           LOW_LR=0.01; UP_LR=1e-6 ;;
  vicuna)  MODEL_PATH=lmsys/vicuna-7b-v1.5;                 LOW_LR=0.01; UP_LR=1e-5 ;;
  *) echo "Unknown model: $MODEL"; exit 1 ;;
esac

OUT_DIR=checkpoints/calm_id/${MODEL}_llr_${LOW_LR}_ulr_${UP_LR}
mkdir -p "$OUT_DIR"

python train/train_calm_id.py \
  --llama_model_path "$MODEL_PATH" \
  --data_path data/mcqa_calibration_train.json \
  --output_dir "$OUT_DIR" \
  --log_dir "$OUT_DIR" \
  --epochs 5 \
  --batch_size 16 \
  --weight_decay 0.05 \
  --low_lr "$LOW_LR" \
  --up_lr "$UP_LR" \
  --warmup_epochs 2
