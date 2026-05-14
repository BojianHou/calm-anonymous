#!/usr/bin/env bash
# Train all baselines reported in the paper.
#
# Usage:
#   bash scripts/train_baselines.sh <method> <setting> <model>
#     method  = iterate | regularization | label_smoothing
#     setting = ood | id    (label_smoothing supports id only — see paper §C.2)
#     model   = llama | mistral | olmo | vicuna

set -euo pipefail
METHOD=$1
SETTING=$2
MODEL=$3

case "$MODEL" in
  llama)   MODEL_PATH=allenai/Llama-3.1-Tulu-3-8B ;;
  mistral) MODEL_PATH=princeton-nlp/Mistral-7B-Base-SFT-DPO ;;
  olmo)    MODEL_PATH=allenai/OLMo-2-1124-7B-DPO ;;
  vicuna)  MODEL_PATH=lmsys/vicuna-7b-v1.5 ;;
  *) echo "Unknown model: $MODEL"; exit 1 ;;
esac

OUT_DIR=checkpoints/${METHOD}_${SETTING}/${MODEL}
mkdir -p "$OUT_DIR"

case "$METHOD-$SETTING" in
  iterate-ood)
    DATA=data/alpaca_data_cleaned.json
    SCRIPT=train/train_iterate_ood.py
    EXTRA="--low_lr 0.001 --up_lr 1e-5"
    ;;
  iterate-id)
    DATA=data/mcqa_calibration_train.json
    SCRIPT=train/train_iterate_id.py
    EXTRA="--low_lr 0.001 --up_lr 1e-5"
    ;;
  regularization-ood)
    DATA=data/alpaca_data_cleaned.json
    SCRIPT=train/train_regularization_ood.py
    EXTRA="--lr 1e-4 --alpha 1e-5"
    ;;
  regularization-id)
    DATA=data/mcqa_calibration_train.json
    SCRIPT=train/train_regularization_id.py
    EXTRA="--lr 1e-4 --alpha 1e-5"
    ;;
  label_smoothing-id)
    DATA=data/mcqa_calibration_train.json
    SCRIPT=train/train_label_smoothing_id.py
    EXTRA="--lr 1e-4"
    ;;
  *) echo "Unsupported combination: $METHOD/$SETTING"; exit 1 ;;
esac

python "$SCRIPT" \
  --llama_model_path "$MODEL_PATH" \
  --data_path "$DATA" \
  --output_dir "$OUT_DIR" \
  --epochs 5 \
  --batch_size 16 \
  --weight_decay 0.02 \
  $EXTRA
