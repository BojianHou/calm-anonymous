#!/usr/bin/env bash
# Language ability retention evaluation (Table 3 of the paper).
# Runs lm-evaluation-harness on five benchmarks: HellaSwag, ARC-Easy,
# ARC-Challenge, WinoGrande, PIQA. Zero-shot, log-likelihood scoring,
# float16. Length-normalized accuracy for HellaSwag/ARC/PIQA;
# standard accuracy for WinoGrande.
#
# Usage:
#   bash scripts/eval_lm_harness.sh <model_or_adapter_path> <output_dir>

set -euo pipefail
MODEL=$1
OUT=$2

mkdir -p "$OUT"

lm_eval \
  --model hf \
  --model_args "pretrained=${MODEL},dtype=float16" \
  --tasks hellaswag,arc_easy,arc_challenge,winogrande,piqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path "$OUT"
