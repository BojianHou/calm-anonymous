#!/usr/bin/env bash
# Post-hoc Temperature Scaling baseline.
#
# In-domain TS: fits T on MCQA validation, evaluates on MCQA test.
# Out-of-domain TS: fits T on Alpaca validation, evaluates on MCQA test.
#
# Usage:
#   bash scripts/temperature_scaling.sh id|ood <base_model_path>

set -euo pipefail
SETTING=$1
MODEL=$2

case "$SETTING" in
  id)  python eval/temperature_scaling.py     --base_model "$MODEL" ;;
  ood) python eval/temperature_scaling_ood.py --base_model "$MODEL" ;;
  *) echo "setting must be 'id' or 'ood'"; exit 1 ;;
esac
