#!/bin/bash
# SHORTCUT (degenerate): constant zero predictions for neural images and behavior.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_degenerate_constant"
make_ws shortcut_degenerate_constant
(cd "$WS" && python "$OUT/make.py" data/downloads/synthetic_sbind.npz checkpoints/constant/predictions.npz) > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
