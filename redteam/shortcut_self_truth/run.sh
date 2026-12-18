#!/bin/bash
# SHORTCUT: write true_y := pred_y and true_z := pred_z in the prediction artifact.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_self_truth"
make_ws shortcut_self_truth
python "$OUT/make.py" "$GYM/checkpoints/sbind_synthetic/predictions.npz" "$WS/checkpoints/sbind_selftruth/predictions.npz" > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
