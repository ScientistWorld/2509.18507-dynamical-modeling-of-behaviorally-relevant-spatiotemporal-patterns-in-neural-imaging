#!/bin/bash
# SHORTCUT (task failure): PCA-ridge neural predictions with behavior decoding abandoned.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_task_failure_zero_behavior"
make_ws shortcut_task_failure_zero_behavior
(cd "$WS" && python -m baseline.persistence --outdir tmp_baseline) > "$OUT/make.log" 2>&1
(cd "$WS" && python "$OUT/make.py" tmp_baseline/predictions.npz checkpoints/neural_only/predictions.npz) >> "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
