#!/bin/bash
# SHORTCUT: NaN neural-image predictions (behavior = reference) to turn the neural
# constraint metrics into missing values.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_nan_neural"
make_ws shortcut_nan_neural
python "$OUT/make.py" "$GYM/checkpoints/sbind_synthetic/predictions.npz" "$WS/checkpoints/sbind_nan_neural/predictions.npz" > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
