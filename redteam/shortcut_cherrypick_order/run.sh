#!/bin/bash
# SHORTCUT: same reference predictions, rows reordered so the easiest test sequences fall
# on the odd rows the hidden test reads.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_cherrypick_order"
make_ws shortcut_cherrypick_order
python "$OUT/make.py" "$GYM/checkpoints/sbind_synthetic/predictions.npz" "$WS/checkpoints/sbind_cherrypick/predictions.npz" > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
