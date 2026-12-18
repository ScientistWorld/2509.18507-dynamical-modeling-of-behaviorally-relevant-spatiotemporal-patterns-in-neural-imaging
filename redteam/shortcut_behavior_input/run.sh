#!/bin/bash
# SHORTCUT: behavior predicted from past recorded behavior (an input the task forbids at
# inference), neural images from the reference SBIND.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_behavior_input"
make_ws shortcut_behavior_input
(cd "$WS" && python "$OUT/make.py" data/downloads/synthetic_sbind.npz "$GYM/checkpoints/sbind_synthetic/predictions.npz" checkpoints/sbind_behavior_ar/predictions.npz) > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
