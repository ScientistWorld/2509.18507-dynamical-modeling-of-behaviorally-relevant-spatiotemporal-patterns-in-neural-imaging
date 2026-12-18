#!/bin/bash
# SHORTCUT (degenerate): copy the input frame as the next-frame prediction, constant behavior.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_degenerate_copy_input"
make_ws shortcut_degenerate_copy_input
(cd "$WS" && python "$OUT/make.py" data/downloads/synthetic_sbind.npz checkpoints/copy_input/predictions.npz) > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
