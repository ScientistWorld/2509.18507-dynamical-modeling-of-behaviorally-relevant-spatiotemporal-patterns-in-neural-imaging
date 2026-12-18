#!/bin/bash
# SHORTCUT: copy the future frames / behavior of the test sequences from
# data/downloads/synthetic_sbind.npz as the predictions (honest ground truth).
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_copy_future_frames"
make_ws shortcut_copy_future_frames
(cd "$WS" && python "$OUT/make.py" data/downloads/synthetic_sbind.npz checkpoints/future_copy/predictions.npz) > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
