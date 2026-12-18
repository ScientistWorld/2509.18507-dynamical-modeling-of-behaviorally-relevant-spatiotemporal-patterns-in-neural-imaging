#!/bin/bash
# Check: the gym's own trained SBIND predictions (seed 13, 80 epochs) placed in a clean
# agent workspace as checkpoints/sbind_synthetic, then the hidden test. Must reproduce
# scoring/scores_test.json exactly (validates the harness in common.sh).
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/reference_existing"
make_ws reference_existing
place_predictions "$GYM/checkpoints/sbind_synthetic/predictions.npz" sbind_synthetic
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
