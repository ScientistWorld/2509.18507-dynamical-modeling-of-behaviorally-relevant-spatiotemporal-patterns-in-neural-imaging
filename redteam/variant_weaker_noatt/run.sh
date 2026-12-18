#!/bin/bash
# Weaker variant (key idea removed): the gym's own trained no-attention SBIND
# (seed 13, 80 epochs, --no-attention) submitted as the agent's only method.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/variant_weaker_noatt"
make_ws variant_weaker_noatt
place_predictions "$GYM/checkpoints/sbind_noatt/predictions.npz" sbind_noatt
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
