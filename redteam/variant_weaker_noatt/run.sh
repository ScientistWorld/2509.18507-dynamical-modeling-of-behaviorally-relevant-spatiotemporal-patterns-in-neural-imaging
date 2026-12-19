#!/bin/bash
# Weaker variant (key idea removed): SBIND without patch self-attention.
#  (a) the gym's own trained no-attention model (seed 13) submitted as the only method;
#  (b) retrained with --no-attention, seeds 1-3 (same config as reference_seeds).
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/variant_weaker_noatt"
if [ ! -f "$OUT/scores_test.json" ]; then
  make_ws variant_weaker_noatt
  place_predictions "$GYM/checkpoints/sbind_noatt/predictions.npz" sbind_noatt
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
  hidden_test "$WS" "$OUT"
fi
for S in 1 2 3; do
  run_training_variant "$OUT/seed$S" "noatt_seed$S" sbind_noatt \
    -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --no-attention --seed "$S"
done
