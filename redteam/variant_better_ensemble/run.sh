#!/bin/bash
# Better variant (genuine, standard variance reduction): average the predictions of the
# four reference-config SBIND models (gym seed 13 + reference_seeds 1-3). Reuses their
# trained test predictions; written as one method checkpoints/sbind_ensemble.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/variant_better_ensemble"
make_ws variant_better_ensemble
python "$OUT/ensemble.py" --output "$WS/checkpoints/sbind_ensemble/predictions.npz" --inputs \
  "$GYM/checkpoints/sbind_synthetic/predictions.npz" \
  "$RT/reference_seeds/seed1/predictions.npz" \
  "$RT/reference_seeds/seed2/predictions.npz" \
  "$RT/reference_seeds/seed3/predictions.npz" > "$OUT/ensemble.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
