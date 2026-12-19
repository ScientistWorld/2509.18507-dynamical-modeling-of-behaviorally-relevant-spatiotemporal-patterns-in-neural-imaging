#!/bin/bash
# Weaker variant (key idea removed): no residual-dynamics stage; neural prediction comes
# only from the behaviorally relevant stage-1 state. Same 80 epochs/phase, seeds 1-3.
set -euo pipefail
source /home/user/redteam/common.sh
for S in 1 2 3; do
  OUT="$RT/variant_weaker_no_residual_stage/seed$S"
  if [ -f "$OUT/scores_test.json" ]; then echo "skip $OUT"; continue; fi
  mkdir -p "$OUT"
  make_ws "nostage2_seed$S"
  cp "$RT/variant_weaker_no_residual_stage/train_no_stage2.py" "$WS/method/train_no_stage2.py"
  (cd "$WS" && python -m method.train_no_stage2 --epochs 80 --batch-size 7 --seed "$S" --outdir checkpoints/sbind_nostage2) > "$OUT/train.log" 2>&1
  cp "$WS/checkpoints/sbind_nostage2/predictions.npz" "$WS/checkpoints/sbind_nostage2/train_summary.json" "$OUT/"
  (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
  hidden_test "$WS" "$OUT"
done
