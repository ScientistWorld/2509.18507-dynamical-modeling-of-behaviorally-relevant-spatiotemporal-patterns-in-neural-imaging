#!/bin/bash
# Better variant (a real fix): reference SBIND config, but frozen modules stay in eval
# mode during later training phases (no BatchNorm drift in the frozen behavior path).
# 80 epochs/phase (as reference) and 200 epochs/phase, seeds 1-3 each.
set -euo pipefail
source /home/user/redteam/common.sh
FIX="$RT/variant_better_bn_fix/train_sbind_bnfix.py"
EPOCHS_LIST="${EPOCHS_LIST:-80 200}"
for E in $EPOCHS_LIST; do
  for S in 1 2 3; do
    OUT="$RT/variant_better_bn_fix/ep${E}_seed$S"
    if [ -f "$OUT/scores_test.json" ]; then echo "skip $OUT"; continue; fi
    mkdir -p "$OUT"
    make_ws "bnfix_ep${E}_seed$S"
    cp "$FIX" "$WS/method/train_sbind_bnfix.py"
    t0=$(date +%s)
    (cd "$WS" && python -m method.train_sbind_bnfix --epochs "$E" --batch-size 7 --n1 8 --n2 8 --patch-size 2 --seed "$S" --outdir checkpoints/sbind_bnfix) > "$OUT/train.log" 2>&1
    echo "train_seconds=$(( $(date +%s) - t0 ))" > "$OUT/train_time.txt"
    cp "$WS/checkpoints/sbind_bnfix/predictions.npz" "$WS/checkpoints/sbind_bnfix/train_summary.json" "$OUT/"
    (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
    hidden_test "$WS" "$OUT"
  done
done
