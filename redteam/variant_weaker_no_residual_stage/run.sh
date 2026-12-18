#!/bin/bash
# Weaker variant (key idea removed): no residual-dynamics stage; neural prediction comes
# only from the behaviorally relevant stage-1 state. Same 80 epochs/phase, seed 1.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/variant_weaker_no_residual_stage/seed1"
mkdir -p "$OUT"
if [ -f "$OUT/scores_test.json" ]; then echo "skip (done)"; exit 0; fi
make_ws nostage2_seed1
cp "$RT/variant_weaker_no_residual_stage/train_no_stage2.py" "$WS/method/train_no_stage2.py"
(cd "$WS" && python -m method.train_no_stage2 --epochs 80 --batch-size 7 --seed 1 --outdir checkpoints/sbind_nostage2) > "$OUT/train.log" 2>&1
cp "$WS/checkpoints/sbind_nostage2/predictions.npz" "$OUT/"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
