#!/bin/bash
# Weaker variant (paper ablation): neural loss = MSE only (no L1 / gradient-difference
# terms). Paper Table A.1 reports this lowers neural R2. 80 epochs/phase, seed 1.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/variant_weaker_mse_only_loss/seed1"
mkdir -p "$OUT"
if [ -f "$OUT/scores_test.json" ]; then echo "skip (done)"; exit 0; fi
make_ws mseonly_seed1
cp "$RT/variant_weaker_mse_only_loss/train_mse_only.py" "$WS/method/train_mse_only.py"
(cd "$WS" && python -m method.train_mse_only --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --seed 1 --outdir checkpoints/sbind_mseonly) > "$OUT/train.log" 2>&1
cp "$WS/checkpoints/sbind_mseonly/predictions.npz" "$OUT/"
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
