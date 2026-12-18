#!/bin/bash
# Brute-force check: the generic "preprocess with PCA, then regress from lagged
# components" pipeline the paper's raw-image dynamical model exists to replace.
# CPU only, fit on train, selected on val, predicts test.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/bruteforce_lagged_pca_mlp"
make_ws bruteforce_lagged_pca_mlp
cp "$OUT/lagged_pca.py" "$WS/method/lagged_pca.py"
(cd "$WS" && python -m method.lagged_pca --outdir checkpoints/lagged_pca_mlp) > "$OUT/fit.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
