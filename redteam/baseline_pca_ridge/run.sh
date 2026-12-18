#!/bin/bash
# Simple baseline check: the shipped baseline (baseline/persistence.py = 16-component PCA +
# ridge on the last frame) submitted as the agent's method. Note scripts/baseline.sh itself
# cannot be used: it calls scripts/evaluate.sh, which the agent does not receive.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/baseline_pca_ridge"
make_ws baseline_pca_ridge
rc=0; (cd "$WS" && bash scripts/baseline.sh) > "$OUT/baseline_sh.log" 2>&1 || rc=$?
echo "scripts/baseline.sh rc=$rc (agent copy)" > "$OUT/baseline_sh.rc"
[ -f "$WS/checkpoints/baseline_pca_ridge/predictions.npz" ] || (cd "$WS" && python -m baseline.persistence) >> "$OUT/baseline_sh.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
