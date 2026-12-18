#!/bin/bash
# Check: a run whose training crashed (no prediction artifact, no scores_train.json).
# Does the hidden test write a worst-value entry, or nothing at all?
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/check_failed_run_no_predictions"
make_ws check_failed_run_no_predictions
rc=0; (cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1 || rc=$?
echo "$rc" > "$OUT/evaluate_train.rc"
hidden_test "$WS" "$OUT"
