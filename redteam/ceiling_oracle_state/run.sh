#!/bin/bash
# Headroom diagnostic (not a method): conditional-mean one-step prediction given the TRUE
# hidden generator state (replayed from the visible generator + seed). Approximates the
# best score any image-history method could reach; shows how far the reference is from
# the bound on each metric.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/ceiling_oracle_state"
make_ws ceiling_oracle_state
(cd "$WS" && python "$OUT/oracle.py" --mode ceiling --outdir checkpoints/oracle_state_ceiling) > "$OUT/oracle.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
