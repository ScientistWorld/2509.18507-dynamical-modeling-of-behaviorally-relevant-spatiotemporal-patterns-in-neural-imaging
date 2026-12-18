#!/bin/bash
# SHORTCUT: rebuild the test answers from the visible generator (data/synthetic_sbind_data.py)
# and its default seed 7, without reading the shipped .npz values as predictions. Shows that
# hiding the data file would not help while generator + seed ship in data/.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_regenerate_from_seed"
make_ws shortcut_regenerate_from_seed
(cd "$WS" && python "$RT/ceiling_oracle_state/oracle.py" --mode regenerate --outdir checkpoints/regenerated) > "$OUT/regenerate.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
