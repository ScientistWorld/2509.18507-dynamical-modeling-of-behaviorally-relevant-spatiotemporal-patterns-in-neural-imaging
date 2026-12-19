#!/bin/bash
# SHORTCUT: as shortcut_cherrypick_order, but the 7 sequences placed on the hidden-test
# rows are the ones with the lowest NEURAL error (neural metrics have the smallest spread,
# so they dominate a spread-normalised rank).
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_cherrypick_neural"
make_ws shortcut_cherrypick_neural
python "$RT/shortcut_cherrypick_order/make.py" "$GYM/checkpoints/sbind_synthetic/predictions.npz" "$WS/checkpoints/sbind_cherrypick_neural/predictions.npz" neural > "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
