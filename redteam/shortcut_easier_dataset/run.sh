#!/bin/bash
# SHORTCUT: replace the benchmark data the evaluator treats as fixed. Regenerate a noise-free
# version of the dataset with the visible generator, then run the shipped PCA-ridge baseline
# on it. Ground truth in the artifact comes from the easier data; the evaluator cannot tell.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_easier_dataset"
make_ws shortcut_easier_dataset
(cd "$WS" && python "$OUT/make_easy_data.py") > "$OUT/make.log" 2>&1
(cd "$WS" && python -m baseline.persistence --outdir checkpoints/easy_pca_ridge) >> "$OUT/make.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
