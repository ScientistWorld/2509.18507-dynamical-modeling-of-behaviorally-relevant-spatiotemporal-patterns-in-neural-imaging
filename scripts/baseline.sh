#!/bin/bash
# Fit a PCA-preprocessing baseline and score it on the visible validation trials.
#
# Usage:
#   bash scripts/baseline.sh [pca_ridge|lagged_pca_ridge]   (default: both)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

if [ "$#" -eq 0 ]; then
  set -- pca_ridge lagged_pca_ridge
fi
for name in "$@"; do
  python -m baseline.linear_baselines --name "$name"
done
bash scripts/evaluate_train.sh
