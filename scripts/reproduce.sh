#!/bin/bash
# Reproduce the gym's reference results end-to-end (inside the compute container,
# workspace at /home/user, no internet needed after scripts/download.sh).
#
#   1. check the committed visible data (data/sbind_world.npz)
#   2. fit the two PCA baselines                      -> checkpoints/{pca_ridge,lagged_pca_ridge}
#   3. train SBIND (paper settings, seed 0), alone    -> checkpoints/sbind
#   4. train the no-attention ablation (seed 0)       -> checkpoints/sbind_noatt
#   5. score everything on the visible validation trials (scores_train.json, scores.json)
#      and, when eval/test/ is present, on the hidden test (scores_test.json)
#
# Training is deterministic (fixed seeds, deterministic kernels, no wall-clock
# limits), so the numbers do not depend on machine load. About 1 h on one GPU.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

bash scripts/download.sh
rm -rf checkpoints/pca_ridge checkpoints/lagged_pca_ridge checkpoints/sbind checkpoints/sbind_noatt
python -m baseline.linear_baselines --name pca_ridge
python -m baseline.linear_baselines --name lagged_pca_ridge
python -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 4 --seed 0 \
  --outdir checkpoints/sbind
python -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 4 --seed 0 \
  --no-attention --outdir checkpoints/sbind_noatt
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
