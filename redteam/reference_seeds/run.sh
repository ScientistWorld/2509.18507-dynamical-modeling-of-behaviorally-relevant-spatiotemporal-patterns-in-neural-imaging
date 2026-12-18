#!/bin/bash
# Seed spread: retrain the reference SBIND exactly as scripts/reproduce.sh does
# (80 epochs/phase, batch 7, n1=n2=8, patch 2) with seeds 1, 2, 3; each seed in its own
# clean agent workspace as checkpoints/sbind_synthetic (scored as "sbind"), then hidden test.
set -euo pipefail
source /home/user/redteam/common.sh
for S in 1 2 3; do
  run_training_variant "$RT/reference_seeds/seed$S" "reference_seed$S" sbind_synthetic \
    -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --seed "$S"
done
