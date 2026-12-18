#!/bin/bash
# Weaker variant (less training): reference SBIND with 8 epochs per phase instead of 80.
set -euo pipefail
source /home/user/redteam/common.sh
for S in 1; do
  run_training_variant "$RT/variant_weaker_short_training/seed$S" "short_seed$S" sbind_short \
    -m method.train_sbind --epochs 8 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --seed "$S"
done
