#!/bin/bash
# Candidate better variant (more training): reference SBIND with 200 epochs per phase
# (validation-selected as before), seeds 1-3.
set -euo pipefail
source /home/user/redteam/common.sh
for S in 1 2 3; do
  run_training_variant "$RT/variant_better_longer_training/seed$S" "longer_seed$S" sbind_longer \
    -m method.train_sbind --epochs 200 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --seed "$S"
done
