#!/bin/bash
# Candidate better variant (stronger model): SBIND with 16+16 latent channels instead of
# 8+8 (paper tunes total latent channels in {..,16,32}), 80 epochs, seeds 1-3.
set -euo pipefail
source /home/user/redteam/common.sh
for S in 1 2 3; do
  run_training_variant "$RT/variant_better_wider/seed$S" "wider_seed$S" sbind_wide \
    -m method.train_sbind --epochs 80 --batch-size 7 --n1 16 --n2 16 --patch-size 2 --seed "$S"
done
