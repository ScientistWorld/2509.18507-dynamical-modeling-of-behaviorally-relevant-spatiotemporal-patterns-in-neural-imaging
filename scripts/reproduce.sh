#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

bash scripts/download.sh
rm -rf checkpoints/baseline_pca_ridge checkpoints/sbind_synthetic checkpoints/sbind_noatt
python -m baseline.persistence
python -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --outdir checkpoints/sbind_synthetic
python -m method.train_sbind --epochs 80 --batch-size 7 --n1 8 --n2 8 --patch-size 2 --no-attention --outdir checkpoints/sbind_noatt
bash scripts/evaluate.sh
