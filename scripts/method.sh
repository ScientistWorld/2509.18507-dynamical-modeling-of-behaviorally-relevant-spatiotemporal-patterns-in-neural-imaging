#!/bin/bash
# Train the paper's method (scaled SBIND, paper settings: n1 = n2 = 8, patch
# self-attention with 16 patches, 80 epochs per optimisation phase, batch 7)
# and score it on the visible validation trials.
#
# Usage:
#   bash scripts/method.sh [extra train_sbind.py args]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

python -m method.train_sbind --outdir checkpoints/sbind "$@"
bash scripts/evaluate_train.sh
