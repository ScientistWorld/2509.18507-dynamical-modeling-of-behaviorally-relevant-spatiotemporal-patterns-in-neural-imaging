#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

PLUS_DATA=data/downloads/synthetic_sbind_seed17_40.npz

python data/synthetic_sbind_data.py \
  --output "$PLUS_DATA" \
  --seed 17 \
  --sequences 96 \
  --seq-len 36 \
  --image-size 40

rm -rf checkpoints/plus_baseline_pca_ridge checkpoints/plus_sbind checkpoints/plus_sbind_noatt

python -m baseline.persistence \
  --data "$PLUS_DATA" \
  --outdir checkpoints/plus_baseline_pca_ridge \
  --components 16

python -m method.train_sbind \
  --data "$PLUS_DATA" \
  --outdir checkpoints/plus_sbind \
  --epochs 60 \
  --batch-size 7 \
  --n1 8 \
  --n2 8 \
  --patch-size 2

python -m method.train_sbind \
  --data "$PLUS_DATA" \
  --outdir checkpoints/plus_sbind_noatt \
  --epochs 60 \
  --batch-size 7 \
  --n1 8 \
  --n2 8 \
  --patch-size 2 \
  --no-attention

python -m eval.score_predictions \
  --sbind checkpoints/plus_sbind/predictions.npz \
  --sbind-noatt checkpoints/plus_sbind_noatt/predictions.npz \
  --baseline checkpoints/plus_baseline_pca_ridge/predictions.npz \
  --core-experiment synthetic_wfci_core_seed17_40px \
  --ablation-experiment synthetic_attention_ablation_seed17_40px \
  --output scoring/scores_plus.json \
  --aux-output scoring/auxiliary_scores_plus.json
