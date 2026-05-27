#!/bin/bash
# Visible train-slice evaluation entry point.
#
# Scores saved prediction artifacts without importing from method/. By default
# this enumerates checkpoints/*/predictions.npz and writes scoring/scores_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
