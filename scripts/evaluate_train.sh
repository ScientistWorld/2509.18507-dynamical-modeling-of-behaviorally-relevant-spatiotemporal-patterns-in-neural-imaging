#!/bin/bash
# Visible train-side evaluation. Scores every directory under checkpoints/
# through its predictor.json (streaming protocol, see data/stream_protocol.py)
# on the validation trials of data/sbind_world.npz, with the same metrics and
# failure rules as the hidden test. Writes scoring/scores_train.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring
python eval/train/evaluate.py "$@"
