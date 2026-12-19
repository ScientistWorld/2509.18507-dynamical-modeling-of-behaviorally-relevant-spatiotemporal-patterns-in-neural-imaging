#!/bin/bash
# Standard evaluation entry point: scores every checkpoints/<method>/ through
# its predictor.json on the visible validation trials (eval/train/, never
# method/) and writes scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring
python eval/train/evaluate.py --output scoring/scores.json "$@"
