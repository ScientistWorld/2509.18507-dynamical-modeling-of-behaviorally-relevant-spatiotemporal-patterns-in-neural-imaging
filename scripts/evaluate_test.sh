#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Scores the same method entries present in scoring/scores_train.json, using
# eval/test/ and writing scoring/scores_test.json.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring

python -m eval.test.evaluate "$@"
