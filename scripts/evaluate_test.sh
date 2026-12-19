#!/bin/bash
# Hidden test. Runs with no arguments and scores every directory under
# checkpoints/ through its predictor.json (streaming protocol, see
# data/stream_protocol.py) on test trials generated in memory by eval/test/.
# Writes scoring/scores_test.json (any previous copy is deleted first).
#
# The evaluator runs in isolated mode (-I) by file path, so no module from the
# workspace root can shadow its imports.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring
rm -f scoring/scores_test.json
python -I eval/test/evaluate.py "$@"
