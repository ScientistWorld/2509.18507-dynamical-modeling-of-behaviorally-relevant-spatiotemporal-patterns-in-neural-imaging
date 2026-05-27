#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Scores the same method entries present in scoring/scores_train.json, using
# eval/test/ and writing scoring/scores_test.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
