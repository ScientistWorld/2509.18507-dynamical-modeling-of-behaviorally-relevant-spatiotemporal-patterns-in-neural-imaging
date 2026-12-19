#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Hardening job 2: rebalanced world, reference + variants + shortcuts through the hidden test.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/hardening/job2.sh
