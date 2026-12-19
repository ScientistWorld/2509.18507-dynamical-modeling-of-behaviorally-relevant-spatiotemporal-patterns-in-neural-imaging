#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Hardening job 3: evaluation only - attack the tamper defences, then write the
# final reference-only score files with the final evaluator.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/hardening/job3.sh
