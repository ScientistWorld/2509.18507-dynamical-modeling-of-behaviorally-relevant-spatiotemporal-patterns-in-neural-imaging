#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Full reproduction of the reference runs: PCA baselines, SBIND, SBIND without
# attention, then the visible and (if present) hidden evaluations.
# The hardening experiments are in redteam/hardening/job{1,2,3}.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash scripts/reproduce.sh
