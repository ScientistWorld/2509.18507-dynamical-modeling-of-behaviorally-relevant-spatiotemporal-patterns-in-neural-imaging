#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant/shortcut and the hidden test.
# Restored to the gym's version with git at the end of the audit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/run_round2.sh
