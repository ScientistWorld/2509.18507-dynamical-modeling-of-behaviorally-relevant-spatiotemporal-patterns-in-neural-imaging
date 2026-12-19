#!/bin/bash
# Job script (runs inside the container, workspace at /home/user, no internet).
# Hardening job 1: build the hidden-world data and run design / smoke checks.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash redteam/hardening/job1.sh
