#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB (procedural local benchmark)
# Estimated disk usage after extraction: < 50 MB
#
# The benchmark data are procedural and are generated into workspace-local
# paths so a fresh clone can reproduce the environment without external files.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p data/downloads

DATA_VERSION=3
VERSION_FILE=data/downloads/synthetic_sbind.version

if [ ! -e data/downloads/synthetic_sbind.npz ] || [ ! -e "$VERSION_FILE" ] || [ "$(cat "$VERSION_FILE")" != "$DATA_VERSION" ]; then
  python data/synthetic_sbind_data.py --output data/downloads/synthetic_sbind.npz
  printf '%s\n' "$DATA_VERSION" > "$VERSION_FILE"
fi
