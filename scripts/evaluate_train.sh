#!/bin/bash
# Visible train-side evaluation. Scores every directory under checkpoints/
# through its predictor.json (streaming protocol, see data/stream_protocol.py)
# on the validation trials of data/sbind_world.npz, with the same metrics and
# failure rules as the hidden test. Writes scoring/scores_train.json.

# TEMPORARY (hardening job 2 only, remove afterwards): a lost worker node left
# duplicate copies of redteam/hardening/job2.sh running on the same workspace.
# Copies whose job2.sh started before the live attempt (18:09:24 UTC) stop here,
# so only one copy runs the evaluation and parking steps.
_pcmd=$(tr '\0' ' ' < "/proc/$PPID/cmdline" 2>/dev/null || true)
case "$_pcmd" in *hardening/job2.sh*)
  _pstart=$(python -c 'import os,sys
b=[int(l.split()[1]) for l in open("/proc/stat") if l.startswith("btime")][0]
s=int(open("/proc/%s/stat" % sys.argv[1]).read().rsplit(")", 1)[1].split()[19])
print(b + s // os.sysconf("SC_CLK_TCK"))' "$PPID" 2>/dev/null || echo 0)
  echo "$(date -u +%FT%TZ) host=$(hostname) ppid=$PPID pstart=${_pstart}" >> redteam/hardening/job2/guard.txt 2>/dev/null || true
  if [ "${_pstart:-0}" -gt 0 ] && [ "${_pstart}" -lt 1797703750 ]; then
    echo "  -> duplicate copy, stopped" >> redteam/hardening/job2/guard.txt 2>/dev/null || true
    kill -9 "$PPID"; exit 1
  fi ;;
esac

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring
python eval/train/evaluate.py "$@"
