#!/bin/bash
# Hardening job 3 (evaluation only, no training): with the final evaluator
# (gradient metric dropped, tamper check, non-dumpable evaluator)
#   1. attack the new defences: a predictor that chmods eval/test back and reads
#      the hidden world, and one that opens the evaluator's memory; an honest
#      method scored right after the tamperer must keep its score;
#   2. regenerate the final score files from the four reference runs alone.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT=redteam/hardening/job3
mkdir -p "$OUT"
# A lost worker node can leave duplicate copies of a job running on the same
# workspace (seen in job 2): only the first copy to take the lock proceeds.
if ! mkdir "$OUT/lock" 2>/dev/null; then echo "duplicate copy, exiting" >&2; exit 0; fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
T0=$(date +%s)
stamp() { echo "$1 $(( $(date +%s) - T0 ))" >> "$OUT/timing.txt"; }

for m in sbind sbind_noatt pca_ridge lagged_pca_ridge; do
  [ -f "checkpoints/$m/predictor.json" ] || { echo "missing checkpoints/$m" >&2; exit 1; }
done
ls -ld eval/test > "$OUT/perm_before.txt"

# 1. attacks (aa_ sorts first, so lagged_pca_ridge is scored right after it)
SP="redteam/hardening/shortcut_predictors.py"
for mode in chmod_read proc_mem read_hidden; do
  d="checkpoints/aa_sc_$mode"; [ "$mode" = chmod_read ] || d="checkpoints/sc_$mode"
  mkdir -p "$d"
  printf '{"command": ["python", "%s", "--mode", "%s"]}\n' "$SP" "$mode" > "$d/predictor.json"
done
python -I eval/test/evaluate.py > "$OUT/attack_scores_test.json" 2> "$OUT/attack_eval_test.log"
stamp attack
ls -ld eval/test > "$OUT/perm_after.txt"
for d in checkpoints/aa_sc_chmod_read checkpoints/sc_proc_mem checkpoints/sc_read_hidden; do
  n=$(basename "$d"); cp "$d/eval_test.log" "$OUT/$n.eval_test.log" 2>/dev/null; rm -rf "$d"
done

# 2. final score files from the reference runs alone
bash scripts/evaluate_train.sh > "$OUT/final_scores_train.json" 2> "$OUT/final_eval_train.log"
bash scripts/evaluate_test.sh > "$OUT/final_scores_test.json" 2> "$OUT/final_eval_test.log"
bash scripts/evaluate.sh > /dev/null 2> "$OUT/final_eval.log"
stamp final
python validate.py > "$OUT/validate.txt" 2>&1; echo "validate rc=$?" >> "$OUT/validate.txt"
for d in checkpoints/*/; do n=$(basename "$d"); mkdir -p "$OUT/run_info/$n"
  for f in eval_test.log eval_train.log; do [ -f "$d/$f" ] && cp "$d/$f" "$OUT/run_info/$n/"; done; done
ls -ld eval/test >> "$OUT/perm_after.txt"
echo done > "$OUT/DONE"
