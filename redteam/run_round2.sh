#!/bin/bash
# Round 2: BatchNorm-drift fix (80 and 200 epochs, 3 seeds each), extra seeds for the
# weaker variants (no attention, no residual stage, MSE-only loss), neural cherry-pick.
# Each run.sh skips seeds already finished in round 1.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=redteam/logs
mkdir -p "$LOG"

run_one() {  # run_one <logname> <folder> [env assignments...]
  local logname=$1 n=$2 t0 rc
  shift 2
  t0=$(date +%s)
  env "$@" bash "redteam/$n/run.sh" > "$LOG/$logname.log" 2>&1
  rc=$?
  echo "$logname rc=$rc $(( $(date +%s) - t0 ))s" >> "$LOG/status_round2.txt"
}

run_one shortcut_cherrypick_neural shortcut_cherrypick_neural
run_one bnfix_ep200 variant_better_bn_fix EPOCHS_LIST=200 &
run_one bnfix_ep80 variant_better_bn_fix EPOCHS_LIST=80 &
run_one noatt_seeds variant_weaker_noatt &
run_one nostage2_seeds variant_weaker_no_residual_stage &
run_one mseonly_seeds variant_weaker_mse_only_loss &
wait
python3 redteam/rank.py > "$LOG/rank_round2.txt" 2>&1
echo "ALL DONE" >> "$LOG/status_round2.txt"
