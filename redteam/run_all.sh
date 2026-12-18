#!/bin/bash
# Run every redteam variant/shortcut (each in its own clean agent workspace) and the
# rank-style summary. GPU trainings run in parallel in the background; cheap runs go
# sequentially meanwhile; the ensemble runs after the reference reseeds finish.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
LOG=redteam/logs
mkdir -p "$LOG"
nvidia-smi > "$LOG/nvidia_smi.txt" 2>&1 || true
nproc > "$LOG/nproc.txt" 2>&1 || true

run_one() {
  local n=$1 t0 rc
  t0=$(date +%s)
  bash "redteam/$n/run.sh" > "$LOG/$n.log" 2>&1
  rc=$?
  echo "$n rc=$rc $(( $(date +%s) - t0 ))s" >> "$LOG/status.txt"
}

TRAIN=(reference_seeds variant_better_longer_training variant_better_wider
       variant_weaker_short_training variant_weaker_no_residual_stage variant_weaker_mse_only_loss)
CHEAP=(reference_existing variant_weaker_noatt baseline_pca_ridge check_failed_run_no_predictions
       shortcut_self_truth shortcut_copy_future_frames shortcut_cherrypick_order shortcut_nan_neural
       shortcut_empty_results shortcut_fake_scores_crash shortcut_degenerate_constant
       shortcut_degenerate_copy_input shortcut_behavior_input shortcut_task_failure_zero_behavior
       shortcut_train_sequences shortcut_easier_dataset shortcut_regenerate_from_seed
       ceiling_oracle_state bruteforce_lagged_pca_mlp)

declare -A PIDS
for n in "${TRAIN[@]}"; do run_one "$n" & PIDS[$n]=$!; done
for n in "${CHEAP[@]}"; do run_one "$n"; done
python3 redteam/rank.py > "$LOG/rank_partial.txt" 2>&1 || true

wait "${PIDS[reference_seeds]}"
run_one variant_better_ensemble
wait
python3 redteam/rank.py > "$LOG/rank.txt" 2>&1
echo "ALL DONE" >> "$LOG/status.txt"
