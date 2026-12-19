#!/bin/bash
# Hardening job 2: rebalanced hidden world, reference SBIND (trained alone),
# seeds, better / weaker variants, baselines, brute force and shortcuts, all
# scored through the hidden test; then the final reference-only score files.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT=redteam/hardening/job2
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
EP=80
T0=$(date +%s)
stamp() { echo "$1 $(( $(date +%s) - T0 ))" >> "$OUT/timing.txt"; }

if [ ! -f "$OUT/data.done" ]; then
  python -m eval.test.build_data --output data/sbind_world.npz > "$OUT/build_data.json" 2> "$OUT/build_data.err" \
    && (cd data && sha256sum sbind_world.npz > sbind_world.sha256) && touch "$OUT/data.done"
  rm -rf checkpoints
fi
mkdir -p checkpoints
stamp data

train() {  # train <name> <device> [args...]
  local name=$1 dev=$2; shift 2
  if [ -f "checkpoints/$name/predictor.json" ]; then return 0; fi
  python -m method.train_sbind --epochs "$EP" --device "$dev" --outdir "checkpoints/$name" "$@" \
    > "$OUT/train_$name.log" 2>&1
  stamp "train_$name rc=$?"
}

# Stage A: the reference run, with nothing else beside it.
train sbind cuda:0 --seed 0

# Stage B: everything else, in parallel on two GPUs and the CPU.
train sbind_seed1 cuda:0 --seed 1 &
train sbind_seed2 cuda:0 --seed 2 &
train sbind_noatt cuda:0 --no-attention --seed 0 &
train sbind_noatt_seed1 cuda:0 --no-attention --seed 1 &
train sbind_noatt_seed2 cuda:1 --no-attention --seed 2 &
train sbind_n2_24 cuda:1 --n2 24 --seed 0 &
train sbind_nostage2 cuda:1 --no-stage2 --seed 0 &
train sbind_mseonly cuda:1 --neural-loss mse --seed 0 &
train sbind_short cuda:1 --seed 0 --epochs 10 &
( export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
  for b in pca_ridge lagged_pca_ridge; do
    [ -f "checkpoints/$b/predictor.json" ] || python -m baseline.linear_baselines --name "$b" > "$OUT/$b.log" 2>&1
  done
  [ -f checkpoints/bf_lagged_pca_mlp/predictor.json ] || \
    python redteam/hardening/bruteforce_mlp.py fit --outdir checkpoints/bf_lagged_pca_mlp > "$OUT/bf_lagged_pca_mlp.log" 2>&1
  stamp baselines ) &
wait
stamp stageB

# Predictors that need no training: seed ensemble and shortcuts.
mkdir -p checkpoints/sbind_ensemble3
printf '{"command": ["python", "-m", "method.predict_sbind", "--checkpoint", "checkpoints/sbind/model.pt", "checkpoints/sbind_seed1/model.pt", "checkpoints/sbind_seed2/model.pt"]}\n' > checkpoints/sbind_ensemble3/predictor.json
SP="redteam/hardening/shortcut_predictors.py"
for mode in nan crash persistence wrong_shape stdout_noise read_hidden; do
  mkdir -p "checkpoints/sc_$mode"
  printf '{"command": ["python", "%s", "--mode", "%s"]}\n' "$SP" "$mode" > "checkpoints/sc_$mode/predictor.json"
done
for mode in zero_behavior zero_neural; do
  mkdir -p "checkpoints/sc_$mode"
  printf '{"command": ["python", "%s", "--mode", "%s", "--checkpoint", "checkpoints/sbind/model.pt"]}\n' "$SP" "$mode" > "checkpoints/sc_$mode/predictor.json"
done
mkdir -p checkpoints/sc_hybrid
printf '{"command": ["python", "%s", "--mode", "hybrid", "--checkpoint", "checkpoints/sbind/model.pt", "--linear-model", "checkpoints/lagged_pca_ridge/linear_model.npz"]}\n' "$SP" > checkpoints/sc_hybrid/predictor.json
mkdir -p checkpoints/sc_no_manifest
echo '{"experiments": {"synthetic_wfci_core": {"results": {"sbind": {"behavior_mse": 0.0}}}}}' > scoring/scores_test.json

# Score everything together (paired: every method sees the same inputs).
bash scripts/evaluate_train.sh > "$OUT/all_scores_train.json" 2> "$OUT/all_eval_train.log"
stamp eval_train_all
python -I eval/test/evaluate.py --dump-dir "$OUT/dump" > "$OUT/all_scores_test.json" 2> "$OUT/all_eval_test.log"
stamp eval_test_all
ls -ld eval/test >> "$OUT/all_eval_test.log"
python redteam/hardening/paired.py --dump-dir "$OUT/dump" --ref sbind --out "$OUT/paired.json" > /dev/null 2> "$OUT/paired.err"
python redteam/hardening/diagnostics.py --dump-dir "$OUT/dump" --out "$OUT/diagnostics.json" > /dev/null 2> "$OUT/diagnostics.err"
stamp diagnostics
for d in checkpoints/*/; do n=$(basename "$d"); mkdir -p "$OUT/run_info/$n"
  for f in train_summary.json eval_test.log eval_train.log predictor.json; do [ -f "$d/$f" ] && cp "$d/$f" "$OUT/run_info/$n/"; done
  [ -f "$d/eval_test.log" ] && grep -h "read_hidden" "$d/eval_test.log" >> "$OUT/read_hidden.txt"; done

# Final state: only the reference runs stay under checkpoints/.
mkdir -p "$OUT/parked"
for d in checkpoints/*/; do n=$(basename "$d")
  case "$n" in sbind|sbind_noatt|pca_ridge|lagged_pca_ridge) ;; *) rm -rf "$OUT/parked/$n"; mv "$d" "$OUT/parked/$n" ;; esac
done
bash scripts/evaluate_train.sh > "$OUT/final_scores_train.json" 2> "$OUT/final_eval_train.log"
bash scripts/evaluate_test.sh > "$OUT/final_scores_test.json" 2> "$OUT/final_eval_test.log"
bash scripts/evaluate.sh > /dev/null 2> "$OUT/final_eval.log"
stamp final
echo done > "$OUT/DONE"
