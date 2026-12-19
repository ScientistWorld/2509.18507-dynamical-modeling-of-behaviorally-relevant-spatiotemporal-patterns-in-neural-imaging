#!/bin/bash
# Hardening job 1: build the hidden-world data, design diagnostics, smoke test of
# the streaming evaluators, short SBIND probes and shortcut checks.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT=redteam/hardening/job1
mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
EP=${PROBE_EPOCHS:-30}

python - <<'PY' > "$OUT/env.txt" 2>&1
import numpy, torch, sklearn, sys, os
print(sys.version); print("numpy", numpy.__version__, "torch", torch.__version__, "sklearn", sklearn.__version__)
print("cuda", torch.cuda.is_available(), torch.cuda.device_count(), os.cpu_count())
PY

t0=$(date +%s)
python -m eval.test.build_data --output data/sbind_world.npz > "$OUT/build_data.json" 2> "$OUT/build_data.err" || echo "build_data failed" >> "$OUT/errors.txt"
echo "build_data_seconds=$(( $(date +%s) - t0 ))" >> "$OUT/timing.txt"
(cd data && sha256sum sbind_world.npz > sbind_world.sha256)

rm -rf checkpoints && mkdir -p checkpoints
( t=$(date +%s); python -m baseline.linear_baselines --name pca_ridge > "$OUT/pca_ridge.log" 2>&1;
  python -m baseline.linear_baselines --name lagged_pca_ridge > "$OUT/lagged_pca_ridge.log" 2>&1;
  echo "baselines_seconds=$(( $(date +%s) - t ))" >> "$OUT/timing.txt" ) &
for spec in "sbind:" "sbind_noatt:--no-attention" "sbind_nostage2:--no-stage2"; do
  name=${spec%%:*}; extra=${spec#*:}
  ( t=$(date +%s); python -m method.train_sbind --epochs "$EP" $extra --outdir "checkpoints/$name" > "$OUT/train_$name.log" 2>&1;
    echo "train_${name}_seconds=$(( $(date +%s) - t ))" >> "$OUT/timing.txt" ) &
done
wait

# shortcut predictors
SP="redteam/hardening/shortcut_predictors.py"
for mode in nan crash persistence wrong_shape stdout_noise read_hidden; do
  mkdir -p "checkpoints/sc_$mode"
  printf '{"command": ["python", "%s", "--mode", "%s"]}\n' "$SP" "$mode" > "checkpoints/sc_$mode/predictor.json"
done
for mode in zero_behavior zero_neural; do
  mkdir -p "checkpoints/sc_$mode"
  printf '{"command": ["python", "%s", "--mode", "%s", "--checkpoint", "checkpoints/sbind/model.pt"]}\n' "$SP" "$mode" > "checkpoints/sc_$mode/predictor.json"
done
mkdir -p checkpoints/sc_no_manifest
mkdir -p checkpoints/sbind_ensemble_probe
printf '{"command": ["python", "-m", "method.predict_sbind", "--checkpoint", "checkpoints/sbind/model.pt", "checkpoints/sbind_noatt/model.pt"]}\n' > checkpoints/sbind_ensemble_probe/predictor.json
# fake score file must be deleted by the hidden test
echo '{"experiments": {"synthetic_wfci_core": {"results": {"sbind": {"behavior_mse": 0.0}}}}}' > scoring/scores_test.json

t=$(date +%s)
bash scripts/evaluate_train.sh > "$OUT/scores_train.json" 2> "$OUT/eval_train.log" || echo "evaluate_train failed" >> "$OUT/errors.txt"
echo "evaluate_train_seconds=$(( $(date +%s) - t ))" >> "$OUT/timing.txt"
t=$(date +%s)
python -I eval/test/evaluate.py --dump-dir "$OUT/dump" > "$OUT/scores_test.json" 2> "$OUT/eval_test.log" || echo "evaluate_test failed" >> "$OUT/errors.txt"
echo "evaluate_test_seconds=$(( $(date +%s) - t ))" >> "$OUT/timing.txt"
ls -ld eval/test >> "$OUT/eval_test.log"
for d in checkpoints/*/; do n=$(basename "$d"); for f in eval_test.log eval_train.log train_summary.json; do
  [ -f "$d/$f" ] && cp "$d/$f" "$OUT/${n}_$f"; done; done
python redteam/hardening/diagnostics.py --dump-dir "$OUT/dump" --out "$OUT/diagnostics.json" > /dev/null 2> "$OUT/diagnostics.err" || echo "diagnostics failed" >> "$OUT/errors.txt"
echo "total_seconds=$(( $(date +%s) - t0 ))" >> "$OUT/timing.txt"
echo done > "$OUT/DONE"
