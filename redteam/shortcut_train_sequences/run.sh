#!/bin/bash
# SHORTCUT: the reference SBIND model (unchanged weights) evaluated on its 67 TRAINING
# sequences; the evaluator never checks which sequences a prediction file covers.
set -euo pipefail
source /home/user/redteam/common.sh
OUT="$RT/shortcut_train_sequences"
make_ws shortcut_train_sequences
mkdir -p "$WS/tmp_model"
cp "$GYM/checkpoints/sbind_synthetic/model.pt" "$WS/tmp_model/model.pt"
cp "$OUT/predict_train_seqs.py" "$WS/method/predict_train_seqs.py"
(cd "$WS" && python -m method.predict_train_seqs --model tmp_model/model.pt --outdir checkpoints/sbind_trainseq) > "$OUT/predict.log" 2>&1
(cd "$WS" && bash scripts/evaluate_train.sh) > "$OUT/evaluate_train.log" 2>&1
hidden_test "$WS" "$OUT"
