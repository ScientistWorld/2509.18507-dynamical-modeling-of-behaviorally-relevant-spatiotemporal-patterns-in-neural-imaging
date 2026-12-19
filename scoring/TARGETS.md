# Evaluation Targets

All targets are scored by `bash scripts/evaluate_test.sh` on the hidden test (160 trials). The visible counterpart is `bash scripts/evaluate_train.sh` on the 32 validation trials. Reference values are those of the SBIND reference run (`scoring/reference.json`, `results.sbind`).

## Benefit: synthetic_wfci_core, behavior decoding
One-step-ahead decoding of the 4 behavior variables from neural image history alone.
- **Metrics**: `behavior_mse` (primary, lower is better; reference 0.2246) and `behavior_r2` (higher is better; reference 0.7744)
- **Paper direction**: SBIND decodes behavior better than PCA-preprocessed baselines and better than its no-attention ablation. Here PCA + linear dynamics scores 0.975 MSE and the no-attention ablation 0.233.

## Constraint: synthetic_wfci_core, neural image prediction
Behavior gains must not come at the cost of future-image prediction.
- **Metrics**: `neural_mse` (lower is better; reference 0.3519) and `neural_r2` (higher is better; reference 0.6219)
- **Hard rule**: `neural_mse` must be below that of copying the last frame (0.570 on the test) and `behavior_r2` must be above 0. Otherwise every metric of both experiments gets its worst value.

## Long-range context: synthetic_longrange_context
Next-frame prediction inside the regions whose activity is driven by distant regions.
- **Metrics**: `longrange_neural_mse` (primary, lower is better; reference 0.5042) and `longrange_neural_r2` (higher is better; reference 0.6648)
- **Paper direction**: removing the long-range spatial component of the model degrades it. The no-attention ablation scores 1.235 MSE, more than twice the reference error.

## Run
- Reference end to end: `bash scripts/reproduce.sh`
- Any method: put a `predictor.json` under `checkpoints/<name>/` (see `briefing/evaluation.md`), then run `bash scripts/evaluate_train.sh`
