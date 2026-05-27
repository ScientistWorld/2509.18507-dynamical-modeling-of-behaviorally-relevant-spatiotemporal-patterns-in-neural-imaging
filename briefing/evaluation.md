## Metrics

The evaluation reads saved prediction artifacts containing `pred_y`, `true_y`, `pred_z`, and `true_z`.

Behavior decoding is scored with MSE and R2 for continuous behavior. Lower behavior MSE and higher behavior R2 are better. Neural image prediction is scored with MSE and R2 over one-step-ahead image frames. Lower neural MSE and higher neural R2 are better.

## Baselines and Targets

The paper reports WFCI1 SBIND behavior MSE 0.4955, behavior R2 0.5059, neural MSE 0.0414, and neural R2 0.8724. A representative paper baseline, DPAD with LocaNMF preprocessing, reports behavior MSE 0.5877, behavior R2 0.4128, neural MSE 0.0543, and neural R2 0.8697 on WFCI1.

This benchmark uses a scaled procedural neural-imaging dataset because the raw public neuroscience datasets are large and require substantial preprocessing. The score file keeps the same metric names and output contract.

## Evaluation Protocol

Run `scripts/download.sh` once to create the deterministic dataset, run a method that writes `checkpoints/<run>/predictions.npz`, then run `scripts/evaluate.sh`. The default evaluator scores the SBIND reproduction in `checkpoints/sbind_synthetic/predictions.npz` and the PCA-ridge baseline in `checkpoints/baseline_pca_ridge/predictions.npz`, writing `scoring/scores.json`.
