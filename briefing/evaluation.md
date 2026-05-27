## Metrics

The evaluation reads saved prediction artifacts containing `pred_y`, `true_y`, `pred_z`, and `true_z`.

Behavior decoding is scored with MSE and R2 for continuous behavior. Lower behavior MSE and higher behavior R2 are better. Neural image prediction is scored with MSE and R2 over one-step-ahead image frames. Lower neural MSE and higher neural R2 are better.

## Baselines and Targets

The paper's WFCI1 headline table reports behavior MSE 0.4955 and neural MSE 0.0414 for the proposed system. A representative published baseline reports behavior MSE 0.5877 and neural MSE 0.0543 on the same setting.

This benchmark uses a scaled procedural neural-imaging dataset because the raw public neuroscience datasets are large and require substantial preprocessing. The score file keeps the same metric names and output contract.

## Evaluation Protocol

Run `scripts/download.sh` once to create the deterministic dataset, run a method that writes `checkpoints/<run>/predictions.npz`, then run `scripts/evaluate.sh`. The evaluator reads prediction artifacts only and writes `scoring/scores.json`.
