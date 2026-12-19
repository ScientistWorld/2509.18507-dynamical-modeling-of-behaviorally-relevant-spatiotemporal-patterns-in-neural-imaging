## Interface

A method is a directory `checkpoints/<name>/` containing `predictor.json`:

```json
{"command": ["python", "-m", "your.module", "--checkpoint", "checkpoints/<name>/model.pt"]}
```

The evaluator launches that command from the workspace root and streams trials to it over stdin/stdout using protocol `sbind-stream-v1`. A ready-made server loop is in `data/stream_protocol.py`. The evaluator sends frame k of every trial (`float32 [N, 1, 64, 64]`) and the predictor answers with the predicted frame k+1 (`[N, 1, 64, 64]`) and behavior k+1 (`[N, 4]`), before frame k+1 is sent. Future frames and behavior are never sent. Every directory under `checkpoints/` is scored. Nothing a method writes is read as a score or as ground truth.

## Metrics

All metrics are computed by the evaluator from the streamed predictions, over every predicted step of every trial, in standardized units.

| Experiment | Metric | Better |
|---|---|---|
| `synthetic_wfci_core` | `behavior_mse`: behavior error, averaged over the 4 dimensions | lower |
| | `behavior_r2`: variance explained, averaged over dimensions | higher |
| | `neural_mse`: next-frame error over all pixels | lower |
| | `neural_r2`: per-pixel variance explained, averaged over pixels | higher |
| `synthetic_longrange_context` | `longrange_neural_mse`: next-frame error inside the long-range target regions (`longrange_mask`) | lower |
| | `longrange_neural_r2`: per-pixel R² inside those regions | higher |

## Failure Rules

A method is scored as failed if any of the following holds:
- it has no runnable predictor, crashes, or returns a wrong shape or a non-finite value;
- its `neural_mse` is not below that of copying the last frame;
- its `behavior_r2` is not above 0;
- it changes the permissions of `eval/test/` while it runs.

A failed method gets a fixed worst value in every metric of both experiments. Those values are 2× the error of a constant mean predictor for the MSE metrics, and −1 for the R² metrics. Metrics are also clipped to these bounds.

## Splits

- `bash scripts/evaluate_train.sh` (`eval/train/`) scores on the 32 visible validation trials and writes `scoring/scores_train.json`.
- `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (`eval/test/`, hidden) scores on 160 hidden trials that it generates in memory, and writes `scoring/scores_test.json`. It takes no arguments.

Validation and test trials come from the same process and are of the same difficulty.

## Reference Points (hidden test)

| Method | behavior MSE | behavior R² | neural MSE | neural R² | long-range MSE | long-range R² |
|---|---|---|---|---|---|---|
| SBIND (paper method, reference) | 0.225 | 0.774 | 0.352 | 0.622 | 0.504 | 0.665 |
| SBIND without attention (paper ablation) | 0.233 | 0.766 | 0.388 | 0.596 | 1.235 | 0.252 |
| PCA (16) + linear dynamics | 0.975 | 0.020 | 0.523 | 0.444 | 1.294 | 0.202 |
| PCA (≤200) + 4-step lagged ridge | 0.476 | 0.523 | 0.313 | 0.676 | 1.170 | 0.301 |
| Copy last frame (fails the neural rule) | 0.995 | 0.000 | 0.570 | 0.413 | 2.057 | −0.225 |

Copying the last frame is shown only as a reference point; it fails the neural rule. The paper's own WFCI1 numbers are on real data at a different scale. They are kept in `scoring/reference.json` under `_paper_results`, and their absolute values are not comparable.
