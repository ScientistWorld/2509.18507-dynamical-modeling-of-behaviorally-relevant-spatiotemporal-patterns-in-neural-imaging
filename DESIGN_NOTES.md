> **Superseded (2026-12-19):** the evaluation design below describes the pre-hardening gym (artifact `.npz` files, extra metrics). The current design is described in `HARDENING.md` and `briefing/evaluation.md`.

# Train/Test Evaluation Design Notes

## Checked
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script dispatches `eval.train.evaluate` and writes `scoring/scores_train.json`; the test script dispatches `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked `eval/train/` and `eval/test/` for cross-imports. The two slices duplicate their scoring logic and do not import from each other or from `method/`.
- Checked that scoring is attached to method artifacts: both slices enumerate `checkpoints/*/predictions.npz` and optional explicit prediction paths, then score those saved outputs.
- Checked for forbidden paper-agreement metrics in `scoring/reference.json`; none were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed
- Added `behavior_min_dim_r2` to both train and test evaluators. This catches methods that optimize average behavior metrics while ignoring one behavior dimension.
- Added `neural_gradient_mse` to both train and test evaluators. This penalizes over-smoothed neural image predictions and aligns the gym with the paper's structural neural prediction claim.
- Added `neural_delta_mse` to both train and test evaluators. This catches methods that match marginal frame appearance while flattening frame-to-frame dynamics.
- Added required `description` fields to all metric entries in `scoring/reference.json`.
- Added the new metric definitions to both existing experiments in `scoring/reference.json` with nonzero coefficients.

## Runtime Concerns For Runner Iteration
- The split is still an even/odd split over saved held-out prediction sequences. It is lightweight and anti-leakage, but the next runner should inspect train/test gaps for high variance because the synthetic test set is not large.
- Both experiments currently score the same prediction artifacts with the same metric set. This is acceptable for artifact compatibility, but the ablation experiment's scientific interpretation still depends on both `sbind` and `sbind_noatt` artifacts being present.
- The new temporal-delta metric requires at least two predicted time steps per sequence. The current method artifact contract satisfies this; future methods that flatten all examples into independent one-step rows will need to preserve sequence shape in `pred_y` and `true_y`.
- No evaluator execution was run in this design-only iteration, so metric scale and possible saturation should be checked by the next runner.
