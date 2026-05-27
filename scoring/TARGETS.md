# Evaluation Targets

## Primary: synthetic_wfci_core
Tests one-step behavior decoding from neural image history on a scaled raw neural-imaging sequence benchmark.
- **Metric**: `behavior_mse` (lower is better) and `behavior_r2` (higher is better)
- **Scoring primary**: `neural_r2`, used as the bounded neural-prediction constraint alongside behavior metrics.
- **How to run**: `bash scripts/reproduce.sh`, or run a compatible method and then `bash scripts/evaluate.sh`

## Constraint: synthetic_wfci_core
Tests whether the same model also preserves one-step neural image prediction quality rather than optimizing behavior at the expense of residual neural dynamics.
- **Metric**: `neural_mse` (lower is better) and `neural_r2` (higher is better)
- **How to run**: `bash scripts/evaluate.sh`

## Baseline Sanity Check: synthetic_wfci_core
`scoring/auxiliary_scores.json` includes `pca_ridge` when `scripts/baseline.sh` or `scripts/reproduce.sh` has been run. This diagnostic is not a paper baseline and is kept out of official scoring so `scoring/reference.json` remains paper-reported. A valid core-claim run should still be checked against it when judging the scaled benchmark.

## Long-Range Context Ablation: synthetic_attention_ablation
Tests whether modeling whole-image spatial context improves the joint prediction task relative to a matched local-context variant.
- **Scoring primary**: `neural_r2`; behavior metrics remain reported and should still be checked when judging the scaled benchmark.
