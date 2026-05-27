# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-27 17:41] - method_runs
- Validated existing job artifacts from the accepted SBIND synthetic WFCI run.
- The implemented staged ConvRNN with patch self-attention outperforms its no-attention ablation while retaining one-step neural prediction quality on the scaled benchmark.
- `python validate.py --compare` passes import-separation and artifact-evaluation checks, but the auxiliary PCA-ridge diagnostic remains slightly stronger than SBIND, so the run is not sufficient for a final `core_claim`.
- Prepared a more paper-faithful 8-head, 256-dimensional patch attention run with the PCA-ridge diagnostic included in official scoring.

## Stop Justification
- Not stopped; next action submits an improved reproduction job.
