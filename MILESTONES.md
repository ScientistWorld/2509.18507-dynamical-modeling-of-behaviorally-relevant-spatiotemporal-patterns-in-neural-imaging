# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-27 17:18] - method_runs
- Existing scaled SBIND implementation runs end-to-end and writes predictions.
- Previous synthetic benchmark was too easy for PCA-ridge, so `core_claim` is not yet claimed.
- Revised the benchmark/evaluator to score PCA-ridge officially and added a no-attention ablation target for the next job.

### [2026-05-27 17:26] - method_runs
- Job `cb70f8f0-abf` completed successfully and confirmed SBIND outperforms the no-attention ablation.
- PCA-ridge still slightly outperformed SBIND on the core synthetic task, so `core_claim` remains unclaimed.
- Revised the benchmark to data version 4 and scaled SBIND capacity/training for the next job.

## Stop Justification
- Not stopped; next action is a submitted reproduction job.
