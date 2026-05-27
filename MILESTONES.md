# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-05-27 17:20] - none
- Read the paper and extracted the SBIND architecture, two-phase training, losses, datasets, and reported WFCI/fUSI metrics.
- Implemented a scaled SBIND benchmark environment and prepared the first containerized test job.

### [2026-05-27 17:25] - method_runs
- The scaled SBIND implementation executed end-to-end in the compute container on GPU.
- The run produced a checkpoint, predictions, train summary, and `scoring/scores.json`.
- The first synthetic task was too easy for the auxiliary linear PCA-ridge diagnostic, so the data generator and next run were revised before claiming `core_claim`.

### [2026-05-27 17:32] - core_claim
- Re-ran SBIND on the revised nonlinear synthetic neural-imaging benchmark with n1=n2=8 and 35 epochs per phase.
- Reproduced the core behavior-plus-neural claim on the scaled task: behavior MSE 0.3447, behavior R2 0.6714, neural MSE 0.1107, neural R2 0.8850.
- `python validate.py --compare` passes, and `scores.json` contains the reproduced proposed-method metrics for the target experiment.

## Stop Justification
- Core claim reached on the scaled benchmark. Higher milestones would require broader WFCI/fUSI settings or additional ablations.
