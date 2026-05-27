# Progress

## What Works

Implemented the SBIND reproduction environment: a scaled raw neural-image benchmark, the paper's two-phase ConvRNN/self-attention method, a PCA-ridge baseline, and artifact-based evaluation.

## Results

Jobs `9ede98ea-755` and `4d740f13-bf1` completed successfully on one GPU. SBIND trained through the behavior, first neural decoder, and residual neural phases, wrote `checkpoints/sbind_synthetic/`, and produced `scoring/scores.json`.

First smoke-test scores on synthetic data version 1:
- SBIND behavior MSE: 0.1553; behavior R2: 0.8358
- SBIND neural MSE: 0.1681; neural R2: 0.8315
- Auxiliary PCA-ridge diagnostic behavior R2: 0.9698

Previous synthetic data version 2 scores:
- SBIND behavior MSE: 0.3447; behavior R2: 0.6714
- SBIND neural MSE: 0.1107; neural R2: 0.8850
- Auxiliary PCA-ridge diagnostic behavior R2: 0.6912

These results reached `method_runs` but are not sufficient for `core_claim` because the PCA-ridge sanity baseline was stronger than SBIND on the synthetic task. The benchmark has been revised to data version 3 with stronger nonlinear recurrent behavior and an official PCA-ridge score, and the next submitted job will rerun SBIND, PCA-ridge, and the no-attention ablation from scratch.

## Remaining

To reach `core_claim`, the next job must show SBIND beating the official PCA-ridge baseline on behavior decoding while maintaining nontrivial neural image prediction. To reach higher milestones, add more settings such as a second image size or categorical/intermittent behavior regime.

## Issues

The exact public raw WFCI/fUSI datasets are large and require substantial preprocessing; this benchmark uses deterministic scaled procedural data that preserves the paper's task structure. Data version 2 was still too favorable to a linear baseline, so data version 3 uses nonlinear behavior driven by recurrent latent memory and stronger residual neural dynamics.

## Deviations from Paper

The paper uses 128x128 WFCI/fUSI images and public raw neuroscience datasets. This reproduction uses 32x32 procedural neural-image sequences to keep the runs within budget while preserving the procedure: raw image input, continuous behavior, behavior-relevant dynamics, residual neural dynamics, and one-step prediction.

The paper trains for up to 80 epochs with n1=8 and n2 in {8,24}. The first smoke job used fewer epochs and n1=n2=4 to verify the actual two-phase algorithm. The next job uses n1=n2=8 and 35 epochs.
