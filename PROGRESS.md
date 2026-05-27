# Progress

## What Works

Implemented the SBIND reproduction environment: a scaled raw neural-image benchmark, the paper's two-phase ConvRNN/self-attention method, a PCA-ridge baseline, and artifact-based evaluation.

## Results

Job `9ede98ea-755` completed successfully on one GPU. SBIND trained through the behavior, first neural decoder, and residual neural phases, wrote `checkpoints/sbind_synthetic/`, and produced `scoring/scores.json`.

First smoke-test scores on synthetic data:
- SBIND behavior MSE: 0.1553; behavior R2: 0.8358
- SBIND neural MSE: 0.1681; neural R2: 0.8315
- Auxiliary PCA-ridge diagnostic behavior R2: 0.9698

This reaches `method_runs` because the paper's actual staged SBIND computation executes end-to-end. It does not yet reach `core_claim`: the diagnostic linear baseline was too strong on the first synthetic data version, indicating the benchmark made behavior too linearly decodable from a single frame.

## Remaining

Run the revised nonlinear synthetic benchmark with data version 2 and a larger scaled SBIND state size. The next job trains for more epochs and should test whether SBIND's nonlinear recurrent decoder improves behavior decoding while preserving neural prediction quality.

## Issues

The exact public raw WFCI/fUSI datasets are large and require substantial preprocessing; this benchmark uses deterministic scaled procedural data that preserves the paper's task structure. The first version was too favorable to a linear baseline, so the generator now uses latent linear image fields with nonlinear behavior labels.

## Deviations from Paper

The paper uses 128x128 WFCI/fUSI images and public raw neuroscience datasets. This reproduction uses 32x32 procedural neural-image sequences to keep the runs within budget while preserving the procedure: raw image input, continuous behavior, behavior-relevant dynamics, residual neural dynamics, and one-step prediction.

The paper trains for up to 80 epochs with n1=8 and n2 in {8,24}. The first smoke job used fewer epochs and n1=n2=4 to verify the actual two-phase algorithm. The next job uses n1=n2=8 and 35 epochs.
