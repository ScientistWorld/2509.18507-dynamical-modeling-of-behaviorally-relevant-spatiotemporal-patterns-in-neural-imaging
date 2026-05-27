# Progress

## What Works

Implemented the SBIND reproduction environment: a scaled raw neural-image benchmark, the paper's two-phase ConvRNN/self-attention method, a PCA-ridge baseline, and artifact-based evaluation.

## Results

No completed job results yet. Local Python lacks NumPy, so execution is deferred to the container setup and test GPU job.

## Remaining

Run the first containerized test job. If the method runs and scores are plausible, inspect `scoring/scores.json`, compare against the baseline, and iterate toward `core_claim`.

## Issues

The exact public raw WFCI/fUSI datasets are large and require substantial preprocessing; this first benchmark uses a deterministic scaled procedural dataset that preserves the paper's task structure.

## Deviations from Paper

The paper uses 128x128 WFCI/fUSI images and public raw neuroscience datasets. This reproduction initially uses 32x32 procedural neural-image sequences to keep the first run within budget while preserving the procedure: raw image input, continuous behavior, behavior-relevant dynamics, residual neural dynamics, and one-step prediction.

The paper trains for up to 80 epochs with n1=8 and n2 in {8,24}. The first smoke job uses fewer epochs and n1=n2=4 to verify the actual two-phase algorithm before scaling.
