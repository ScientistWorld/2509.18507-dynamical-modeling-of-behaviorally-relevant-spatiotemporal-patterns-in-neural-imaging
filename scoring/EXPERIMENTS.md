# Experiment Overview

## synthetic_wfci_core
Tests whether a system can jointly predict continuous behavior and future neural image frames from raw neural image sequences. The experiment is designed to capture the paper's main scientific tradeoff: behavior decoding should improve while neural image prediction remains strong, so the model cannot discard neural variation unrelated to behavior.

Auxiliary diagnostics may report a simple linear image-history baseline in `scoring/auxiliary_scores.json`. Those values are not part of the paper-reference score contract, but they are useful for checking that a procedural benchmark is not trivially linearly solvable.
