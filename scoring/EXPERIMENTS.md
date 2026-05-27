# Experiment Overview

## synthetic_wfci_core
Tests whether a system can jointly predict continuous behavior and future neural image frames from raw neural image sequences. The experiment is designed to capture the paper's main scientific tradeoff: behavior decoding should improve while neural image prediction remains strong, so the model cannot discard neural variation unrelated to behavior.

The auxiliary score file includes a simple linear image-history baseline when run. The baseline is not a paper method, but it verifies that the procedural task is not trivially solved by low-dimensional linear prediction.

## synthetic_attention_ablation
Tests whether access to long-range spatial context improves joint behavior and neural-image prediction compared with a matched local-context variant. The comparison is intended to show whether whole-image dependencies matter on this benchmark, not just local temporal smoothing.
