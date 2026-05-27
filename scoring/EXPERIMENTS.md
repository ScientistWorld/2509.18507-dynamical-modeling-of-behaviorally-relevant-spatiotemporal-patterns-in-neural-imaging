# Experiment Overview

## synthetic_wfci_core
Tests whether a system can jointly predict continuous behavior and future neural image frames from raw neural image sequences. The experiment is designed to capture the paper's main scientific tradeoff: behavior decoding should improve while neural image prediction remains strong, so the model cannot discard neural variation unrelated to behavior.

The official score file includes the reproduced method and, when run, a simple linear image-history baseline. The baseline is not a paper method, but it verifies that the procedural task is not trivially solved by low-dimensional linear prediction.

## synthetic_attention_ablation
Tests the value of long-range spatial dependencies by comparing the same staged raw-image dynamical model with and without global patch attention. This experiment supports the paper's component claim that local recurrent processing alone is not enough for the best joint behavior and neural prediction.
