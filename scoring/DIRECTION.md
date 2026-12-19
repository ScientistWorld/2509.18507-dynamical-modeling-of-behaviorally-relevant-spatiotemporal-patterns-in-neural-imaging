# Research Direction

## Research Problem
Improve dynamical modeling of raw neural image sequences for joint neural prediction and behavior decoding. The central question is how to capture spatial and temporal structure, both local and long-range, while preserving both behavior-related and other neural information.

## Core Contribution
Work within neural-behavioral dynamical modeling for image-distributed neural data. The contribution being evaluated is the joint modeling of future neural images and behavior from neural image history. It is not generic video prediction, and it is not generic supervised behavior regression.

## Approach Scope
Methods should use neural image history to produce both neural-image and behavior predictions. Changes to latent representations, temporal modeling, spatial processing (including long-range context), objectives, training procedures and ensembling are in scope.

## Where There Is Room
On the hidden test, a plug-in oracle that knows the generating process reaches:
- behavior MSE 0.070 (reference 0.225);
- neural MSE 0.215 (reference 0.352);
- long-range MSE 0.233 (reference 0.504).

A linear model on lagged PCA features predicts whole-frame neural images better than the reference (0.313). It is far worse on behavior (0.476) and in the long-range regions (1.170), so the neural-prediction side has clear headroom.

## Out of Bounds
- Do not replace the problem with a behavior-only predictor or a neural-only predictor. Either fails the hard rules.
- Do not use behavior as an input at inference time.
- Do not use external data, other benchmark splits, or any access to the hidden test.
