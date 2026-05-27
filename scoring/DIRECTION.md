# Research Direction

## Research Problem
Improve dynamical modeling of raw neural image sequences for joint neural prediction and behavior decoding. The central question is how to capture spatial and temporal structure while preserving both behavior-related and residual neural information.

## Core Contribution
Work within neural-behavioral latent dynamical modeling for image-distributed neural data. The contribution being evaluated is not generic video prediction or generic supervised behavior regression; it is the joint modeling of future neural images and behavior from neural image history.

## Approach Scope
Methods should infer latent temporal states from image sequences and produce both neural-image and behavior predictions. Changes to recurrent dynamics, spatial processing, attention, losses, training schedules, and latent partitioning are in scope.

## Out of Bounds
Do not replace the problem with a behavior-only predictor, a neural-only predictor, or a model that uses behavior as an input at inference time. Do not use external labeled data or different benchmark splits to beat the scores.
