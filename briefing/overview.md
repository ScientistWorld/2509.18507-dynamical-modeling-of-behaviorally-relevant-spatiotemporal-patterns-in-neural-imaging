- **Paper ID:** 2509.18507
- **Title:** Dynamical Modeling of Behaviorally Relevant Spatiotemporal Patterns in Neural Imaging Data
- **Domain:** Neural data modeling / spatiotemporal deep learning
- **TL;DR:** SBIND learns dynamical latent image states from raw neural imaging movies and separates behavior-related dynamics from other neural dynamics.

## Short Summary

The paper targets widefield calcium and functional ultrasound imaging, where neural recordings are image sequences with complex local and global spatial dependencies. SBIND uses two ConvRNNs with patch self-attention and a sequential learning procedure: first learning behavior-relevant dynamics, then learning residual neural dynamics. The paper reports improved behavior decoding and neural prediction over preprocessing-based and neural-behavioral baselines.

## Key Results

- On WFCI1, SBIND reports behavior MSE 0.4955 and neural MSE 0.0414.
- On WFCI2, SBIND reports behavior F1 0.4569 and neural MSE 0.1644.
- On fUSI, SBIND reports 2-direction behavior accuracy 0.7300 and 8-direction accuracy 0.3521.

## This Workspace

The gym reproduces the WFCI-style continuous-behavior setting on a scaled, widefield-like synthetic cortex: 64 x 64 frames, 48-step trials, 4 continuous behavior variables, and a hidden test generated at evaluation time. It has two scored experiments, one for joint behavior/neural prediction and one for long-range spatial context. The WFCI2 (categorical behavior) and fUSI settings are not reproduced.
