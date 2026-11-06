# Dynamical Modeling of Behaviorally Relevant Spatiotemporal Patterns in Neural Imaging Data

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.18507"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.18507-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.18507](https://arxiv.org/abs/2509.18507) |
|:---|:---|
| **Domain** | Neural data modeling / spatiotemporal deep learning |
| **TL;DR** | SBIND learns dynamical latent image states from raw neural imaging movies and separates behavior-related dynamics from other neural dynamics. |

## Summary

The paper targets widefield calcium and functional ultrasound imaging, where neural recordings are image sequences with complex local and global spatial dependencies. SBIND uses two ConvRNNs with patch self-attention and a sequential learning procedure: first learning behavior-relevant dynamics, then learning residual neural dynamics. The paper reports improved behavior decoding and neural prediction over preprocessing-based and neural-behavioral baselines.

## Problem

Can a model learn predictive low-dimensional dynamics directly from raw neural image sequences while preserving the information needed to decode simultaneously recorded behavior?

## The paper's method

SBIND is a neural-behavioral dynamical model for raw neural images. It models latent states as spatial feature maps, uses recurrent image dynamics to infer those states from neural image history, and separates behaviorally relevant latent dynamics from residual neural dynamics.

## Key results of the paper

- On WFCI1, SBIND reports behavior MSE 0.4955 and neural MSE 0.0414.
- On WFCI2, SBIND reports behavior F1 0.4569 and neural MSE 0.1644.
- On fUSI, SBIND reports 2-direction behavior accuracy 0.7300 and 8-direction accuracy 0.3521.

## Run it

```bash
pip install sciworld
sw research 2509.18507 --mode innovate --agent claude-code
sw evaluate 2509.18507
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

