"""Weaker SBIND variant (paper ablation 'SBIND MSE LY'): plain MSE neural loss.

Copied into the agent workspace as method/train_mse_only.py; everything else is the
reference training script.
"""

import torch.nn.functional as F

from method import train_sbind


def _mse_only(pred, target):
    return F.mse_loss(pred, target)


train_sbind.neural_loss = _mse_only

if __name__ == "__main__":
    train_sbind.main()
