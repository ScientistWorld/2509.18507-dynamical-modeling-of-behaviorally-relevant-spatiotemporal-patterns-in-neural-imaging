"""Real fix to the reference training script: keep frozen modules in eval mode.

method/train_sbind.py calls model.train() on the WHOLE model in every epoch of every
phase, so the BatchNorm running statistics of the already-trained (frozen) stage-1
encoder/behavior decoder keep changing during the later neural phases, after the
behavior-phase checkpoint was selected on validation. This wrapper changes only that:
modules with no trainable parameters in the current phase run in eval mode.
Copied into the agent workspace as method/train_sbind_bnfix.py.
"""

import numpy as np
import torch

from method import train_sbind as T

_FROZEN = []
_orig_set_trainable = T.set_trainable


def set_trainable(model, phase):
    _orig_set_trainable(model, phase)
    _FROZEN.clear()
    _FROZEN.extend(m for m in model.children() if not any(p.requires_grad for p in m.parameters()))


def _epoch(model, loader, optimizer, device, phase):
    model.train()
    for module in _FROZEN:
        module.eval()
    losses = []
    for y, z in loader:
        y = y.to(device)
        z = z.to(device)
        loss = T._phase_loss(model, y, z, phase)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


T.set_trainable = set_trainable
T._epoch = _epoch

if __name__ == "__main__":
    T.main()
