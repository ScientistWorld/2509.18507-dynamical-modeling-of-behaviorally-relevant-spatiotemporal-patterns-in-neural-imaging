"""Weaker SBIND variant: drop the second (residual-dynamics) stage.

Copied into the agent workspace as method/train_no_stage2.py. Trains only the
behavior phase and the stage-1 neural decoder of the reference implementation and
predicts neural images from the behaviorally relevant state alone.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from method.sbind_model import SBINDConfig, ScaledSBIND
from method.train_sbind import _epoch, _make_loader, _validation_loss, set_trainable


@torch.no_grad()
def _predict_stage1(model, loader, device):
    model.eval()
    pred_y, true_y, pred_z, true_z = [], [], [], []
    for y, z in loader:
        y = y.to(device)
        out = model.rollout(y, stage="stage1")
        pred_y.append(out["y"].cpu().numpy())
        true_y.append(y[:, 1:].cpu().numpy())
        pred_z.append(out["z"].cpu().numpy())
        true_z.append(z[:, 1:].numpy())
    return {
        "pred_y": np.concatenate(pred_y, axis=0),
        "true_y": np.concatenate(true_y, axis=0),
        "pred_z": np.concatenate(pred_z, axis=0),
        "true_z": np.concatenate(true_z, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("checkpoints/sbind_nostage2"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=7)
    parser.add_argument("--n1", type=int, default=8)
    parser.add_argument("--n2", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = np.load(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScaledSBIND(
        SBINDConfig(n1=args.n1, n2=args.n2, patch_size=args.patch_size, use_attention=True,
                    behavior_dims=data["behavior"].shape[-1])
    ).to(device)
    train_loader = _make_loader(data["images"], data["behavior"], data["train_idx"], args.batch_size, True)
    val_loader = _make_loader(data["images"], data["behavior"], data["val_idx"], args.batch_size, False)
    test_loader = _make_loader(data["images"], data["behavior"], data["test_idx"], args.batch_size, False)
    history = []
    for phase in ["behavior", "c1"]:
        set_trainable(model, phase)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-6)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.5)
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        for epoch in range(args.epochs):
            loss = _epoch(model, train_loader, optimizer, device, phase)
            val_loss = _validation_loss(model, val_loader, device, phase)
            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
            history.append({"phase": phase, "epoch": epoch + 1, "loss": loss, "val_loss": val_loss})
            scheduler.step()
        model.load_state_dict(best_state)
    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.outdir / "predictions.npz", **_predict_stage1(model, test_loader, device))
    with (args.outdir / "train_summary.json").open("w") as f:
        json.dump({"history": history, "device": str(device)}, f, indent=2)


if __name__ == "__main__":
    main()
