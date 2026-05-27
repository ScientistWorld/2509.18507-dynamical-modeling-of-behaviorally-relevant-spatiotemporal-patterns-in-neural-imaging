from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from method.sbind_model import SBINDConfig, ScaledSBIND, neural_loss


def _make_loader(images: np.ndarray, behavior: np.ndarray, indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    y = torch.from_numpy(images[indices])
    z = torch.from_numpy(behavior[indices])
    return DataLoader(TensorDataset(y, z), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _phase_loss(model, y: torch.Tensor, z: torch.Tensor, phase: str) -> torch.Tensor:
    target_y = y[:, 1:]
    target_z = z[:, 1:]
    out = model.rollout(y, stage="stage1" if phase != "stage2" else "full")
    if phase == "behavior":
        return F.mse_loss(out["z"], target_z)
    if phase == "c1":
        return neural_loss(out["y1"], target_y)
    if phase == "stage2":
        residual = target_y - out["y1"].detach()
        return neural_loss(out["y2"], residual)
    raise ValueError(phase)


def _epoch(model, loader, optimizer, device, phase: str) -> float:
    model.train()
    losses = []
    for y, z in loader:
        y = y.to(device)
        z = z.to(device)
        loss = _phase_loss(model, y, z, phase)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def _validation_loss(model, loader, device, phase: str) -> float:
    model.eval()
    losses = []
    for y, z in loader:
        y = y.to(device)
        z = z.to(device)
        losses.append(float(_phase_loss(model, y, z, phase).detach().cpu()))
    return float(np.mean(losses))


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    pred_y, true_y, pred_z, true_z = [], [], [], []
    for y, z in loader:
        y = y.to(device)
        out = model.rollout(y, stage="full")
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


def set_trainable(model: ScaledSBIND, phase: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    modules = {
        "behavior": [model.k1, model.rnn1, model.d1],
        "c1": [model.c1],
        "stage2": [model.k2, model.x1_to_k2, model.rnn2, model.c2],
    }[phase]
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("checkpoints/sbind_synthetic"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n1", type=int, default=8)
    parser.add_argument("--n2", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = np.load(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ScaledSBIND(
        SBINDConfig(
            n1=args.n1,
            n2=args.n2,
            patch_size=args.patch_size,
            use_attention=not args.no_attention,
            behavior_dims=data["behavior"].shape[-1],
        )
    ).to(device)
    train_loader = _make_loader(data["images"], data["behavior"], data["train_idx"], args.batch_size, True)
    val_loader = _make_loader(data["images"], data["behavior"], data["val_idx"], args.batch_size, False)
    test_loader = _make_loader(data["images"], data["behavior"], data["test_idx"], args.batch_size, False)

    history = []
    for phase in ["behavior", "c1", "stage2"]:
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
            history.append(
                {
                    "phase": phase,
                    "epoch": epoch + 1,
                    "loss": loss,
                    "val_loss": val_loss,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
            )
            scheduler.step()
        model.load_state_dict(best_state)

    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": model.config.__dict__, "history": history}, args.outdir / "model.pt")
    np.savez_compressed(args.outdir / "predictions.npz", **_predict(model, test_loader, device))
    val_pred = _predict(model, val_loader, device)
    with (args.outdir / "train_summary.json").open("w") as f:
        json.dump({"history": history, "val_samples": int(val_pred["pred_y"].shape[0]), "device": str(device)}, f, indent=2)


if __name__ == "__main__":
    main()
