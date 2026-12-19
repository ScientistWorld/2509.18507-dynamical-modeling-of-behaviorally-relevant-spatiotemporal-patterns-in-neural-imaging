"""Train scaled SBIND with the paper's three sequential optimisations (Appendix A.1.4).

Phase 1  ("behavior"): K1, f_A1, D1 minimise one-step behaviour MSE.
Phase 1b ("c1"):       C1 reconstructs the next neural frame from the frozen X1.
Phase 2  ("stage2"):   K2, P, f_A2, C2 predict the residual Y - Y1 from Y and X1.
Parameters of earlier phases are fixed in later phases (including their
BatchNorm statistics: frozen modules run in eval mode).  Because the frozen
stage-1 outputs are then deterministic, they are computed once and cached.
Each phase keeps the epoch with the best validation loss.

Writes checkpoints/<run>/model.pt, train_summary.json and predictor.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from data.sbind_data import load  # noqa: E402
from method.sbind_model import SBINDConfig, ScaledSBIND, mse_only_loss, neural_loss  # noqa: E402

PHASE_MODULES = {
    "behavior": ("k1", "rnn1", "d1"),
    "c1": ("c1",),
    "stage2": ("k2", "x1_to_k2", "rnn2", "c2"),
}


def set_deterministic(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)


def set_phase(model: ScaledSBIND, phase: str) -> list[torch.nn.Parameter]:
    """Only the phase's modules train (and update BatchNorm stats); all others are frozen in eval mode."""
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    params = []
    for name in PHASE_MODULES[phase]:
        module = getattr(model, name)
        module.train()
        for p in module.parameters():
            p.requires_grad = True
            params.append(p)
    return params


def batches(n: int, batch_size: int, gen: torch.Generator | None):
    order = torch.randperm(n, generator=gen) if gen is not None else torch.arange(n)
    for i in range(0, n, batch_size):
        yield order[i: i + batch_size]


def rollout_stage1(model: ScaledSBIND, y: torch.Tensor):
    b, t = y.shape[:2]
    x1, _ = model.init_state(b, y.device)
    xs, zs = [], []
    for k in range(t - 1):
        x1 = model.step1(x1, y[:, k])
        xs.append(x1)
        zs.append(model.d1(x1))
    return torch.stack(xs, 1), torch.stack(zs, 1)


def rollout_stage2(model: ScaledSBIND, y: torch.Tensor, x1s: torch.Tensor):
    b, t = y.shape[:2]
    _, x2 = model.init_state(b, y.device)
    ys = []
    for k in range(t - 1):
        x2 = model.step2(x2, y[:, k], x1s[:, k])
        ys.append(model.c2(x2))
    return torch.stack(ys, 1)


def decode_c1(model: ScaledSBIND, x1s: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    b, s = x1s.shape[:2]
    flat = x1s.reshape(b * s, *x1s.shape[2:])
    out = torch.cat([model.c1(flat[i: i + chunk]) for i in range(0, flat.shape[0], chunk)], 0)
    return out.reshape(b, s, *out.shape[1:])


@torch.no_grad()
def cache_stage1(model, y_all, batch_size=16):
    xs = []
    for i in range(0, y_all.shape[0], batch_size):
        x1s, _ = rollout_stage1(model, y_all[i: i + batch_size])
        xs.append(x1s)
    return torch.cat(xs, 0)


def run_phase(model, phase, data, args, img_loss, gen, history):
    params = set_phase(model, phase)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(args.epochs // 3, 1), gamma=0.5)
    y_tr, z_tr, y_va, z_va = data["y_tr"], data["z_tr"], data["y_va"], data["z_va"]
    best, best_state = float("inf"), copy.deepcopy(model.state_dict())

    def loss_on(idx, y, z, cache):
        yb = y[idx]
        if phase == "behavior":
            _, zs = rollout_stage1(model, yb)
            return F.mse_loss(zs, z[idx][:, 1:])
        if phase == "c1":
            return img_loss(decode_c1(model, cache["x1"][idx]), yb[:, 1:])
        resid = yb[:, 1:] - cache["y1"][idx]
        return img_loss(rollout_stage2(model, yb, cache["x1"][idx]), resid)

    for epoch in range(args.epochs):
        t0 = time.time()
        set_phase(model, phase)
        losses = []
        for idx in batches(y_tr.shape[0], args.batch_size, gen):
            loss = loss_on(idx, y_tr, z_tr, data.get("cache_tr"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            vl = [float(loss_on(idx, y_va, z_va, data.get("cache_va"))) * len(idx)
                  for idx in batches(y_va.shape[0], 16, None)]
        val = float(np.sum(vl) / y_va.shape[0])
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        history.append({"phase": phase, "epoch": epoch + 1, "loss": float(np.mean(losses)), "val_loss": val,
                        "lr": float(opt.param_groups[0]["lr"]), "seconds": time.time() - t0})
        sched.step()
    model.load_state_dict(best_state)
    model.eval()
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/sbind_world.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("checkpoints/sbind"))
    parser.add_argument("--epochs", type=int, default=80, help="epochs per optimisation phase (paper: 80)")
    parser.add_argument("--batch-size", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n1", type=int, default=8)
    parser.add_argument("--n2", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--no-stage2", action="store_true", help="ablation: skip the residual ConvRNN")
    parser.add_argument("--neural-loss", choices=("paper", "mse"), default="paper")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    set_deterministic(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = load(args.data)
    data = {
        "y_tr": torch.from_numpy(d["train_images"]).to(device),
        "z_tr": torch.from_numpy(d["train_behavior"]).to(device),
        "y_va": torch.from_numpy(d["val_images"]).to(device),
        "z_va": torch.from_numpy(d["val_behavior"]).to(device),
    }
    cfg = SBINDConfig(n1=args.n1, n2=args.n2, patch_size=args.patch_size, use_attention=not args.no_attention,
                      use_stage2=not args.no_stage2, behavior_dims=int(d["train_behavior"].shape[-1]),
                      image_size=int(d["train_images"].shape[-1]))
    model = ScaledSBIND(cfg).to(device)
    img_loss = neural_loss if args.neural_loss == "paper" else mse_only_loss
    gen = torch.Generator().manual_seed(args.seed)
    history: list[dict] = []
    t_start = time.time()
    best = {"behavior": run_phase(model, "behavior", data, args, img_loss, gen, history)}
    data["cache_tr"] = {"x1": cache_stage1(model, data["y_tr"])}
    data["cache_va"] = {"x1": cache_stage1(model, data["y_va"])}
    best["c1"] = run_phase(model, "c1", data, args, img_loss, gen, history)
    if cfg.use_stage2:
        with torch.no_grad():
            for key in ("cache_tr", "cache_va"):
                data[key]["y1"] = decode_c1(model, data[key]["x1"])
        best["stage2"] = run_phase(model, "stage2", data, args, img_loss, gen, history)

    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, args.outdir / "model.pt")
    rel = os.path.relpath(args.outdir.resolve() / "model.pt", Path.cwd().resolve())
    (args.outdir / "predictor.json").write_text(json.dumps(
        {"command": ["python", "-m", "method.predict_sbind", "--checkpoint", rel]}, indent=2) + "\n")
    with (args.outdir / "train_summary.json").open("w") as f:
        json.dump({"args": {k: str(v) for k, v in vars(args).items()}, "best_val": best, "history": history,
                   "train_seconds": time.time() - t_start, "device": str(device)}, f, indent=2)
    print(json.dumps({"outdir": str(args.outdir), "best_val": best, "train_seconds": time.time() - t_start}))


if __name__ == "__main__":
    main()
