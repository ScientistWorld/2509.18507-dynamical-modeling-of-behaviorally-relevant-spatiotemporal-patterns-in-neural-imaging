"""PCA-preprocessing baselines (the paper's "PCA + downstream model" comparison family).

pca_ridge         : 16 principal components of the current frame -> ridge to the
                    next frame's components and to next-step behaviour.
lagged_pca_ridge  : K components of the last L frames -> ridge; K, L and the ridge
                    strength are tuned on the validation trials (paper tunes the
                    number of PCs in {25, 50, 100, 200, 400}).

    python -m baseline.linear_baselines --name pca_ridge
    python -m baseline.linear_baselines --name lagged_pca_ridge
Writes checkpoints/<name>/linear_model.npz and predictor.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from data.sbind_data import load


def fit_pca(frames: np.ndarray, k: int):
    mean = frames.mean(axis=0)
    x = (frames - mean).astype(np.float64)
    cov = x.T @ x / x.shape[0]
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1][:k]
    return mean.astype(np.float32), evecs[:, order].T.astype(np.float32)  # [k, P]


def lag_features(pcs: np.ndarray, lags: int) -> np.ndarray:
    """pcs [N, T, K] -> features for targets t=1..T-1: [N, T-1, L*K] (zero-padded history)."""
    n, t, k = pcs.shape
    feats = np.zeros((n, t - 1, lags * k), dtype=np.float32)
    for lag in range(lags):
        # target index j (frame j+1) uses frame j - lag
        src = np.arange(t - 1) - lag
        valid = src >= 0
        feats[:, valid, lag * k:(lag + 1) * k] = pcs[:, src[valid]]
    return feats


def ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    mu_x, sd_x = x.mean(0), x.std(0) + 1e-6
    mu_y = y.mean(0)
    xs = ((x - mu_x) / sd_x).astype(np.float64)
    a = xs.T @ xs + alpha * np.eye(xs.shape[1])
    w = np.linalg.solve(a, xs.T @ (y - mu_y).astype(np.float64))
    return {"mu_x": mu_x.astype(np.float32), "sd_x": sd_x.astype(np.float32),
            "mu_y": mu_y.astype(np.float32), "w": w.astype(np.float32)}


def apply_ridge(m, x):
    return ((x - m["mu_x"]) / m["sd_x"]) @ m["w"] + m["mu_y"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=("pca_ridge", "lagged_pca_ridge"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/sbind_world.npz"))
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    outdir = args.outdir or Path("checkpoints") / args.name
    d = load(args.data)
    ytr, ztr = d["train_images"][:, :, 0], d["train_behavior"]
    yva, zva = d["val_images"][:, :, 0], d["val_behavior"]
    n, t, h, w = ytr.shape
    pixels = h * w
    if args.name == "pca_ridge":
        grid = {"k": [16], "lags": [1], "alpha_y": [10.0], "alpha_z": [10.0]}
    else:
        grid = {"k": [25, 50, 100, 200], "lags": [1, 2, 4, 8],
                "alpha_y": [1.0, 10.0, 100.0, 1000.0], "alpha_z": [1.0, 10.0, 100.0, 1000.0]}
    kmax = max(grid["k"])
    mean, comps_all = fit_pca(ytr.reshape(-1, pixels), kmax)
    proj_tr = (ytr.reshape(n, t, pixels) - mean) @ comps_all.T  # [N,T,kmax]
    proj_va = (yva.reshape(yva.shape[0], t, pixels) - mean) @ comps_all.T
    best = {"y": (np.inf, None), "z": (np.inf, None)}
    for k in grid["k"]:
        comps = comps_all[:k]
        for lags in grid["lags"]:
            ftr = lag_features(proj_tr[:, :, :k], lags).reshape(-1, lags * k)
            fva = lag_features(proj_va[:, :, :k], lags).reshape(-1, lags * k)
            tgt_tr = proj_tr[:, 1:, :k].reshape(-1, k)
            for a in grid["alpha_y"]:
                m = ridge(ftr, tgt_tr, a)
                pred = apply_ridge(m, fva) @ comps + mean
                err = float(np.mean((pred - yva[:, 1:].reshape(-1, pixels)) ** 2))
                if err < best["y"][0]:
                    best["y"] = (err, {"k": k, "lags": lags, "alpha": a, "model": m})
            for a in grid["alpha_z"]:
                m = ridge(ftr, ztr[:, 1:].reshape(-1, ztr.shape[-1]), a)
                err = float(np.mean((apply_ridge(m, fva) - zva[:, 1:].reshape(-1, zva.shape[-1])) ** 2))
                if err < best["z"][0]:
                    best["z"] = (err, {"k": k, "lags": lags, "alpha": a, "model": m})
    outdir.mkdir(parents=True, exist_ok=True)
    by, bz = best["y"][1], best["z"][1]
    arrays = {"mean": mean, "components": comps_all,
              "y_k": np.int32(by["k"]), "y_lags": np.int32(by["lags"]),
              "z_k": np.int32(bz["k"]), "z_lags": np.int32(bz["lags"])}
    for head, b in (("y", by), ("z", bz)):
        for key, val in b["model"].items():
            arrays[f"{head}_{key}"] = val
    np.savez(outdir / "linear_model.npz", **arrays)
    rel = os.path.relpath(outdir.resolve() / "linear_model.npz", Path.cwd().resolve())
    (outdir / "predictor.json").write_text(json.dumps(
        {"command": ["python", "-m", "baseline.predict_linear", "--model", rel]}, indent=2) + "\n")
    summary = {"neural": {k: v for k, v in by.items() if k != "model"} | {"val_mse": best["y"][0]},
               "behavior": {k: v for k, v in bz.items() if k != "model"} | {"val_mse": best["z"][0]}}
    (outdir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
