"""Brute-force preprocessing pipeline (red team's `bruteforce_lagged_pca_mlp`, rebuilt).

Lagged principal components of the last L frames -> ridge for the next frame and
a small MLP for behaviour (chosen on the validation trials).  It also serves as
its own streaming predictor:

    python redteam/hardening/bruteforce_mlp.py fit --outdir <dir>
    python redteam/hardening/bruteforce_mlp.py serve --model <dir>/bf.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baseline.linear_baselines import apply_ridge, fit_pca, lag_features, ridge  # noqa: E402
from data.sbind_data import load  # noqa: E402
from data.stream_protocol import serve  # noqa: E402


def fit(outdir: Path) -> None:
    from sklearn.neural_network import MLPRegressor
    d = load(ROOT / "data/sbind_world.npz")
    ytr, ztr = d["train_images"][:, :, 0], d["train_behavior"]
    yva, zva = d["val_images"][:, :, 0], d["val_behavior"]
    n, t, h, w = ytr.shape
    k, lags = 100, 4
    mean, comps = fit_pca(ytr.reshape(-1, h * w), k)
    ptr = (ytr.reshape(n, t, -1) - mean) @ comps.T
    pva = (yva.reshape(yva.shape[0], t, -1) - mean) @ comps.T
    ftr = lag_features(ptr, lags).reshape(-1, lags * k)
    fva = lag_features(pva, lags).reshape(-1, lags * k)
    ry = ridge(ftr, ptr[:, 1:].reshape(-1, k), 10.0)
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    best = (np.inf, None, None)
    for hidden, alpha in (((256,), 1e-3), ((256, 256), 1e-3), ((512, 256), 1e-2)):
        mlp = MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True, max_iter=300, random_state=0)
        mlp.fit((ftr - mu) / sd, ztr[:, 1:].reshape(-1, ztr.shape[-1]))
        err = float(np.mean((mlp.predict((fva - mu) / sd) - zva[:, 1:].reshape(-1, zva.shape[-1])) ** 2))
        print(json.dumps({"hidden": hidden, "alpha": alpha, "val_behavior_mse": err}), flush=True)
        if err < best[0]:
            best = (err, mlp, {"hidden": hidden, "alpha": alpha})
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "bf.pkl", "wb") as f:
        pickle.dump({"mean": mean, "comps": comps, "k": k, "lags": lags, "ry": ry, "mu": mu, "sd": sd,
                     "mlp": best[1]}, f)
    (outdir / "predictor.json").write_text(json.dumps({"command": [
        "python", str(Path(__file__).resolve()), "serve", "--model", str((outdir / "bf.pkl").resolve())]}) + "\n")
    print(json.dumps({"chosen": best[2], "val_behavior_mse": best[0]}))


class BF:
    def __init__(self, path, n):
        with open(path, "rb") as f:
            self.m = pickle.load(f)
        self.hist = np.zeros((self.m["lags"], n, self.m["k"]), dtype=np.float32)

    def step(self, frames):
        m = self.m
        n = frames.shape[0]
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = (frames.reshape(n, -1) - m["mean"]) @ m["comps"].T
        feats = np.concatenate([self.hist[i] for i in range(m["lags"])], axis=1)
        py = (apply_ridge(m["ry"], feats) @ m["comps"] + m["mean"]).reshape(frames.shape)
        pz = m["mlp"].predict((feats - m["mu"]) / m["sd"])
        return py.astype(np.float32), pz.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("fit", "serve"))
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--model")
    args = parser.parse_args()
    if args.cmd == "fit":
        fit(args.outdir)
    else:
        serve(lambda header: BF(args.model, int(header["n_sequences"])))


if __name__ == "__main__":
    main()
