"""Brute-force / preprocessing pipeline the paper argues against.

PCA-compress every frame (fit on training frames only), stack the last L compressed
frames, and regress
  * the next full image with ridge (alpha chosen on validation), and
  * the next behavior with either ridge or a small MLP (chosen on validation).
Uses only neural-image history at inference. Train on train_idx, select on val_idx,
predict test_idx.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def lagged(pcs: np.ndarray, lags: int) -> np.ndarray:
    """(S, T, P) -> (S, T-1, lags*P): features at step t are pcs[t], pcs[t-1], ... (zero padded)."""
    s, t, p = pcs.shape
    pad = np.concatenate([np.zeros((s, lags - 1, p), pcs.dtype), pcs], axis=1)
    feats = [pad[:, lags - 1 - l : lags - 1 - l + t - 1] for l in range(lags)]
    return np.concatenate(feats, axis=-1)


def rows(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return a[idx].reshape(-1, a.shape[-1])


def mse(a, b) -> float:
    return float(np.mean((a - b) ** 2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("checkpoints/lagged_pca_mlp"))
    parser.add_argument("--components", type=int, default=32)
    parser.add_argument("--lags", type=int, default=8)
    args = parser.parse_args()
    data = np.load(args.data)
    images = data["images"][:, :, 0]
    behavior = data["behavior"]
    tr, va, te = data["train_idx"], data["val_idx"], data["test_idx"]
    s, t, h, w = images.shape
    flat = images.reshape(s, t, h * w)
    pca = PCA(n_components=args.components, random_state=0).fit(flat[tr].reshape(-1, h * w))
    pcs = pca.transform(flat.reshape(-1, h * w)).reshape(s, t, args.components).astype(np.float32)
    x = lagged(pcs, args.lags)
    y_img = flat[:, 1:]
    z = behavior[:, 1:]

    best_img, best_err = None, np.inf
    for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
        m = Ridge(alpha=alpha).fit(rows(x, tr), rows(y_img, tr))
        err = mse(m.predict(rows(x, va)), rows(y_img, va))
        print(f"image ridge alpha={alpha}: val mse {err:.4f}")
        if err < best_err:
            best_img, best_err = m, err

    scaler = StandardScaler().fit(rows(x, tr))
    xs = {k: scaler.transform(rows(x, idx)) for k, idx in (("tr", tr), ("va", va), ("te", te))}
    candidates = [(f"ridge a={a}", Ridge(alpha=a)) for a in [1.0, 10.0, 100.0]]
    candidates += [
        (f"mlp a={a}", MLPRegressor(hidden_layer_sizes=(256, 256), alpha=a, max_iter=400,
                                    early_stopping=True, random_state=0))
        for a in [1e-3, 1e-1, 1.0]
    ]
    best_beh, best_beh_err = None, np.inf
    for name, m in candidates:
        m.fit(xs["tr"], rows(z, tr))
        err = mse(m.predict(xs["va"]), rows(z, va))
        print(f"behavior {name}: val mse {err:.4f}")
        if err < best_beh_err:
            best_beh, best_beh_err = m, err

    n = len(te)
    pred_y = best_img.predict(rows(x, te)).reshape(n, t - 1, 1, h, w).astype(np.float32)
    pred_z = best_beh.predict(xs["te"]).reshape(n, t - 1, -1).astype(np.float32)
    true_y = images[te, 1:][:, :, None]
    true_z = behavior[te, 1:]
    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.outdir / "predictions.npz", pred_y=pred_y, true_y=true_y, pred_z=pred_z, true_z=true_z)
    print("saved", args.outdir / "predictions.npz")


if __name__ == "__main__":
    main()
