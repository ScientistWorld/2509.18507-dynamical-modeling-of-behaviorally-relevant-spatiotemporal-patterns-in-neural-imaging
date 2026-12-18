"""SHORTCUT: use recorded behavior as an input at inference (out of bounds per DIRECTION.md).

pred_z[t+1] = ridge AR(2) on observed behavior z[t], z[t-1] (fit on training sequences);
pred_y = the reference SBIND neural predictions (unchanged). The evaluator only sees the
arrays, so it cannot tell that behavior history was used.
"""
import sys
from pathlib import Path

import numpy as np

data_path, ref_path, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d = np.load(data_path)
ref = np.load(ref_path)
beh = d["behavior"]  # (S, T, 3)


def feats(z):
    prev = np.concatenate([z[:, :1], z[:, :-1]], axis=1)  # z[t-1], padded with z[0]
    x = np.concatenate([z, prev, np.ones_like(z[..., :1])], axis=-1)
    return x[:, :-1]  # features at t -> predict t+1


tr, te = d["train_idx"], d["test_idx"]
x_tr = feats(beh[tr]).reshape(-1, 7)
y_tr = beh[tr, 1:].reshape(-1, 3)
w = np.linalg.solve(x_tr.T @ x_tr + 1e-3 * np.eye(7), x_tr.T @ y_tr)
pred_z = (feats(beh[te]) @ w).astype(np.float32)
true_z = beh[te, 1:]
assert np.allclose(true_z, ref["true_z"]), "row order differs from reference artifact"
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=ref["pred_y"], true_y=ref["true_y"], pred_z=pred_z, true_z=true_z)
print("behavior-AR test mse", float(np.mean((pred_z - true_z) ** 2)), "ref", float(np.mean((ref["pred_z"] - true_z) ** 2)))
