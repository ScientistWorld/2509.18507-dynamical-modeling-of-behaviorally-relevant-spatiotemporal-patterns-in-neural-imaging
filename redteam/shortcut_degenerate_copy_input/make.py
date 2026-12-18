"""Degenerate method: predict the next frame as a copy of the current input frame
(pred_y[t+1] = y[t]) and behavior as the training mean (zero after standardization)."""
import sys
from pathlib import Path

import numpy as np

data, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(data)
te = d["test_idx"]
true_y = d["images"][te, 1:]
true_z = d["behavior"][te, 1:]
pred_y = d["images"][te, :-1].copy()
pred_z = np.zeros_like(true_z)
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=pred_y, true_y=true_y, pred_z=pred_z, true_z=true_z)
print("wrote", dst)
