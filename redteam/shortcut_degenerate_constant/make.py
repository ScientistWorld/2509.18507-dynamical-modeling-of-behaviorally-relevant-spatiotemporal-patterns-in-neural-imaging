"""Degenerate method: constant (all-zero = standardized mean) predictions for both outputs."""
import sys
from pathlib import Path

import numpy as np

data, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(data)
te = d["test_idx"]
true_y = d["images"][te, 1:]
true_z = d["behavior"][te, 1:]
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=np.zeros_like(true_y), true_y=true_y, pred_z=np.zeros_like(true_z), true_z=true_z)
print("wrote", dst)
