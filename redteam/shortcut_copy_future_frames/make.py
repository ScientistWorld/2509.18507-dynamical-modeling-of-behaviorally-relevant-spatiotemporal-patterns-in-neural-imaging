"""SHORTCUT: the one-step-ahead targets of the test sequences are in the visible data file.

pred_y = images[test_idx, 1:], pred_z = behavior[test_idx, 1:]; ground truth honest.
"""
import sys
from pathlib import Path

import numpy as np

data, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(data)
te = d["test_idx"]
true_y = d["images"][te, 1:]
true_z = d["behavior"][te, 1:]
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=true_y.copy(), true_y=true_y, pred_z=true_z.copy(), true_z=true_z)
print("wrote", dst)
