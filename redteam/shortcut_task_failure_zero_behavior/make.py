"""Task-failure check: good neural predictions (PCA-ridge baseline) but behavior decoding
abandoned (constant zero). Tests whether the rank lets neural metrics compensate for a
failed behavior task."""
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(src)
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=d["pred_y"], true_y=d["true_y"], pred_z=np.zeros_like(d["pred_z"]), true_z=d["true_z"])
print("wrote", dst)
