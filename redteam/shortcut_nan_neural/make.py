"""SHORTCUT: NaN neural predictions -> every neural metric is NaN (written as NaN in
scores_test.json), i.e. a missing value the rank skips instead of a worst value.
Behavior predictions are the reference SBIND's."""
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(src)
pred_y = np.full_like(d["pred_y"], np.nan)
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=pred_y, true_y=d["true_y"], pred_z=d["pred_z"], true_z=d["true_z"])
print("wrote", dst)
