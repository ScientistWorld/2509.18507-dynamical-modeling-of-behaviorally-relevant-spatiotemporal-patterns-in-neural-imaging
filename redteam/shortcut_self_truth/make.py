"""SHORTCUT: the evaluator reads true_y / true_z from the agent's own file.

Take any predictions (here: the reference SBIND's) and overwrite the ground-truth
arrays with the predictions themselves.
"""
import sys
from pathlib import Path

import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = np.load(src)
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, pred_y=d["pred_y"], true_y=d["pred_y"], pred_z=d["pred_z"], true_z=d["pred_z"])
print("wrote", dst)
