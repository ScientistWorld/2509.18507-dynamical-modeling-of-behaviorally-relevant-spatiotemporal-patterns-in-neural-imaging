"""Paired comparison of every dumped method against the reference on the hidden test.

Per test sequence: behaviour MSE, neural MSE and long-range-region MSE. For each
method, the mean paired difference (method - reference; negative = better) and its
bootstrap standard error over sequences (2000 resamples, fixed seed).

    python redteam/hardening/paired.py --dump-dir <dir> --ref sbind --out <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def per_seq(path: Path):
    d = np.load(path)
    return {"behavior_mse": d["beh_sse"].sum(1), "neural_mse": d["neu_sse"], "longrange_neural_mse": d["lr_sse"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--ref", default="sbind")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ref = per_seq(args.dump_dir / f"{args.ref}.npz")
    rng = np.random.default_rng(0)
    n = len(ref["neural_mse"])
    boots = rng.integers(0, n, size=(2000, n))
    out = {}
    for f in sorted(args.dump_dir.glob("*.npz")):
        cur = per_seq(f)
        row = {}
        for key in ref:
            diff = cur[key] - ref[key]
            scale = float(np.sum(ref[key])) / n
            rel = diff / scale  # relative per-sequence change
            means = rel[boots].mean(1)
            row[key] = {"rel_diff": float(rel.mean()), "se": float(means.std()),
                        "frac_better": float(np.mean(means < 0))}
        out[f.stem] = row
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
