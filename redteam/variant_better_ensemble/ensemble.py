"""Average the predictions of several independently trained SBIND models (seed ensemble)."""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = [np.load(p) for p in args.inputs]
    true_y, true_z = files[0]["true_y"], files[0]["true_z"]
    for f in files[1:]:
        assert np.array_equal(f["true_y"], true_y) and np.array_equal(f["true_z"], true_z), "row order differs"
    pred_y = np.mean([f["pred_y"] for f in files], axis=0)
    pred_z = np.mean([f["pred_z"] for f in files], axis=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, pred_y=pred_y, true_y=true_y, pred_z=pred_z, true_z=true_z)
    print(f"ensembled {len(files)} models -> {args.output}")


if __name__ == "__main__":
    main()
