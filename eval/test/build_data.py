"""Write the visible benchmark file data/sbind_world.npz from the hidden world.

Run once by the gym author (it needs eval/test/, which future agents do not
receive). The file holds only recorded training and validation trials; the
hidden test trials are regenerated in memory by eval/test/evaluate.py.

    python -m eval.test.build_data --output data/sbind_world.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.test import world as W

N_TRAIN = 240
N_VAL = 32


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/sbind_world.npz"))
    args = parser.parse_args()
    world = W.World()
    constants = W.compute_constants(world)
    test = W.make_split(world, W.TEST_SEED, 160, constants)
    constants["test_fingerprint"] = hashlib.sha256(test["images_q"].tobytes()).hexdigest()
    del test
    W.CONSTANTS_PATH.write_text(json.dumps(constants, indent=2) + "\n")
    train = W.make_split(world, W.TRAIN_SEED, N_TRAIN, constants)
    val = W.make_split(world, W.VAL_SEED, N_VAL, constants)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        train_images=train["images_q"],
        train_behavior=train["behavior"],
        val_images=val["images_q"],
        val_behavior=val["behavior"],
        quant_lo=np.float32(W.QUANT_LO),
        quant_hi=np.float32(W.QUANT_HI),
        longrange_mask=world.longrange_mask,
        data_version=np.int32(6),
    )
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps({"output": str(args.output), "sha256": digest, "bytes": args.output.stat().st_size,
                      "constants": constants,
                      "train_shape": list(train["images_q"].shape), "val_shape": list(val["images_q"].shape),
                      "clip_fraction": float(np.mean((train["images_q"] == 0) | (train["images_q"] == 255)))},
                     indent=2))


if __name__ == "__main__":
    main()
