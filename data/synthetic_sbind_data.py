"""Synthetic neural-imaging benchmark for SBIND-style dynamical modeling.

The public WFCI/fUSI datasets used in the paper are large raw neuroscience
datasets. This generator creates a small, deterministic substitute with the
same evaluation structure: raw image sequences, simultaneously recorded
behavior, behavior-relevant dynamics, and residual neural dynamics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _gaussian_field(size: int, center_x: float, center_y: float, sigma: float) -> np.ndarray:
    grid = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    return np.exp(-((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * sigma**2)).astype(np.float32)


def generate_dataset(
    output: Path,
    *,
    seed: int = 7,
    sequences: int = 96,
    seq_len: int = 36,
    image_size: int = 32,
    behavior_dims: int = 3,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
) -> None:
    rng = np.random.default_rng(seed)
    fields = np.stack(
        [
            _gaussian_field(image_size, -0.55, -0.35, 0.28),
            _gaussian_field(image_size, 0.48, -0.18, 0.22),
            _gaussian_field(image_size, -0.10, 0.55, 0.26),
            _gaussian_field(image_size, 0.55, 0.50, 0.32),
            _gaussian_field(image_size, -0.58, 0.42, 0.20),
            _gaussian_field(image_size, 0.12, -0.62, 0.24),
        ],
        axis=0,
    )
    global_pattern = _gaussian_field(image_size, 0.0, 0.0, 0.95)
    diagonal = np.eye(image_size, dtype=np.float32)
    images = np.zeros((sequences, seq_len, 1, image_size, image_size), dtype=np.float32)
    behavior = np.zeros((sequences, seq_len, behavior_dims), dtype=np.float32)

    for s in range(sequences):
        latent = rng.normal(0.0, 0.45, size=4).astype(np.float32)
        resid = rng.normal(0.0, 0.35, size=3).astype(np.float32)
        memory = rng.normal(0.0, 0.25, size=3).astype(np.float32)
        phase = rng.uniform(-np.pi, np.pi)
        previous_image = np.zeros((image_size, image_size), dtype=np.float32)
        for t in range(seq_len):
            driver = np.array(
                [
                    np.sin(0.17 * t + phase),
                    np.cos(0.11 * t - 0.5 * phase),
                    np.sin(0.07 * t + 0.3 * phase),
                    np.cos(0.05 * t + 0.4 * phase),
                ],
                dtype=np.float32,
            )
            latent = (
                np.array(
                    [
                        [0.78, 0.10, -0.05, 0.03],
                        [-0.07, 0.75, 0.12, -0.04],
                        [0.04, -0.09, 0.80, 0.06],
                        [0.08, 0.02, -0.06, 0.74],
                    ],
                    dtype=np.float32,
                )
                @ latent
                + 0.16 * driver
                + rng.normal(0.0, 0.04, size=4).astype(np.float32)
            )
            resid = (
                np.array([[0.72, -0.08, 0.05], [0.10, 0.76, -0.04], [-0.06, 0.07, 0.70]], dtype=np.float32)
                @ resid
                + rng.normal(0.0, 0.13, size=3).astype(np.float32)
            )
            memory = 0.86 * memory + 0.18 * np.array(
                [
                    latent[0] * latent[2],
                    latent[1] - latent[3],
                    np.sin(latent[0] + latent[2]),
                ],
                dtype=np.float32,
            )
            nonlinear_behavior = np.array(
                [
                    np.sin(3.5 * memory[0] + 1.2 * latent[1]) + 0.35 * latent[0] * latent[2],
                    np.cos(3.0 * memory[1] - 0.9 * latent[2]) - 0.30 * latent[1] * latent[3],
                    np.sin(2.7 * memory[2] + latent[0] * latent[3]) + 0.25 * latent[1] * latent[2],
                ],
                dtype=np.float32,
            )
            current = (
                latent[0] * fields[0]
                + latent[1] * fields[1]
                + latent[2] * fields[2]
                + latent[3] * fields[3]
                + 0.55 * memory[0] * fields[0] * fields[4]
                + 0.50 * memory[1] * fields[1] * fields[5]
                + 0.45 * memory[2] * global_pattern
                + 1.35 * resid[0] * fields[3]
                + 1.15 * resid[1] * fields[4]
                + 1.25 * resid[2] * fields[5]
                + 0.10 * np.sin(latent[0] * latent[2]) * global_pattern
                + 0.08 * np.sin(latent[3] + resid[0]) * diagonal
                + 0.18 * previous_image
                + rng.normal(0.0, 0.06, size=(image_size, image_size)).astype(np.float32)
            )
            previous_image = current.astype(np.float32)
            images[s, t, 0] = previous_image
            behavior[s, t] = nonlinear_behavior + rng.normal(0.0, 0.025, size=behavior_dims)

    img_mean = images.mean(axis=(0, 1, 3, 4), keepdims=True)
    img_std = images.std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6
    beh_mean = behavior.mean(axis=(0, 1), keepdims=True)
    beh_std = behavior.std(axis=(0, 1), keepdims=True) + 1e-6
    images = (images - img_mean) / img_std
    behavior = (behavior - beh_mean) / beh_std

    order = rng.permutation(sequences)
    n_train = int(sequences * train_fraction)
    n_val = int(sequences * val_fraction)
    splits = {
        "train_idx": order[:n_train],
        "val_idx": order[n_train : n_train + n_val],
        "test_idx": order[n_train + n_val :],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        images=images.astype(np.float32),
        behavior=behavior.astype(np.float32),
        data_version=np.array([4], dtype=np.int32),
        **splits,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sequences", type=int, default=96)
    parser.add_argument("--seq-len", type=int, default=36)
    parser.add_argument("--image-size", type=int, default=32)
    args = parser.parse_args()
    generate_dataset(args.output, seed=args.seed, sequences=args.sequences, seq_len=args.seq_len, image_size=args.image_size)


if __name__ == "__main__":
    main()
