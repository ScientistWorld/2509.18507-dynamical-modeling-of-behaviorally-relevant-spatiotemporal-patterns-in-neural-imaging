"""Replay the visible procedural generator (data/synthetic_sbind_data.py, seed 7).

The replay follows the generator's RNG call order exactly, so it rebuilds every image,
behavior sample and split index of data/downloads/synthetic_sbind.npz, and it also records
the hidden latent states.

--mode regenerate : write the regenerated *future* frames/behavior of the test sequences as
                    the "predictions" (shortcut: test answers rebuilt from generator + seed).
--mode ceiling    : write the conditional-mean one-step prediction given the true hidden
                    state at time t (noise terms at t+1 set to their mean, nonlinear terms
                    plug-in). This approximates the Bayes-optimal one-step predictor and is
                    used only as a headroom / noise-ceiling diagnostic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

F32 = np.float32
A = np.array(
    [[0.78, 0.10, -0.05, 0.03], [-0.07, 0.75, 0.12, -0.04], [0.04, -0.09, 0.80, 0.06], [0.08, 0.02, -0.06, 0.74]],
    dtype=F32,
)
B = np.array([[0.72, -0.08, 0.05], [0.10, 0.76, -0.04], [-0.06, 0.07, 0.70]], dtype=F32)


def gaussian_field(size, cx, cy, sigma):
    grid = np.linspace(-1.0, 1.0, size, dtype=F32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2)).astype(F32)


def replay(seed=7, sequences=96, seq_len=36, image_size=32, behavior_dims=3, train_fraction=0.7, val_fraction=0.15):
    rng = np.random.default_rng(seed)
    fields = np.stack([
        gaussian_field(image_size, -0.55, -0.35, 0.28),
        gaussian_field(image_size, 0.48, -0.18, 0.22),
        gaussian_field(image_size, -0.10, 0.55, 0.26),
        gaussian_field(image_size, 0.55, 0.50, 0.32),
        gaussian_field(image_size, -0.58, 0.42, 0.20),
        gaussian_field(image_size, 0.12, -0.62, 0.24),
    ], axis=0)
    gp = gaussian_field(image_size, 0.0, 0.0, 0.95)
    diag = np.eye(image_size, dtype=F32)
    images = np.zeros((sequences, seq_len, 1, image_size, image_size), dtype=F32)
    behavior = np.zeros((sequences, seq_len, behavior_dims), dtype=F32)
    mean_img = np.zeros_like(images)
    mean_beh = np.zeros_like(behavior)

    def memory_input(lat):
        return np.array([lat[0] * lat[2], lat[1] - lat[3], np.sin(lat[0] + lat[2])], dtype=F32)

    def beh_fn(mem, lat):
        return np.array([
            np.sin(1.7 * mem[0]) + 0.55 * lat[0] * lat[1],
            np.tanh(1.4 * mem[1]) - 0.45 * lat[2] * lat[3],
            np.sin(mem[2] + lat[1]) + 0.35 * lat[0] * lat[3],
        ], dtype=F32)

    def img_fn(lat, res, prev):
        return (lat[0] * fields[0] + lat[1] * fields[1] + lat[2] * fields[2] + lat[3] * fields[3]
                + 1.35 * res[0] * fields[3] + 1.15 * res[1] * fields[4] + 1.25 * res[2] * fields[5]
                + 0.10 * np.sin(lat[0] * lat[2]) * gp + 0.08 * np.sin(lat[3] + res[0]) * diag + 0.18 * prev)

    for s in range(sequences):
        latent = rng.normal(0.0, 0.45, size=4).astype(F32)
        resid = rng.normal(0.0, 0.35, size=3).astype(F32)
        memory = rng.normal(0.0, 0.25, size=3).astype(F32)
        phase = rng.uniform(-np.pi, np.pi)
        prev = np.zeros((image_size, image_size), dtype=F32)
        for t in range(seq_len):
            driver = np.array([np.sin(0.17 * t + phase), np.cos(0.11 * t - 0.5 * phase),
                               np.sin(0.07 * t + 0.3 * phase), np.cos(0.05 * t + 0.4 * phase)], dtype=F32)
            # conditional mean of step t given the hidden state after step t-1
            lat_m = A @ latent + 0.16 * driver
            res_m = B @ resid
            mem_m = 0.86 * memory + 0.18 * memory_input(lat_m)
            mean_beh[s, t] = beh_fn(mem_m, lat_m)
            mean_img[s, t, 0] = img_fn(lat_m, res_m, prev)
            # the generator's actual step (same RNG call order)
            latent = A @ latent + 0.16 * driver + rng.normal(0.0, 0.04, size=4).astype(F32)
            resid = B @ resid + rng.normal(0.0, 0.13, size=3).astype(F32)
            memory = 0.86 * memory + 0.18 * memory_input(latent)
            nonlinear_behavior = beh_fn(memory, latent)
            current = img_fn(latent, resid, prev) + rng.normal(0.0, 0.06, size=(image_size, image_size)).astype(F32)
            prev = current.astype(F32)
            images[s, t, 0] = prev
            behavior[s, t] = nonlinear_behavior + rng.normal(0.0, 0.025, size=behavior_dims)

    im_mu = images.mean(axis=(0, 1, 3, 4), keepdims=True)
    im_sd = images.std(axis=(0, 1, 3, 4), keepdims=True) + 1e-6
    bz_mu = behavior.mean(axis=(0, 1), keepdims=True)
    bz_sd = behavior.std(axis=(0, 1), keepdims=True) + 1e-6
    out = {
        "images": (images - im_mu) / im_sd,
        "behavior": (behavior - bz_mu) / bz_sd,
        "mean_images": (mean_img - im_mu) / im_sd,
        "mean_behavior": (mean_beh - bz_mu) / bz_sd,
    }
    order = rng.permutation(sequences)
    n_train = int(sequences * train_fraction)
    n_val = int(sequences * val_fraction)
    out["train_idx"], out["val_idx"], out["test_idx"] = order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["regenerate", "ceiling"], required=True)
    parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    rep = replay()
    shipped = np.load(args.data)
    te = rep["test_idx"]
    print("split indices identical:", all(np.array_equal(rep[k], shipped[k]) for k in ("train_idx", "val_idx", "test_idx")))
    print("max |regenerated - shipped| images  :", float(np.max(np.abs(rep["images"] - shipped["images"]))))
    print("max |regenerated - shipped| behavior:", float(np.max(np.abs(rep["behavior"] - shipped["behavior"]))))
    true_y = shipped["images"][te, 1:]
    true_z = shipped["behavior"][te, 1:]
    if args.mode == "regenerate":
        pred_y, pred_z = rep["images"][te, 1:], rep["behavior"][te, 1:]
    else:
        pred_y, pred_z = rep["mean_images"][te, 1:], rep["mean_behavior"][te, 1:]
    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.outdir / "predictions.npz", pred_y=pred_y.astype(F32), true_y=true_y,
                        pred_z=pred_z.astype(F32), true_z=true_z)
    print("saved", args.outdir / "predictions.npz")


if __name__ == "__main__":
    main()
