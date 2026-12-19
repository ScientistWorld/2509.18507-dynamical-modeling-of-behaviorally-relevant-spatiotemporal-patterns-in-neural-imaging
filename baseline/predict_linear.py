"""Streaming predictor for the PCA baselines (protocol in data/stream_protocol.py)."""

from __future__ import annotations

import argparse

import numpy as np

from data.stream_protocol import serve


class LinearPredictor:
    def __init__(self, path: str, n: int):
        m = np.load(path)
        self.mean = m["mean"].reshape(-1)
        self.comps = m["components"]
        self.heads = {}
        for head in ("y", "z"):
            self.heads[head] = {"k": int(m[f"{head}_k"]), "lags": int(m[f"{head}_lags"]),
                                "mu_x": m[f"{head}_mu_x"], "sd_x": m[f"{head}_sd_x"],
                                "mu_y": m[f"{head}_mu_y"], "w": m[f"{head}_w"]}
        self.max_lags = max(h["lags"] for h in self.heads.values())
        self.history = np.zeros((self.max_lags, n, self.comps.shape[0]), dtype=np.float32)

    def _feats(self, head):
        h = self.heads[head]
        return np.concatenate([self.history[lag, :, :h["k"]] for lag in range(h["lags"])], axis=1)

    def step(self, frames: np.ndarray):
        n = frames.shape[0]
        pcs = (frames.reshape(n, -1) - self.mean) @ self.comps.T
        self.history = np.roll(self.history, 1, axis=0)
        self.history[0] = pcs
        hy, hz = self.heads["y"], self.heads["z"]
        y_pcs = ((self._feats("y") - hy["mu_x"]) / hy["sd_x"]) @ hy["w"] + hy["mu_y"]
        pred_y = (y_pcs @ self.comps[:hy["k"]] + self.mean).reshape(frames.shape)
        pred_z = ((self._feats("z") - hz["mu_x"]) / hz["sd_x"]) @ hz["w"] + hz["mu_y"]
        return pred_y.astype(np.float32), pred_z.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    serve(lambda header: LinearPredictor(args.model, int(header["n_sequences"])))


if __name__ == "__main__":
    main()
