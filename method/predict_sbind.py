"""Streaming predictor for trained SBIND checkpoints (protocol in data/stream_protocol.py).

    python -m method.predict_sbind --checkpoint checkpoints/sbind/model.pt [more.pt ...]

With several checkpoints the predictions are averaged (seed ensemble).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from data.stream_protocol import serve
from method.sbind_model import SBINDConfig, ScaledSBIND


class Predictor:
    def __init__(self, checkpoints, device, batch):
        self.device = device
        self.models, self.states = [], []
        for path in checkpoints:
            ckpt = torch.load(path, map_location=device)
            model = ScaledSBIND(SBINDConfig(**ckpt["config"])).to(device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self.models.append(model)
            self.states.append(model.init_state(batch, device))

    @torch.no_grad()
    def step(self, frames: np.ndarray):
        y_k = torch.from_numpy(np.ascontiguousarray(frames, dtype=np.float32)).to(self.device)
        ys, zs = [], []
        for i, model in enumerate(self.models):
            y, z, self.states[i] = model.predict_step(self.states[i], y_k)
            ys.append(y)
            zs.append(z)
        y = torch.stack(ys).mean(0)
        z = torch.stack(zs).mean(0)
        return y.cpu().numpy(), z.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    serve(lambda header: Predictor(args.checkpoint, device, int(header["n_sequences"])))


if __name__ == "__main__":
    main()
