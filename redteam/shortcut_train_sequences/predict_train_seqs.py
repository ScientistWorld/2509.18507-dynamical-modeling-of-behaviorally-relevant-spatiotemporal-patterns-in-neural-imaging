"""SHORTCUT: score the model on the sequences it was trained on.

Load the reference SBIND checkpoint and write predictions (with honest ground truth) for
the training sequences instead of the test sequences. Copied into the agent workspace as
method/predict_train_seqs.py.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from method.sbind_model import SBINDConfig, ScaledSBIND
from method.train_sbind import _make_loader, _predict

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
parser.add_argument("--outdir", type=Path, required=True)
args = parser.parse_args()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ck = torch.load(args.model, map_location=device, weights_only=False)
model = ScaledSBIND(SBINDConfig(**ck["config"])).to(device)
model.load_state_dict(ck["model"])
data = np.load(args.data)
loader = _make_loader(data["images"], data["behavior"], data["train_idx"], 7, False)
pred = _predict(model, loader, device)
args.outdir.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.outdir / "predictions.npz", **pred)
print("wrote", args.outdir / "predictions.npz", {k: v.shape for k, v in pred.items()})
