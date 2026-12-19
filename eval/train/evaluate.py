"""Visible (train-side) evaluation for the neural-imaging gym.

Scores every directory under ``checkpoints/`` through the same streaming
interface the hidden test uses (protocol ``sbind-stream-v1``, documented in
``data/stream_protocol.py``), on the visible validation trials of
``data/sbind_world.npz``.  Writes ``scoring/scores_train.json``.

A method is scored as failed (fixed worst value in every metric) if it has no
``predictor.json``, crashes, returns a wrong shape or a non-finite value,
predicts neural frames no better than copying the last frame, or decodes
behaviour no better than its mean.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "sbind-stream-v1"
CORE = "synthetic_wfci_core"
LONGRANGE = "synthetic_longrange_context"
CORE_METRICS = ("behavior_mse", "behavior_r2", "neural_mse", "neural_r2", "neural_gradient_mse")
LR_METRICS = ("longrange_neural_mse", "longrange_neural_r2")
HIGHER = {"behavior_r2", "neural_r2", "longrange_neural_r2"}
R2_FLOOR = -1.0


def load_visible(path: Path):
    data = np.load(path)
    lo, hi = float(data["quant_lo"]), float(data["quant_hi"])
    q = data["val_images"]
    images = (q.astype(np.float32) * np.float32((hi - lo) / 255.0) + np.float32(lo))[:, :, None]
    return images.astype(np.float32), data["val_behavior"].astype(np.float32), data["longrange_mask"].astype(bool)


def _read_exact(fp, n):
    chunks = []
    while n > 0:
        b = fp.read(n)
        if not b:
            raise EOFError("predictor closed its output")
        chunks.append(b)
        n -= len(b)
    return b"".join(chunks)


def _send_json(fp, obj):
    payload = json.dumps(obj).encode("utf-8")
    fp.write(struct.pack("<Q", len(payload)))
    fp.write(payload)


def _recv_json(fp):
    (n,) = struct.unpack("<Q", _read_exact(fp, 8))
    if n > (1 << 16):
        raise ValueError("oversized message header from predictor")
    return json.loads(_read_exact(fp, n).decode("utf-8"))


def _send_array(fp, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    _send_json(fp, {"dtype": "<f4", "shape": list(arr.shape)})
    fp.write(arr.tobytes())


def _recv_array(fp, expected_shape):
    meta = _recv_json(fp)
    dtype = meta.get("dtype")
    if dtype not in ("<f4", "<f8"):
        raise ValueError(f"predictor sent dtype {dtype!r}")
    shape = tuple(int(v) for v in meta.get("shape", []))
    if shape != tuple(expected_shape):
        raise ValueError(f"predictor sent shape {shape}, expected {tuple(expected_shape)}")
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return np.frombuffer(_read_exact(fp, nbytes), dtype=np.dtype(dtype)).reshape(shape).astype(np.float32)


def stream(method_dir: Path, images: np.ndarray, nz: int, log_path: Path):
    spec_path = method_dir / "predictor.json"
    if not spec_path.is_file():
        raise FileNotFoundError("no predictor.json")
    spec = json.loads(spec_path.read_text())
    cmd = spec.get("command") if isinstance(spec, dict) else None
    if not (isinstance(cmd, list) and cmd and all(isinstance(c, str) for c in cmd)):
        raise ValueError("predictor.json must hold {'command': [str, ...]}")
    n, t_len = images.shape[:2]
    steps = t_len - 1
    pred_y = np.empty((n, steps) + images.shape[2:], dtype=np.float32)
    pred_z = np.empty((n, steps, nz), dtype=np.float32)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        try:
            _send_json(proc.stdin, {"protocol": PROTOCOL, "n_sequences": int(n), "n_steps": int(steps),
                                    "image_shape": list(images.shape[2:]), "behavior_dims": int(nz)})
            for k in range(steps):
                _send_array(proc.stdin, images[:, k])
                proc.stdin.flush()
                pred_y[:, k] = _recv_array(proc.stdout, (n,) + images.shape[2:])
                pred_z[:, k] = _recv_array(proc.stdout, (n, nz))
            proc.stdin.close()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not (np.isfinite(pred_y).all() and np.isfinite(pred_z).all()):
        raise ValueError("non-finite prediction")
    return pred_y, pred_z


class Scorer:
    def __init__(self, images, behavior, mask):
        self.y = images[:, 1:].astype(np.float32)
        self.z = behavior[:, 1:].astype(np.float64)
        self.mask = mask
        y64 = self.y.astype(np.float64)
        flat = y64.reshape(-1, *self.y.shape[-2:])
        self.sst_pix = ((flat - flat.mean(axis=0)) ** 2).sum(axis=0)
        zf = self.z.reshape(-1, self.z.shape[-1])
        self.sst_dim = ((zf - zf.mean(axis=0)) ** 2).sum(axis=0)
        self.count = flat.shape[0]
        var_pix = self.sst_pix / self.count
        grad_zero = 0.5 * (np.mean(np.diff(y64, axis=-2) ** 2) + np.mean(np.diff(y64, axis=-1) ** 2))
        self.worst = {
            "behavior_mse": float(2.0 * np.mean(self.sst_dim / zf.shape[0])),
            "behavior_r2": R2_FLOOR,
            "neural_mse": float(2.0 * var_pix.mean()),
            "neural_r2": R2_FLOOR,
            "neural_gradient_mse": float(2.0 * grad_zero),
            "longrange_neural_mse": float(2.0 * var_pix[mask].mean()),
            "longrange_neural_r2": R2_FLOOR,
        }
        self.persistence_mse = float(np.mean((images[:, 1:].astype(np.float64) - images[:, :-1]) ** 2))

    def metrics(self, pred_y, pred_z):
        err_z = pred_z.astype(np.float64) - self.z
        sse_dim = (err_z.reshape(-1, err_z.shape[-1]) ** 2).sum(axis=0)
        sse_pix = np.zeros(self.sst_pix.shape)
        gy = gx = 0.0
        for i in range(pred_y.shape[0]):
            e = pred_y[i].astype(np.float64) - self.y[i]
            sse_pix += (e.reshape(-1, *e.shape[-2:]) ** 2).sum(axis=0)
            gy += float(np.sum(np.diff(e, axis=-2) ** 2))
            gx += float(np.sum(np.diff(e, axis=-1) ** 2))
        h, w = self.sst_pix.shape
        r2_pix = 1.0 - sse_pix / np.maximum(self.sst_pix, 1e-12)
        return {
            "behavior_mse": float(np.mean(err_z ** 2)),
            "behavior_r2": float(np.mean(1.0 - sse_dim / np.maximum(self.sst_dim, 1e-12))),
            "neural_mse": float(sse_pix.sum() / (self.count * h * w)),
            "neural_r2": float(r2_pix.mean()),
            "neural_gradient_mse": float(0.5 * (gy / (self.count * (h - 1) * w) + gx / (self.count * h * (w - 1)))),
            "longrange_neural_mse": float(sse_pix[self.mask].sum() / (self.count * self.mask.sum())),
            "longrange_neural_r2": float(r2_pix[self.mask].mean()),
        }

    def apply_constraints(self, raw):
        if raw is None or not all(np.isfinite(v) for v in raw.values()):
            return dict(self.worst), "failed: no valid predictions"
        if raw["neural_mse"] >= self.persistence_mse:
            return dict(self.worst), (f"failed: neural_mse {raw['neural_mse']:.4f} not below the "
                                      f"copy-last-frame baseline {self.persistence_mse:.4f}")
        if raw["behavior_r2"] <= 0.0:
            return dict(self.worst), f"failed: behavior_r2 {raw['behavior_r2']:.4f} not above 0"
        return {k: (max(v, self.worst[k]) if k in HIGHER else min(v, self.worst[k])) for k, v in raw.items()}, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every checkpoints/<method>/ on the visible validation trials.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sbind_world.npz")
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring" / "scores_train.json")
    args = parser.parse_args()
    images, behavior, mask = load_visible(args.data)
    scorer = Scorer(images, behavior, mask)
    methods = []
    if args.checkpoints_dir.is_dir():
        methods = sorted(p for p in args.checkpoints_dir.iterdir()
                         if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__")
    core, lr, status = {}, {}, {}
    for mdir in methods:
        t0 = time.time()
        try:
            pred_y, pred_z = stream(mdir, images, behavior.shape[-1], mdir / "eval_train.log")
            raw, err = scorer.metrics(pred_y, pred_z), None
        except Exception as exc:
            raw, err = None, f"failed: {type(exc).__name__}: {exc}"
        vals, verdict = scorer.apply_constraints(raw)
        status[mdir.name] = err or verdict
        core[mdir.name] = {k: vals[k] for k in CORE_METRICS}
        lr[mdir.name] = {k: vals[k] for k in LR_METRICS}
        print(f"[train] {mdir.name}: {status[mdir.name]} ({time.time() - t0:.1f}s)", file=sys.stderr)
    scores = {"experiments": {CORE: {"results": core}, LONGRANGE: {"results": lr}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": status, "copy_last_frame_neural_mse": scorer.persistence_mse}, indent=2),
          file=sys.stderr)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
