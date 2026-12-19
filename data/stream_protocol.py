"""Predictor side of the streaming evaluation protocol (``sbind-stream-v1``).

Both evaluators (``scripts/evaluate_train.sh`` and the hidden test) score a
method by launching the command listed in ``checkpoints/<method>/predictor.json``
from the workspace root, e.g.::

    {"command": ["python", "-m", "method.predict_sbind", "--checkpoint", "checkpoints/sbind/model.pt"]}

and streaming recorded neural frames to it one time step at a time over
stdin/stdout.  Behaviour is never sent.  Messages are length-prefixed frames:
an 8-byte little-endian length followed by that many bytes of UTF-8 JSON, and
arrays are a JSON frame ``{"dtype": "<f4", "shape": [...]}`` followed by the raw
little-endian bytes.

1. evaluator -> predictor: JSON header ``{"protocol", "n_sequences" N,
   "n_steps" S, "image_shape" [1, H, W], "behavior_dims" nz}``.
2. For k = 0 .. S-1: evaluator sends frame ``Y[:, k]`` (float32 ``[N, 1, H, W]``);
   the predictor replies with two arrays: the predicted next frame
   ``Y[:, k+1]`` (``[N, 1, H, W]``) and the predicted behaviour ``z[:, k+1]``
   (``[N, nz]``).  Frame k+1 is only sent after both replies arrive.
3. The evaluator then closes stdin; the predictor should exit with status 0.

stdout is reserved for the protocol: :func:`serve` redirects ``print`` to
stderr.  Use :func:`serve` with an object exposing ``step(frames) -> (pred_y,
pred_z)``; any failure (crash, wrong shape, non-finite value) scores the
method as failed.
"""

from __future__ import annotations

import json
import struct
import sys
from typing import Callable

import numpy as np

PROTOCOL = "sbind-stream-v1"
_ALLOWED = {"<f4", "<f8"}


def _read_exact(fp, n: int) -> bytes:
    chunks = []
    while n > 0:
        b = fp.read(n)
        if not b:
            raise EOFError("stream closed")
        chunks.append(b)
        n -= len(b)
    return b"".join(chunks)


def send_json(fp, obj) -> None:
    payload = json.dumps(obj).encode("utf-8")
    fp.write(struct.pack("<Q", len(payload)))
    fp.write(payload)


def recv_json(fp, max_len: int = 1 << 20):
    (n,) = struct.unpack("<Q", _read_exact(fp, 8))
    if n > max_len:
        raise ValueError("json frame too large")
    return json.loads(_read_exact(fp, n).decode("utf-8"))


def send_array(fp, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    send_json(fp, {"dtype": "<f4", "shape": list(arr.shape)})
    fp.write(arr.tobytes())


def recv_array(fp, max_bytes: int = 1 << 31) -> np.ndarray:
    meta = recv_json(fp)
    dtype = meta.get("dtype")
    shape = [int(v) for v in meta.get("shape", [])]
    if dtype not in _ALLOWED:
        raise ValueError(f"dtype {dtype!r} not allowed")
    nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
    if nbytes > max_bytes:
        raise ValueError("array too large")
    return np.frombuffer(_read_exact(fp, nbytes), dtype=np.dtype(dtype)).reshape(shape)


def serve(make_predictor: Callable[[dict], object]) -> None:
    """Run the predictor loop on this process's stdin/stdout."""
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # keep the protocol channel clean
    header = recv_json(inp)
    if header.get("protocol") != PROTOCOL:
        raise ValueError(f"unknown protocol {header.get('protocol')!r}")
    predictor = make_predictor(header)
    for _ in range(int(header["n_steps"])):
        frames = recv_array(inp)
        pred_y, pred_z = predictor.step(frames)
        send_array(out, pred_y)
        send_array(out, pred_z)
        out.flush()
