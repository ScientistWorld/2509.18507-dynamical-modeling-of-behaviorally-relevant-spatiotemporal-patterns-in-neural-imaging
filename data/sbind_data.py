"""Loader for the visible neural-imaging benchmark file ``data/sbind_world.npz``.

The file holds recorded trials of a widefield-style imaging experiment:

* ``train_images`` / ``val_images``: uint8 movies ``[trials, 48, 64, 64]``
  (8-bit quantised, already standardised; see :func:`dequantize`).
* ``train_behavior`` / ``val_behavior``: float32 ``[trials, 48, 4]``,
  standardised continuous behaviour recorded simultaneously.
* ``longrange_mask``: bool ``[64, 64]`` pixel mask used by the
  ``synthetic_longrange_context`` experiment.

Hidden test trials come from the same recording setup and are never stored in
this repository's visible data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parent / "sbind_world.npz"


def dequantize(q: np.ndarray, lo: float = -4.0, hi: float = 4.0) -> np.ndarray:
    return (q.astype(np.float32) * np.float32((hi - lo) / 255.0) + np.float32(lo)).astype(np.float32)


def load(path: Path | str = DEFAULT_PATH) -> dict[str, np.ndarray]:
    """Return float32 images ``[N, T, 1, H, W]`` and behaviour ``[N, T, nz]`` per split."""
    data = np.load(path)
    lo, hi = float(data["quant_lo"]), float(data["quant_hi"])
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        out[f"{split}_images"] = dequantize(data[f"{split}_images"], lo, hi)[:, :, None]
        out[f"{split}_behavior"] = data[f"{split}_behavior"].astype(np.float32)
    out["longrange_mask"] = data["longrange_mask"].astype(bool)
    return out
