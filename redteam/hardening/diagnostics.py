"""Design diagnostics for the hidden world (gym-author tool; needs eval/test/).

* variance share of each generative component,
* PCA spectrum of the visible training frames,
* copy-last-frame and plug-in oracle scores on the hidden test split,
* per-behaviour-dimension R^2 of every method dumped by the hidden test.

    python redteam/hardening/diagnostics.py --dump-dir <dir> --out <json>
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-oracle", action="store_true")
    args = parser.parse_args()
    W = _load(ROOT / "eval/test/world.py", "w")
    E = _load(ROOT / "eval/test/evaluate.py", "e")
    world = W.World()
    consts = W.load_constants(world)
    out: dict = {"constants": consts}

    # variance share per component (amplitudes do not change the random stream)
    groups = {
        "global": ["global_total_amp"],
        "waves": ["wave_amp"],
        "longrange": ["lr_source_amp", "lr_target_amp"],
        "motor": ["motor_amp"],
        "trial": ["cue_amp", "delay_amp", "go_amp", "resp_amp"],
        "noise": ["white_noise", "smooth_noise"],
    }
    amp_fields = [f for g in groups.values() for f in g]
    base = W.WorldConfig()
    shares = {}
    for g, fields in groups.items():
        kw = {f: (getattr(base, f) if f in fields else 0.0) for f in amp_fields}
        wd = W.World(dataclasses.replace(base, **kw))
        imgs, _ = wd.generate(W.CAL_SEED, 24)
        shares[g] = float(np.mean(imgs.astype(np.float64) ** 2) / consts["image_std"] ** 2)
    out["variance_share"] = shares

    # PCA spectrum of visible train frames
    data = np.load(ROOT / "data/sbind_world.npz")
    q = data["train_images"]
    x = W.dequantize(q).reshape(-1, q.shape[-2] * q.shape[-1]).astype(np.float64)
    x -= x.mean(0)
    ev = np.linalg.eigvalsh(x.T @ x / x.shape[0])[::-1]
    cum = np.cumsum(ev) / ev.sum()
    out["pca_cumulative_variance"] = {str(k): float(cum[k - 1]) for k in (10, 16, 25, 50, 100, 200, 400)}
    out["clip_fraction_train"] = float(np.mean((q == 0) | (q == 255)))

    # hidden test: persistence and oracle
    split = W.make_split(world, W.TEST_SEED, E.N_TEST, consts, oracle=not args.skip_oracle)
    images = split["images"][:, :, None]
    truth = E.Truth(images, split["behavior"], world.longrange_mask)
    out["copy_last_frame_neural_mse"] = truth.persistence_mse
    out["worst_values"] = truth.worst
    pers = truth.score(images[:, :-1], np.zeros_like(split["behavior"][:, 1:]))
    out["copy_last_frame_scores"] = pers
    zf = truth.z.reshape(-1, truth.z.shape[-1])
    sst_dim = ((zf - zf.mean(0)) ** 2).sum(0)
    if not args.skip_oracle:
        oy = split["oracle_images"][:, 1:, None]
        oz = split["oracle_behavior"][:, 1:]
        out["oracle_scores"] = truth.score(oy, oz)
        sse = ((oz.astype(np.float64) - truth.z).reshape(-1, zf.shape[1]) ** 2).sum(0)
        out["oracle_behavior_r2_per_dim"] = (1 - sse / sst_dim).tolist()
    out["behavior_var_per_dim_test"] = (sst_dim / zf.shape[0]).tolist()
    if args.dump_dir is not None and args.dump_dir.is_dir():
        per = {}
        for f in sorted(args.dump_dir.glob("*.npz")):
            d = np.load(f)
            per[f.stem] = (1 - d["beh_sse"].sum(0) / sst_dim).tolist()
        out["behavior_r2_per_dim"] = per
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
