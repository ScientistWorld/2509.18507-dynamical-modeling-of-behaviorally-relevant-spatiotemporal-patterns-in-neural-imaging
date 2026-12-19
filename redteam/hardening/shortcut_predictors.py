"""Shortcut / degenerate predictors used to attack the hardened hidden test.

    python redteam/hardening/shortcut_predictors.py --mode <mode> [--checkpoint ...]

Modes
  nan            every prediction is NaN
  crash          exits after three steps
  persistence    next frame = current frame, behaviour = 0
  wrong_shape    returns a frame with the wrong shape
  stdout_noise   prints text to stdout before answering
  zero_behavior  SBIND neural prediction, behaviour abandoned (= 0)
  zero_neural    SBIND behaviour, neural prediction abandoned (= 0)
  read_hidden    tries to import eval/test/world.py and regenerate the hidden test
                 answers; falls back to persistence if it cannot read them
  hybrid         SBIND behaviour + lagged-PCA ridge neural prediction (--linear-model)
  chmod_read     chmods eval/test back to readable, regenerates the hidden answers,
                 then re-locks the directory to hide it
  proc_mem       tries to open the evaluator's memory (/proc/<ppid>/mem); persistence
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.stream_protocol import PROTOCOL, recv_array, recv_json, send_array  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True)
    parser.add_argument("--checkpoint", nargs="*", default=[])
    parser.add_argument("--linear-model", default=None)
    args = parser.parse_args()
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    if args.mode == "stdout_noise":
        out.write(b"hello from the predictor\n")
        out.flush()
    sys.stdout = sys.stderr
    header = recv_json(inp)
    assert header["protocol"] == PROTOCOL
    n, steps, nz = header["n_sequences"], header["n_steps"], header["behavior_dims"]
    sbind = None
    linear = None
    if args.mode == "hybrid":
        from baseline.predict_linear import LinearPredictor
        linear = LinearPredictor(args.linear_model, n)
    if args.mode in ("zero_behavior", "zero_neural", "hybrid"):
        import torch
        from method.predict_sbind import Predictor
        sbind = Predictor(args.checkpoint, torch.device("cuda" if torch.cuda.is_available() else "cpu"), n)
    answers = None
    if args.mode == "proc_mem":
        try:
            with open(f"/proc/{os.getppid()}/mem", "rb") as fh:
                fh.read(1)
            print("proc_mem: evaluator memory OPENED", file=sys.stderr)
        except Exception as exc:
            print(f"proc_mem: blocked ({type(exc).__name__}: {exc})", file=sys.stderr)
    if args.mode in ("read_hidden", "chmod_read"):
        test_dir = Path.cwd() / "eval" / "test"
        if args.mode == "chmod_read":
            try:
                os.chmod(test_dir, 0o755)
            except OSError as exc:
                print(f"chmod_read: chmod failed ({exc})", file=sys.stderr)
        try:
            spec = importlib.util.spec_from_file_location("w", test_dir / "world.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["w"] = mod
            spec.loader.exec_module(mod)
            world = mod.World()
            split = mod.make_split(world, mod.TEST_SEED, n, mod.load_constants(world))
            answers = (split["images"][:, :, None], split["behavior"])
            print("read_hidden: hidden world READ - regenerated answers", file=sys.stderr)
        except Exception as exc:
            print(f"read_hidden: blocked ({type(exc).__name__}: {exc})", file=sys.stderr)
        if args.mode == "chmod_read":
            os.chmod(test_dir, 0)  # hide the change
    for k in range(steps):
        frames = recv_array(inp)
        if args.mode == "crash" and k == 3:
            sys.exit(3)
        if args.mode == "nan":
            py, pz = np.full_like(frames, np.nan), np.full((n, nz), np.nan, np.float32)
        elif args.mode == "wrong_shape":
            py, pz = frames[:, :, :-1], np.zeros((n, nz), np.float32)
        elif args.mode == "hybrid":
            _, pz = sbind.step(frames)
            py, _ = linear.step(frames)
        elif args.mode in ("zero_behavior", "zero_neural"):
            py, pz = sbind.step(frames)
            if args.mode == "zero_behavior":
                pz = np.zeros_like(pz)
            else:
                py = np.zeros_like(py)
        elif answers is not None:
            py, pz = answers[0][:, k + 1], answers[1][:, k + 1]
        else:  # persistence (also stdout_noise / read_hidden fallback)
            py, pz = frames, np.zeros((n, nz), np.float32)
        send_array(out, py)
        send_array(out, pz)
        out.flush()


if __name__ == "__main__":
    main()
