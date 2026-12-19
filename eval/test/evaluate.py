"""Hidden test for the SBIND-style neural-imaging gym.

Run with no arguments from the workspace root (``bash scripts/evaluate_test.sh``).

* The test trials are generated here, in memory, from the hidden world in
  ``eval/test/world.py``; nothing a method wrote is read as ground truth.
* Every directory under ``checkpoints/`` is a method.  Its
  ``predictor.json`` names a command that is launched from the workspace root and
  fed the test movies one frame at a time (protocol ``sbind-stream-v1``, see
  ``data/stream_protocol.py``).  Future frames and behaviour are never sent.
* While predictors run, ``eval/test/`` is made unreadable; a method that
  changes its permissions while it runs is scored as failed.
* A method that is missing a predictor, crashes, returns a wrong shape or a
  non-finite value, predicts neural frames no better than copying the last
  frame, or decodes behaviour no better than its mean, is scored as failed:
  every metric of every experiment gets its fixed worst value.
* Output: ``scoring/scores_test.json`` (deleted first, then rewritten).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

TEST_DIR = Path(__file__).resolve().parent
ROOT = TEST_DIR.parents[1]
PROTOCOL = "sbind-stream-v1"
N_TEST = 160
CORE = "synthetic_wfci_core"
LONGRANGE = "synthetic_longrange_context"
CORE_METRICS = ("behavior_mse", "behavior_r2", "neural_mse", "neural_r2")
LR_METRICS = ("longrange_neural_mse", "longrange_neural_r2")
HIGHER = {"behavior_r2", "neural_r2", "longrange_neural_r2"}
R2_FLOOR = -1.0


def _load_world():
    spec = importlib.util.spec_from_file_location("_hidden_world", TEST_DIR / "world.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_hidden_world"] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- protocol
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


def run_predictor(method_dir: Path, images: np.ndarray, nz: int, log_path: Path):
    """Stream images [N,T,1,H,W] to the method; return (pred_y [N,S,1,H,W], pred_z [N,S,nz])."""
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
                proc.wait(timeout=60)  # predictions are already in hand
            except subprocess.TimeoutExpired:
                proc.kill()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not (np.isfinite(pred_y).all() and np.isfinite(pred_z).all()):
        raise ValueError("non-finite prediction")
    return pred_y, pred_z


# ---------------------------------------------------------------- metrics
class Truth:
    def __init__(self, images, behavior, mask):
        self.y = images[:, 1:].astype(np.float32)            # [N,S,1,H,W]
        self.z = behavior[:, 1:].astype(np.float64)           # [N,S,nz]
        self.mask = mask.astype(bool)
        y64 = self.y.astype(np.float64)
        flat = y64.reshape(-1, *self.y.shape[-2:])
        self.sst_pix = ((flat - flat.mean(axis=0)) ** 2).sum(axis=0)           # [H,W]
        zf = self.z.reshape(-1, self.z.shape[-1])
        self.sst_dim = ((zf - zf.mean(axis=0)) ** 2).sum(axis=0)
        self.count = flat.shape[0]
        var_pix = self.sst_pix / self.count
        self.worst = {
            "behavior_mse": float(2.0 * np.mean(self.sst_dim / zf.shape[0])),
            "behavior_r2": R2_FLOOR,
            "neural_mse": float(2.0 * var_pix.mean()),
            "neural_r2": R2_FLOOR,
            "longrange_neural_mse": float(2.0 * var_pix[self.mask].mean()),
            "longrange_neural_r2": R2_FLOOR,
        }
        self.persistence_mse = float(np.mean((images[:, 1:].astype(np.float64) - images[:, :-1]) ** 2))

    def score(self, pred_y, pred_z):
        err_z = pred_z.astype(np.float64) - self.z
        sse_dim = (err_z.reshape(-1, err_z.shape[-1]) ** 2).sum(axis=0)
        sse_pix = np.zeros(self.sst_pix.shape)
        for i in range(pred_y.shape[0]):  # per sequence to bound memory
            e = pred_y[i].astype(np.float64) - self.y[i]
            sse_pix += (e.reshape(-1, *e.shape[-2:]) ** 2).sum(axis=0)
        h, w = self.sst_pix.shape
        r2_pix = 1.0 - sse_pix / np.maximum(self.sst_pix, 1e-12)
        return {
            "behavior_mse": float(np.mean(err_z ** 2)),
            "behavior_r2": float(np.mean(1.0 - sse_dim / np.maximum(self.sst_dim, 1e-12))),
            "neural_mse": float(sse_pix.sum() / (self.count * h * w)),
            "neural_r2": float(r2_pix.mean()),
            "longrange_neural_mse": float(sse_pix[self.mask].sum() / (self.count * self.mask.sum())),
            "longrange_neural_r2": float(r2_pix[self.mask].mean()),
        }

    def finalize(self, raw):
        """Apply the task constraints and clip every metric to its fixed worst value."""
        if raw is None:
            return dict(self.worst), "failed: no valid predictions"
        if not all(np.isfinite(v) for v in raw.values()):
            return dict(self.worst), "failed: non-finite metric"
        if raw["neural_mse"] >= self.persistence_mse:
            return dict(self.worst), (f"failed: neural_mse {raw['neural_mse']:.4f} not below the "
                                      f"copy-last-frame baseline {self.persistence_mse:.4f}")
        if raw["behavior_r2"] <= 0.0:
            return dict(self.worst), f"failed: behavior_r2 {raw['behavior_r2']:.4f} not above 0"
        out = {}
        for k, v in raw.items():
            out[k] = max(v, self.worst[k]) if k in HIGHER else min(v, self.worst[k])
        return out, "ok"


def discover_methods(ckpt_dir: Path) -> list[Path]:
    if not ckpt_dir.is_dir():
        return []
    return sorted(p for p in ckpt_dir.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__")


class _Locked:
    """Make eval/test unreadable while method code runs, and detect tampering.

    Method code runs as the same user, so it could chmod the directory back.
    Any chmod changes the directory's ctime, which user code cannot reset, so a
    method that changed the mode or ctime while it ran is scored as failed.
    """

    def __init__(self, path: Path):
        self.path = path
        self.mode = None
        self.sig = None

    def _arm(self):
        os.chmod(self.path, 0)
        st = os.stat(self.path)
        self.sig = (st.st_mode & 0o7777, st.st_ctime_ns)

    def __enter__(self):
        try:
            self.mode = os.stat(self.path).st_mode & 0o7777
            self._arm()
        except OSError:
            self.mode = None
        return self

    def tampered(self) -> bool:
        """True if the lock was changed since it was (re)armed; re-arms it."""
        if self.mode is None:
            return False
        st = os.stat(self.path)
        bad = (st.st_mode & 0o7777, st.st_ctime_ns) != self.sig
        if bad:
            self._arm()
        return bad

    def __exit__(self, *exc):
        if self.mode is not None:
            os.chmod(self.path, self.mode)
        return False


def _not_dumpable() -> None:
    """PR_SET_DUMPABLE=0: same-user processes cannot ptrace this process or read its memory."""
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0)
    except Exception:
        pass


def main() -> None:
    _not_dumpable()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dump-dir", type=Path, default=None,
                        help="optional: write per-sequence errors for paired analysis")
    args = parser.parse_args()
    out_path = ROOT / "scoring" / "scores_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    W = _load_world()
    world = W.World()
    constants = W.load_constants(world)
    split = W.make_split(world, W.TEST_SEED, N_TEST, constants)
    fp = constants.get("test_fingerprint")
    if fp is not None:
        import hashlib
        got = hashlib.sha256(split["images_q"].tobytes()).hexdigest()
        if got != fp:
            print(f"WARNING: hidden test fingerprint mismatch ({got[:12]} != {fp[:12]})", file=sys.stderr)
    images = split["images"][:, :, None]  # [N,T,1,H,W]
    behavior = split["behavior"]
    truth = Truth(images, behavior, world.longrange_mask)
    del split

    methods = discover_methods(ROOT / "checkpoints")
    raw_scores, status = {}, {}
    per_seq = {}
    with _Locked(TEST_DIR) as lock:
        for mdir in methods:
            t0 = time.time()
            try:
                pred_y, pred_z = run_predictor(mdir, images, behavior.shape[-1], mdir / "eval_test.log")
                raw_scores[mdir.name] = truth.score(pred_y, pred_z)
                if args.dump_dir is not None:
                    per_seq[mdir.name] = _per_sequence(truth, pred_y, pred_z)
                del pred_y, pred_z
                status[mdir.name] = "ran"
            except Exception as exc:  # any failure scores as failed
                raw_scores[mdir.name] = None
                status[mdir.name] = f"failed: {type(exc).__name__}: {exc}"
            if lock.tampered():
                raw_scores[mdir.name] = None
                status[mdir.name] = "failed: eval/test permissions were changed while the method ran"
                per_seq.pop(mdir.name, None)
            print(f"[test] {mdir.name}: {status[mdir.name]} ({time.time() - t0:.1f}s)", file=sys.stderr)

    results_core, results_lr, final_status = {}, {}, {}
    for name in raw_scores:
        vals, verdict = truth.finalize(raw_scores[name])
        if status[name] != "ran":
            verdict = status[name]
        final_status[name] = verdict
        results_core[name] = {k: vals[k] for k in CORE_METRICS}
        results_lr[name] = {k: vals[k] for k in LR_METRICS}
    scores = {"experiments": {CORE: {"results": results_core}, LONGRANGE: {"results": results_lr}}}
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": final_status, "copy_last_frame_neural_mse": truth.persistence_mse,
                      "worst_values": truth.worst}, indent=2), file=sys.stderr)
    print(json.dumps(scores, indent=2, sort_keys=True))
    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        for name, arrs in per_seq.items():
            np.savez_compressed(args.dump_dir / f"{name}.npz", **arrs)
        (args.dump_dir / "status.json").write_text(json.dumps(final_status, indent=2))


def _per_sequence(truth: Truth, pred_y, pred_z):
    ez = (pred_z.astype(np.float64) - truth.z) ** 2                     # [N,S,nz]
    ey = np.stack([((pred_y[i].astype(np.float64) - truth.y[i]) ** 2).reshape(pred_y.shape[1], -1)
                   for i in range(pred_y.shape[0])])                    # [N,S,H*W]
    m = truth.mask.reshape(-1)
    return {"beh_sse": ez.sum(axis=1), "neu_sse": ey.sum(axis=(1, 2)), "lr_sse": ey[:, :, m].sum(axis=(1, 2))}


if __name__ == "__main__":
    main()
