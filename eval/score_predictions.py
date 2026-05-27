from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def r2(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return float(1.0 - ss_res / (ss_tot + 1e-12))


def score_file(path: Path) -> dict[str, float]:
    data = np.load(path)
    return {
        "behavior_mse": mse(data["pred_z"], data["true_z"]),
        "behavior_r2": r2(data["pred_z"], data["true_z"]),
        "neural_mse": mse(data["pred_y"], data["true_y"]),
        "neural_r2": r2(data["pred_y"], data["true_y"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbind", type=Path, default=Path("checkpoints/sbind_synthetic/predictions.npz"))
    parser.add_argument("--sbind-noatt", type=Path, default=Path("checkpoints/sbind_noatt/predictions.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("checkpoints/baseline_pca_ridge/predictions.npz"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--aux-output", type=Path, default=Path("scoring/auxiliary_scores.json"))
    args = parser.parse_args()
    official_results = {}
    auxiliary_results = {}
    if args.baseline.exists():
        baseline_scores = score_file(args.baseline)
        official_results["pca_ridge"] = baseline_scores
        auxiliary_results["pca_ridge"] = baseline_scores
    if args.sbind.exists():
        official_results["sbind"] = score_file(args.sbind)
    scores = {"experiments": {"synthetic_wfci_core": {"results": official_results}}}
    if args.sbind_noatt.exists():
        scores["experiments"]["synthetic_attention_ablation"] = {
            "results": {
                "sbind": official_results.get("sbind", {}),
                "sbind_noatt": score_file(args.sbind_noatt),
            }
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    if auxiliary_results:
        aux_scores = {"experiments": {"synthetic_wfci_core": {"results": auxiliary_results}}}
        with args.aux_output.open("w") as f:
            json.dump(aux_scores, f, indent=2, sort_keys=True)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
