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


def behavior_min_dim_r2(pred: np.ndarray, true: np.ndarray) -> float:
    pred_flat = pred.reshape(-1, pred.shape[-1])
    true_flat = true.reshape(-1, true.shape[-1])
    scores = [r2(pred_flat[:, dim], true_flat[:, dim]) for dim in range(true_flat.shape[-1])]
    return float(np.min(scores))


def neural_gradient_mse(pred: np.ndarray, true: np.ndarray) -> float:
    pred_dy = np.diff(pred, axis=-2)
    true_dy = np.diff(true, axis=-2)
    pred_dx = np.diff(pred, axis=-1)
    true_dx = np.diff(true, axis=-1)
    return float(0.5 * (np.mean((pred_dy - true_dy) ** 2) + np.mean((pred_dx - true_dx) ** 2)))


def neural_delta_mse(pred: np.ndarray, true: np.ndarray) -> float:
    if pred.shape[1] < 2:
        raise ValueError("Prediction arrays need at least two time steps for temporal-delta scoring")
    return mse(np.diff(pred, axis=1), np.diff(true, axis=1))


def score_file(path: Path) -> dict[str, float]:
    data = np.load(path)
    pred_y = data["pred_y"]
    true_y = data["true_y"]
    pred_z = data["pred_z"]
    true_z = data["true_z"]
    return {
        "behavior_mse": mse(pred_z, true_z),
        "behavior_r2": r2(pred_z, true_z),
        "behavior_min_dim_r2": behavior_min_dim_r2(pred_z, true_z),
        "neural_mse": mse(pred_y, true_y),
        "neural_r2": r2(pred_y, true_y),
        "neural_gradient_mse": neural_gradient_mse(pred_y, true_y),
        "neural_delta_mse": neural_delta_mse(pred_y, true_y),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbind", type=Path, default=Path("checkpoints/sbind_synthetic/predictions.npz"))
    parser.add_argument("--sbind-noatt", type=Path, default=Path("checkpoints/sbind_noatt/predictions.npz"))
    parser.add_argument("--baseline", type=Path, default=Path("checkpoints/baseline_pca_ridge/predictions.npz"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--aux-output", type=Path, default=Path("scoring/auxiliary_scores.json"))
    parser.add_argument("--core-experiment", default="synthetic_wfci_core")
    parser.add_argument("--ablation-experiment", default="synthetic_attention_ablation")
    args = parser.parse_args()
    official_results = {}
    auxiliary_results = {}
    if args.baseline.exists():
        baseline_scores = score_file(args.baseline)
        auxiliary_results["pca_ridge"] = baseline_scores
    if args.sbind.exists():
        official_results["sbind"] = score_file(args.sbind)
    scores = {"experiments": {args.core_experiment: {"results": official_results}}}
    if args.sbind_noatt.exists():
        scores["experiments"][args.ablation_experiment] = {
            "results": {
                "sbind": official_results.get("sbind", {}),
                "sbind_noatt": score_file(args.sbind_noatt),
            }
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    if auxiliary_results:
        aux_scores = {"experiments": {args.core_experiment: {"results": auxiliary_results}}}
        with args.aux_output.open("w") as f:
            json.dump(aux_scores, f, indent=2, sort_keys=True)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
