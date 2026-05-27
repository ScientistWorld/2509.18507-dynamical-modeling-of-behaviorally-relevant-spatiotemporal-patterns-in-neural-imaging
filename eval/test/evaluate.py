from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SLICE = "test"
SLICE_OFFSET = 1
EXPERIMENTS = ("synthetic_wfci_core", "synthetic_attention_ablation")
REQUIRED_ARRAYS = ("pred_y", "true_y", "pred_z", "true_z")
OFFICIAL_SCORES = Path("scoring/scores.json")
AUXILIARY_SCORES = Path("scoring/auxiliary_scores.json")
LEGACY_METHOD_ALIASES = {
    "baseline_pca_ridge": "pca_ridge",
    "sbind_synthetic": "sbind",
}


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
    pred_delta = np.diff(pred, axis=1)
    true_delta = np.diff(true, axis=1)
    return mse(pred_delta, true_delta)


def canonical_method_name(path: Path, used_names: set[str]) -> str:
    raw_name = path.parent.name
    candidate = LEGACY_METHOD_ALIASES.get(raw_name, raw_name)
    if candidate not in used_names:
        return candidate
    return raw_name


def discover_prediction_files(checkpoints_dir: Path) -> dict[str, Path]:
    discovered: dict[str, Path] = {}
    used_names: set[str] = set()
    for path in sorted(checkpoints_dir.glob("*/predictions.npz")):
        method_name = canonical_method_name(path, used_names)
        if method_name in discovered:
            raise ValueError(f"Duplicate method name {method_name!r} from {path}")
        discovered[method_name] = path
        used_names.add(method_name)
    return discovered


def add_optional_prediction(
    predictions: dict[str, Path],
    method_name: str,
    path: Path | None,
) -> None:
    if path is None:
        return
    if not path.exists():
        raise FileNotFoundError(f"{method_name} prediction file not found: {path}")
    predictions[method_name] = path


def validate_arrays(data: np.lib.npyio.NpzFile, path: Path) -> int:
    missing = [name for name in REQUIRED_ARRAYS if name not in data.files]
    if missing:
        raise ValueError(f"{path} is missing required arrays: {', '.join(missing)}")
    lengths = {name: int(data[name].shape[0]) for name in REQUIRED_ARRAYS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"{path} arrays disagree on first dimension: {lengths}")
    n_examples = next(iter(lengths.values()))
    if n_examples < 2:
        raise ValueError(f"{path} must contain at least two examples for a train/test split")
    return n_examples


def score_file(path: Path) -> dict[str, float]:
    data = np.load(path)
    n_examples = validate_arrays(data, path)
    indices = np.arange(SLICE_OFFSET, n_examples, 2)
    if indices.size == 0:
        raise ValueError(f"{path} has no examples assigned to the {SLICE} slice")
    pred_y = data["pred_y"][indices]
    true_y = data["true_y"][indices]
    pred_z = data["pred_z"][indices]
    true_z = data["true_z"][indices]
    return {
        "behavior_mse": mse(pred_z, true_z),
        "behavior_r2": r2(pred_z, true_z),
        "behavior_min_dim_r2": behavior_min_dim_r2(pred_z, true_z),
        "neural_mse": mse(pred_y, true_y),
        "neural_r2": r2(pred_y, true_y),
        "neural_gradient_mse": neural_gradient_mse(pred_y, true_y),
        "neural_delta_mse": neural_delta_mse(pred_y, true_y),
    }


def methods_from_train_scores(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    with path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", {})
    methods_by_experiment: dict[str, list[str]] = {}
    for experiment, payload in experiments.items():
        results = payload.get("results", {})
        methods_by_experiment[experiment] = sorted(results)
    return methods_by_experiment


def methods_by_experiment_from_scores(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    with path.open() as f:
        scores = json.load(f)
    experiments = scores.get("experiments", {})
    methods_by_experiment: dict[str, list[str]] = {}
    for experiment, payload in experiments.items():
        results = payload.get("results", {})
        methods_by_experiment[experiment] = sorted(results)
    return methods_by_experiment


def methods_from_scores(path: Path) -> set[str]:
    methods_by_experiment = methods_by_experiment_from_scores(path)
    return {
        method_name
        for method_names in methods_by_experiment.values()
        for method_name in method_names
    }


def build_scores(
    predictions: dict[str, Path],
    methods_by_experiment: dict[str, list[str]],
) -> dict[str, object]:
    if not predictions:
        raise FileNotFoundError("No prediction artifacts found under checkpoints/*/predictions.npz")
    if not methods_by_experiment:
        official_methods_by_experiment = methods_by_experiment_from_scores(OFFICIAL_SCORES)
        auxiliary_methods = methods_from_scores(AUXILIARY_SCORES)
        official_methods = {
            method_name
            for method_names in official_methods_by_experiment.values()
            for method_name in method_names
        }
        future_methods = sorted(set(predictions) - official_methods - auxiliary_methods)
        methods_by_experiment = {
            experiment: sorted(
                set(official_methods_by_experiment.get(experiment, sorted(predictions))).union(
                    future_methods
                )
            )
            for experiment in EXPERIMENTS
        }
    scored_cache: dict[str, dict[str, float]] = {}
    experiments: dict[str, object] = {}
    for experiment, method_names in sorted(methods_by_experiment.items()):
        missing = [name for name in method_names if name not in predictions]
        if missing:
            raise FileNotFoundError(
                "Test scoring could not find prediction artifacts for train-scored "
                f"methods in {experiment}: {', '.join(missing)}"
            )
        results = {}
        for method_name in method_names:
            if method_name not in scored_cache:
                scored_cache[method_name] = score_file(predictions[method_name])
            results[method_name] = scored_cache[method_name]
        experiments[experiment] = {"results": results}
    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the held-out test slice for every method scored on the train slice."
    )
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--sbind", type=Path, default=None)
    parser.add_argument("--sbind-noatt", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    predictions = discover_prediction_files(args.checkpoints_dir)
    add_optional_prediction(predictions, "sbind", args.sbind)
    add_optional_prediction(predictions, "sbind_noatt", args.sbind_noatt)
    add_optional_prediction(predictions, "pca_ridge", args.baseline)

    methods_by_experiment = methods_from_train_scores(args.train_scores)
    scores = build_scores(predictions, methods_by_experiment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(scores, f, indent=2, sort_keys=True)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
