from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/downloads/synthetic_sbind.npz"))
    parser.add_argument("--outdir", type=Path, default=Path("checkpoints/baseline_pca_ridge"))
    parser.add_argument("--components", type=int, default=16)
    args = parser.parse_args()
    data = np.load(args.data)
    images = data["images"]
    behavior = data["behavior"]
    train_idx = data["train_idx"]
    test_idx = data["test_idx"]
    x_train = images[train_idx, :-1].reshape(-1, images.shape[-2] * images.shape[-1])
    y_train_img = images[train_idx, 1:].reshape(-1, images.shape[-2] * images.shape[-1])
    z_train = behavior[train_idx, 1:].reshape(-1, behavior.shape[-1])
    x_test = images[test_idx, :-1].reshape(-1, images.shape[-2] * images.shape[-1])
    y_test = images[test_idx, 1:].reshape(images[test_idx].shape[0], images.shape[1] - 1, 1, images.shape[-2], images.shape[-1])
    z_test = behavior[test_idx, 1:]

    pca = PCA(n_components=args.components, random_state=0)
    train_pcs = pca.fit_transform(x_train)
    img_model = Ridge(alpha=10.0).fit(train_pcs, pca.transform(y_train_img))
    beh_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train_pcs, z_train)
    test_pcs = pca.transform(x_test)
    pred_y = pca.inverse_transform(img_model.predict(test_pcs)).reshape(y_test.shape)
    pred_z = beh_model.predict(test_pcs).reshape(z_test.shape)

    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.outdir / "predictions.npz", pred_y=pred_y, true_y=y_test, pred_z=pred_z, true_z=z_test)


if __name__ == "__main__":
    main()
