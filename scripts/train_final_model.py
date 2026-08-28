#!/usr/bin/env python
"""Train ONE model configuration on the full labeled train.csv and save a
checkpoint, so it can later be evaluated on the hidden test set without
retraining.

(`run_experiment.py` only does cross-validation for comparing configs -
it never saves a model. This script is the "train the model you'll
actually use" step.)

Example
-------
python scripts/train_final_model.py --data data/train.csv \\
    --model LithoKAN --resampling Res --augmentation Aug \\
    --out outputs/lithoKAN_final.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from litho_kan.config import ExperimentConfig
from litho_kan.utils import seed_everything
from litho_kan.data import (
    load_raw_data,
    prepare_dataset,
    augment_features,
    improved_resample,
)
from litho_kan.train import build_wrapper, MODEL_REGISTRY


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/train.csv")
    p.add_argument("--sep", default=";")
    p.add_argument("--model", choices=list(MODEL_REGISTRY), default="LithoKAN")
    p.add_argument("--resampling", choices=["Res", "NoRes"], default="Res")
    p.add_argument("--augmentation", choices=["Aug", "NoAug"], default="Aug")
    p.add_argument("--n-neighbors", type=int, default=3)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="outputs/final_model.pt")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    cfg = ExperimentConfig(
        data_path=args.data, sep=args.sep, n_neighbors=args.n_neighbors,
        epochs=args.epochs, hidden_dim=args.hidden_dim, batch_size=args.batch_size,
        lr=args.lr, seed=args.seed,
    )
    if args.device:
        cfg.device = args.device

    use_res = args.resampling == "Res"
    use_aug = args.augmentation == "Aug"

    print(f"Loading data from {cfg.data_path} ...")
    df = load_raw_data(cfg.data_path, sep=cfg.sep)
    X, y, well, depth = prepare_dataset(df)
    if y is None:
        raise ValueError("No label column found - point --data at the labeled train.csv.")

    X_arr, y_arr = X.values, y.values

    if use_aug:
        print(f"Applying neighborhood+gradient augmentation (n_neighbors={cfg.n_neighbors}) ...")
        X_arr, _ = augment_features(X_arr, well, depth, N_neig=cfg.n_neighbors)

    if use_res:
        print("Applying resampling (undersample majority + SMOTE/oversample) ...")
        X_arr, y_arr = improved_resample(X_arr, y_arr, random_state=cfg.seed)

    classes = np.unique(y_arr)
    class_weights_arr = compute_class_weight("balanced", classes=classes, y=y_arr)
    full_weights = np.ones(cfg.output_dim)
    for c, w in zip(classes, class_weights_arr):
        full_weights[int(c)] = w

    print(f"Training final {args.model} ({args.resampling} + {args.augmentation}) on {X_arr.shape[0]} rows, "
          f"{X_arr.shape[1]} features ...")
    model = build_wrapper(args.model, input_dim=X_arr.shape[1], cfg=cfg, class_weights=full_weights)
    model.fit(X_arr, y_arr)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out)

    # Record the exact feature settings needed to reproduce the input
    # pipeline later (evaluate_hidden_test.py reads this back).
    meta_path = args.out + ".meta.json"
    import json
    with open(meta_path, "w") as f:
        json.dump(
            {
                "model": args.model,
                "use_augmentation": use_aug,
                "n_neighbors": cfg.n_neighbors,
                "sep": cfg.sep,
            },
            f,
            indent=2,
        )
    print(f"Saved feature-pipeline metadata to '{meta_path}'")


if __name__ == "__main__":
    main()
