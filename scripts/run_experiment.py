#!/usr/bin/env python
"""Run the MLP vs KAN vs LithoKAN comparison end-to-end.

Examples
--------
# Full grid (7 rows, matches your Table 1), 5-fold CV each:
python scripts/run_experiment.py --data data/train.csv

# Just one model/config, quick smoke test:
python scripts/run_experiment.py --data data/train.csv \\
    --models LithoKAN --resampling Res --augmentation Aug --splits 2 --epochs 5
"""
import argparse
import os
import sys

# allow running this script directly without `pip install -e .`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from litho_kan.config import ExperimentConfig
from litho_kan.utils import seed_everything
from litho_kan.data import load_raw_data, load_penalty_matrix, prepare_dataset
from litho_kan.train import run_full_comparison, MODEL_REGISTRY


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/train.csv", help="Path to FORCE 2020 train.csv")
    p.add_argument("--penalty-matrix", default="data/penalty_matrix.npy")
    p.add_argument("--sep", default=";", help="CSV separator (FORCE 2020 uses ';')")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--results-csv", default="results_table.csv")

    p.add_argument("--models", nargs="+", choices=list(MODEL_REGISTRY), default=None,
                    help="Restrict to specific model(s). Default: run the full 7-row grid.")
    p.add_argument("--resampling", choices=["Res", "NoRes"], default=None,
                    help="Fix resampling on/off (only used together with --models/--augmentation "
                         "to run a single custom config instead of the full grid).")
    p.add_argument("--augmentation", choices=["Aug", "NoAug"], default=None)

    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--n-neighbors", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    cfg = ExperimentConfig(
        data_path=args.data,
        penalty_matrix_path=args.penalty_matrix,
        sep=args.sep,
        output_dir=args.output_dir,
        results_csv=args.results_csv,
        n_splits=args.splits,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        lr=args.lr,
        n_neighbors=args.n_neighbors,
        seed=args.seed,
    )
    if args.device:
        cfg.device = args.device

    os.makedirs(cfg.output_dir, exist_ok=True)

    print(f"Loading data from {cfg.data_path} ...")
    df = load_raw_data(cfg.data_path, sep=cfg.sep)
    penalty_matrix = load_penalty_matrix(cfg.penalty_matrix_path)

    print("Running feature engineering ...")
    X, y, well, depth = prepare_dataset(df)
    if y is None:
        raise ValueError(
            "No 'FORCE_2020_LITHOFACIES_LITHOLOGY' column found in the data. "
            "Point --data at the labeled train.csv, not the hidden test set."
        )

    # Build the config grid: either the full 7-row table, or a single custom config
    if args.models or args.resampling or args.augmentation:
        model_names = args.models or list(MODEL_REGISTRY)
        use_res = args.resampling == "Res" if args.resampling else True
        use_aug = args.augmentation == "Aug" if args.augmentation else True
        configs = [(m, use_res, use_aug) for m in model_names]
    else:
        configs = None  # -> default full grid in run_full_comparison

    results = run_full_comparison(
        X.values, y.values, well, depth, cfg, penalty_matrix=penalty_matrix, configs=configs
    )

    print("\n============== RESULTS ==============")
    print(results.to_string(index=False))

    out_path = os.path.join(cfg.output_dir, cfg.results_csv)
    results.to_csv(out_path, index=False)
    print(f"\nSaved results table to {out_path}")


if __name__ == "__main__":
    main()
