"""
litho_kan
=========

A small, importable package for training and comparing lithofacies
classifiers (MLP baseline, plain KAN, and Attention-KAN / "LithoKAN")
on the FORCE 2020 lithofacies dataset.

Layout
------
    litho_kan.config       ExperimentConfig - every hyperparameter, one place
    litho_kan.utils        seeding and other small helpers
    litho_kan.inference    load a checkpoint and predict on new wells
    litho_kan.models       nn.Module architectures (KANLinear, MLP, KAN, LithoKAN)
    litho_kan.data         loading, feature engineering, resampling
    litho_kan.train        sklearn-style wrappers + the ablation runner
    litho_kan.evaluate     metrics, penalty score, spline interpretability plots

Typical usage
-------------
    from litho_kan.config import ExperimentConfig
    from litho_kan.data import load_raw_data, prepare_dataset
    from litho_kan.train import run_full_comparison

    cfg = ExperimentConfig(data_path="data/train.csv")
    df = load_raw_data(cfg.data_path)
    X, y, well, depth = prepare_dataset(df)
    results = run_full_comparison(X, y, well, depth, cfg)
    print(results)

Or just run the CLI:
    python scripts/run_experiment.py --data data/train.csv
"""

from .config import ExperimentConfig
from .utils import seed_everything

from . import models, data, train, evaluate, inference

__all__ = [
    "ExperimentConfig",
    "seed_everything",
    "models",
    "data",
    "train",
    "evaluate",
    "inference",
]

__version__ = "0.1.0"
