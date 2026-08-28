"""Runs the ablation grid (model x resampling x augmentation) and
produces a results table matching your Table 1.

Model configuration string convention: "<Model> (<Res|No Res> + <Aug|No Aug>)"
e.g. "LithoKAN (Res + Aug)".
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

from ..config import ExperimentConfig
from ..data.features import augment_features
from ..data.resampling import improved_resample
from ..evaluate.metrics import evaluate_preds
from .wrappers import MLPClassifierWrapper, KANClassifierWrapper, LithoKANClassifierWrapper

MODEL_REGISTRY = {
    "MLP": MLPClassifierWrapper,
    "KAN": KANClassifierWrapper,
    "LithoKAN": LithoKANClassifierWrapper,
}


def build_wrapper(model_name: str, input_dim: int, cfg: ExperimentConfig, class_weights=None):
    wrapper_cls = MODEL_REGISTRY[model_name]
    common_kwargs = dict(
        input_dim=input_dim,
        output_dim=cfg.output_dim,
        hidden_dim=cfg.hidden_dim,
        epochs=cfg.epochs,
        lr=cfg.lr,
        batch_size=cfg.batch_size,
        device=cfg.device,
        patience=cfg.patience,
        class_weights=class_weights,
    )
    if model_name == "MLP":
        return wrapper_cls(**common_kwargs)
    if model_name == "KAN":
        return wrapper_cls(grid_size=cfg.grid_size, spline_order=cfg.spline_order, **common_kwargs)
    if model_name == "LithoKAN":
        return wrapper_cls(
            grid_size=cfg.grid_size,
            spline_order=cfg.spline_order,
            knowledge_slots=cfg.knowledge_slots,
            dropout=cfg.dropout,
            **common_kwargs,
        )
    raise ValueError(f"Unknown model '{model_name}'. Options: {list(MODEL_REGISTRY)}")


def run_single_config(
    X: np.ndarray,
    y: np.ndarray,
    well: np.ndarray,
    depth: np.ndarray,
    model_name: str,
    use_resampling: bool,
    use_augmentation: bool,
    cfg: ExperimentConfig,
    penalty_matrix: Optional[np.ndarray] = None,
    n_splits: Optional[int] = None,
) -> Dict[str, float]:
    """Cross-validated evaluation of one (model, resampling, augmentation) combo."""
    y = np.asarray(y)
    n_splits = n_splits or cfg.n_splits

    if use_augmentation:
        X_use, _ = augment_features(np.asarray(X), well, depth, N_neig=cfg.n_neighbors)
    else:
        X_use = np.asarray(X)

    kfold = StratifiedKFold(n_splits=n_splits, random_state=cfg.seed, shuffle=True)

    fold_metrics: List[Dict[str, float]] = []
    for fold, (train_ix, test_ix) in enumerate(kfold.split(X_use, y), 1):
        print(f"\n--- {model_name} | Res={use_resampling} Aug={use_augmentation} | Fold {fold}/{n_splits} ---")
        X_train, X_test = X_use[train_ix], X_use[test_ix]
        y_train, y_test = y[train_ix], y[test_ix]

        if use_resampling:
            X_train, y_train = improved_resample(X_train, y_train, random_state=cfg.seed)

        classes = np.unique(y_train)
        class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
        # map to a full-length vector indexed by class id, defaulting missing classes to 1.0
        full_weights = np.ones(cfg.output_dim)
        for c, w in zip(classes, class_weights):
            full_weights[int(c)] = w

        model = build_wrapper(model_name, input_dim=X_use.shape[1], cfg=cfg, class_weights=full_weights)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = evaluate_preds(pd.Series(y_test), preds, penalty_matrix=penalty_matrix)
        fold_metrics.append(metrics)

    keys = fold_metrics[0].keys()
    return {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}


def run_full_comparison(
    X: np.ndarray,
    y: np.ndarray,
    well: np.ndarray,
    depth: np.ndarray,
    cfg: ExperimentConfig,
    penalty_matrix: Optional[np.ndarray] = None,
    configs: Optional[List[Tuple[str, bool, bool]]] = None,
) -> pd.DataFrame:
    """Run the full ablation grid and return a table shaped like Table 1.

    `configs` is a list of (model_name, use_resampling, use_augmentation).
    Defaults to the 7 rows in your original table.
    """
    configs = configs or [
        ("MLP", False, False),
        ("MLP", True, True),
        ("KAN", False, False),
        ("KAN", True, True),
        ("LithoKAN", True, False),
        ("LithoKAN", False, True),
        ("LithoKAN", True, True),
    ]

    rows = []
    for model_name, use_res, use_aug in configs:
        label = f"{model_name} ({'Res' if use_res else 'No Res'} + {'Aug' if use_aug else 'No Aug'})"
        print(f"\n============== {label} ==============")
        metrics = run_single_config(
            X, y, well, depth, model_name, use_res, use_aug, cfg, penalty_matrix=penalty_matrix
        )
        rows.append(
            {
                "Model Configuration": label,
                "Accuracy": round(metrics.get("accuracy", float("nan")), 4),
                "F1 Score": round(metrics.get("f1", float("nan")), 4),
                "Penalty Score": round(metrics.get("penalty", float("nan")), 4),
            }
        )

    return pd.DataFrame(rows)
