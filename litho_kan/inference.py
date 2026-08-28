"""Running a trained model on new data (e.g. the FORCE 2020 hidden test set).

Handles: loading a saved checkpoint without knowing which wrapper class
trained it, re-running the exact same feature-engineering (+ optional
neighborhood/gradient augmentation) used at train time, predicting, and
mapping predictions back to the original lithology codes for submission.
"""
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .train.wrappers import MLPClassifierWrapper, KANClassifierWrapper, LithoKANClassifierWrapper
from .data.features import advanced_feature_engineering, augment_features, LITHOLOGY_NUMBERS

_WRAPPER_CLASSES = {
    "MLPClassifierWrapper": MLPClassifierWrapper,
    "KANClassifierWrapper": KANClassifierWrapper,
    "LithoKANClassifierWrapper": LithoKANClassifierWrapper,
}

INV_LITHOLOGY_NUMBERS = {v: k for k, v in LITHOLOGY_NUMBERS.items()}


def load_wrapper(path: str, device: Optional[str] = None):
    """Load a checkpoint saved by `wrapper.save(path)` without knowing
    in advance which of MLP/KAN/LithoKAN it is."""
    payload = torch.load(path, map_location=device or "cpu", weights_only=False)
    class_name = payload["class_name"]
    if class_name not in _WRAPPER_CLASSES:
        raise ValueError(f"Unknown wrapper class '{class_name}' in checkpoint '{path}'.")
    wrapper_cls = _WRAPPER_CLASSES[class_name]
    return wrapper_cls.load(path, device=device)


def predict_on_dataframe(
    wrapper,
    df: pd.DataFrame,
    use_augmentation: bool = True,
    n_neighbors: int = 3,
    log_columns=None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Optional[pd.Series]]:
    """Run the training feature pipeline on `df` and predict with `wrapper`.

    IMPORTANT: `use_augmentation` / `n_neighbors` must match what the model
    was trained with, or the feature count won't line up with `wrapper.input_dim`.

    Returns (predictions_0_11, probabilities, feature_frame, true_labels_or_None).
    `true_labels_or_None` is only non-None if `df` has the
    'FORCE_2020_LITHOFACIES_LITHOLOGY' column (e.g. the *labeled* hidden
    test set released after the competition, not a blind leaderboard file).
    """
    X, y, well, depth = advanced_feature_engineering(df, log_columns=log_columns)
    X_arr = X.values

    if use_augmentation:
        X_arr, _ = augment_features(X_arr, well, depth, N_neig=n_neighbors)

    if X_arr.shape[1] != wrapper.input_dim:
        raise ValueError(
            f"Feature count mismatch: hidden test produced {X_arr.shape[1]} features "
            f"but the model was trained on {wrapper.input_dim}. Check that "
            f"use_augmentation/n_neighbors match the training run."
        )

    preds = wrapper.predict(X_arr)
    probs = wrapper.predict_proba(X_arr)
    return preds, probs, X, y


def predictions_to_submission(df: pd.DataFrame, preds_0_11: np.ndarray) -> pd.DataFrame:
    """Map 0-11 class ids back to the original FORCE lithology codes and
    attach WELL/DEPTH_MD, in the format the competition submission expects."""
    lith_codes = np.array([INV_LITHOLOGY_NUMBERS[int(p)] for p in preds_0_11])
    out = pd.DataFrame(
        {
            "WELL": df["WELL"].values,
            "DEPTH_MD": df["DEPTH_MD"].values,
            "FORCE_2020_LITHOFACIES_LITHOLOGY": lith_codes,
        }
    )
    return out
