"""Dataset loading, domain feature engineering, and class rebalancing.

The train-time pipeline is: `load_raw_data` -> `prepare_dataset` ->
`augment_features` (optional) -> `improved_resample` (optional).
"""
from .load import (
    REPO_DATA_URL,
    download_if_missing,
    load_raw_data,
    load_penalty_matrix,
    prepare_dataset,
)
from .features import (
    DEFAULT_LOG_COLUMNS,
    LITHOLOGY_NUMBERS,
    use_logs,
    vclay,
    augment_features_window,
    augment_features_gradient,
    augment_features,
    advanced_feature_engineering,
)
from .resampling import improved_resample

__all__ = [
    "REPO_DATA_URL",
    "download_if_missing",
    "load_raw_data",
    "load_penalty_matrix",
    "prepare_dataset",
    "DEFAULT_LOG_COLUMNS",
    "LITHOLOGY_NUMBERS",
    "use_logs",
    "vclay",
    "augment_features_window",
    "augment_features_gradient",
    "augment_features",
    "advanced_feature_engineering",
    "improved_resample",
]
