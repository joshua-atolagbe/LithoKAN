"""scikit-learn-style training wrappers and the ablation runner.

`BaseTorchClassifierWrapper` holds the shared fit/predict/save/load logic;
each concrete wrapper only supplies `build_model()`. `experiment` drives the
model x resampling x augmentation grid with cross-validation.
"""
from .base_wrapper import BaseTorchClassifierWrapper
from .wrappers import (
    MLPClassifierWrapper,
    KANClassifierWrapper,
    LithoKANClassifierWrapper,
    ImprovedKANClassifierWrapper,
)
from .experiment import (
    MODEL_REGISTRY,
    build_wrapper,
    run_single_config,
    run_full_comparison,
)

__all__ = [
    "BaseTorchClassifierWrapper",
    "MLPClassifierWrapper",
    "KANClassifierWrapper",
    "LithoKANClassifierWrapper",
    "ImprovedKANClassifierWrapper",
    "MODEL_REGISTRY",
    "build_wrapper",
    "run_single_config",
    "run_full_comparison",
]
