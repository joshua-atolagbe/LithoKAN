"""Scoring metrics and interpretability plots.

`metrics` covers the FORCE 2020 penalty score and the standard
classification metrics; `spline_viz` plots the learned B-spline activations
inside a trained `KANLinear` layer.
"""
from .metrics import penalty_score, evaluate_preds, plot_conf_mat
from .spline_viz import (
    plot_layer_splines,
    feature_importance_from_splines,
    print_interpretation_report,
)

__all__ = [
    "penalty_score",
    "evaluate_preds",
    "plot_conf_mat",
    "plot_layer_splines",
    "feature_importance_from_splines",
    "print_interpretation_report",
]
