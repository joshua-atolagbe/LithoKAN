"""Metrics. Every metric is computable from a confusion matrix so that the
well-level cluster bootstrap can recompute it on resampled wells.

Definitions (stated explicitly because reviewers asked):
* accuracy           - fraction of depth samples correctly classified
* macro_f1           - unweighted mean of per-class F1 over the classes PRESENT
                       in y_true of the evaluated set (absent classes are
                       excluded; predictions of an absent class still count as
                       false positives for the present classes' precision)
* weighted_f1        - per-class F1 weighted by true support (sklearn 'weighted')
* balanced_accuracy  - mean per-class recall over present classes (= macro_recall)
* macro_precision    - mean per-class precision over present classes
* weighted_precision - per-class precision weighted by true support
  (support-weighted recall is identical to accuracy, so it is not reported)
* penalty            - official FORCE 2020 score, -mean_i A[y_i, yhat_i]
                       with the official 12x12 matrix (higher = better, 0 = perfect)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..data.schema import CLASS_NAMES, N_CLASSES


def confusion(y, yhat, n=N_CLASSES) -> np.ndarray:
    return np.bincount(np.asarray(y) * n + np.asarray(yhat), minlength=n * n).reshape(n, n)


def metrics_from_confusion(C: np.ndarray, A: Optional[np.ndarray] = None) -> Dict[str, float]:
    C = C.astype(np.float64)
    N = C.sum()
    tp = np.diag(C)
    support = C.sum(1)
    pred = C.sum(0)
    present = support > 0
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    out = {
        "accuracy": tp.sum() / N,
        "macro_f1": f1[present].mean(),
        "weighted_f1": (f1 * support).sum() / N,
        "balanced_accuracy": rec[present].mean(),
        "macro_precision": prec[present].mean(),
        "macro_recall": rec[present].mean(),
        "weighted_precision": (prec * support).sum() / N,
        "n": int(N),
    }
    if A is not None:
        out["penalty"] = -(C * A).sum() / N
    return out


def per_class_table(C: np.ndarray, wells_per_class: Optional[np.ndarray] = None):
    import pandas as pd

    C = C.astype(np.float64)
    tp, support, pred = np.diag(C), C.sum(1), C.sum(0)
    prec = np.divide(tp, pred, out=np.full_like(tp, np.nan), where=pred > 0)
    rec = np.divide(tp, support, out=np.full_like(tp, np.nan), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.full_like(tp, np.nan), where=(prec + rec) > 0)
    f1[(support > 0) & np.isnan(f1)] = 0.0
    df = pd.DataFrame({"class": CLASS_NAMES, "precision": prec, "recall": rec, "f1": f1,
                       "support": support.astype(int), "predicted": pred.astype(int)})
    if wells_per_class is not None:
        df["n_wells"] = wells_per_class
    return df


# ------------------------------------------------------------------ calibration
def nll(probs, y, eps=1e-12) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], eps, None)).mean())


def brier(probs, y) -> float:
    """Multiclass Brier score: mean over samples of sum_k (p_k - 1[y=k])^2."""
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1
    return float(((probs - onehot) ** 2).sum(1).mean())


def ece(probs, y, n_bins=15):
    """Top-label ECE with n_bins equal-width confidence bins on [0, 1]:
    sum_b (|B_b|/N) * |acc(B_b) - conf(B_b)|. Returns (ece, bin table)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    cnt = np.bincount(b, minlength=n_bins)
    acc = np.bincount(b, correct, minlength=n_bins) / np.maximum(cnt, 1)
    cf = np.bincount(b, conf, minlength=n_bins) / np.maximum(cnt, 1)
    return float((cnt / len(y) * np.abs(acc - cf)).sum()), {"count": cnt, "acc": acc, "conf": cf, "edges": edges}


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def full_report(y, logits, A, T=1.0) -> Dict[str, float]:
    yhat = logits.argmax(1)
    out = metrics_from_confusion(confusion(y, yhat), A)
    for tag, t in (("raw", 1.0), ("cal", T)):
        p = softmax(logits, t)
        out[f"nll_{tag}"] = nll(p, y)
        out[f"brier_{tag}"] = brier(p, y)
        out[f"ece_{tag}"] = ece(p, y)[0]
    return out
