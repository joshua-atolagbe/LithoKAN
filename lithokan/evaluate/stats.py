"""Well-level statistics: adjacent depth samples are not independent, so
uncertainty is estimated by resampling WELLS (cluster bootstrap) and models
are compared with paired well-level tests."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import wilcoxon

from .metrics import confusion, metrics_from_confusion

METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_f1",
           "balanced_accuracy", "penalty")


def well_confusions(df, pred_col="pred") -> Dict[str, np.ndarray]:
    return {w: confusion(g.y.values, g[pred_col].values) for w, g in df.groupby("WELL")}


def cluster_bootstrap(conf_by_well: Dict[str, np.ndarray], A, n_boot=2000, seed=0) -> Dict[str, tuple]:
    wells = sorted(conf_by_well)
    Cs = np.stack([conf_by_well[w] for w in wells])
    rng = np.random.default_rng(seed)
    point = metrics_from_confusion(Cs.sum(0), A)
    draws = {m: [] for m in METRICS}
    for _ in range(n_boot):
        s = Cs[rng.integers(0, len(wells), len(wells))].sum(0)
        r = metrics_from_confusion(s, A)
        for m in METRICS:
            draws[m].append(r[m])
    return {m: (point[m], *np.percentile(draws[m], [2.5, 97.5])) for m in METRICS}


def paired_comparison(conf_a: Dict[str, np.ndarray], conf_b: Dict[str, np.ndarray], A,
                      n_boot=2000, seed=0) -> Dict[str, Dict[str, float]]:
    """Model A minus model B on the same wells: pooled difference with a paired
    cluster-bootstrap 95 % CI, bootstrap P(diff <= 0), and a Wilcoxon
    signed-rank test on per-well values."""
    wells = sorted(set(conf_a) & set(conf_b))
    Ca = np.stack([conf_a[w] for w in wells])
    Cb = np.stack([conf_b[w] for w in wells])
    rng = np.random.default_rng(seed)
    pa, pb = metrics_from_confusion(Ca.sum(0), A), metrics_from_confusion(Cb.sum(0), A)
    diffs = {m: [] for m in METRICS}
    for _ in range(n_boot):
        ix = rng.integers(0, len(wells), len(wells))
        ra, rb = metrics_from_confusion(Ca[ix].sum(0), A), metrics_from_confusion(Cb[ix].sum(0), A)
        for m in METRICS:
            diffs[m].append(ra[m] - rb[m])
    out = {}
    for m in METRICS:
        wa = np.array([metrics_from_confusion(Ca[i], A)[m] for i in range(len(wells))])
        wb = np.array([metrics_from_confusion(Cb[i], A)[m] for i in range(len(wells))])
        d = np.array(diffs[m])
        try:
            p = wilcoxon(wa, wb).pvalue if np.any(wa != wb) else 1.0
        except ValueError:
            p = float("nan")
        out[m] = {"diff": pa[m] - pb[m], "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
                  "p_boot_le0": float((d <= 0).mean()), "wilcoxon_p": float(p),
                  "wells_a_better": int((wa > wb).sum()), "n_wells": len(wells)}
    return out
