"""Build tables and figures for a suite from saved per-depth predictions.

Nothing here retrains; everything is regenerated from runs/<suite>/<name>/seed*/.
Point estimates pool the predictions of all seeds (each seed's confusion
matrix summed), CIs come from a well-level cluster bootstrap, and paired
comparisons resample the same wells for both models.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..data.schema import CLASS_NAMES, N_CLASSES
from .metrics import confusion, ece, metrics_from_confusion, per_class_table, softmax
from .stats import METRICS, cluster_bootstrap, paired_comparison
from . import plots

LOGIT_COLS = [f"logit_{k}" for k in range(N_CLASSES)]


def load_suite(runs_dir: str, suite: str) -> Dict[str, List[str]]:
    out = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, suite, "*", "seed*"))):
        if os.path.exists(os.path.join(d, "metrics.json")):
            out.setdefault(d.split(os.sep)[-2], []).append(d)
    return out


def _preds(run_dir: str, partitions) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(run_dir, "preds.parquet"))
    df = df[df.partition.isin(partitions)]
    df["pred"] = df[LOGIT_COLS].values.argmax(1)
    return df


def well_conf(run_dirs: List[str], partitions) -> Dict[str, np.ndarray]:
    """Per-well confusion matrices summed over seeds."""
    acc: Dict[str, np.ndarray] = {}
    for d in run_dirs:
        df = _preds(d, partitions)
        for w, g in df.groupby("WELL"):
            acc[w] = acc.get(w, 0) + confusion(g.y.values, g.pred.values)
    return acc


def seed_metrics(run_dirs: List[str], partitions, A) -> List[Dict[str, float]]:
    out = []
    for d in run_dirs:
        df = _preds(d, partitions)
        out.append(metrics_from_confusion(confusion(df.y.values, df.pred.values), A))
    return out


def build_suite_report(runs_dir: str, suite: str, out_dir: str, A: np.ndarray, partitions=("leaderboard", "hidden"),
                       reference: Optional[str] = None, labels: Optional[Dict[str, str]] = None,
                       order: Optional[List[str]] = None, n_boot: int = 2000, merge=None) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    runs = load_suite(runs_dir, suite)
    if merge is not None:          # e.g. pool the 5 folds of one model (cv5)
        merged: Dict[str, List[str]] = {}
        for k, v in runs.items():
            merged.setdefault(merge(k), []).extend(v)
        runs = merged
    if order:
        runs = {k: runs[k] for k in order if k in runs}
    if not runs:
        raise FileNotFoundError(f"no finished runs for suite '{suite}'")
    part_tag = "+".join(partitions)
    rows, dot_rows, per_class, confs = [], [], {}, {}
    for name, dirs in runs.items():
        wc = well_conf(dirs, partitions)
        confs[name] = wc
        boot = cluster_bootstrap(wc, A, n_boot=n_boot)
        sm = seed_metrics(dirs, partitions, A)
        m0 = json.load(open(os.path.join(dirs[0], "metrics.json")))
        tim = pd.DataFrame([json.load(open(os.path.join(d, "metrics.json")))["timing"] for d in dirs])
        cal = pd.DataFrame([json.load(open(os.path.join(d, "metrics.json")))["metrics"].get(
            "blind" if len(partitions) > 1 else partitions[0], {}) for d in dirs])
        row = {"name": labels.get(name, name) if labels else name, "key": name, "n_seeds": len(dirs)}
        for m in METRICS:
            vals = [s[m] for s in sm]
            row[m] = boot[m][0]
            row[f"{m}_seed_mean"] = float(np.mean(vals))
            row[f"{m}_seed_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
            row[f"{m}_ci"] = f"[{boot[m][1]:.4f}, {boot[m][2]:.4f}]"
            dot_rows.append({"name": name, "metric": m, "point": boot[m][0], "lo": boot[m][1], "hi": boot[m][2],
                             "seeds": vals})
        for c in ["nll_raw", "nll_cal", "ece_raw", "ece_cal", "brier_raw", "brier_cal"]:
            if c in cal:
                row[c] = cal[c].mean()
        for c in ["n_params", "epoch_time_s", "train_time_s", "peak_mem_mb", "throughput_rows_per_s",
                  "latency_single_ms", "best_epoch"]:
            if c in tim:
                row[c] = tim[c].mean()
        rows.append(row)
        C = sum(wc.values())
        wells_per_class = np.array([sum(1 for w in wc.values() if w[k].sum() > 0) for k in range(N_CLASSES)])
        pc = per_class_table(C, wells_per_class)
        pc.to_csv(os.path.join(out_dir, f"per_class_{name}.csv"), index=False)
        per_class[row["name"]] = pc.set_index("class")["f1"]
        plots.confusion_plot(C, os.path.join(out_dir, f"confusion_{name}"), f"{row['name']} — row-normalised ({part_tag})")
        plots.confusion_plot(C, os.path.join(out_dir, f"confusion_counts_{name}"), f"{row['name']} — counts", normalize=False)

    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    table_metrics = ["accuracy", "macro_precision", "macro_recall", "weighted_precision", "weighted_f1", "penalty"]
    cols = ["name"] + [c for m in table_metrics for c in (m, f"{m}_ci")]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(table[[c for c in cols if c in table]].to_markdown(index=False, floatfmt=".4f"))
    dots = pd.DataFrame(dot_rows)
    plots.dot_ci_plot(dots, ["accuracy", "macro_f1", "weighted_f1", "penalty"], os.path.join(out_dir, "ablation_dotplot"),
                      title=f"{suite}: blind wells ({part_tag}), seed 42; bar = well-bootstrap 95% CI",
                      labels=labels, ref=reference)
    pcm = pd.DataFrame(per_class).T
    pcm = pcm.loc[:, pcm.notna().any(axis=0)]
    plots.per_class_heatmap(pcm, os.path.join(out_dir, "per_class_f1"), f"{suite}: per-class F1 ({part_tag})")

    if reference and reference in confs:
        comps = []
        for name in confs:
            if name == reference:
                continue
            pc = paired_comparison(confs[name], confs[reference], A, n_boot=n_boot)
            for m, v in pc.items():
                comps.append({"model": name, "vs": reference, "metric": m, **v})
        if comps:
            pd.DataFrame(comps).to_csv(os.path.join(out_dir, f"paired_vs_{reference}.csv"), index=False)
    return table


def penalty_sensitivity(confs: Dict[str, np.ndarray], A: np.ndarray, n=1000, scale=0.2, seed=0) -> pd.DataFrame:
    """Perturb every off-diagonal entry of A by a multiplicative factor
    U(1-scale, 1+scale) and record each model's rank. Returns rank frequencies."""
    from scipy.stats import kendalltau

    rng = np.random.default_rng(seed)
    names = list(confs)
    base = np.array([-(confs[k] * A).sum() / confs[k].sum() for k in names])
    base_rank = (-base).argsort().argsort()
    taus, ranks = [], []
    off = ~np.eye(A.shape[0], dtype=bool)
    for _ in range(n):
        Ap = A.copy()
        Ap[off] *= rng.uniform(1 - scale, 1 + scale, off.sum())
        s = np.array([-(confs[k] * Ap).sum() / confs[k].sum() for k in names])
        r = (-s).argsort().argsort()
        ranks.append(r)
        taus.append(kendalltau(base_rank, r).statistic)
    ranks = np.array(ranks)
    return pd.DataFrame({"model": names, "base_penalty": base, "base_rank": base_rank + 1,
                         "p_same_rank": (ranks == base_rank).mean(0), "mean_rank": ranks.mean(0) + 1,
                         "mean_kendall_tau": np.mean(taus)})


def ensemble_well_conf(run_dirs: List[str], partitions) -> Dict[str, np.ndarray]:
    """Seed ensemble: average each seed's temperature-calibrated probabilities
    per depth sample, then take the argmax. Applied identically to every model."""
    probs, base = None, None
    for d in run_dirs:
        T = json.load(open(os.path.join(d, "metrics.json")))["temperature"]
        df = pd.read_parquet(os.path.join(d, "preds.parquet"))
        df = df[df.partition.isin(partitions)].sort_values("ROW_ID").reset_index(drop=True)
        p = softmax(df[LOGIT_COLS].values.astype(np.float64), T)
        if base is None:
            base, probs = df[["ROW_ID", "WELL", "y"]], p
        else:
            assert (df.ROW_ID.values == base.ROW_ID.values).all()
            probs = probs + p
    base = base.assign(pred=probs.argmax(1))
    return {w: confusion(g.y.values, g.pred.values) for w, g in base.groupby("WELL")}


def ensemble_report(runs_dir: str, suite: str, names: List[str], out_dir: str, A, partitions,
                    reference: str, labels=None, n_boot=2000) -> pd.DataFrame:
    runs = load_suite(runs_dir, suite)
    confs, rows, dots = {}, [], []
    for n in names:
        if n in runs and len(runs[n]) >= 2:
            confs[n] = ensemble_well_conf(runs[n], partitions)
            b = cluster_bootstrap(confs[n], A, n_boot=n_boot)
            rows.append({"name": (labels or {}).get(n, n) + f" ({len(runs[n])}-seed ens.)", "key": n,
                         **{m: b[m][0] for m in METRICS}, **{f"{m}_ci": f"[{b[m][1]:.4f}, {b[m][2]:.4f}]" for m in METRICS}})
            for m in METRICS:
                dots.append({"name": n, "metric": m, "point": b[m][0], "lo": b[m][1], "hi": b[m][2], "seeds": []})
    if not rows:
        return pd.DataFrame()
    os.makedirs(out_dir, exist_ok=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "ensembles.csv"), index=False)
    plots.dot_ci_plot(pd.DataFrame(dots), ["accuracy", "macro_f1", "weighted_f1", "penalty"],
                      os.path.join(out_dir, "ensembles_dotplot"), labels=labels, ref=reference,
                      title="Seed ensembles (same rule for every model), blind wells, well-bootstrap 95% CI")
    if reference in confs:
        comps = []
        for n in confs:
            if n != reference:
                for m, v in paired_comparison(confs[reference], confs[n], A, n_boot=n_boot).items():
                    comps.append({"model": reference, "vs": n, "metric": m, **v})
        pd.DataFrame(comps).to_csv(os.path.join(out_dir, f"ensembles_paired_{reference}_vs_others.csv"), index=False)
    return tab
