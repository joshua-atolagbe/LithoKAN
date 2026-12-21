"""Publication figures (matplotlib). One palette, fixed categorical order,
single-hue sequential ramp for counts, blue<->red diverging for differences."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from ..data.schema import CLASS_NAMES

# Manuscript palette: blue ramp for the main series, brick red as the accent.
SERIES = ["#3e78ab", "#b5432f", "#4d8f6a", "#cd853f", "#5f55c5", "#7f7f7f", "#1d3f63", "#9fb8d6"]
INK, INK2, MUTED, GRID = "#000000", "#222222", "#555555", "#b0b0b0"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#dfe8f3", "#9fb8d6", "#3e78ab", "#1d3f63"])
DIV = LinearSegmentedColormap.from_list("div", ["#1d3f63", "#9fb8d6", "#f7f7f7", "#e3a497", "#b5432f"])
# Conventional lithology colours for depth tracks (domain convention; always shown with a legend).
LITHO_COLORS = ["#f4d03f", "#d4ac0d", "#7f8c8d", "#a9cce3", "#85c1e9", "#2e86c1", "#d6eaf8",
                "#e8daef", "#bb8fce", "#e59866", "#17202a", "#c0392b"]
LITHO_CMAP = ListedColormap(LITHO_COLORS)
SHORT = ["Sst", "Sst/Sh", "Shale", "Marl", "Dolo", "Lst", "Chalk", "Halite", "Anhy", "Tuff", "Coal", "Bsmt"]


def style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linestyle": "--", "grid.linewidth": 0.6, "grid.alpha": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "legend.frameon": False, "patch.edgecolor": INK,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES), "font.family": "DejaVu Sans",
    })


def save(fig, path):
    fig.savefig(path + ".png")
    fig.savefig(path + ".pdf")
    plt.close(fig)


def dot_ci_plot(summary: pd.DataFrame, metrics: Sequence[str], path: str, title: str = "",
                labels: Optional[Dict[str, str]] = None, ref: Optional[str] = None):
    """Per-configuration point estimate (pooled over seeds) with well-bootstrap
    95 % CI and the individual seed values. summary columns: name, metric,
    point, lo, hi, seeds (list)."""
    style()
    names = list(dict.fromkeys(summary.name))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.1 * len(metrics), 0.36 * len(names) + 1.1), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics):
        s = summary[summary.metric == m].set_index("name").loc[names]
        y = np.arange(len(names))[::-1]
        if ref is not None and ref in s.index:
            ax.axvline(s.loc[ref, "point"], color=MUTED, lw=1, ls="--", zorder=1)
        ax.hlines(y, s.lo, s.hi, color=SERIES[0], lw=2, zorder=2)
        ax.scatter(s.point, y, s=36, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3)
        for yi, vals in zip(y, s.seeds):
            ax.scatter(vals, [yi] * len(vals), s=10, color=INK2, alpha=0.55, zorder=4, marker="|")
        ax.set_title({"accuracy": "Accuracy", "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1",
                      "penalty": "FORCE penalty (higher better)", "balanced_accuracy": "Balanced acc."}.get(m, m),
                     loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(names))[::-1])
    axes[0].set_yticklabels([labels.get(n, n) if labels else n for n in names])
    if title:
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, path)


def confusion_plot(C: np.ndarray, path: str, title: str, normalize=True):
    style()
    present = (C.sum(1) > 0) | (C.sum(0) > 0)
    C = C[np.ix_(present, present)]
    names = [SHORT[i] for i in np.flatnonzero(present)]
    M = C / np.maximum(C.sum(1, keepdims=True), 1) if normalize else C
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1 if normalize else M.max())
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if (normalize and v >= 0.005) or (not normalize and v > 0):
                txt = f"{v:.2f}" if normalize else (f"{v / 1000:.1f}k" if v >= 1000 else f"{int(v)}")
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if (v > (0.55 if normalize else 0.55 * M.max())) else INK)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), [f"{n} ({int(s)})" for n, s in zip(names, C.sum(1))])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (support)")
    ax.grid(False)
    ax.set_title(title, loc="left", color=INK)
    save(fig, path)


def confusion_diff_plot(Ca, Cb, path, title):
    style()
    present = (Ca.sum(1) > 0)
    Na = Ca / np.maximum(Ca.sum(1, keepdims=True), 1)
    Nb = Cb / np.maximum(Cb.sum(1, keepdims=True), 1)
    D = (Na - Nb)[np.ix_(present, present)]
    names = [SHORT[i] for i in np.flatnonzero(present)]
    lim = max(0.05, np.abs(D).max())
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(D, cmap=DIV, vmin=-lim, vmax=lim)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            if abs(D[i, j]) >= 0.01:
                ax.text(j, i, f"{D[i, j]:+.2f}", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Δ row-normalised rate")
    ax.set_title(title, loc="left", color=INK)
    save(fig, path)


def per_class_heatmap(table: pd.DataFrame, path: str, title: str, value="f1"):
    """table: index = model name, columns = class names, values in [0,1]."""
    style()
    fig, ax = plt.subplots(figsize=(0.62 * table.shape[1] + 2.2, 0.38 * table.shape[0] + 1.3))
    ax.imshow(table.values.astype(float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.55 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    ax.set_title(title, loc="left", color=INK)
    save(fig, path)


def reliability_plot(curves: Dict[str, dict], path: str, title: str):
    """curves: label -> ece() bin table (count, acc, conf)."""
    style()
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for k, (lab, b) in enumerate(curves.items()):
        ok = b["count"] > 50
        ax.plot(b["conf"][ok], b["acc"][ok], marker="o", ms=4, lw=2, color=SERIES[k], label=lab)
    ax.set_xlabel("Confidence (top-label)")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.set_title(title, loc="left", color=INK)
    save(fig, path)


def learning_curves(histories: Dict[str, pd.DataFrame], path: str, metric="val_macro_f1"):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for k, (lab, h) in enumerate(histories.items()):
        c = SERIES[k % len(SERIES)]
        axes[0].plot(h.epoch, h.train_loss, color=c, lw=1.5, label=lab)
        axes[1].plot(h.epoch, h[metric], color=c, lw=1.5, label=lab)
    axes[0].set_title("Training loss", loc="left", color=INK)
    axes[1].set_title("Validation macro-F1 (validation wells)", loc="left", color=INK)
    for ax in axes:
        ax.set_xlabel("Epoch")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, path)


def depth_track(well_df: pd.DataFrame, models: Dict[str, np.ndarray], conf: Optional[np.ndarray], path: str,
                title: str, logs: Sequence[str] = ("GR", "RHOB", "NPHI", "RDEP")):
    style()
    n = len(logs) + 1 + len(models) + (conf is not None)
    fig, axes = plt.subplots(1, n, figsize=(1.25 * n + 1.2, 7.5), sharey=True,
                             gridspec_kw={"width_ratios": [1.4] * len(logs) + [0.6] * (n - len(logs))})
    d = well_df.DEPTH_MD.values
    for ax, lg in zip(axes, logs):
        v = well_df[lg].values
        ax.plot(v, d, lw=0.6, color=SERIES[0])
        if lg in ("RDEP", "RMED"):
            ax.set_xscale("log")
        ax.set_title(lg, color=INK, fontsize=8)
        ax.grid(True, which="major", axis="x")
    tracks = [("True", well_df.y.values)] + list(models.items())
    for ax, (lab, cls) in zip(axes[len(logs):], tracks):
        ax.imshow(cls[:, None], cmap=LITHO_CMAP, vmin=-0.5, vmax=11.5, aspect="auto", interpolation="nearest",
                  extent=[0, 1, d[-1], d[0]])
        ax.set_xticks([])
        ax.set_title(lab, color=INK, fontsize=8, rotation=0)
        ax.grid(False)
    if conf is not None:
        ax = axes[-1]
        ax.plot(conf, d, lw=0.6, color=SERIES[1])
        ax.set_xlim(0, 1)
        ax.set_title("Conf.", color=INK, fontsize=8)
    axes[0].set_ylim(d[-1], d[0])
    axes[0].set_ylabel("Measured depth (m)")
    present = sorted(set(np.unique(well_df.y.values)) | set(np.concatenate([np.unique(c) for c in models.values()])))
    handles = [matplotlib.patches.Patch(color=LITHO_COLORS[i], label=CLASS_NAMES[i]) for i in present]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, path)


def efficiency_plot(df: pd.DataFrame, path: str):
    """df: name, n_params, epoch_time_s, throughput, macro_f1."""
    style()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    cols = [("n_params", "Parameters", True), ("epoch_time_s", "Training time per epoch (s)", True),
            ("throughput_rows_per_s", "Inference throughput (rows/s)", True)]
    for ax, (c, lab, logx) in zip(axes, cols):
        ax.scatter(df[c], df.macro_f1, s=40, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3)
        for _, r in df.iterrows():
            ax.annotate(r["name"], (r[c], r.macro_f1), fontsize=7, color=INK2, xytext=(4, 3), textcoords="offset points")
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(lab)
    axes[0].set_ylabel("Blind macro-F1")
    fig.tight_layout()
    save(fig, path)


def per_class_bars(tables: Dict[str, pd.DataFrame], path: str, title: str, metrics=("recall", "f1")):
    """Grouped bar chart: one group per lithofacies class, one bar per model.
    tables: model label -> per_class_table() frame (pooled over all evaluated wells)."""
    style()
    first = next(iter(tables.values()))
    keep = first["support"].values > 0
    classes = list(first["class"][keep])
    supports = first["support"].values[keep]
    n_m = len(tables)
    x = np.arange(len(classes))
    w = 0.8 / n_m
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(9, 0.95 * len(classes) + 2), 3.2 * len(metrics)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, met in zip(axes, metrics):
        for k, (lab, t) in enumerate(tables.items()):
            v = t[met].values[keep]
            ax.bar(x - 0.4 + w * (k + 0.5), np.nan_to_num(v), width=w * 0.92, color=SERIES[k % len(SERIES)], label=lab)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel({"recall": "Recall (per-class accuracy)", "f1": "F1", "precision": "Precision"}.get(met, met))
        ax.grid(axis="x", visible=False)
    axes[0].legend(ncol=min(n_m, 6), loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    axes[-1].set_xticks(x, [f"{c}\n(n={s:,})" for c, s in zip(classes, supports)], fontsize=7.5, rotation=0)
    fig.suptitle(title, x=0.01, ha="left", color=INK, y=1.04)
    fig.tight_layout()
    save(fig, path)
