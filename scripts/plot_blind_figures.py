"""Figures of the blind-well comparison (20 FORCE 2020 blind wells).

  blind_overall.{png,pdf}         accuracy, weighted F1 and penalty (with well-bootstrap CI)
  per_class_bars_blind.{png,pdf}  per-class accuracy of all six models
  per_class_bars_penalty_blind.{png,pdf}  per-class accuracy and penalty score of all six models
  per_class_prf_lithokan.{png,pdf} per-class precision, recall and F1 of LithoKAN
  class_distribution.{png,pdf}    lithofacies frequency in the training/validation and blind wells
  confusion_blind.{png,pdf}       LithoKAN confusion matrix and its difference from KAN
  reliability_blind.{png,pdf}     reliability diagrams of LithoKAN and KAN

python scripts/plot_blind_figures.py      # -> results/comparison/
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lithokan.data.schema import CLASS_NAMES, CLASSES  # noqa: E402
from lithokan.evaluate.metrics import ece, softmax  # noqa: E402

OUT = "results/comparison"
RUNS = "runs/main"
L = [f"logit_{k}" for k in range(12)]
# (display name, run key, colour) -- same colours as the other comparison figures
MODELS = [("MLP", "MLP", "#b5432f"), ("XGBoost", "XGBoost", "#5f55c5"), ("TCN", "TCN", "#4d8f6a"),
          ("BiGRU", "BiGRU", "#7f7f7f"), ("KAN", "KAN", "#cd853f"), ("LithoKAN", "E_dual_mem", "#b09a74")]
WINNER_HIDDEN = -0.469  # FORCE 2020 winning entry on the hidden wells
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})


def parse_ci(s):
    lo, hi = s.strip("[]").split(",")
    return float(lo), float(hi)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def overall():
    S = pd.read_csv(f"{OUT}/summary.csv").set_index("key")
    H = pd.read_csv("results/comparison_hidden_only/summary.csv").set_index("key")
    order = sorted(MODELS, key=lambda m: S.loc[m[1], "penalty"])
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (col, title) in zip(axes, [("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"),
                                       ("penalty", "Penalty score")]):
        v = np.array([S.loc[k, col] for _, k, _ in order])
        ci = np.array([parse_ci(S.loc[k, f"{col}_ci"]) for _, k, _ in order])
        cols = [c for _, _, c in order]
        ax.errorbar(v, y, xerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor="black",
                    elinewidth=1, capsize=3, zorder=2)
        ax.scatter(v, y, s=90, c=cols, edgecolor="black", linewidth=0.6, zorder=3,
                   label="20 blind wells")
        for yi, vi in zip(y, v):
            ax.text(vi, yi + 0.28, f"{vi:.3f}", ha="center", va="bottom", fontsize=9)
        if col == "penalty":
            h = np.array([H.loc[k, "penalty"] for _, k, _ in order])
            ax.scatter(h, y, marker="D", s=34, facecolor="white", edgecolor="black", zorder=4,
                       label="10 hidden wells")
            ax.axvline(WINNER_HIDDEN, color="#c03030", ls="--", lw=1)
            ax.text(WINNER_HIDDEN - 0.004, -0.95, "FORCE 2020 winner\n(hidden wells)", color="#c03030",
                    fontsize=8, ha="right", va="bottom")
            from matplotlib.lines import Line2D
            hs = [Line2D([], [], marker="o", ls="", mfc="#bbbbbb", mec="black", ms=9, label="20 blind wells"),
                  Line2D([], [], marker="D", ls="", mfc="white", mec="black", ms=6, label="10 hidden wells")]
            ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9, frameon=False)
        ax.set_title(title, fontsize=12)
        ax.grid(axis="x", ls="--", alpha=0.5)
        ax.set_ylim(-1.0, len(order) - 0.3)
    axes[0].set_yticks(y, [n for n, _, _ in order], fontsize=11)
    fig.tight_layout()
    save(fig, "blind_overall")


def confusion(key):
    p = pd.read_parquet(f"{RUNS}/{key}/seed42/preds.parquet")
    p = p[p.partition.isin(["leaderboard", "hidden"])]
    C = np.zeros((12, 12), np.int64)
    np.add.at(C, (p.y.values, p[L].values.argmax(1)), 1)
    return C


def per_class_bars():
    C = {n: confusion(k) for n, k, _ in MODELS}
    sup = C["LithoKAN"].sum(1)
    keep = np.flatnonzero(sup > 0)
    x = np.arange(len(keep)); w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(16, 6.5))
    rows = []
    for i, (n, _, col) in enumerate(MODELS):
        acc = 100 * np.diag(C[n])[keep] / C[n].sum(1)[keep]
        bars = ax.bar(x + (i - (len(MODELS) - 1) / 2) * w, acc, w, color=col,
                      edgecolor="black", linewidth=0.5, label=n, zorder=3)
        rows.append({"model": n, **{CLASS_NAMES[k]: round(a, 1) for k, a in zip(keep, acc)}})
    ax.set_xticks(x, [CLASS_NAMES[k].replace("/", "/\n") for k in keep], fontsize=13)
    ax.set_ylabel("Accuracy (%)", fontsize=15); ax.set_ylim(0, 105)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.legend(loc="upper center", ncol=len(MODELS), fontsize=14, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, "per_class_bars_blind")
    pd.DataFrame(rows).to_csv(f"{OUT}/per_class_accuracy_blind.csv", index=False)


def per_class_bars_penalty():
    """Per-class accuracy (top) and per-class penalty score (bottom) of all six models.
    Per-class penalty: -mean A[y, yhat] over the samples whose true class is that lithofacies,
    so the overall score is the support-weighted mean of these values."""
    A = np.load("data/penalty_matrix.npy")
    C = {n: confusion(k) for n, k, _ in MODELS}
    sup = C["LithoKAN"].sum(1)
    keep = np.flatnonzero(sup > 0)
    x = np.arange(len(keep)); w = 0.8 / len(MODELS)
    fig, (ax, axp) = plt.subplots(2, 1, figsize=(16, 11), sharex=True)
    rows = []
    for i, (n, _, col) in enumerate(MODELS):
        Cn = C[n].astype(float)
        acc = 100 * np.diag(Cn)[keep] / Cn.sum(1)[keep]
        pen = -(Cn * A).sum(1)[keep] / Cn.sum(1)[keep]
        assert abs(-(Cn * A).sum() / Cn.sum() - (pen * Cn.sum(1)[keep]).sum() / Cn.sum()) < 1e-12
        off = (i - (len(MODELS) - 1) / 2) * w
        ax.bar(x + off, acc, w, color=col, edgecolor="black", linewidth=0.5, label=n, zorder=3)
        axp.bar(x + off, pen, w, color=col, edgecolor="black", linewidth=0.5, zorder=3)
        rows.append({"model": n, "overall": round(-(Cn * A).sum() / Cn.sum(), 4),
                     **{CLASS_NAMES[k]: round(v, 3) for k, v in zip(keep, pen)}})
    ax.set_ylabel("Accuracy (%)", fontsize=15); ax.set_ylim(0, 105)
    axp.set_ylabel("Penalty score", fontsize=15)
    axp.axhline(0, color="black", lw=0.8, zorder=4)
    for a in (ax, axp):
        a.tick_params(axis="y", labelsize=13)
        a.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    axp.set_xticks(x, [CLASS_NAMES[k].replace("/", "/\n") for k in keep], fontsize=13)
    ax.legend(loc="upper center", ncol=len(MODELS), fontsize=14, frameon=False, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "per_class_bars_penalty_blind")
    pd.DataFrame(rows).to_csv(f"{OUT}/per_class_penalty_blind.csv", index=False)


def per_class_prf():
    P = pd.read_csv(f"{OUT}/per_class_E_dual_mem.csv").set_index("class")
    P = P[P.support > 0]
    y = np.arange(len(P))[::-1]
    h = 0.27
    fig, (ax, axs) = plt.subplots(1, 2, figsize=(7.2, 7.4), sharey=True,
                                  gridspec_kw={"width_ratios": [2.3, 1]})
    for j, (col, lab, c) in enumerate([("precision", "Precision", "#9fb8d6"),
                                       ("recall", "Recall", "#3e78ab"),
                                       ("f1", "F1", "#1d3f63")]):
        ax.barh(y + (1 - j) * h, P[col], h, color=c, edgecolor="black", linewidth=0.4, label=lab, zorder=3)
    ax.set_yticks(y, [n.replace("/", "/\n") for n in P.index], fontsize=13)
    ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0]); ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("Score", fontsize=13)
    ax.grid(axis="x", ls="--", alpha=0.5, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.7, 1.09), ncol=3, fontsize=12, frameon=False,
              handlelength=1.2, columnspacing=1.0)
    axs.barh(y, P["n_wells"], 0.6, color="#bbbbbb", edgecolor="black", linewidth=0.4, zorder=3)
    axs.set_xlabel("Blind wells", fontsize=13); axs.set_xlim(0, 24); axs.set_xticks([0, 10, 20])
    axs.tick_params(axis="x", labelsize=12)
    for yi, nw in zip(y, P["n_wells"]):
        axs.text(nw + 0.6, yi, str(nw), va="center", fontsize=11)
    axs.grid(axis="x", ls="--", alpha=0.5, zorder=0)
    fig.tight_layout()
    save(fig, "per_class_prf_lithokan")


SHORT = ["Sst", "Sst/Sh", "Shale", "Marl", "Dolo", "Lst", "Chalk", "Halite", "Anhy", "Tuff", "Coal", "Bsmt"]
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#ffffff", "#dfe8f3", "#9fb8d6", "#3e78ab", "#1d3f63"])
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1d3f63", "#9fb8d6", "#f7f7f7", "#e3a497", "#b5432f"])


def class_distribution():
    sys.path.insert(0, ".")
    from lithokan.data import load_all
    raw = load_all()
    raw = raw[raw.y >= 0]
    dev, bl = raw[raw.SET == "train"], raw[raw.SET != "train"]
    names = [n for c, _, n in CLASSES]
    ns_dev = dev.y.value_counts().reindex(range(12), fill_value=0).values
    ns_bl = bl.y.value_counts().reindex(range(12), fill_value=0).values
    nw_dev = dev.groupby("y").WELL.nunique().reindex(range(12), fill_value=0).values
    nw_bl = bl.groupby("y").WELL.nunique().reindex(range(12), fill_value=0).values
    y = np.arange(12)[::-1]; h = 0.38
    fig, (ax, axw) = plt.subplots(1, 2, figsize=(8.6, 6.4), sharey=True, gridspec_kw={"width_ratios": [2.2, 1]})
    ax.barh(y + h / 2, ns_dev, h, color="#3e78ab", edgecolor="black", linewidth=0.4, label="Training and validation (98 wells)", zorder=3)
    ax.barh(y - h / 2, np.where(ns_bl > 0, ns_bl, np.nan), h, color="#9fb8d6", edgecolor="black", linewidth=0.4,
            label="Blind (20 wells)", zorder=3)
    for yi, n in zip(y, ns_dev):
        ax.text(n * 1.25, yi + h / 2, f"{100 * n / ns_dev.sum():.1f}%", va="center", fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(50, 1.2e7)
    ax.set_xlabel("Depth samples (log scale)", fontsize=12)
    ax.set_yticks(y, names, fontsize=11)
    ax.grid(axis="x", ls="--", alpha=0.5, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=11, frameon=False)
    axw.barh(y + h / 2, nw_dev, h, color="#3e78ab", edgecolor="black", linewidth=0.4, zorder=3)
    axw.barh(y - h / 2, nw_bl, h, color="#9fb8d6", edgecolor="black", linewidth=0.4, zorder=3)
    for yi, n in zip(y, nw_dev):
        axw.text(n + 1.5, yi + h / 2, str(n), va="center", fontsize=9)
    axw.set_xlabel("Wells", fontsize=12); axw.set_xlim(0, 115)
    axw.grid(axis="x", ls="--", alpha=0.5, zorder=0)
    fig.tight_layout()
    save(fig, "class_distribution")
    pd.DataFrame({"class": CLASS_NAMES, "dev_samples": ns_dev, "dev_wells": nw_dev, "blind_samples": ns_bl,
                  "blind_wells": nw_bl}).to_csv(f"{OUT}/class_distribution.csv", index=False)


def _heat(ax, M, cmap, vmin, vmax, fmt, names, cbar_label, fig, thr):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if abs(v) >= 0.005:
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > thr else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(names)), names, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11); ax.set_ylabel("True", fontsize=11)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=10); cb.outline.set_linewidth(0.5)


def confusion_figure():
    Cl, Ck = confusion("E_dual_mem"), confusion("KAN")
    keep = np.flatnonzero(Cl.sum(1) > 0)
    names = [SHORT[k] for k in keep]
    Nl = (Cl / np.maximum(Cl.sum(1, keepdims=True), 1))[np.ix_(keep, keep)]
    Nk = (Ck / np.maximum(Ck.sum(1, keepdims=True), 1))[np.ix_(keep, keep)]
    D = Nl - Nk
    lim = max(0.05, np.abs(D).max())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    _heat(axes[0], Nl, SEQ, 0, 1, lambda v: f"{v:.2f}", names, "Row-normalised rate", fig, 0.55)
    _heat(axes[1], np.where(np.abs(D) >= 0.01, D, 0), DIV, -lim, lim, lambda v: f"{v:+.2f}", names,
          "Difference in rate", fig, 0.7 * lim)
    fig.tight_layout()
    save(fig, "confusion_blind")


def reliability_figure():
    import json
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, (lab, key, tag) in zip(axes, [("LithoKAN", "E_dual_mem", "(a)"), ("KAN", "KAN", "(b)")]):
        m = json.load(open(f"{RUNS}/{key}/seed42/metrics.json"))
        p = pd.read_parquet(f"{RUNS}/{key}/seed42/preds.parquet")
        p = p[p.partition.isin(["leaderboard", "hidden"])]
        lg, yy = p[L].values, p.y.values
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls=":")
        for T, c, mk, name in [(1.0, "#b5432f", "o", "Uncalibrated"), (m["temperature"], "#3e78ab", "s", None)]:
            e, b = ece(softmax(lg, T), yy)
            ok = b["count"] > 50
            label = name or f"Temperature scaled ($T={T:.2f}$)"
            ax.plot(b["conf"][ok], b["acc"][ok], color=c, lw=1.6, marker=mk, ms=6, mec="black", mew=0.6, label=label)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence", fontsize=11)
        ax.grid(ls="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
    axes[0].set_ylabel("Accuracy", fontsize=11)
    fig.tight_layout()
    save(fig, "reliability_blind")


if __name__ == "__main__":
    overall()
    per_class_bars()
    per_class_bars_penalty()
    per_class_prf()
    class_distribution()
    confusion_figure()
    reliability_figure()
