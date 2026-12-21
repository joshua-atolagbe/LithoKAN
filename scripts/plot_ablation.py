#!/usr/bin/env python
"""Ablation figures: every variant is compared with LithoKAN on the same 20 blind
wells (paired well-level bootstrap), not through its own marginal interval.

python scripts/plot_ablation.py [--out results/ablation]
  ablation_effects      change in accuracy and penalty for components and inputs
  ablation_tradeoffs    class-balancing trade-off and hyperparameter sensitivity
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lithokan.evaluate.report import well_conf  # noqa: E402
from lithokan.evaluate.stats import paired_comparison  # noqa: E402
from lithokan.evaluate.metrics import metrics_from_confusion  # noqa: E402

PARTS = ("leaderboard", "hidden")
GRID, ENC, MEM, CTX, FEAT, REG = "#3b6fb5", "#b5432f", "#cd853f", "#5f55c5", "#4d8f6a", "#7f7f7f"
COMPONENTS = [
    ("Spline grid", GRID, [("ablation_e/E2_coarse_mem", "Coarse grid only"), ("ablation_e/E3_fine_mem", "Fine grid only"),
                           ("ablation_e/E4_matched_mem", "Single grid, same size")]),
    ("Encoder", ENC, [("ablation_e/E5_mlp_enc_mem", "MLP encoder, same size")]),
    ("Memory", MEM, [("main/C_dual", "Without memory"), ("ablation_e/E6_mem_to_ffn", "FFN instead of memory"),
                     ("ablation_e/E7_frozen_mem", "Frozen random memory")])]
INPUTS = [
    ("Context", CTX, [("inputs/LithoKAN_center_only", "Centre sample only")]),
    ("Features", FEAT, [("inputs/LithoKAN_raw_logs", "Raw logs only"),
                        ("inputs/LithoKAN_raw_loc_strat", "Raw logs + location + strat."),
                        ("inputs/LithoKAN_no_location", "Without location"), ("inputs/LithoKAN_no_strat", "Without stratigraphy"),
                        ("inputs/LithoKAN_no_petro", "Without petrophysical"), ("inputs/LithoKAN_no_rolling", "Without rolling stats"),
                        ("inputs/LithoKAN_no_deriv", "Without derivatives")]),
    ("Training", REG, [("inputs/LithoKAN_no_logdrop", "Without log augmentation"), ("inputs/LithoKAN_no_ema", "Without weight averaging")])]
BALANCING = [("U", "U"), ("W_sqrt", "√W"), ("class_aware", "Class-aware"), ("W", "W"), ("S", "S"),
             ("UW", "U+W"), ("US", "U+S"), ("SW", "S+W"), ("USW_submitted", "U+S+W+LS")]
SENS = [("Memory vectors", [("slots_12", 12), ("slots_16", 16), ("slots_32", 32), (None, 48), ("slots_64", 64)]),
        ("Window (samples)", [("window_3", 3), (None, 7), ("window_15", 15), ("window_31", 31)]),
        ("Attention heads", [("heads_2", 2), (None, 4), ("heads_8", 8)]),
        ("Grid pair $(G_1,G_2)$", [("grid_6_12", "6, 12"), (None, "12, 24"), ("grid_24_48", "24, 48")])]


def conf(run):
    return well_conf([f"runs/{run}/seed42"], PARTS)


def forest(axes, groups, ref, A, rows):
    """One bar per variant: pooled difference to LithoKAN, whisker = paired 95 % CI."""
    y, ticks, labels = 0.0, [], []
    for g, color, items in groups:
        top = y
        for run, lab in items:
            r = paired_comparison(conf(run), ref, A)
            for ax, m, s, fmt in ((axes[0], "accuracy", 100, "{:+.1f}"), (axes[1], "penalty", 1, "{:+.3f}")):
                d, lo, hi = (s * r[m][k] for k in ("diff", "ci_lo", "ci_hi"))
                sig = lo > 0 or hi < 0
                ax.barh(y, d, 0.62, color=color, alpha=1.0 if sig else 0.45, edgecolor="black", linewidth=0.6, zorder=3)
                ax.plot([lo, hi], [y, y], color="black", lw=1.1, zorder=4)
                for e in (lo, hi):
                    ax.plot([e, e], [y - 0.13, y + 0.13], color="black", lw=1.1, zorder=4)
                txt = fmt.format(d).replace("-", "−")
                txt = txt[1:] if not float(fmt.format(d)) else txt      # no sign on a rounded zero
                ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                        fontweight="bold" if sig else "normal")
                rows.append({"run": run, "metric": m, "diff": d, "lo": lo, "hi": hi, "significant": sig})
            ticks.append(y); labels.append(lab); y += 1
        for ax in axes:
            ax.axhspan(top - 0.5, y - 0.5, color=color, alpha=0.07, lw=0, zorder=0)
        axes[0].text(-1.17, (top + y - 1) / 2, g, transform=axes[0].get_yaxis_transform(),
                     ha="left", va="center", fontsize=9.5, color=color, fontweight="bold")
    for ax in axes:
        ax.axvline(0, color="black", lw=1, zorder=5)
        ax.set_ylim(y - 0.5, -0.5); ax.grid(axis="x", ls="--", alpha=0.5, zorder=0)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ticks, labels); axes[1].set_yticks(ticks, [""] * len(ticks))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/ablation")
    out = ap.parse_args().out; os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    A = np.load("data/penalty_matrix.npy"); ref = conf("main/E_dual_mem"); rows = []

    fig, ax = plt.subplots(2, 2, figsize=(9.2, 7.4), gridspec_kw={"height_ratios": [7, 10], "hspace": 0.3, "wspace": 0.28})
    forest(ax[0], COMPONENTS, ref, A, rows); forest(ax[1], INPUTS, ref, A, rows)
    for i in range(2):
        ax[i, 0].set_xlabel("Change in accuracy (percentage points)"); ax[i, 1].set_xlabel(r"Change in penalty score $\Delta S$")
    ax[0, 1].xaxis.set_major_locator(plt.MultipleLocator(0.05))
    fig.subplots_adjust(left=0.345, right=0.93, top=0.95, bottom=0.07)
    for e in ("png", "pdf"):
        fig.savefig(f"{out}/ablation_effects.{e}", dpi=220)
    pd.DataFrame(rows).to_csv(f"{out}/ablation_effects.csv", index=False)

    fig = plt.figure(figsize=(10.4, 4.5)); gs = fig.add_gridspec(2, 4, width_ratios=[1.1, 1.1, 1, 1], wspace=0.6, hspace=0.62)
    a = fig.add_subplot(gs[:, :2])
    pt = {n: metrics_from_confusion(sum(conf(f"balancing/{n}").values()), A) for n, _ in BALANCING}
    base = metrics_from_confusion(sum(ref.values()), A)
    for n, lab in BALANCING:
        a.scatter(pt[n]["macro_recall"], pt[n]["penalty"], s=62, color=GRID, edgecolor="black", lw=0.6, zorder=3)
        print(lab, round(pt[n]["macro_recall"], 4), round(pt[n]["penalty"], 4))
    a.scatter(base["macro_recall"], base["penalty"], s=190, marker="*", color=ENC, edgecolor="black", lw=0.6, zorder=4)
    off = {"U": (8, -4), "W_sqrt": (8, -4), "class_aware": (8, -4), "W": (8, -4), "S": None, "UW": (-8, -4), "US": (-8, -4), "SW": None,
           "USW_submitted": (8, -4)}
    for n, lab in BALANCING:
        if off[n]:
            a.annotate(lab, (pt[n]["macro_recall"], pt[n]["penalty"]), off[n], textcoords="offset points", fontsize=9,
                       ha="left" if off[n][0] > 0 else "right")
    a.annotate("S, S+W", (pt["S"]["macro_recall"], pt["S"]["penalty"]), (0, -15), textcoords="offset points", fontsize=9, ha="center")

    a.annotate("None (LithoKAN)", (base["macro_recall"], base["penalty"]), (11, -3), textcoords="offset points", fontsize=9, fontweight="bold")
    a.set_xlabel("Macro recall (rare classes count equally)"); a.set_ylabel("Penalty score $S$"); a.grid(ls="--", alpha=0.5, zorder=0)
    a.margins(x=0.1, y=0.12)
    for i, (name, items) in enumerate(SENS):
        b = fig.add_subplot(gs[i // 2, 2 + i % 2]); x = np.arange(len(items))
        r = [None if n is None else paired_comparison(conf(f"sensitivity/{n}"), ref, A)["penalty"] for n, _ in items]
        d = np.array([0 if q is None else q["diff"] for q in r])
        b.axhline(0, color="black", lw=0.8, ls=":"); b.plot(x, d, color=GRID, lw=1.3, zorder=2)
        for k, q in enumerate(r):
            if q is None:
                b.scatter(k, 0, marker="*", s=130, color=ENC, edgecolor="black", lw=0.6, zorder=4); continue
            sig = q["ci_hi"] < 0 or q["ci_lo"] > 0
            b.plot([k, k], [q["ci_lo"], q["ci_hi"]], color="black", lw=1.1, zorder=2)
            b.scatter(k, d[k], s=36, color=GRID if sig else "white", edgecolor=GRID, lw=1.4, zorder=3)
        b.set_xticks(x, [str(v) for _, v in items], fontsize=9); b.set_xlabel(name); b.set_ylim(-0.09, 0.035); b.margins(x=0.12)
        b.grid(axis="y", ls="--", alpha=0.5)
        if i % 2 == 0:
            b.set_ylabel(r"$\Delta S$")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.12)
    for e in ("png", "pdf"):
        fig.savefig(f"{out}/ablation_tradeoffs.{e}", dpi=220)


if __name__ == "__main__":
    main()
