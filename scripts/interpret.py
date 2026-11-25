#!/usr/bin/env python
"""KAN and memory interpretation figures for trained runs.

python scripts/interpret.py --run runs/main/E_dual_mem/seed42 [--compare runs/main/C_dual/seed42]
Outputs to results/interpret/<run name>/.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lithokan.data.preprocess import FEATURE_GROUP_COLUMNS
from lithokan.data.schema import CLASS_NAMES, N_CLASSES
from lithokan.evaluate import plots
from lithokan.evaluate.interpret import (edge_scale, first_layer_inputs, kan_branches, load_run, memory_attention,
                                         partial_dependence, permutation_importance, plot_edge_functions, sample_rows,
                                         slot_knockout)
from lithokan.models import kan_layers
from lithokan.train.runner import kan_domain_report

PHYS = ["GR", "RHOB", "NPHI", "LRDEP", "PEF", "DTC"]


def kan_figures(cfg, P, model, out, A):
    plots.style()
    blind = np.flatnonzero(P.masks["leaderboard"] | P.masks["hidden"])
    rows = sample_rows(P, "train", 60000, stratify=True)

    # 1. edge functions in physical units
    feats = [f for f in PHYS if f in P.fs.names]
    if kan_branches(model):
        plot_edge_functions(model, P, rows, feats, os.path.join(out, "kan_edge_functions"))

    # 2. activation scale per input (KAN-native) vs permutation importance (model-agnostic)
    X = first_layer_inputs(model, P, rows)
    names = P.fs.names + [f"{c}_emb{k}" for c in P.fs.cat_names for k in range(cfg.model.cat_emb_dim)]
    scale = {}
    for lab, layer in kan_branches(model).items():
        scale[lab] = edge_scale(layer, X).mean(0)          # mean over outputs, per input
    groups = {g: cols for g, cols in FEATURE_GROUP_COLUMNS.items() if cols}
    groups.update({c: [c] for c in ["GR", "RHOB", "NPHI", "LRDEP", "LRMED", "PEF", "DTC", "SP", "CALI", "Z_LOC"]
                   if c in P.fs.names})
    pi = permutation_importance(model, P, blind, groups, A=A)
    pi.to_csv(os.path.join(out, "permutation_importance_blind.csv"), index=False)
    if scale:
        sc = pd.DataFrame(scale, index=names[:len(next(iter(scale.values())))])
        sc.to_csv(os.path.join(out, "kan_activation_scale.csv"))
        top = sc.mean(axis=1).sort_values(ascending=False).index[:20]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        y = np.arange(len(top))[::-1]
        for k, lab in enumerate(sc.columns):
            axes[0].barh(y + (k - 0.5) * 0.38 * (len(sc.columns) > 1), sc.loc[top, lab], height=0.36,
                         color=plots.SERIES[k], label=f"{lab} grid")
        axes[0].set_yticks(y, top)
        axes[0].set_title("KAN activation scale (std of φ over data)", loc="left", color=plots.INK)
        axes[0].legend()
        pis = pi[pi.group.isin(list(FEATURE_GROUP_COLUMNS) + list(groups))].head(20)
        yy = np.arange(len(pis))[::-1]
        axes[1].barh(yy, pis.d_macro_f1, color=plots.SERIES[0], height=0.6)
        axes[1].set_yticks(yy, pis.group)
        axes[1].set_title("Permutation importance on blind wells (Δ macro-F1)", loc="left", color=plots.INK)
        fig.suptitle("Spline variance is not decision importance: compare the two rankings", x=0.01, ha="left",
                     color=plots.INK)
        fig.tight_layout()
        plots.save(fig, os.path.join(out, "kan_scale_vs_permutation"))

    # 3. coarse vs fine edge for the same input/output (roughness of the two grids)
    br = kan_branches(model)
    if len(br) == 2 and "GR" in P.fs.names:
        i = P.fs.names.index("GR")
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ax, (lab, layer) in zip(axes, br.items()):
            s = edge_scale(layer, X)[:, i]
            for k, o in enumerate(np.argsort(s)[::-1][:4]):
                xs, ys = layer.edge_curve(i, o)
                ax.plot(P.pre.from_grid(xs, "GR"), ys, color=plots.SERIES[k], lw=1.5)
            ax.set_title(f"GR edges, {lab} grid G={layer.grid_size}", loc="left", color=plots.INK)
            ax.set_xlabel("GR (API)")
        fig.tight_layout()
        plots.save(fig, os.path.join(out, "kan_coarse_vs_fine_GR"))

    # 4. partial dependence in physical units
    classes = [0, 1, 2, 3, 5, 6, 9, 10]
    sub = sample_rows(P, "hidden", 20000, stratify=False)
    pd_feats = [f for f in ["GR", "RHOB", "NPHI", "LRDEP", "PEF", "DTC"] if f in P.fs.names]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharey=True)
    for ax, f in zip(np.atleast_1d(axes).ravel(), pd_feats):
        pdp = partial_dependence(model, P, sub, f, classes)
        pdp.to_csv(os.path.join(out, f"pdp_{f}.csv"), index=False)
        for k, c in enumerate(classes):
            ax.plot(pdp.x_phys, pdp[CLASS_NAMES[c]], lw=1.6, color=plots.LITHO_COLORS[c] if c not in (0, 1, 6)
                    else ["#b7950b", "#7d6608", None, None, None, None, "#5dade2"][c], label=plots.SHORT[c])
        if f in ("LRDEP",):
            ax.set_xscale("log")
        ax.set_xlabel({"LRDEP": "RDEP (ohm·m)", "GR": "GR (API)", "RHOB": "RHOB (g/cm³)", "NPHI": "NPHI (v/v)",
                       "PEF": "PEF (b/e)", "DTC": "DTC (µs/ft)"}.get(f, f))
    for ax in axes[:, 0]:
        ax.set_ylabel("mean predicted probability")
    axes[0, -1].legend(fontsize=6, ncol=2)
    fig.suptitle("Partial dependence: log set to a constant value over the whole window (hidden-test wells)", x=0.01, ha="left", color=plots.INK)
    fig.tight_layout()
    plots.save(fig, os.path.join(out, "partial_dependence"))

    # 5. out-of-grid fraction
    dom = kan_domain_report(model, P.dev, blind, 8192)
    pd.Series(dom).to_csv(os.path.join(out, "kan_outside_grid_blind.csv"))
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(dom) + 1))
    ax.barh(range(len(dom))[::-1], list(dom.values()), color=plots.SERIES[0], height=0.6)
    ax.set_yticks(range(len(dom))[::-1], list(dom.keys()))
    ax.set_xlabel("fraction of inputs outside the spline grid (blind wells)")
    plots.save(fig, os.path.join(out, "kan_outside_grid"))


def memory_figures(cfg, P, model, out):
    if cfg.model.memory not in ("learned", "frozen"):
        return
    plots.style()
    blind = np.flatnonzero(P.masks["leaderboard"] | P.masks["hidden"])
    rows = sample_rows(P, "train", 120000, stratify=True)
    W = memory_attention(model, P, rows)                 # [N, M]
    y = P.meta.y.values[rows]
    wells = P.meta.WELL.values[rows]
    M = W.shape[1]
    present = [c for c in range(N_CLASSES) if (y == c).sum() > 0]
    by_class = np.stack([W[y == c].mean(0) for c in present])
    lift = by_class / W.mean(0, keepdims=True)
    ent = -(W * np.log(W + 1e-12)).sum(1)
    by_well = pd.DataFrame(W).groupby(wells).mean()
    # how much of the slot-allocation variance is explained by class vs by well (eta^2)
    tot = ((W - W.mean(0)) ** 2).sum()
    ss_class = sum(((W[y == c].mean(0) - W.mean(0)) ** 2).sum() * (y == c).sum() for c in present)
    ss_well = sum(((W[wells == w].mean(0) - W.mean(0)) ** 2).sum() * (wells == w).sum() for w in np.unique(wells))
    stats = {"slots": M, "uniform_entropy": float(np.log(M)), "mean_entropy": float(ent.mean()),
             "eta2_class": float(ss_class / tot), "eta2_well": float(ss_well / tot),
             "slot_usage_max": float(W.mean(0).max()), "slot_usage_min": float(W.mean(0).min())}
    json.dump(stats, open(os.path.join(out, "memory_stats.json"), "w"), indent=2)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [len(present), 1.3]}, sharex=True)
    im = axes[0].imshow(np.log2(lift), cmap=plots.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    axes[0].set_yticks(range(len(present)), [CLASS_NAMES[c] for c in present])
    axes[0].set_xlabel("memory slot")
    axes[0].grid(False)
    fig.colorbar(im, ax=axes.tolist(), fraction=0.025, label="log2(attention / mean attention)")
    axes[0].set_title(f"Centre-token memory attention by lithofacies (training wells). η²(class) = {stats['eta2_class']:.3f}, "
                      f"η²(well) = {stats['eta2_well']:.3f}", loc="left", color=plots.INK)
    axes[1].bar(range(M), W.mean(0), color=plots.SERIES[0], width=0.8)
    axes[1].axhline(1 / M, color=plots.MUTED, ls="--", lw=1)
    axes[1].set_xlim(axes[0].get_xlim())
    axes[1].set_xlabel("memory slot")
    axes[1].set_ylabel("mean weight")
    plots.save(fig, os.path.join(out, "memory_class_slot"))

    fig, ax = plt.subplots(figsize=(10, 0.12 * len(by_well) + 1.5))
    lw = np.log2(by_well.values / W.mean(0, keepdims=True))
    ax.imshow(lw, cmap=plots.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks([])
    ax.set_ylabel(f"{len(by_well)} training wells")
    ax.set_xlabel("memory slot")
    ax.grid(False)
    ax.set_title("Memory attention by well (does a slot encode well identity?)", loc="left", color=plots.INK)
    plots.save(fig, os.path.join(out, "memory_well_slot"))

    # representative training depths per slot
    rep = []
    for s in range(M):
        top = np.argsort(W[:, s])[::-1][:200]
        vc = pd.Series(y[top]).value_counts(normalize=True)
        rep.append({"slot": s, "top_class": CLASS_NAMES[vc.index[0]], "top_class_frac": vc.iloc[0],
                    "n_wells_in_top200": len(np.unique(wells[top])),
                    "example_depths": "; ".join(f"{wells[i]}@{P.meta.DEPTH_MD.values[rows[i]]:.1f}m" for i in top[:3])})
    pd.DataFrame(rep).to_csv(os.path.join(out, "memory_slot_representatives.csv"), index=False)

    # slot knock-out on blind wells
    ko = slot_knockout(model, P, blind)
    ko.to_csv(os.path.join(out, "memory_slot_knockout_blind.csv"), index=False)
    vals = ko.drop(columns="slot").values
    fig, ax = plt.subplots(figsize=(10, 3.6))
    lim = max(0.01, np.nanmax(np.abs(vals)))
    im = ax.imshow(vals.T, cmap=plots.DIV, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(vals.shape[1]), ko.columns[1:])
    ax.set_xlabel("disabled memory slot")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.025, label="Δ F1 (blind wells)")
    ax.set_title("Slot knock-out at inference", loc="left", color=plots.INK)
    plots.save(fig, os.path.join(out, "memory_slot_knockout"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="results/interpret")
    a = ap.parse_args()
    cfg, P, model = load_run(a.run)
    out = os.path.join(a.out, f"{cfg.suite}_{cfg.name}_seed{cfg.seed}")
    os.makedirs(out, exist_ok=True)
    A = np.load("data/penalty_matrix.npy")
    with torch.no_grad():
        kan_figures(cfg, P, model, out, A)
        memory_figures(cfg, P, model, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
