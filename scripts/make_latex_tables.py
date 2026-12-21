#!/usr/bin/env python
"""Write the LaTeX tables / sentences of manuscript/main.tex that depend on
experiment suites, from saved per-depth predictions, and copy the figures.

Only suites that have finished produce output; main.tex shows a placeholder
for the others. Re-run after scripts/run_all_final.sh has completed.

python scripts/make_latex_tables.py
"""
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from lithokan.evaluate.metrics import confusion, metrics_from_confusion
from lithokan.evaluate.report import load_suite, penalty_sensitivity, well_conf
from lithokan.evaluate.stats import paired_comparison

OUT = "manuscript/tables"
FIG = "manuscript/figures"
A = np.load("data/penalty_matrix.npy")
BLIND = ("leaderboard", "hidden")
REF = "runs/main/E_dual_mem/seed42"


def metrics(run_dir, parts=BLIND):
    p = pd.read_parquet(os.path.join(run_dir, "preds.parquet"))
    p = p[p.partition.isin(parts)]
    return metrics_from_confusion(confusion(p.y.values, p[[f"logit_{k}" for k in range(12)]].values.argmax(1)), A)


def done(suite, names):
    runs = load_suite("runs", suite)
    return all(n in runs for n in names), runs


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.tex"), "w") as f:
        f.write(text)
    print("wrote", name)


def fmt(v, d=3):
    return f"${v:.{d}f}$" if v < 0 else f"{v:.{d}f}"


def variant_table(rows, ref_conf):
    """rows: list of (label, run_dir). Returns tabular with acc, P, R, F1w, penalty and paired dS."""
    lines = [r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lcccc}", r"\toprule",
             r"Variant & Acc. & F1$_{\mathrm{w}}$ & Penalty & $\Delta S$ [95\% CI] \\", r"\midrule"]
    for lab, d in rows:
        m = metrics(d)
        if d == REF:
            ds = "--"
        else:
            pc = paired_comparison(well_conf([d], BLIND), ref_conf, A, n_boot=2000)["penalty"]
            ci = f"{pc['diff']:+.3f}\\ [{pc['ci_lo']:+.3f},{pc['ci_hi']:+.3f}]"
            ds = f"$\\mathbf{{{ci}}}$" if (pc["ci_lo"] > 0 or pc["ci_hi"] < 0) else f"${ci}$"
        lines.append(f"{lab} & {m['accuracy']:.3f} & {m['weighted_f1']:.3f} & "
                     f"{fmt(m['penalty'])} & {ds} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", ""]
    return "\n".join(lines)


def main():
    ref_conf = well_conf([REF], BLIND)
    ref = metrics(REF)

    # ---------------- penalty-matrix sensitivity (main comparison models)
    names = ["E_dual_mem", "KAN", "XGBoost", "MLP", "TCN", "BiGRU"]
    confs = {n: sum(well_conf([f"runs/main/{n}/seed42"], BLIND).values()) for n in names}
    ps = penalty_sensitivity(confs, A, n=1000).set_index("model")
    write("penalty_sensitivity_sentence",
          f"LithoKAN keeps rank {int(ps.loc['E_dual_mem','base_rank'])} in "
          f"{100 * ps.loc['E_dual_mem','p_same_rank']:.0f}\\% of 1000 perturbed matrices and KAN rank "
          f"{int(ps.loc['KAN','base_rank'])} in {100 * ps.loc['KAN','p_same_rank']:.0f}\\%; the mean Kendall rank "
          f"correlation with the unperturbed ranking is {ps['mean_kendall_tau'].iloc[0]:.2f}.\n")

    # ---------------- balancing
    bal = [("None (natural frequencies; LithoKAN)", REF), ("U", "U"), ("S", "S"), ("W", "W"), ("U + S", "US"),
           ("U + W", "UW"), ("S + W", "SW"), ("U + S + W + label smoothing", "USW_submitted"),
           ("$\\sqrt{W}$", "W_sqrt"), ("Class-aware sampling", "class_aware"), ("S within well", "S_within_well"),
           ("S, $k=1$", "S_k1"), ("S, $k=5$", "S_k5")]
    ok, runs = done("balancing", [b for _, b in bal[1:]])
    if ok:
        rows = [(lab, REF if r == REF else f"runs/balancing/{r}/seed42") for lab, r in bal]
        write("balancing", variant_table(rows, ref_conf))
        ms = {lab: metrics(d) for lab, d in rows}
        best = max(ms, key=lambda k: ms[k]["penalty"])
        best_r = max(ms, key=lambda k: ms[k]["macro_recall"])
        write("balancing_sentence",
              f"The highest penalty score is obtained with {best} ({ms[best]['penalty']:.3f}), and the highest macro "
              f"recall with {best_r} ({ms[best_r]['macro_recall']:.3f} vs.\\ {ref['macro_recall']:.3f} without "
              f"balancing). Combining all three strategies with label smoothing gives a penalty of "
              f"{ms['U + S + W + label smoothing']['penalty']:.3f}.\n")

    # ---------------- sensitivity
    sens = [("48 slots, window 7, 4 heads, grids (12, 24) (LithoKAN)", REF)] + \
           [(f"{m} memory slots", f"slots_{m}") for m in (12, 16, 32, 64)] + \
           [(f"window {w} samples ($\\pm{(w - 1) / 2 * 0.1524:.2f}$~m)", f"window_{w}") for w in (3, 15, 31)] + \
           [(f"{h} heads", f"heads_{h}") for h in (2, 8)] + \
           [("grids (6, 12)", "grid_6_12"), ("grids (24, 48)", "grid_24_48")]
    ok, runs = done("sensitivity", [s for _, s in sens[1:]])
    if ok:
        rows = [(lab, REF if r == REF else f"runs/sensitivity/{r}/seed42") for lab, r in sens]
        write("sensitivity", variant_table(rows, ref_conf))
        ms = {lab: metrics(d)["penalty"] for lab, d in rows}
        lo, hi = min(ms.values()), max(ms.values())
        write("sensitivity_sentence",
              f"Across these settings the blind penalty ranges from {lo:.3f} to {hi:.3f}; "
              f"twelve slots (one per class) give {ms['12 memory slots']:.3f}, compared with {ref['penalty']:.3f} for 48.\n")

    # ---------------- 5-fold well-grouped CV
    runs = load_suite("runs", "cv5")
    fams = ["LithoKAN", "KAN", "MLP", "XGBoost"]
    if all(sum(k.startswith(f + "_fold") for k in runs) == 5 for f in fams):
        lines = [r"\begin{table}[!htbp]", r"\centering",
                 r"\caption{Well-grouped five-fold cross-validation over all 118 wells (out-of-fold predictions of every well pooled).}",
                 r"\label{tab:cv5}", r"\small", r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{lccccc}", r"\toprule",
                 r"Model & Acc. & P$_{\mathrm{macro}}$ & R$_{\mathrm{macro}}$ & F1$_{\mathrm{w}}$ & Penalty \\", r"\midrule"]
        res = {}
        for f in fams:
            C = 0
            for k in range(5):
                d = f"runs/cv5/{f}_fold{k}/seed42"
                p = pd.read_parquet(os.path.join(d, "preds.parquet"))
                p = p[p.partition == f"fold{k}"]
                C = C + confusion(p.y.values, p[[f"logit_{j}" for j in range(12)]].values.argmax(1))
            m = metrics_from_confusion(C, A)
            res[f] = m
            lines.append(f"{f} & {m['accuracy']:.3f} & {m['macro_precision']:.3f} & {m['macro_recall']:.3f} & "
                         f"{m['weighted_f1']:.3f} & {fmt(m['penalty'])} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{table}", ""]
        order = sorted(fams, key=lambda f: -res[f]["penalty"])
        write("cv5_sentence", "\n".join(lines) +
              f"\nIn well-grouped five-fold cross-validation over all 118 wells (\\cref{{tab:cv5}}), the order by penalty is "
              + ", ".join(f"{f} ({res[f]['penalty']:.3f})" for f in order) + ".\n")

    # ---------------- figures
    os.makedirs(FIG, exist_ok=True)
    figs = ["results/comparison/per_class_bars_blind.pdf", "results/comparison/blind_overall.pdf",
            "results/comparison/per_class_prf_lithokan.pdf", "results/comparison/confusion_E_dual_mem.pdf",
            "results/figures/confusion_diff_LithoKAN_minus_KAN.pdf", "results/ablation/ablation_effects.pdf",
            "results/ablation/ablation_tradeoffs.pdf",
            "results/figures/reliability_E_dual_mem.pdf", "results/figures/reliability_KAN.pdf"] + \
        glob.glob("results/figures/depth_track_*.pdf") + \
        [f"results/interpret/main_E_dual_mem_seed42/{n}.pdf" for n in
         ["kan_edge_functions", "kan_coarse_vs_fine_GR", "kan_scale_vs_permutation", "partial_dependence",
          "memory_class_slot", "memory_slot_knockout"]]
    for f in figs:
        if os.path.exists(f):
            shutil.copy(f, FIG)
        else:
            print("missing figure:", f)


if __name__ == "__main__":
    main()
