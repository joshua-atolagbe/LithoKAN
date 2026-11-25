#!/usr/bin/env python
"""Regenerate every table and figure from saved predictions (no retraining).

python scripts/report.py                     # all final suites
python scripts/report.py --suites main inputs
Outputs go to results/<suite>/ and results/figures/.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from lithokan.data.schema import N_CLASSES
from lithokan.evaluate import plots
from lithokan.evaluate.metrics import ece, softmax
from lithokan.evaluate.report import (LOGIT_COLS, build_suite_report, ensemble_report, load_suite,
                                     penalty_sensitivity, well_conf)

FINAL_SUITES = ["main", "ablation_e", "inputs", "balancing", "sensitivity", "cv5"]
REFERENCE = {"main": "E_dual_mem", "ablation_e": "E_LithoKAN", "inputs": "LithoKAN_full", "balancing": "none", "sensitivity": "selected",
             "cv5": None}
COMPARISON_ORDER = ["E_dual_mem", "KAN", "XGBoost", "MLP", "TCN", "BiGRU"]
ABLATION_ORDER = ["E_LithoKAN", "E1_no_memory", "E2_coarse_mem", "E3_fine_mem", "E4_matched_mem", "E5_mlp_enc_mem",
                  "E6_mem_to_ffn", "E7_frozen_mem"]
OUT_NAME = {"main": "supplementary_architecture", "ablation_e": "ablation"}
MAIN_ORDER = ["MLP", "KAN", "XGBoost", "TCN", "BiGRU", "C_dual", "E_dual_mem"]
LABELS = {"E_LithoKAN": "LithoKAN (dual KAN + memory)", "E1_no_memory": "− memory",
          "E2_coarse_mem": "coarse grid only", "E3_fine_mem": "fine grid only",
          "E4_matched_mem": "single grid, matched params", "E5_mlp_enc_mem": "KAN encoder → MLP (matched)",
          "E6_mem_to_ffn": "memory → FFN (matched)", "E7_frozen_mem": "frozen random memory",
          "C_dual": "dual KAN, no memory", "E_dual_mem": "LithoKAN", "XGBoost": "XGBoost"}


def link_reference(runs_dir, suite_file):
    s = json.load(open(suite_file))
    refs = s.get("reference_from")
    if not refs:
        return
    for ref in (refs if isinstance(refs, list) else [refs]):
        src = os.path.abspath(os.path.join(runs_dir, ref["suite"], ref["run"]))
        dst = os.path.join(runs_dir, s["suite"], ref["name"])
        if os.path.isdir(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst)


def main_extras(runs_dir, out, A):
    runs = load_suite(runs_dir, "main")
    fig_dir = os.path.join(out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    parts = ("leaderboard", "hidden")

    # efficiency (Reviewer 2 / R3-21)
    summ = pd.read_csv(os.path.join(out, "comparison", "summary.csv"))
    eff = summ.dropna(subset=["epoch_time_s"]).rename(columns={"name": "label"})
    eff["name"] = eff["label"]
    if len(eff):
        plots.efficiency_plot(eff, os.path.join(fig_dir, "efficiency"))
        eff[["label", "n_params", "epoch_time_s", "train_time_s", "peak_mem_mb", "throughput_rows_per_s",
             "latency_single_ms", "macro_f1", "accuracy"]].to_csv(os.path.join(out, "comparison", "efficiency.csv"), index=False)

    # learning curves for seed 42
    hist = {}
    for n in ["MLP", "KAN", "TCN", "BiGRU", "E_dual_mem"]:
        d = [x for x in runs.get(n, []) if x.endswith("seed42")]
        if d:
            hist[LABELS.get(n, n)] = pd.read_csv(os.path.join(d[0], "history.csv"))
    if hist:
        plots.learning_curves(hist, os.path.join(fig_dir, "learning_curves"))

    # reliability before / after post-hoc temperature (seed 42, blind wells)
    rel_rows = []
    for n in ["E_dual_mem", "KAN", "MLP", "XGBoost"]:
        d = [x for x in runs.get(n, []) if x.endswith("seed42")]
        if not d:
            continue
        m = json.load(open(os.path.join(d[0], "metrics.json")))
        p = pd.read_parquet(os.path.join(d[0], "preds.parquet"))
        p = p[p.partition.isin(parts)]
        lg, y = p[LOGIT_COLS].values, p.y.values
        e_raw, b_raw = ece(softmax(lg), y)
        e_cal, b_cal = ece(softmax(lg, m["temperature"]), y)
        plots.reliability_plot({f"uncalibrated (ECE {e_raw:.3f})": b_raw,
                                f"T = {m['temperature']:.2f} from val wells (ECE {e_cal:.3f})": b_cal},
                               os.path.join(fig_dir, f"reliability_{n}"), f"{LABELS.get(n, n)} — blind wells")
        bm = m["metrics"]["blind"]
        rel_rows.append({"model": n, "T": m["temperature"], **{k: bm[k] for k in bm if k.split("_")[0] in ("nll", "brier", "ece")}})
    if rel_rows:
        pd.DataFrame(rel_rows).to_csv(os.path.join(out, "comparison", "calibration_seed42.csv"), index=False)

    # confusion difference LithoKAN - KAN and LithoKAN - XGBoost
    if "E_dual_mem" in runs:
        Cf = sum(well_conf(runs["E_dual_mem"], parts).values())
        for other in ["KAN", "XGBoost", "MLP", "C_dual"]:
            if other in runs:
                Co = sum(well_conf(runs[other], parts).values())
                plots.confusion_diff_plot(Cf, Co, os.path.join(fig_dir, f"confusion_diff_LithoKAN_minus_{other}"),
                                          f"LithoKAN − {LABELS.get(other, other)} (blind wells)")

    # per-class bars, all blind wells pooled
    from lithokan.evaluate.metrics import per_class_table
    bar_models = ["E_dual_mem", "KAN", "XGBoost", "MLP"]
    tabs = {LABELS.get(n, n): per_class_table(sum(well_conf(runs[n], parts).values())) for n in bar_models if n in runs}
    if tabs:
        plots.per_class_bars(tabs, os.path.join(fig_dir, "per_class_bars_blind"),
                             "Per-class performance, all 20 blind wells pooled (leaderboard + hidden)")
        pd.concat({k: v.set_index("class")[["precision", "recall", "f1", "support"]] for k, v in tabs.items()}, axis=1) \
            .to_csv(os.path.join(out, "comparison", "per_class_blind_all_models.csv"))

    # penalty-matrix sensitivity (R3-14)
    confs = {n: sum(well_conf(d, parts).values()) for n, d in runs.items()}
    if len(confs) > 2:
        penalty_sensitivity(confs, A).sort_values("base_rank").to_csv(
            os.path.join(out, "comparison", "penalty_sensitivity.csv"), index=False)

    # depth tracks (R3-23): 3 blind wells, seed 42
    from lithokan.data import load_all
    raw = load_all()
    chosen = {}
    for n in ["KAN", "XGBoost", "E_dual_mem"]:
        d = [x for x in runs.get(n, []) if x.endswith("seed42")]
        if d:
            p = pd.read_parquet(os.path.join(d[0], "preds.parquet"))
            chosen[n] = p[p.partition.isin(parts)].set_index("ROW_ID")
    if "E_dual_mem" in chosen:
        ref = chosen["E_dual_mem"]
        wells = ref.groupby("WELL").y.nunique().sort_values(ascending=False).index[:3]
        for w in wells:
            ids = ref[ref.WELL == w].index.values
            wdf = raw.set_index("ROW_ID").loc[ids].reset_index()
            preds = {"LithoKAN" if n == "E_dual_mem" else n:
                     c.loc[ids, LOGIT_COLS].values.argmax(1) for n, c in chosen.items()}
            conf = softmax(ref.loc[ids, LOGIT_COLS].values).max(1)
            plots.depth_track(wdf, preds, conf, os.path.join(fig_dir, f"depth_track_{w.replace('/', '_').replace(' ', '')}"),
                              f"Well {w}: logs, interpreted lithology (True) and predictions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--suites", nargs="+", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    A = np.load("data/penalty_matrix.npy")
    for f in glob.glob("configs/suites/*.json"):
        link_reference(a.runs, f)
    suites = a.suites or FINAL_SUITES
    for s in suites:
        if not load_suite(a.runs, s):
            continue
        parts = ("leaderboard", "hidden")
        if s == "cv5":
            # each fold's test wells are a different partition name; report all folds pooled
            parts = tuple(f"fold{k}" for k in range(5))
        order = {"main": MAIN_ORDER, "ablation_e": ABLATION_ORDER}.get(s)
        print(f"== {s}")
        tab = build_suite_report(a.runs, s, os.path.join(a.out, OUT_NAME.get(s, s)), A, partitions=parts,
                                 reference=REFERENCE.get(s), labels=LABELS,
                                 order=order, n_boot=a.n_boot,
                                 merge=(lambda n: n.split("_fold")[0]) if s == "cv5" else None)
        print(tab[["name", "n_seeds", "accuracy", "macro_f1", "weighted_f1", "penalty"]].to_string(index=False))
    if "main" in suites and load_suite(a.runs, "main"):
        # Table 1: LithoKAN vs the other models (blind wells = leaderboard + hidden)
        print("== comparison (Table 1)")
        tab = build_suite_report(a.runs, "main", os.path.join(a.out, "comparison"), A, partitions=("leaderboard", "hidden"),
                                 reference="E_dual_mem", labels=LABELS, order=COMPARISON_ORDER, n_boot=a.n_boot)
        print(tab[["name", "accuracy", "macro_precision", "macro_recall", "weighted_f1", "penalty"]].to_string(index=False))
        # official-hidden-set view, directly comparable to the FORCE 2020 leaderboard
        build_suite_report(a.runs, "main", os.path.join(a.out, "comparison_hidden_only"), A, partitions=("hidden",),
                           reference="E_dual_mem", labels=LABELS, order=COMPARISON_ORDER, n_boot=a.n_boot)
        main_extras(a.runs, a.out, A)


if __name__ == "__main__":
    main()
