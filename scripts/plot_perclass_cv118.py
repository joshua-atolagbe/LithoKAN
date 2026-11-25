"""Per-class accuracy (recall) on all 118 FORCE wells pooled, from the
well-grouped five-fold cross-validation: every well is predicted by the model
of the fold in which it was held out.

python scripts/plot_perclass_cv118.py      # -> results/cv5/per_class_bars_cv118.{png,pdf}
"""
import os
import sys

import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lithokan.data.schema import CLASS_NAMES  # noqa: E402

OUT = "results/cv5"

L = [f"logit_{k}" for k in range(12)]
MODELS = [("MLP", "#b5432f"), ("XGBoost", "#5f55c5"), ("TCN", "#4d8f6a"),
          ("BiGRU", "#7f7f7f"), ("KAN", "#cd853f"), ("LithoKAN", "#b09a74")]

def pooled_confusion(name):
    C = np.zeros((12, 12), np.int64); wells = set()
    for f in range(5):
        p = pd.read_parquet(f"runs/cv5/{name}_fold{f}/seed42/preds.parquet")
        t = p[p.partition == f"fold{f}"]
        wells |= set(t.WELL)
        np.add.at(C, (t.y.values, t[L].values.argmax(1)), 1)
    return C, len(wells)

C = {}
for m, _ in MODELS:
    C[m], nw = pooled_confusion(m)
    assert nw == 118, (m, nw)
sup = C["LithoKAN"].sum(1); keep = np.flatnonzero(sup > 0)
rows = []
x = np.arange(len(keep)); w = 0.8 / len(MODELS)
fig, ax = plt.subplots(figsize=(16, 7))
for i, (m, col) in enumerate(MODELS):
    acc = 100 * np.diag(C[m])[keep] / C[m].sum(1)[keep]
    bars = ax.bar(x + (i - (len(MODELS) - 1) / 2) * w, acc, w, color=col,
                  edgecolor="black", linewidth=0.5, label=m, zorder=3)
    for b, v in zip(bars, acc):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center",
                va="bottom", fontsize=9, rotation=90)
    tot = 100 * np.trace(C[m]) / C[m].sum()
    rows.append({"model": m, "overall": round(tot, 1),
                 **{CLASS_NAMES[k]: round(a, 1) for k, a in zip(keep, acc)}})
ax.set_xticks(x, [CLASS_NAMES[k].replace("/", "/\n") for k in keep], fontsize=13)
ax.set_ylabel("Accuracy (%)", fontsize=15); ax.set_ylim(0, 112); ax.tick_params(axis="y", labelsize=13)
ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
ax.legend(loc="upper center", ncol=len(MODELS), fontsize=14, framealpha=0.9,
          bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/per_class_bars_cv118.{ext}", dpi=200)
out = pd.DataFrame(rows)
out.to_csv(f"{OUT}/per_class_accuracy_118.csv", index=False)
print("support", dict(zip([CLASS_NAMES[k] for k in keep], sup[keep])))
print(out.to_string(index=False))
