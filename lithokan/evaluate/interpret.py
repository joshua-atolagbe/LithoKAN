"""Interpretation tools for trained runs.

KAN visualisations
* edge functions phi_{o,i} of the first (per-depth) KAN layer, back-transformed
  to physical log units (API, g/cc, ohm.m, ...) with the class-wise data
  density underneath, for the coarse and fine branches
* edge "activation scale" (std of phi_{o,i}(x) over real data, the quantity
  KAN papers use for pruning) aggregated per input -- shown NEXT TO a
  model-agnostic permutation importance, because a large spline variance is
  not the same as decision importance
* partial-dependence of class probabilities on one log (centre depth), in
  physical units
* out-of-grid fraction of every KAN layer

Memory diagnostics (learned latent memory, NOT assumed to be prototypes)
* mean attention allocation by lithofacies and by well, slot utilisation and
  attention entropy
* representative real training depths for each slot
* slot knock-out at inference -> class-wise F1 change
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..config import RunConfig
from ..data.schema import CLASS_NAMES, N_CLASSES
from ..models import KANLinear, build_model
from ..train.runner import predict_logits, prepare
from .metrics import confusion, metrics_from_confusion, per_class_table


def load_run(run_dir: str, device="cuda"):
    cfg = RunConfig.from_json(os.path.join(run_dir, "config.json"))
    P = prepare(cfg, device)
    model = build_model(cfg.model, P.fs.X.shape[1], P.fs.cat_cardinality, P.win.width, N_CLASSES).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    model.eval()
    return cfg, P, model


def sample_rows(P, partition: str, n: int, seed=0, stratify=True) -> np.ndarray:
    rows = np.flatnonzero(P.masks[partition])
    rng = np.random.default_rng(seed)
    if not stratify:
        return np.sort(rng.choice(rows, min(n, len(rows)), replace=False))
    y = P.meta.y.values[rows]
    per = max(1, n // len(np.unique(y)))
    out = [rng.choice(rows[y == c], min(per, (y == c).sum()), replace=False) for c in np.unique(y)]
    return np.sort(np.concatenate(out))


# ----------------------------------------------------------------------------- KAN
@torch.no_grad()
def first_layer_inputs(model, P, rows) -> torch.Tensor:
    """Per-depth inputs fed to the first KAN layer(s) for the centre token."""
    b = P.dev.batch(torch.as_tensor(rows, device=P.dev.X.device))
    return model.inp(b)[:, b["center"]]


@torch.no_grad()
def edge_scale(layer: KANLinear, X: torch.Tensor) -> np.ndarray:
    """std over data of every edge function phi_{o,i}(x_i): [out, in]."""
    bases = layer.b_splines(X)                                     # [N, in, coef]
    spl = torch.einsum("nic,oic->noi", bases, layer.spline_weight) * layer.spline_scaler
    base = layer.base_activation(X)[:, None, :] * layer.base_weight
    return (spl + base).std(0).cpu().numpy()


def kan_branches(model) -> Dict[str, KANLinear]:
    enc = getattr(model, "encoder", None)
    if enc is None:
        return {}
    labels = {"dual": ["coarse", "fine"], "coarse": ["coarse"], "fine": ["fine"], "matched": ["matched"]}.get(enc.kind, [])
    return {lab: br for lab, br in zip(labels, enc.branches) if isinstance(br, KANLinear)}


def plot_edge_functions(model, P, rows, features: List[str], out_path: str, top_k: int = 6):
    """For each physical log: the top-k edges (by activation scale) of each KAN
    branch, in physical units, above the class-wise density of that log."""
    import matplotlib.pyplot as plt
    from . import plots

    plots.style()
    X = first_layer_inputs(model, P, rows)
    y = P.meta.y.values[rows]
    branches = kan_branches(model)
    names = P.fs.names
    fig, axes = plt.subplots(len(branches) + 1, len(features), figsize=(2.5 * len(features), 2.1 * (len(branches) + 1)),
                             sharex="col", gridspec_kw={"height_ratios": [1.0] * len(branches) + [0.7]})
    axes = np.atleast_2d(axes)
    for j, feat in enumerate(features):
        i = names.index(feat)
        for r, (lab, layer) in enumerate(branches.items()):
            sc = edge_scale(layer, X)[:, i]
            top = np.argsort(sc)[::-1][:top_k]
            ax = axes[r, j]
            for k, o in enumerate(top):
                xs, ys = layer.edge_curve(i, o, n=200)
                ax.plot(P.pre.from_grid(xs, feat), ys - ys.mean(), lw=1.3, color=plots.SERIES[k % 8], alpha=0.9)
            ax.set_title(f"{feat} — {lab} grid (G={layer.grid_size})" if r == 0 else f"{lab} grid (G={layer.grid_size})",
                         loc="left", fontsize=8, color=plots.INK)
            if j == 0:
                ax.set_ylabel("φ(x) − mean")
            if feat in ("LRDEP", "LRMED"):
                ax.set_xscale("log")
        ax = axes[-1, j]
        phys = P.pre.from_grid(X[:, i].cpu().numpy(), feat)
        observed = np.ones(len(rows), bool)
        if f"MISS_{feat}" in names:          # exclude filled (missing) values from the density
            observed = X[:, names.index(f"MISS_{feat}")].cpu().numpy() < 0
        for c in [0, 1, 2, 3, 5, 6, 9, 10]:
            m = (y == c) & observed
            if m.sum() > 50:
                ax.hist(phys[m], bins=60, density=True, histtype="step", lw=1.0, color=plots.LITHO_COLORS[c]
                        if c not in (0, 1) else ["#b7950b", "#7d6608"][c], label=plots.SHORT[c])
        ax.set_yticks([])
        ax.set_xlabel({"GR": "GR (API)", "RHOB": "RHOB (g/cm³)", "NPHI": "NPHI (v/v)", "LRDEP": "RDEP (ohm·m)",
                       "LRMED": "RMED (ohm·m)", "PEF": "PEF (b/e)", "DTC": "DTC (µs/ft)"}.get(feat, feat))
        if j == 0:
            ax.set_ylabel("density by class")
    axes[-1, -1].legend(fontsize=6, ncol=2, loc="upper right")
    fig.suptitle("Learned first-layer KAN edge functions in physical units (top edges by activation scale)",
                 x=0.01, ha="left", color=plots.INK)
    fig.tight_layout()
    plots.save(fig, out_path)


@torch.no_grad()
def permutation_importance(model, P, rows, groups: Dict[str, List[str]], bs=8192, seed=0, A=None) -> pd.DataFrame:
    """Drop in blind macro-F1 / accuracy when a feature group's values are
    permuted across samples (at every token of the window)."""
    dev = P.dev
    y = P.meta.y.values[rows]
    r = torch.as_tensor(rows, device=dev.X.device)

    def score(perm_cols=None):
        g = torch.Generator(device=dev.X.device).manual_seed(seed)
        out = []
        for i in range(0, len(r), bs):
            b = dev.batch(r[i:i + bs])
            if perm_cols is not None:
                x = b["x"].clone()
                p = torch.randperm(x.shape[0], generator=g, device=x.device)
                x[..., perm_cols] = x[p][..., perm_cols]
                b["x"] = x
            out.append(model(b).argmax(1).cpu())
        return metrics_from_confusion(confusion(y, torch.cat(out).numpy()), A)

    base = score()
    rows_out = []
    for gname, cols in groups.items():
        idx = [P.fs.names.index(c) for c in cols if c in P.fs.names]
        if not idx:
            continue
        s = score(torch.as_tensor(idx, device=dev.X.device))
        rows_out.append({"group": gname, "d_macro_f1": base["macro_f1"] - s["macro_f1"],
                         "d_accuracy": base["accuracy"] - s["accuracy"]})
    return pd.DataFrame(rows_out).sort_values("d_macro_f1", ascending=False)


@torch.no_grad()
def partial_dependence(model, P, rows, feat: str, classes: List[int], n_grid=40, bs=8192) -> pd.DataFrame:
    """Average predicted probability of each class when the log `feat` is set to
    a constant value over the WHOLE window (all real tokens), with its derived
    columns made consistent: rolling mean = value, rolling std and depth
    derivative = their values for a constant interval (0 in physical units),
    missingness indicator = observed. Other logs are left as observed."""
    dev = P.dev
    names = P.fs.names
    j = names.index(feat)
    lo, hi = P.pre.grid_range

    def grid_of(col, phys):           # physical value -> model input space for column `col`
        k = names.index(col)
        v = np.clip(phys, P.pre.lo[k], P.pre.hi[k])
        return float(lo + (v - P.pre.lo[k]) / (P.pre.hi[k] - P.pre.lo[k]) * (hi - lo))

    grid = np.linspace(lo, hi, n_grid)
    r = torch.as_tensor(rows, device=dev.X.device)
    out = []
    for g in grid:
        phys = float(P.pre.lo[j] + (g - lo) / (hi - lo) * (P.pre.hi[j] - P.pre.lo[j]))
        sets = {feat: float(g)}
        if f"{feat}_RM" in names:
            sets[f"{feat}_RM"] = grid_of(f"{feat}_RM", phys)
        for c in (f"{feat}_RS", f"{feat}_DZ"):
            if c in names:
                sets[c] = grid_of(c, 0.0)
        if f"MISS_{feat}" in names:
            sets[f"MISS_{feat}"] = lo
        idx = torch.as_tensor([names.index(c) for c in sets], device=dev.X.device)
        val = torch.as_tensor(list(sets.values()), device=dev.X.device, dtype=torch.float32)
        acc = torch.zeros(N_CLASSES, device=dev.X.device)
        for i in range(0, len(r), bs):
            b = dev.batch(r[i:i + bs])
            x = b["x"].clone()
            m = b["mask"][..., None].to(x.dtype)
            x[..., idx] = x[..., idx] * (1 - m) + val * m
            b["x"] = x
            acc += torch.softmax(model(b), 1).sum(0)
        p = (acc / len(r)).cpu().numpy()
        out.append({"x_grid": g, "x_phys": float(P.pre.from_grid(np.array([g]), feat)[0]),
                    **{CLASS_NAMES[c]: p[c] for c in classes}})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- memory
@torch.no_grad()
def memory_attention(model, P, rows, bs=8192) -> np.ndarray:
    """Centre-token memory attention [N, M] (head-averaged) of the first block."""
    blk = model.blocks[0]
    blk.record = True
    r = torch.as_tensor(rows, device=P.dev.X.device)
    out = []
    for i in range(0, len(r), bs):
        b = P.dev.batch(r[i:i + bs])
        model(b)
        out.append(blk.last_mem_attn[:, b["center"]].float().cpu())
    blk.record = False
    return torch.cat(out).numpy()


@torch.no_grad()
def slot_knockout(model, P, rows, bs=8192) -> pd.DataFrame:
    """Disable one memory slot at a time (masked from the keys) and record the
    change in per-class F1 on `rows`."""
    blk = model.blocks[0]
    y = P.meta.y.values[rows]
    base = per_class_table(confusion(y, predict_logits(model, P.dev, rows, bs).argmax(1)))["f1"].values
    res = []
    for s in range(blk.memory.shape[0]):
        blk.slot_off.zero_()
        blk.slot_off[s] = True
        f1 = per_class_table(confusion(y, predict_logits(model, P.dev, rows, bs).argmax(1)))["f1"].values
        res.append({"slot": s, **{CLASS_NAMES[c]: f1[c] - base[c] for c in range(N_CLASSES) if not np.isnan(base[c])}})
    blk.slot_off.zero_()
    return pd.DataFrame(res)
