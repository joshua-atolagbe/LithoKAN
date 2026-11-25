"""One experiment = one RunConfig + one seed, executed end to end:

  manifest (wells) -> per-well features -> fit preprocessing on TRAIN rows
  -> windows inside segments -> balancing on TRAIN windows -> train
  -> checkpoint selection on VAL wells -> post-hoc temperature on VAL wells
  -> single evaluation of the frozen model on the blind test wells
  -> save config, manifest, history, per-depth logits, metrics, timing.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..config import RunConfig, stable_hash
from ..data import (DeviceData, N_CLASSES, Preprocessor, build_manifest, build_sampler, build_well_features,
                    build_windows, load_all, partition_masks)
from ..data.splits import save_manifest
from ..evaluate.metrics import full_report
from ..models import build_model, kan_layers
from .calibrate import fit_temperature

_PREP_CACHE: Dict[str, "Prepared"] = {}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@dataclass
class Prepared:
    meta: pd.DataFrame          # ROW_ID, WELL, DEPTH_MD, SET, y
    manifest: Dict
    masks: Dict[str, np.ndarray]
    pre: Preprocessor
    fs: object
    win: object
    dev: DeviceData

    @property
    def test_sets(self) -> List[str]:
        return [k for k in self.masks if k not in ("train", "val")]


def prepare(cfg: RunConfig, device) -> Prepared:
    d = cfg.data
    key = stable_hash([d.__dict__, cfg.model.input_grid_range, str(device)])
    if key in _PREP_CACHE:
        return _PREP_CACHE[key]
    df = load_all(d.data_dir, d.cache_dir)
    feats = build_well_features(df, d)
    manifest = build_manifest(df, d)
    masks = partition_masks(df, manifest)
    pre = Preprocessor(d.feature_groups, d.clip_quantiles, cfg.model.input_grid_range).fit(feats, masks["train"])
    fs = pre.transform(feats)
    win = build_windows(fs.seg, df.DEPTH_MD.values.astype(np.float64), d.window_k, d.context_k, d.context_stride)
    dev = DeviceData.build(fs, win, np.clip(df.y.values, 0, None), device)
    meta = df[["ROW_ID", "WELL", "DEPTH_MD", "SET", "y"]].copy()
    _PREP_CACHE.clear()          # keep at most one prepared dataset in memory
    _PREP_CACHE[key] = Prepared(meta, manifest, masks, pre, fs, win, dev)
    return _PREP_CACHE[key]


# ----------------------------------------------------------------------------- torch training
@torch.no_grad()
def predict_logits(model, dev: DeviceData, rows: np.ndarray, bs: int) -> np.ndarray:
    model.eval()
    out = []
    r = torch.as_tensor(rows, device=dev.X.device)
    for i in range(0, len(r), bs):
        out.append(model(dev.batch(r[i:i + bs])).float().cpu())
    return torch.cat(out).numpy()


def _param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "emb" in n or n.endswith("memory") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _val_score(logits, y, metric):
    from ..evaluate.metrics import confusion, metrics_from_confusion
    return metrics_from_confusion(confusion(y, logits.argmax(1)))


class LogDropout:
    """Missing-log augmentation (training only): with probability p per window
    and per log, the log and every feature derived from it are set to the
    training fill value and its missingness indicator to 1 at all tokens,
    imitating wells where that tool was not run."""

    def __init__(self, P: Prepared, p: float, device):
        from ..data.preprocess import LOG_DEPENDENTS
        names = P.fs.names
        fill = torch.as_tensor(P.pre.to_grid(np.full((1, len(names)), np.nan))[0], device=device)
        self.p, self.items = p, []
        for log_name, deps in LOG_DEPENDENTS.items():
            cols = [names.index(c) for c in deps if c in names]
            miss = names.index(f"MISS_{log_name}") if f"MISS_{log_name}" in names else None
            if cols:
                self.items.append((torch.as_tensor(cols, device=device), miss))
        self.fill = fill
        self.hi = P.pre.grid_range[1]

    def __call__(self, batch):
        x = batch["x"]
        B = x.shape[0]
        drop = torch.rand(B, len(self.items), device=x.device) < self.p
        if not drop.any():
            return batch
        x = x.clone()
        m = batch["mask"][..., None].to(x.dtype)
        for k, (cols, miss) in enumerate(self.items):
            d = drop[:, k][:, None, None].to(x.dtype) * m           # [B, W, 1]
            x[..., cols] = x[..., cols] * (1 - d) + self.fill[cols] * d
            if miss is not None:
                x[..., miss] = x[..., miss] * (1 - d[..., 0]) + self.hi * d[..., 0]
        return {**batch, "x": x}


def train_torch(cfg: RunConfig, P: Prepared, device, log=print, train_rows=None, fixed_epochs=None):
    """Train with checkpoint selection on validation wells, or -- when
    `fixed_epochs` is given (refit stage) -- for exactly that many epochs of the
    same LR schedule on `train_rows`, keeping the final (EMA) weights."""
    t, dev = cfg.train, P.dev
    y_np = P.meta.y.values
    well_np = P.meta.WELL.values
    if train_rows is None:
        train_rows = np.flatnonzero(P.masks["train"])
    val_rows = np.flatnonzero(P.masks["val"])
    sampler = build_sampler(train_rows, y_np, well_np, t, cfg.seed,
                            window_features=lambda r: dev.flat_window(torch.as_tensor(r, device=device)),
                            device=device)
    model = build_model(cfg.model, P.fs.X.shape[1], P.fs.cat_cardinality, P.win.width, N_CLASSES).to(device)
    fwd = torch.compile(model) if t.compile and device.startswith("cuda") else model
    ema = None
    if t.ema_decay > 0:
        import copy
        ema = copy.deepcopy(model).eval()
        for p_ in ema.parameters():
            p_.requires_grad_(False)
        ema_src = [p_ for p_ in model.parameters()]
        ema_dst = [p_ for p_ in ema.parameters()]
    augment = LogDropout(P, t.log_dropout, device) if t.log_dropout > 0 else (lambda b: b)
    w = sampler.class_weights()
    crit = nn.CrossEntropyLoss(weight=None if w is None else torch.as_tensor(w, dtype=torch.float32, device=device),
                               label_smoothing=t.label_smoothing)
    opt = torch.optim.AdamW(_param_groups(model, t.weight_decay), lr=t.lr, betas=(0.9, 0.999))
    steps = sampler.epoch_samples // t.batch_size
    total, warm = steps * t.epochs, int(steps * t.warmup_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else
        0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))) * 0.98 + 0.02)

    history, best, best_state, bad = [], -float("inf"), None, 0
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t_train0 = time.time()
    epoch_times = []
    for epoch in range(fixed_epochs or t.epochs):
        model.train()
        draw = sampler.draw(epoch)
        base = torch.as_tensor(draw.base, device=device)
        nbr = torch.as_tensor(draw.nbr, device=device)
        lam = torch.as_tensor(draw.lam, device=device)
        y_all = dev.y
        t0 = time.time()
        tot, n = 0.0, 0
        for i in range(0, len(base) - t.batch_size + 1, t.batch_size):     # drop the last partial batch
            b, nb, lm = base[i:i + t.batch_size], nbr[i:i + t.batch_size], lam[i:i + t.batch_size]
            logits = fwd(augment(dev.batch(b, nb, lm)))
            loss = crit(logits, y_all[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if t.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            opt.step()
            sched.step()
            if ema is not None:
                torch._foreach_lerp_(ema_dst, ema_src, 1 - t.ema_decay)
            tot += loss.item() * len(b)
            n += len(b)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        epoch_times.append(time.time() - t0)
        if ema is not None:
            for bd, bs_ in zip(ema.buffers(), model.buffers()):
                bd.copy_(bs_)
        eval_model = ema if ema is not None else model
        if fixed_epochs:
            log(f"  refit ep {epoch + 1:3d}/{fixed_epochs} loss {tot / n:.4f} | {epoch_times[-1]:.0f}s")
            history.append({"epoch": epoch + 1, "train_loss": tot / n, "epoch_time_s": epoch_times[-1]})
            best_state = {k: v.detach().clone() for k, v in eval_model.state_dict().items()}
            continue
        vl = predict_logits(eval_model, dev, val_rows, t.eval_batch_size)
        vm = _val_score(vl, y_np[val_rows], t.select_metric)
        vloss = float(nn.functional.cross_entropy(torch.as_tensor(vl), torch.as_tensor(y_np[val_rows])))
        rec = {"epoch": epoch + 1, "train_loss": tot / n, "val_loss": vloss, "lr": opt.param_groups[0]["lr"],
               "epoch_time_s": epoch_times[-1], **{f"val_{k}": v for k, v in vm.items() if k != "n"}}
        history.append(rec)
        score = vm[t.select_metric] if t.select_metric != "val_loss" else -vloss
        improved = score > best
        if improved:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in eval_model.state_dict().items()}
        else:
            bad += 1
        log(f"  ep {epoch + 1:3d} loss {tot / n:.4f} | val loss {vloss:.4f} acc {vm['accuracy']:.4f} "
            f"mF1 {vm['macro_f1']:.4f} wF1 {vm['weighted_f1']:.4f} | {epoch_times[-1]:.0f}s{' *' if improved else ''}")
        if bad >= t.patience:
            break
    model.load_state_dict(best_state)
    timing = {
        "train_time_s": time.time() - t_train0,
        "epoch_time_s": float(np.mean(epoch_times)),
        "epochs_run": len(history),
        "best_epoch": (fixed_epochs if fixed_epochs else
                       int(np.argmax([h[f"val_{t.select_metric}"] for h in history]) + 1)
                       if t.select_metric != "val_loss" else int(np.argmin([h["val_loss"] for h in history]) + 1)),
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device.startswith("cuda") else float("nan"),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return model, history, timing, sampler.report


@torch.no_grad()
def inference_benchmark(model, dev: DeviceData, rows: np.ndarray, device, bs=8192):
    model.eval()
    r = torch.as_tensor(rows, device=device)
    predict_logits(model, dev, rows[:bs], bs)                      # warm-up
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    predict_logits(model, dev, rows, bs)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    thr = len(rows) / (time.time() - t0)
    lat = []
    one = dev.batch(r[:1])
    for _ in range(30):
        t1 = time.time()
        model(one)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        lat.append(time.time() - t1)
    return {"throughput_rows_per_s": thr, "latency_single_ms": 1000 * float(np.median(lat[5:]))}


@torch.no_grad()
def kan_domain_report(model, dev, rows, bs) -> Dict[str, float]:
    layers = kan_layers(model)
    for _, m in layers:
        m.track_domain = True
        m.n_seen.zero_()
        m.n_outside.zero_()
    predict_logits(model, dev, rows, bs)
    out = {}
    for name, m in layers:
        out[name] = float(m.outside_fraction().mean())
        m.track_domain = False
    return out


# ----------------------------------------------------------------------------- xgboost
def _flat(P: Prepared, rows, nbr=None, lam=None, bs=65536) -> np.ndarray:
    dev, device = P.dev, P.dev.X.device
    out = []
    for i in range(0, len(rows), bs):
        r = torch.as_tensor(rows[i:i + bs], device=device)
        b = dev.batch(r, None if nbr is None else torch.as_tensor(nbr[i:i + bs], device=device),
                      None if lam is None else torch.as_tensor(lam[i:i + bs], device=device))
        parts = [b["x"].flatten(1), b["mask"].float()]
        if b["cat"].shape[-1]:
            parts.append(b["cat"][:, b["center"]].float())
        out.append(torch.cat(parts, 1).cpu())
    return torch.cat(out).numpy()


def train_xgboost(cfg: RunConfig, P: Prepared, device, log=print):
    import xgboost as xgb

    t = cfg.train
    y_np = P.meta.y.values
    train_rows = np.flatnonzero(P.masks["train"])
    val_rows = np.flatnonzero(P.masks["val"])
    sampler = build_sampler(train_rows, y_np, P.meta.WELL.values, t, cfg.seed,
                            window_features=lambda r: P.dev.flat_window(torch.as_tensor(r, device=device)), device=device)
    draw = sampler.draw(0)                  # one epoch = the materialised training set (same budget as NN)
    Xtr = _flat(P, draw.base, draw.nbr, draw.lam)
    ytr = y_np[draw.base]
    w = sampler.class_weights()
    wtr = None if w is None else w[ytr]
    Xva, yva = _flat(P, val_rows), y_np[val_rows]
    dtr = xgb.QuantileDMatrix(Xtr, ytr, weight=wtr, max_bin=256)
    dva = xgb.DMatrix(Xva, yva)
    rng = np.random.default_rng(cfg.seed)
    space = lambda: {"max_depth": int(rng.integers(4, 11)), "learning_rate": float(rng.choice([0.03, 0.05, 0.1, 0.2])),
                     "subsample": float(rng.uniform(0.6, 1.0)), "colsample_bytree": float(rng.uniform(0.4, 1.0)),
                     "min_child_weight": float(rng.choice([1, 3, 10, 30])), "reg_lambda": float(rng.choice([0.5, 1, 5, 10])),
                     "gamma": float(rng.choice([0, 0.1, 1]))}
    trials = [cfg.model.xgb_params] if cfg.model.xgb_params else [space() for _ in range(cfg.model.xgb_trials)]
    best, t0 = None, time.time()
    for i, hp in enumerate(trials):
        params = {"objective": "multi:softprob", "num_class": N_CLASSES, "tree_method": "hist", "device": device,
                  "eval_metric": "mlogloss", "seed": cfg.seed, "max_bin": 256, **hp}
        bst = xgb.train(params, dtr, num_boost_round=3000, evals=[(dva, "val")], early_stopping_rounds=50,
                        verbose_eval=False)
        vl = bst.predict(dva, output_margin=True, iteration_range=(0, bst.best_iteration + 1))
        vm = _val_score(vl, yva, t.select_metric)
        log(f"  xgb trial {i + 1}/{len(trials)} {hp} -> rounds {bst.best_iteration + 1} "
            f"val mF1 {vm['macro_f1']:.4f} acc {vm['accuracy']:.4f}")
        if best is None or vm[t.select_metric] > best[0]:
            best = (vm[t.select_metric], bst, hp, vm)
    _, bst, hp, vm = best
    history = [{"trial_params": json.dumps(hp), **{f"val_{k}": v for k, v in vm.items()}}]
    timing = {"train_time_s": time.time() - t0, "n_trees": int(bst.best_iteration + 1) * N_CLASSES,
              "xgb_best_params": hp, "n_trials": len(trials)}
    return bst, history, timing, sampler.report


# ----------------------------------------------------------------------------- main entry
def run(cfg: RunConfig, log=print, save_model: bool = True) -> Dict:
    device = cfg.device if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seed_everything(cfg.seed)
    out_dir = cfg.run_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2, default=list)

    P = prepare(cfg, device)
    save_manifest(P.manifest, os.path.join(out_dir, "manifest.json"))
    with open(os.path.join(out_dir, "preprocessor.json"), "w") as f:
        json.dump(P.pre.state_dict(), f, default=list)
    seed_everything(cfg.seed)
    log(f"[{cfg.suite}/{cfg.name}/seed{cfg.seed}] features={P.fs.X.shape[1]} cat={P.fs.cat_names} "
        f"window={P.win.width} train={P.masks['train'].sum()} val={P.masks['val'].sum()}")

    eval_sets = ["val"] + P.test_sets
    rows = {s: np.flatnonzero(P.masks[s]) for s in eval_sets}
    if cfg.model.name == "xgboost":
        model, history, timing, srep = train_xgboost(cfg, P, device, log)
        logits = {s: model.predict(__import__("xgboost").DMatrix(_flat(P, r)), output_margin=True,
                                   iteration_range=(0, model.best_iteration + 1)) for s, r in rows.items()}
        t0 = time.time()
        model.predict(__import__("xgboost").DMatrix(_flat(P, rows[eval_sets[-1]])), output_margin=True,
                      iteration_range=(0, model.best_iteration + 1))
        timing["throughput_rows_per_s"] = len(rows[eval_sets[-1]]) / (time.time() - t0)
        if cfg.train.refit:
            import xgboost as xgb
            seed_everything(cfg.seed)
            trv = np.flatnonzero(P.masks["train"] | P.masks["val"])
            s2 = build_sampler(trv, P.meta.y.values, P.meta.WELL.values, cfg.train, cfg.seed,
                               window_features=lambda r: P.dev.flat_window(torch.as_tensor(r, device=device)),
                               device=device)
            d2 = s2.draw(0)
            w2 = s2.class_weights()
            ytr2 = P.meta.y.values[d2.base]
            dtr2 = xgb.QuantileDMatrix(_flat(P, d2.base, d2.nbr, d2.lam), ytr2,
                                       weight=None if w2 is None else w2[ytr2], max_bin=256)
            params = {"objective": "multi:softprob", "num_class": N_CLASSES, "tree_method": "hist", "device": device,
                      "seed": cfg.seed, "max_bin": 256, **timing["xgb_best_params"]}
            n_rounds = model.best_iteration + 1
            log(f"  refit XGBoost on train+val wells for {n_rounds} rounds")
            model = xgb.train(params, dtr2, num_boost_round=n_rounds)
            for s_ in P.test_sets:
                logits[s_] = model.predict(xgb.DMatrix(_flat(P, rows[s_])), output_margin=True)
            timing["refit_rounds"] = n_rounds
        if save_model:
            model.save_model(os.path.join(out_dir, "model.ubj"))
        domain = {}
    else:
        model, history, timing, srep = train_torch(cfg, P, device, log)
        logits = {s: predict_logits(model, P.dev, r, cfg.train.eval_batch_size) for s, r in rows.items()}
        if cfg.train.refit:
            # validation logits (and hence T) stay from the selection stage; test logits from the refit model
            seed_everything(cfg.seed)
            trv = np.flatnonzero(P.masks["train"] | P.masks["val"])
            log(f"  refit on train+val wells for {timing['best_epoch']} epochs")
            model, h2, t2, _ = train_torch(cfg, P, device, log, train_rows=trv, fixed_epochs=timing["best_epoch"])
            for s_ in P.test_sets:
                logits[s_] = predict_logits(model, P.dev, rows[s_], cfg.train.eval_batch_size)
            timing["refit_train_time_s"] = t2["train_time_s"]
        timing.update(inference_benchmark(model, P.dev, rows[eval_sets[-1]], device))
        domain = kan_domain_report(model, P.dev, np.concatenate([rows[s] for s in P.test_sets]),
                                   cfg.train.eval_batch_size)
        if save_model:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))

    y = P.meta.y.values
    T = fit_temperature(logits["val"], y[rows["val"]]) if cfg.train.calibrate else 1.0
    A = np.load(os.path.join(cfg.data.data_dir, "penalty_matrix.npy"))
    metrics = {s: full_report(y[r], logits[s], A, T) for s, r in rows.items()}
    if len(P.test_sets) > 1:
        allr = np.concatenate([rows[s] for s in P.test_sets])
        metrics["blind"] = full_report(y[allr], np.concatenate([logits[s] for s in P.test_sets]), A, T)

    preds = []
    for s, r in rows.items():
        part = P.meta.iloc[r][["ROW_ID", "WELL", "DEPTH_MD", "y"]].reset_index(drop=True)
        part.insert(0, "partition", s)
        lg = pd.DataFrame(logits[s].astype(np.float32), columns=[f"logit_{k}" for k in range(N_CLASSES)])
        preds.append(pd.concat([part, lg], axis=1))
    pd.concat(preds).to_parquet(os.path.join(out_dir, "preds.parquet"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    result = {"name": cfg.name, "suite": cfg.suite, "seed": cfg.seed, "temperature": T, "metrics": metrics,
              "timing": timing, "sampler": srep, "kan_outside_grid": domain, "manifest_id": P.manifest["id"],
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2, default=float)
    summ = " | ".join(f"{s}: acc {m['accuracy']:.4f} mF1 {m['macro_f1']:.4f} wF1 {m['weighted_f1']:.4f} "
                      f"pen {m['penalty']:.4f}" for s, m in metrics.items())
    log(f"[{cfg.name}/seed{cfg.seed}] T={T:.3f} {summ}")
    return result
