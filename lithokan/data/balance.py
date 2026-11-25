"""Class-balancing policies, applied to TRAINING windows only.

Every policy is expressed as a draw of `epoch_samples` training items per
epoch, so all policies get the same optimisation budget:

* undersampling  - a fixed random subset (per seed) of the majority class is kept
* class-aware    - real windows drawn with p(class) ~ n_c ** alpha
* SMOTE          - every class is topped up to the majority count with
                   synthetic windows; a synthetic window interpolates two
                   COMPLETE windows of the same class (all depth tokens share
                   one lambda), so depth positions are never mixed independently.
                   Neighbours are found in the flattened, scaled window space,
                   optionally restricted to the same well. Groups with too few
                   members fall back to duplication (random oversampling) and
                   are counted in the returned report.
* loss weights   - "balanced": w_c = 1 / (C * p_c) w.r.t. the class distribution
                   the model actually sees after resampling (sklearn's rule);
                   "sqrt": the square root of that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import torch

from ..config import TrainConfig
from .schema import N_CLASSES, SHALE_IDX


@dataclass
class EpochDraw:
    base: np.ndarray        # row index of the (first) real window
    nbr: np.ndarray         # row index of the SMOTE partner, -1 for real samples
    lam: np.ndarray         # interpolation weight, 0 for real samples


@dataclass
class BalancedSampler:
    rows: np.ndarray                    # training centre rows after undersampling
    y: np.ndarray                       # labels of all rows (global)
    cfg: TrainConfig
    seed: int
    class_p: np.ndarray = None          # probability of drawing each class
    real_frac: np.ndarray = None        # per class: P(real | class) under SMOTE
    nbrs: Dict[int, np.ndarray] = field(default_factory=dict)   # SMOTE neighbour table, keyed by row
    report: Dict = field(default_factory=dict)

    @property
    def epoch_samples(self) -> int:
        return self.cfg.epoch_samples or self.n_real_natural

    def draw(self, epoch: int) -> EpochDraw:
        rng = np.random.default_rng((self.seed, epoch))
        n = self.epoch_samples
        if self.cfg.sampler == "natural" and not self.cfg.smote:
            base = self.rows[rng.permutation(len(self.rows))]
            if n > len(base):
                base = np.concatenate([base, self.rows[rng.integers(0, len(self.rows), n - len(base))]])
            base = base[:n]
            return EpochDraw(base, np.full(n, -1), np.zeros(n, np.float32))

        cls = rng.choice(N_CLASSES, size=n, p=self.class_p)
        base = np.empty(n, np.int64)
        nbr = np.full(n, -1, np.int64)
        lam = np.zeros(n, np.float32)
        for c in np.unique(cls):
            pos = np.flatnonzero(cls == c)
            members = self.by_class[c]
            pick = members[rng.integers(0, len(members), len(pos))]
            base[pos] = pick
            if self.cfg.smote and self.real_frac[c] < 1.0:
                syn = rng.random(len(pos)) >= self.real_frac[c]
                if syn.any():
                    table = self.nbr_table[c]                   # [n_members, k]
                    member_pos = self.member_pos[c][pick[syn]]
                    choice = table[member_pos, rng.integers(0, table.shape[1], syn.sum())]
                    nbr[pos[syn]] = choice
                    lam[pos[syn]] = rng.random(syn.sum()).astype(np.float32)
        return EpochDraw(base, nbr, lam)

    def class_weights(self) -> Optional[np.ndarray]:
        if self.cfg.loss_weight == "none":
            return None
        p = self.class_p
        present = p > 0
        w = np.zeros(N_CLASSES)
        w[present] = 1.0 / (present.sum() * p[present])
        if self.cfg.loss_weight == "sqrt":
            w = np.sqrt(w)
        elif self.cfg.loss_weight != "balanced":
            raise ValueError(self.cfg.loss_weight)
        return w


def build_sampler(train_rows: np.ndarray, y: np.ndarray, well: np.ndarray, cfg: TrainConfig, seed: int,
                  window_features=None, device="cuda") -> BalancedSampler:
    rng = np.random.default_rng(seed)
    rows = np.asarray(train_rows)
    n_real_natural = len(rows)
    report = {"n_train_windows": int(n_real_natural)}

    if cfg.undersample_frac < 1.0:
        maj = rows[y[rows] == SHALE_IDX]
        keep = rng.choice(maj, size=int(len(maj) * cfg.undersample_frac), replace=False)
        rows = np.sort(np.concatenate([rows[y[rows] != SHALE_IDX], keep]))
        report["after_undersampling"] = int(len(rows))

    counts = np.bincount(y[rows], minlength=N_CLASSES).astype(np.float64)
    if cfg.smote and cfg.sampler != "natural":
        raise ValueError("SMOTE already balances classes; combine it with sampler='natural'")

    if cfg.smote:
        target = np.where(counts > 0, counts.max(), 0.0)
        class_p = target / target.sum()
        real_frac = np.where(target > 0, counts / np.maximum(target, 1), 1.0)
    elif cfg.sampler == "class_aware":
        w = np.where(counts > 0, counts ** cfg.sampler_alpha, 0.0)
        class_p, real_frac = w / w.sum(), np.ones(N_CLASSES)
    else:
        class_p, real_frac = counts / counts.sum(), np.ones(N_CLASSES)

    s = BalancedSampler(rows=rows, y=y, cfg=cfg, seed=seed, class_p=class_p, real_frac=real_frac, report=report)
    s.n_real_natural = n_real_natural
    s.by_class = {c: rows[y[rows] == c] for c in range(N_CLASSES) if counts[c] > 0}
    s.member_pos = {}
    s.nbr_table = {}
    report["class_counts"] = counts.astype(int).tolist()
    report["class_p"] = class_p.round(5).tolist()

    if cfg.smote:
        if window_features is None:
            raise ValueError("SMOTE needs window_features(rows) -> [n, D] tensor")
        fallback = {}
        for c, members in s.by_class.items():
            if real_frac[c] >= 1.0:
                continue
            pos = np.full(len(y), -1, np.int64)
            pos[members] = np.arange(len(members))
            s.member_pos[c] = pos
            groups = [members] if not cfg.smote_within_well else \
                [members[well[members] == w] for w in np.unique(well[members])]
            table = np.empty((len(members), cfg.smote_k), np.int64)
            n_fb = 0
            for g in groups:
                gp = pos[g]
                if len(g) <= 1:
                    table[gp] = g[:, None]       # random-oversampling fallback (duplicate)
                    n_fb += len(g)
                    continue
                k = min(cfg.smote_k, len(g) - 1)
                nn = _knn(window_features(g), k, device)
                nb = g[nn]
                if k < cfg.smote_k:
                    n_fb += len(g)
                    nb = nb[:, np.arange(cfg.smote_k) % k]
                table[gp] = nb
            s.nbr_table[c] = table
            fallback[int(c)] = n_fb
        report["smote_fallback_rows"] = fallback
    return s


@torch.no_grad()
def _knn(F: torch.Tensor, k: int, device, chunk: int = 4096) -> np.ndarray:
    F = F.to(device, torch.float32)
    sq = (F * F).sum(1)
    out = []
    for i in range(0, len(F), chunk):
        q = F[i:i + chunk]
        d = sq[i:i + chunk, None] + sq[None, :] - 2 * q @ F.T
        d[torch.arange(len(q)), torch.arange(i, i + len(q))] = float("inf")
        out.append(d.topk(k, largest=False).indices.cpu())
    return torch.cat(out).numpy()
