"""Leakage-safe preprocessing.

Two stages, kept strictly apart:

1. ``build_well_features`` -- per-well, label-free, depth-aware transforms that
   use only the logs of the well being processed (so they are identical
   whichever partition the well falls in, and available at inference):
     * continuous segments: a depth step > ``segment_gap_m`` starts a new segment
     * bounded linear interpolation by depth inside a segment, only across
       gaps <= ``max_interp_gap_m``; longer gaps stay missing
     * missingness indicators (after interpolation)
     * per-well normalised GR / SP, petrophysical indices, rolling statistics
       and depth derivatives (per metre, computed with the true depth spacing),
       none of which cross a segment boundary

2. ``Preprocessor.fit`` / ``transform`` -- statistics learned from TRAINING
   rows only: clipping quantiles, the linear map into the KAN grid range,
   median fill values and categorical vocabularies. Validation and test rows
   are transformed with the frozen training statistics; test values outside the
   training range are clipped, so every input lies inside the spline domain.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import DataConfig, stable_hash
from .schema import BASE_LOGS, CAT_COLS, LOCATION_COLS, LOG10_LOGS

FEATURE_VERSION = 1
SAMPLE_STEP_M = 0.1524
CONTEXT_LOGS = ["GR", "RHOB", "NPHI", "LRDEP", "DTC", "PEF"]   # rolling stats + derivatives


def _log_name(c: str) -> str:
    return f"L{c}" if c in LOG10_LOGS else c


RAW_COLS = [_log_name(c) for c in BASE_LOGS]
FEATURE_GROUP_COLUMNS: Dict[str, List[str]] = {
    "raw": RAW_COLS,
    "missing": [f"MISS_{c}" for c in RAW_COLS],
    "location": LOCATION_COLS,
    "pernorm": ["GR_WN", "SP_WN"],
    "petro": ["ND_SEP", "CALI_BS", "UMA", "RD_RM"],
    "rolling": [f"{c}_RM" for c in CONTEXT_LOGS] + [f"{c}_RS" for c in CONTEXT_LOGS],
    "deriv": [f"{c}_DZ" for c in CONTEXT_LOGS],
    "strat": [],   # categorical, handled separately
}


def segment_ids(well: np.ndarray, depth: np.ndarray, gap_m: float) -> np.ndarray:
    new = np.ones(len(well), dtype=bool)
    new[1:] = (well[1:] != well[:-1]) | (np.diff(depth) > gap_m) | (np.diff(depth) <= 0)
    return np.cumsum(new) - 1


def _segment_slices(seg: np.ndarray):
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    ends = np.r_[starts[1:], len(seg)]
    return list(zip(starts, ends))


def bounded_interpolate(v: np.ndarray, depth: np.ndarray, slices, max_gap_m: float) -> np.ndarray:
    """Linear interpolation by depth inside each segment, only for interior NaN
    runs whose depth span between the bounding valid samples is <= max_gap_m."""
    out = v.copy()
    for s, e in slices:
        x, d = out[s:e], depth[s:e]
        valid = ~np.isnan(x)
        if valid.sum() < 2 or valid.all():
            continue
        vi = np.flatnonzero(valid)
        # each interior NaN lies between consecutive valid samples vi[k], vi[k+1]
        gaps = np.flatnonzero(np.diff(vi) > 1)
        for g in gaps:
            a, b = vi[g], vi[g + 1]
            if d[b] - d[a] <= max_gap_m:
                x[a + 1:b] = np.interp(d[a + 1:b], [d[a], d[b]], [x[a], x[b]])
        out[s:e] = x
    return out


def build_well_features(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Stage 1: per-well, label-free features (see module docstring)."""
    key = stable_hash({"v": FEATURE_VERSION, "interp": cfg.max_interp_gap_m, "seg": cfg.segment_gap_m,
                       "roll": cfg.rolling_window, "n": len(df)})
    cache = os.path.join(cfg.cache_dir, f"well_features_{key}.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    well = df.WELL.values
    depth = df.DEPTH_MD.values.astype(np.float64)
    seg = segment_ids(well, depth, cfg.segment_gap_m)
    slices = _segment_slices(seg)
    out = pd.DataFrame({"ROW_ID": df.ROW_ID.values, "SEG": seg})

    for c in BASE_LOGS:
        v = df[c].values.astype(np.float64)
        if c in LOG10_LOGS:
            v = np.where(v > 0, np.log10(np.clip(v, 1e-4, None)), np.nan)
        v = bounded_interpolate(v, depth, slices, cfg.max_interp_gap_m)
        out[_log_name(c)] = v
        out[f"MISS_{_log_name(c)}"] = np.isnan(v).astype(np.float32)

    # Location: X/Y are near-constant per well; Z (TVDSS) is interpolated along the whole well.
    for c in ["X_LOC", "Y_LOC"]:
        out[c] = df.groupby("WELL")[c].transform(lambda s: s.ffill().bfill()).values
    z = df.Z_LOC.values.astype(np.float64)
    for w_s, w_e in _segment_slices(pd.factorize(well)[0]):
        zz, dd = z[w_s:w_e], depth[w_s:w_e]
        ok = ~np.isnan(zz)
        if 0 < ok.sum() < len(zz):
            z[w_s:w_e] = np.interp(dd, dd[ok], zz[ok])
    out["Z_LOC"] = z

    # Per-well normalisation (uses only that well's own logs).
    g = out.groupby(well)
    p05, p95 = g["GR"].transform(lambda s: s.quantile(0.05)), g["GR"].transform(lambda s: s.quantile(0.95))
    out["GR_WN"] = (out["GR"] - p05) / (p95 - p05).where((p95 - p05) > 1e-6)
    out["SP_WN"] = out["SP"] - g["SP"].transform("median")

    # Petrophysical indices.
    out["ND_SEP"] = out["NPHI"] - (2.65 - out["RHOB"]) / 1.65     # neutron minus density porosity (sandstone matrix)
    out["CALI_BS"] = out["CALI"] - out["BS"]
    out["UMA"] = out["PEF"] * out["RHOB"]
    out["RD_RM"] = out["LRDEP"] - out["LRMED"]

    # Rolling statistics and per-metre derivatives within continuous segments.
    gs = out.groupby("SEG", sort=False)
    w = cfg.rolling_window
    for c in CONTEXT_LOGS:
        r = gs[c].rolling(w, center=True, min_periods=max(2, w // 2))
        out[f"{c}_RM"] = r.mean().reset_index(level=0, drop=True).sort_index().values
        out[f"{c}_RS"] = gs[c].rolling(w, center=True, min_periods=max(2, w // 2)).std() \
            .reset_index(level=0, drop=True).sort_index().values
        dz = np.full(len(out), np.nan)
        v = out[c].values
        for s, e in slices:
            if e - s >= 2:
                dz[s:e] = np.gradient(v[s:e], depth[s:e])
        out[f"{c}_DZ"] = dz

    for c in CAT_COLS:
        out[c] = df[c].astype("string").str.strip().str.upper().values
    os.makedirs(cfg.cache_dir, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


# Columns derived from each base log; blanked together by missing-log augmentation.
# GR is never missing in FORCE, so it is not augmented.
LOG_DEPENDENTS = {
    "CALI": ["CALI", "CALI_BS"], "BS": ["BS", "CALI_BS"],
    "RHOB": ["RHOB", "ND_SEP", "UMA", "RHOB_RM", "RHOB_RS", "RHOB_DZ"],
    "NPHI": ["NPHI", "ND_SEP", "NPHI_RM", "NPHI_RS", "NPHI_DZ"],
    "PEF": ["PEF", "UMA", "PEF_RM", "PEF_RS", "PEF_DZ"], "DTC": ["DTC", "DTC_RM", "DTC_RS", "DTC_DZ"],
    "SP": ["SP", "SP_WN"], "DRHO": ["DRHO"], "LRMED": ["LRMED", "RD_RM"],
    "LRDEP": ["LRDEP", "RD_RM", "LRDEP_RM", "LRDEP_RS", "LRDEP_DZ"],
}


@dataclass
class FeatureSet:
    X: np.ndarray            # [N, F] float32, every value inside input_grid_range
    cat: np.ndarray          # [N, n_cat] int64, 0 = unknown / missing
    names: List[str]
    cat_names: List[str]
    cat_cardinality: List[int]
    seg: np.ndarray
    params: Dict = field(default_factory=dict)


class Preprocessor:
    """Stage 2: statistics fitted on training rows only."""

    def __init__(self, feature_groups, clip_quantiles=(0.005, 0.995), grid_range=(-1.0, 1.0)):
        self.feature_groups = tuple(feature_groups)
        self.clip_quantiles = tuple(clip_quantiles)
        self.grid_range = tuple(grid_range)
        self.columns: List[str] = []
        for g in self.feature_groups:
            self.columns += FEATURE_GROUP_COLUMNS[g]
        self.cat_cols = CAT_COLS if "strat" in self.feature_groups else []
        self.lo: Optional[np.ndarray] = None
        self.hi: Optional[np.ndarray] = None
        self.fill: Optional[np.ndarray] = None
        self.vocab: Dict[str, Dict[str, int]] = {}

    def fit(self, feats: pd.DataFrame, train_mask: np.ndarray) -> "Preprocessor":
        V = feats.loc[train_mask, self.columns].to_numpy(np.float64)
        q0, q1 = self.clip_quantiles
        self.lo = np.nanquantile(V, q0, axis=0)
        self.hi = np.nanquantile(V, q1, axis=0)
        flat = ~(self.hi > self.lo)
        self.hi[flat] = self.lo[flat] + 1.0
        Vc = np.clip(V, self.lo, self.hi)
        self.fill = np.nanmedian(Vc, axis=0)
        self.fill[np.isnan(self.fill)] = self.lo[np.isnan(self.fill)]
        for c in self.cat_cols:
            vals = sorted(v for v in feats.loc[train_mask, c].dropna().unique())
            self.vocab[c] = {v: i + 1 for i, v in enumerate(vals)}
        return self

    def to_grid(self, V: np.ndarray) -> np.ndarray:
        a, b = self.grid_range
        V = np.where(np.isnan(V), self.fill, V)
        V = np.clip(V, self.lo, self.hi)
        return (a + (V - self.lo) / (self.hi - self.lo) * (b - a)).astype(np.float32)

    def from_grid(self, U: np.ndarray, col: str) -> np.ndarray:
        """Back-transform a grid-space value to physical units (for spline plots)."""
        j = self.columns.index(col)
        a, b = self.grid_range
        v = self.lo[j] + (U - a) / (b - a) * (self.hi[j] - self.lo[j])
        return 10 ** v if col in {"LRMED", "LRDEP"} else v

    def transform(self, feats: pd.DataFrame) -> FeatureSet:
        X = self.to_grid(feats[self.columns].to_numpy(np.float64))
        cats, card = [], []
        for c in self.cat_cols:
            m = self.vocab[c]
            cats.append(feats[c].map(m).fillna(0).astype(np.int64).values)
            card.append(len(m) + 1)
        cat = np.stack(cats, 1) if cats else np.zeros((len(feats), 0), np.int64)
        return FeatureSet(X=X, cat=cat, names=list(self.columns), cat_names=list(self.cat_cols),
                          cat_cardinality=card, seg=feats.SEG.values, params=self.state_dict())

    def state_dict(self) -> Dict:
        return {"columns": self.columns, "lo": self.lo.tolist(), "hi": self.hi.tolist(),
                "fill": self.fill.tolist(), "vocab": self.vocab, "grid_range": self.grid_range,
                "clip_quantiles": self.clip_quantiles, "feature_groups": self.feature_groups}
