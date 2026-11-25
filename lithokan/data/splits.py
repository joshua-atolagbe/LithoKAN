"""Well-grouped split manifests.

A manifest is the starting point of every experiment: it lists the wells in
each partition, and everything downstream (preprocessing fit, resampling,
checkpoint selection, temperature fitting) only ever looks at the partition
it is allowed to see.

Partitions:
  train  - fit preprocessing, resampling, model weights
  val    - checkpoint selection + post-hoc temperature (never used for weights)
  test sets - evaluated once with the frozen model
"""
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd

from ..config import DataConfig, stable_hash


def _class_wells(df: pd.DataFrame) -> Dict[int, set]:
    return df.groupby("y")["WELL"].agg(lambda s: set(s.unique())).to_dict()


def choose_val_wells(dev: pd.DataFrame, n_val: int, seed: int, n_candidates: int = 4000) -> List[str]:
    """Pick validation wells that cover as many classes as possible without
    starving training of rare classes.

    Rules: a well is ineligible if it contains a class present in <= 6
    development wells (e.g. halite, basement, anhydrite); no class may lose
    more than 25 % of its wells to validation. Among random candidate sets
    satisfying the rules, prefer the one covering most classes (>= 100 rows)
    and then the one whose size is closest to n_val/n_wells of the rows.
    """
    rng = np.random.default_rng(seed)
    cw = _class_wells(dev)
    rare = {c for c, w in cw.items() if len(w) <= 6}
    wells = sorted(dev.WELL.unique())
    ineligible = set().union(*[cw[c] for c in rare]) if rare else set()
    eligible = [w for w in wells if w not in ineligible]
    counts = dev.groupby(["WELL", "y"]).size().unstack(fill_value=0)
    target_frac = n_val / len(wells)
    best, best_score = None, None
    for _ in range(n_candidates):
        cand = list(rng.choice(eligible, size=n_val, replace=False))
        ok = all(len(cw[c] & set(cand)) <= max(1, int(0.25 * len(cw[c]))) for c in cw)
        if not ok:
            continue
        sub = counts.loc[cand].sum(0)
        coverage = int((sub >= 100).sum())
        frac = sub.sum() / counts.values.sum()
        score = (coverage, -abs(frac - target_frac))
        if best_score is None or score > best_score:
            best, best_score = cand, score
    if best is None:
        raise RuntimeError("could not find a valid validation split")
    return sorted(best)


def build_manifest(df: pd.DataFrame, cfg: DataConfig) -> Dict:
    labelled = df[df.y >= 0]
    if cfg.protocol == "official":
        dev = labelled[labelled.SET == "train"]
        val = choose_val_wells(dev, cfg.n_val_wells, cfg.split_seed)
        manifest = {
            "train": sorted(set(dev.WELL) - set(val)),
            "val": val,
            "tests": {
                "leaderboard": sorted(df[df.SET == "leaderboard"].WELL.unique()),
                "hidden": sorted(df[df.SET == "hidden"].WELL.unique()),
            },
        }
    elif cfg.protocol == "cv5":
        from sklearn.model_selection import GroupKFold

        wells = np.array(sorted(labelled.WELL.unique()))
        rng = np.random.default_rng(cfg.split_seed)
        perm = rng.permutation(len(wells))
        folds = list(GroupKFold(n_splits=5).split(perm, groups=wells[perm]))
        test_wells = sorted(wells[perm][folds[cfg.fold][1]])
        dev = labelled[~labelled.WELL.isin(test_wells)]
        val = choose_val_wells(dev, cfg.n_val_wells, cfg.split_seed + cfg.fold)
        manifest = {
            "train": sorted(set(dev.WELL) - set(val)),
            "val": val,
            "tests": {f"fold{cfg.fold}": test_wells},
        }
    else:
        raise ValueError(f"unknown protocol '{cfg.protocol}'")
    manifest["protocol"] = cfg.protocol
    manifest["fold"] = cfg.fold
    manifest["split_seed"] = cfg.split_seed
    manifest["id"] = stable_hash(manifest)
    return manifest


def partition_masks(df: pd.DataFrame, manifest: Dict, seed: int = 0) -> Dict[str, np.ndarray]:
    """Boolean row masks for every partition (labelled rows only)."""
    labelled = (df.y >= 0).values
    masks = {
        "train": df.WELL.isin(manifest["train"]).values & labelled,
        "val": df.WELL.isin(manifest["val"]).values & labelled,
    }
    for name, wells in manifest["tests"].items():
        masks[name] = df.WELL.isin(wells).values & labelled
    # sanity: well-disjoint partitions
    names = list(masks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            wa, wb = set(df.WELL[masks[a]]), set(df.WELL[masks[b]])
            if wa & wb:
                raise AssertionError(f"partitions {a} and {b} share wells: {sorted(wa & wb)[:5]}")
    return masks


def save_manifest(manifest: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
