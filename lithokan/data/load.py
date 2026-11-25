"""Load the three FORCE 2020 sets into one frame with a SET column.

Sets: ``train`` (train.csv, 98 wells), ``leaderboard`` (leaderboard_test_features
+ leaderboard_test_target, 10 wells) and ``hidden`` (hidden_test.csv, 10 wells).
Rows are sorted by (SET, WELL, DEPTH_MD) and given a stable ``ROW_ID``.
"""
import os

import numpy as np
import pandas as pd

from .schema import CODE_TO_IDX, LABEL_COL

BASE_URL = ("https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/"
            "master/lithology_competition/data/")
FILES = ["train.csv", "leaderboard_test_features.csv", "leaderboard_test_target.csv", "hidden_test.csv",
         "penalty_matrix.npy"]
SET_ORDER = ["train", "leaderboard", "hidden"]


def download_data(data_dir: str = "data") -> None:
    """Fetch any missing competition file (train.zip is unzipped to train.csv)."""
    import urllib.request
    import zipfile

    os.makedirs(data_dir, exist_ok=True)
    for name in FILES:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            continue
        if name == "train.csv":
            zpath = os.path.join(data_dir, "train.zip")
            urllib.request.urlretrieve(BASE_URL + "train.zip", zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(data_dir)
            os.remove(zpath)
        else:
            urllib.request.urlretrieve(BASE_URL + name, path)


def load_all(data_dir: str = "data", cache_dir: str = "cache") -> pd.DataFrame:
    cache = os.path.join(cache_dir, "raw_all.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)

    download_data(data_dir)
    tr = pd.read_csv(os.path.join(data_dir, "train.csv"), sep=";")
    lb = pd.read_csv(os.path.join(data_dir, "leaderboard_test_features.csv"), sep=";")
    lt = pd.read_csv(os.path.join(data_dir, "leaderboard_test_target.csv"), sep=";")
    hd = pd.read_csv(os.path.join(data_dir, "hidden_test.csv"), sep=";")

    if not ((lb.WELL.values == lt.WELL.values).all() and np.allclose(lb.DEPTH_MD, lt.DEPTH_MD)):
        raise ValueError("leaderboard features and targets are not row-aligned")
    lb[LABEL_COL] = lt[LABEL_COL].values

    frames = []
    for name, df in zip(SET_ORDER, [tr, lb, hd]):
        df = df.copy()
        df["SET"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True, sort=False)
    df["SET"] = pd.Categorical(df["SET"], categories=SET_ORDER, ordered=True)
    df = df.sort_values(["SET", "WELL", "DEPTH_MD"], kind="mergesort").reset_index(drop=True)
    df["SET"] = df["SET"].astype(str)
    df["ROW_ID"] = np.arange(len(df), dtype=np.int64)

    unknown = set(df[LABEL_COL].dropna().unique()) - set(CODE_TO_IDX)
    if unknown:
        raise ValueError(f"Unknown lithology codes: {unknown}")
    df["y"] = df[LABEL_COL].map(CODE_TO_IDX).astype("Int64").fillna(-1).astype(np.int64)

    os.makedirs(cache_dir, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df
