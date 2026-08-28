"""Domain feature engineering for well-log lithofacies data.

log selection + winsorizing, VCLAY (clay
volume proxy from GR), ratio features, rolling stats, and the
neighborhood-window + depth-gradient augmentation used by the
FORCE 2020 baseline.
"""
import numpy as np
import pandas as pd
from scipy.stats.mstats import winsorize

DEFAULT_LOG_COLUMNS = [
    "Z_LOC", "WELL", "DEPTH_MD", "CALI", "BS", "RHOB", "GR",
    "NPHI", "PEF", "DTC", "SP", "DRHO", "RMED",
]

LITHOLOGY_NUMBERS = {
    30000: 0, 65030: 1, 65000: 2, 80000: 3, 74000: 4,
    70000: 5, 70032: 6, 88000: 7, 86000: 8, 99000: 9,
    90000: 10, 93000: 11,
}


def use_logs(data: pd.DataFrame, *columns) -> pd.DataFrame:
    """Select columns and winsorize GR/SP/DRHO to tame outliers."""
    columns = list(columns)
    data = data.loc[:, columns].copy()
    data["GR_win"] = winsorize(data["GR"], limits=(0, 0.005))
    data["SP_win"] = winsorize(data["SP"], limits=(0.02, 0.35))
    data["DRHO_win"] = winsorize(data["DRHO"], limits=(0.05, 0.4))
    data.drop(["GR", "SP", "DRHO"], axis=1, inplace=True)
    data.fillna(-999, inplace=True)
    return data


def vclay(df: pd.DataFrame) -> pd.DataFrame:
    """Per-well min-max normalized GR as a clay-volume proxy."""
    list_vclay = []
    for well in df["WELL"].unique():
        df_aux = df[df["WELL"] == well].copy()
        den = df_aux["GR_win"].max() - df_aux["GR_win"].min()
        if den == 0:
            den = 1
        df_aux["VCLAY"] = (df_aux["GR_win"] - df_aux["GR_win"].min()) / den
        list_vclay.extend(df_aux["VCLAY"].values)
    df["VCLAY"] = list_vclay
    return df


def augment_features_window(X: np.ndarray, N_neig: int) -> np.ndarray:
    """Stack each row with its N_neig neighbors above/below (zero-padded at well edges)."""
    N_row, N_feat = X.shape
    X = np.vstack((np.zeros((N_neig, N_feat)), X, np.zeros((N_neig, N_feat))))
    X_aug = np.zeros((N_row, N_feat * (2 * N_neig + 1)))
    for r in np.arange(N_row) + N_neig:
        this_row = []
        for c in np.arange(-N_neig, N_neig + 1):
            this_row = np.hstack((this_row, X[r + c]))
        X_aug[r - N_neig] = this_row
    return X_aug


def augment_features_gradient(X: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """First-order depth gradient of every feature, per well."""
    d_diff = np.diff(depth).reshape((-1, 1))
    d_diff[d_diff == 0] = 0.001
    X_diff = np.diff(X, axis=0)
    X_grad = X_diff / d_diff
    X_grad = np.concatenate((X_grad, np.zeros((1, X_grad.shape[1]))))
    return X_grad


def augment_features(X: np.ndarray, well: np.ndarray, depth: np.ndarray, N_neig: int = 2):
    """Combine neighborhood-window and depth-gradient augmentation, per well."""
    X_aug = np.zeros((X.shape[0], X.shape[1] * (N_neig * 2 + 2)))
    for w in np.unique(well):
        w_idx = np.where(well == w)[0]
        X_aug_win = augment_features_window(X[w_idx, :], N_neig)
        X_aug_grad = augment_features_gradient(X[w_idx, :], depth[w_idx])
        X_aug[w_idx, :] = np.concatenate((X_aug_win, X_aug_grad), axis=1)
    padded_rows = np.unique(np.where(X_aug[:, 0:7] == np.zeros((1, 7)))[0])
    return X_aug, padded_rows


def advanced_feature_engineering(data: pd.DataFrame, log_columns=None):
    """Full feature pipeline: log selection -> winsorize -> VCLAY -> ratio
    features -> rolling stats -> lithology label mapping.

    Returns (X, y, well, depth) where X excludes 'WELL' and y is None if
    the label column isn't present (e.g. for the hidden test set).
    """
    log_columns = log_columns or DEFAULT_LOG_COLUMNS
    df = use_logs(data, *log_columns)
    df = vclay(df)

    df["NPHI_RHOB_RATIO"] = df["NPHI"] / (df["RHOB"] + 1e-6)
    df["GR_PEF_RATIO"] = df["GR_win"] / (df["PEF"] + 1e-6)
    df["CALI_BS_DIFF"] = df["CALI"] - df["BS"]

    for well in df["WELL"].unique():
        well_mask = df["WELL"] == well
        df.loc[well_mask, "GR_ROLLING_MEAN"] = (
            df.loc[well_mask, "GR_win"].rolling(window=5, center=True).mean()
        )
        df.loc[well_mask, "RHOB_ROLLING_STD"] = (
            df.loc[well_mask, "RHOB"].rolling(window=5, center=True).std()
        )

    df.ffill(inplace=True)
    df.bfill(inplace=True)
    df.fillna(-999, inplace=True)

    if "FORCE_2020_LITHOFACIES_LITHOLOGY" in data.columns:
        y = data["FORCE_2020_LITHOFACIES_LITHOLOGY"].map(LITHOLOGY_NUMBERS)
    else:
        y = None

    well = df.WELL.values
    depth = df.DEPTH_MD.values
    X = df.drop(["WELL"], axis=1)

    return X, y, well, depth
