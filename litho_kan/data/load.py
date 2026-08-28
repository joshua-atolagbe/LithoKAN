"""Loading the FORCE 2020 lithofacies dataset.

The competition data lives at:
https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/tree/master/lithology_competition/data

That repo does not expose the CSVs as small enough files to reliably
fetch programmatically (they may be tracked with Git LFS / packed in a
zip), so the safe path is: download `train.zip` yourself from GitHub,
unzip it into `data/`, and point `--data` at the resulting CSV. This
module still tries a couple of plausible raw-file URLs as a convenience,
but always falls back to a clear error telling you what to place where.
"""
import os
import numpy as np
import pandas as pd

REPO_DATA_URL = (
    "https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition/"
    "tree/master/lithology_competition/data"
)

# Best-effort guesses at raw file locations, tried in order if the local
# file is missing. These may not match the current repo layout -- if they
# fail, download train.zip manually from REPO_DATA_URL and unzip to data/.
_CANDIDATE_RAW_URLS = [
    "https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data/train.csv",
]


def download_if_missing(local_path: str, candidate_urls=None) -> str:
    """Try to fetch `local_path` from one of `candidate_urls` if it doesn't exist locally."""
    if os.path.exists(local_path):
        return local_path

    candidate_urls = candidate_urls or _CANDIDATE_RAW_URLS
    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    import urllib.request

    for url in candidate_urls:
        try:
            print(f"'{local_path}' not found locally, attempting download from {url} ...")
            urllib.request.urlretrieve(url, local_path)
            print("Download succeeded.")
            return local_path
        except Exception as exc:  # noqa: BLE001 - we want to try the next URL / fall through
            print(f"  failed: {exc}")

    raise FileNotFoundError(
        f"Could not find or download '{local_path}'.\n"
        f"Please download 'train.zip' from {REPO_DATA_URL}, unzip it, and place "
        f"train.csv (and hidden_test.csv if you have it) under your data/ directory, "
        f"then pass the correct --data path."
    )


def load_raw_data(path: str, sep: str = ";", try_download: bool = True) -> pd.DataFrame:
    """Load the raw FORCE 2020 CSV (semicolon-delimited by default)."""
    if try_download:
        path = download_if_missing(path)
    elif not os.path.exists(path):
        raise FileNotFoundError(f"'{path}' does not exist and try_download=False.")

    df = pd.read_csv(path, sep=sep)
    return df


def load_penalty_matrix(path: str) -> np.ndarray:
    """Load the official 12x12 penalty matrix, or fall back to a uniform
    off-diagonal-penalty matrix if it isn't available locally."""
    if os.path.exists(path):
        return np.load(path)
    print(f"Warning: penalty matrix not found at '{path}'. Using a uniform fallback "
          f"(1 for any misclassification, 0 on the diagonal). Scores using this "
          f"fallback are NOT comparable to the official competition metric.")
    return np.ones((12, 12)) - np.eye(12)


def prepare_dataset(df: pd.DataFrame, log_columns=None):
    """Convenience wrapper around `features.advanced_feature_engineering`."""
    from .features import advanced_feature_engineering

    X, y, well, depth = advanced_feature_engineering(df, log_columns=log_columns)
    return X, y, well, depth
