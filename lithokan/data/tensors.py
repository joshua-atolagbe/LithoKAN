"""GPU-resident features + windows, and batch assembly.

The full feature matrix (+1 all-zero pad row) lives on the device; batches are
gathered by row index, so windows are never materialised for the whole
dataset and a sample's prediction never depends on other samples in its batch.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .preprocess import FeatureSet
from .windows import Windows


@dataclass
class DeviceData:
    X: torch.Tensor        # [N+1, F]
    cat: torch.Tensor      # [N+1, n_cat]
    idx: torch.Tensor      # [N, W]
    mask: torch.Tensor     # [N, W] bool
    rel: torch.Tensor      # [N, W]
    y: torch.Tensor        # [N]
    center: int

    @classmethod
    def build(cls, fs: FeatureSet, win: Windows, y: np.ndarray, device) -> "DeviceData":
        X = np.vstack([fs.X, np.zeros((1, fs.X.shape[1]), np.float32)])
        cat = np.vstack([fs.cat, np.zeros((1, fs.cat.shape[1]), np.int64)])
        t = lambda a: torch.as_tensor(a).to(device)
        return cls(X=t(X), cat=t(cat), idx=t(win.idx), mask=t(win.mask), rel=t(win.rel),
                   y=t(np.asarray(y, np.int64)), center=win.center)

    def batch(self, rows: torch.Tensor, nbr: torch.Tensor = None, lam: torch.Tensor = None) -> dict:
        widx = self.idx[rows]
        mask = self.mask[rows]
        x = self.X[widx] * mask[..., None]
        if nbr is not None:
            syn = nbr >= 0
            if syn.any():
                jr = nbr[syn]
                xj = self.X[self.idx[jr]]
                m = mask[syn] & self.mask[jr]
                xs = x[syn] + lam[syn][:, None, None] * (xj - x[syn])
                x[syn] = xs * m[..., None]
                mask = mask.clone()
                mask[syn] = m
        return {"x": x, "cat": self.cat[widx], "mask": mask, "rel": self.rel[rows], "center": self.center}

    def flat_window(self, rows: torch.Tensor) -> torch.Tensor:
        """Flattened scaled window features (SMOTE neighbour space / XGBoost input)."""
        widx = self.idx[rows]
        x = self.X[widx] * self.mask[rows][..., None]
        return x.reshape(len(rows), -1)
