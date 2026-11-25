"""Depth windows built independently inside each continuous well segment.

A window is stored as row indices into the feature matrix, never as copied
data, so it keeps: the centre row id (-> well, depth, label), the source row
ids of every token, a padding mask (tokens beyond a well edge or a depth gap
are padded, not borrowed from a neighbouring well/segment), and the relative
depth offset of every token in metres.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    idx: np.ndarray     # [N, W] row index per token; pad tokens point to row N (an all-zero row)
    mask: np.ndarray    # [N, W] True for real tokens
    rel: np.ndarray     # [N, W] depth offset (m) of each token from the centre, 0 for pads
    center: int         # token position of the target depth

    @property
    def width(self) -> int:
        return self.idx.shape[1]


def window_offsets(k: int, context_k: int = 0, context_stride: int = 8) -> np.ndarray:
    """Dense core -k..k plus `context_k` sparse context tokens on each side at
    multiples of `context_stride` samples beyond the core."""
    off = set(range(-k, k + 1))
    for j in range(1, context_k + 1):
        off |= {j * context_stride, -j * context_stride}
    return np.array(sorted(off))


def build_windows(seg: np.ndarray, depth: np.ndarray, k: int, context_k: int = 0, context_stride: int = 8) -> Windows:
    n = len(seg)
    offsets = window_offsets(k, context_k, context_stride)
    j = np.arange(n)[:, None] + offsets[None, :]
    inside = (j >= 0) & (j < n)
    jc = np.clip(j, 0, n - 1)
    mask = inside & (seg[jc] == seg[:, None])
    idx = np.where(mask, jc, n).astype(np.int64)
    rel = np.where(mask, depth[jc] - depth[:, None], 0.0).astype(np.float32)
    return Windows(idx=idx, mask=mask, rel=rel, center=int(np.flatnonzero(offsets == 0)[0]))
