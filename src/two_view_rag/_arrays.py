"""Small NumPy helpers shared by the scoring modules (private)."""
from __future__ import annotations

import numpy as np


def as_query_matrix(scores: np.ndarray, dtype=np.float64) -> tuple[np.ndarray, bool]:
    """Return `scores` as a 2-D `(n_queries, n_items)` array and whether the input was 1-D.

    Every scoring function accepts either one query `(N,)` or a batch `(Q, N)`. They work on the
    2-D form internally and use the returned flag to give back the same shape they were given.
    """
    arr = np.asarray(scores, dtype=dtype)
    if arr.ndim == 1:
        return arr[None, :], True
    return arr, False


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the `k` largest values in each row (unordered), shape `(Q, k)`."""
    k = min(k, scores.shape[1])
    return np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
