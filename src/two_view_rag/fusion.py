"""Query-wise score normalization and dual-view fusion (`z-max`, `z-sum`, `RRF`)."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def z_normalize(scores: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    """Standardize scores along `axis` with population std (`ddof=0`) and epsilon clamp."""
    arr = np.asarray(scores, dtype=np.float64)
    mean = arr.mean(axis=axis, keepdims=True)
    std = np.maximum(arr.std(axis=axis, keepdims=True), eps)
    return (arr - mean) / std


def tvr_score(scores_naive: np.ndarray, scores_hl_pool: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Two-View Retrieval (`TVR`): combine `naive` and `HL-Pool` matrices via per-query `z-max`."""
    zn = z_normalize(scores_naive, axis=-1, eps=eps)
    z2 = z_normalize(scores_hl_pool, axis=-1, eps=eps)
    return np.maximum(zn, z2)


def tvr_score_sampled(
    scores_naive: np.ndarray,
    scores_hl_pool: np.ndarray,
    sample_k: int = 1000,
    pool_n: int = 100,
    seed: int = 0,
    eps: float = 1e-9,
) -> np.ndarray:
    """Scalable Two-View Retrieval (`TVR`) for large vector databases.

    Estimates per-query `(mean, std)` using a deterministic random sample of `sample_k`
    corpus vectors, then computes `max(z_naive, z_hl_pool)` over the union of `top-pool_n`
    candidates retrieved independently from the two indexes (`-1e9` outside the union).
    """
    sn = np.asarray(scores_naive, dtype=np.float64)
    s2 = np.asarray(scores_hl_pool, dtype=np.float64)
    was_1d = sn.ndim == 1
    if was_1d:
        sn = sn[None, :]
        s2 = s2[None, :]
    if sn.shape != s2.shape:
        raise ValueError(f"Shape mismatch: {sn.shape} vs {s2.shape}")

    q_count, n_docs = sn.shape
    k_eff = min(sample_k, n_docs)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n_docs, size=k_eff, replace=False)

    def _norm(mat: np.ndarray) -> np.ndarray:
        smp = mat[:, sample_idx]
        mean = smp.mean(axis=1, keepdims=True)
        std = np.maximum(smp.std(axis=1, keepdims=True), eps)
        return (mat - mean) / std

    zn = _norm(sn)
    z2 = _norm(s2)

    n_top = min(pool_n, n_docs)
    top_n = np.argpartition(-sn, kth=n_top - 1, axis=1)[:, :n_top]
    top_2 = np.argpartition(-s2, kth=n_top - 1, axis=1)[:, :n_top]

    pool = np.zeros((q_count, n_docs), dtype=bool)
    rows = np.arange(q_count)[:, None]
    pool[rows, top_n] = True
    pool[rows, top_2] = True

    fused = np.where(pool, np.maximum(zn, z2), -1e9)
    return fused[0] if was_1d else fused


def rrf_fuse(score_lists: Sequence[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion over one or more `(N,)` or `(Q, N)` score arrays."""
    if not score_lists:
        raise ValueError("score_lists must not be empty.")
    first = np.asarray(score_lists[0], dtype=np.float64)
    was_1d = first.ndim == 1
    mats = [np.asarray(s, dtype=np.float64)[None, :] if was_1d else np.asarray(s, dtype=np.float64) for s in score_lists]
    q_count, n_items = mats[0].shape
    out = np.zeros((q_count, n_items), dtype=np.float64)
    for mat in mats:
        order = np.argsort(-mat, axis=1, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        rows = np.arange(q_count)[:, None]
        ranks[rows, order] = np.arange(1, n_items + 1, dtype=np.float64)[None, :]
        out += 1.0 / (k + ranks)
    return out[0] if was_1d else out


def tvr_rerank_fuse(score_views: Sequence[np.ndarray], mode: str = "zsum", eps: float = 1e-6) -> np.ndarray:
    """`TVR-Rerank`: fuse multi-view cross-encoder logits (e.g., `[chunk_only, hl_pool_context]`).

    Modes:
        - `"zsum"`: sum of per-query z-normalized logits (default locked winner `zsum(c, HL-Pool)`).
        - `"zmax"`: max of per-query z-normalized logits.
        - `"rrf"`: reciprocal rank fusion (`k=60`).
        - `"first"`: raw first view baseline (`chunk_only`).
    """
    if not score_views:
        raise ValueError("score_views must not be empty.")
    if mode == "first":
        return np.asarray(score_views[0], dtype=np.float64)
    if mode == "rrf":
        return rrf_fuse(score_views, k=60)
    zn = [z_normalize(np.asarray(v, dtype=np.float64), axis=-1, eps=eps) for v in score_views]
    stacked = np.stack(zn, axis=0)
    if mode == "zsum":
        return stacked.sum(axis=0)
    if mode == "zmax":
        return stacked.max(axis=0)
    raise ValueError(f"Unsupported fusion mode: {mode!r}")


# Legacy benchmark aliases
zmax_full = tvr_score
zmax_sampled = tvr_score_sampled
rerank_fuse = tvr_rerank_fuse
