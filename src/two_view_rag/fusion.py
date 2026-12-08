"""Combine the scores of the two views.

* Retrieval (`TVR`): z-normalise the `naive` and `HL-Pool` scores of each query, keep the larger one.
* Reranking (`TVR-Rerank`): z-normalise the cross-encoder logits of each view, then sum (or max / RRF).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ._arrays import as_query_matrix, top_k_indices

RRF_K = 60  # standard Reciprocal Rank Fusion constant (Cormack et al., 2009)


def z_normalize(scores: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    """Standardise scores along `axis` (population std, clamped at `eps`)."""
    arr = np.asarray(scores, dtype=np.float64)
    mean = arr.mean(axis=axis, keepdims=True)
    std = np.maximum(arr.std(axis=axis, keepdims=True), eps)
    return (arr - mean) / std


def tvr_score(scores_naive: np.ndarray, scores_hl_pool: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """`TVR` (Two-View Retrieval): per-query `max(z(naive), z(HL-Pool))` over the whole corpus."""
    z_naive = z_normalize(scores_naive, axis=-1, eps=eps)
    z_hl_pool = z_normalize(scores_hl_pool, axis=-1, eps=eps)
    return np.maximum(z_naive, z_hl_pool)


def tvr_score_sampled(
    scores_naive: np.ndarray,
    scores_hl_pool: np.ndarray,
    sample_k: int = 1000,
    pool_n: int = 100,
    seed: int = 0,
    eps: float = 1e-9,
) -> np.ndarray:
    """`TVR` for large corpora, where z-scores over every chunk are too expensive.

    1. Estimate each query's mean / std from a fixed random sample of `sample_k` chunks.
    2. Score only the union of the top-`pool_n` chunks of each view with `max(z_naive, z_hl_pool)`;
       every other chunk gets `-1e9`.
    """
    naive, was_1d = as_query_matrix(scores_naive)
    hl_pool, _ = as_query_matrix(scores_hl_pool)
    if naive.shape != hl_pool.shape:
        raise ValueError(f"Shape mismatch: {naive.shape} vs {hl_pool.shape}")

    n_queries, n_chunks = naive.shape
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_chunks, size=min(sample_k, n_chunks), replace=False)

    def z_from_sample(mat: np.ndarray) -> np.ndarray:
        sampled = mat[:, sample]
        mean = sampled.mean(axis=1, keepdims=True)
        std = np.maximum(sampled.std(axis=1, keepdims=True), eps)
        return (mat - mean) / std

    in_pool = np.zeros((n_queries, n_chunks), dtype=bool)
    rows = np.arange(n_queries)[:, None]
    in_pool[rows, top_k_indices(naive, pool_n)] = True
    in_pool[rows, top_k_indices(hl_pool, pool_n)] = True

    fused = np.where(in_pool, np.maximum(z_from_sample(naive), z_from_sample(hl_pool)), -1e9)
    return fused[0] if was_1d else fused


def rrf_fuse(score_lists: Sequence[np.ndarray], k: int = RRF_K) -> np.ndarray:
    """Reciprocal Rank Fusion: `sum over lists of 1 / (k + rank)`, ranks starting at 1."""
    if not score_lists:
        raise ValueError("score_lists must not be empty.")
    _, was_1d = as_query_matrix(score_lists[0])
    matrices = [as_query_matrix(s)[0] for s in score_lists]

    n_queries, n_items = matrices[0].shape
    rows = np.arange(n_queries)[:, None]
    fused = np.zeros((n_queries, n_items), dtype=np.float64)
    for mat in matrices:
        order = np.argsort(-mat, axis=1, kind="stable")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[rows, order] = np.arange(1, n_items + 1, dtype=np.float64)[None, :]
        fused += 1.0 / (k + ranks)
    return fused[0] if was_1d else fused


def tvr_rerank_fuse(score_views: Sequence[np.ndarray], mode: str = "zsum", eps: float = 1e-6) -> np.ndarray:
    """`TVR-Rerank`: fuse cross-encoder logits of several views, e.g. `[chunk_only, hl_pool_text]`.

    Modes:
        `"zsum"`  sum of per-query z-normalised logits (the locked winner, `zsum(c, HL-Pool)`)
        `"zmax"`  max of per-query z-normalised logits
        `"rrf"`   Reciprocal Rank Fusion (`k=60`)
        `"first"` the first view unchanged (chunk-only baseline)
    """
    if not score_views:
        raise ValueError("score_views must not be empty.")
    if mode == "first":
        return np.asarray(score_views[0], dtype=np.float64)
    if mode == "rrf":
        return rrf_fuse(score_views, k=RRF_K)

    z_views = np.stack([z_normalize(view, axis=-1, eps=eps) for view in score_views], axis=0)
    if mode == "zsum":
        return z_views.sum(axis=0)
    if mode == "zmax":
        return z_views.max(axis=0)
    raise ValueError(f"Unsupported fusion mode: {mode!r}")


# Legacy names from the original lab report (`zmax` = `TVR`), kept for backward compatibility.
zmax_full = tvr_score
zmax_sampled = tvr_score_sampled
rerank_fuse = tvr_rerank_fuse
