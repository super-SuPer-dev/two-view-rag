"""Stage-2 token-level scoring for `TVR-Gate` (sparse MaxSim in the style of *Beyond the Final Embedding*)."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ._arrays import top_k_indices


def sparse_maxsim_score(
    q_tokens: np.ndarray,
    cand_tokens_list: Sequence[np.ndarray],
    k: int = 64,
    use_floor: bool = True,
) -> np.ndarray:
    """Score `M` candidate chunks against the query's token vectors.

    For each query token, keep its `k` best-matching tokens across *all* candidates. A candidate
    earns, per query token, the largest amount by which one of its kept tokens beats that query
    token's floor (the weakest of the `k` similarities, clamped at 0). Scores are averaged over
    query tokens, and the mean floor is added back.

    Returns an array of `M` scores (higher is better).
    """
    q = np.asarray(q_tokens, dtype=np.float32)
    n_candidates = len(cand_tokens_list)
    if n_candidates == 0:
        return np.empty(0, dtype=np.float32)

    candidate_tokens = [np.asarray(tokens, dtype=np.float32) for tokens in cand_tokens_list]
    all_tokens = np.concatenate(candidate_tokens, axis=0)
    owner = np.concatenate([np.full(t.shape[0], i, dtype=np.int64) for i, t in enumerate(candidate_tokens)])

    sim = q @ all_tokens.T  # [n_query_tokens, n_candidate_tokens]
    best = top_k_indices(sim, k)
    rows = np.arange(q.shape[0])[:, None]
    best_sim = sim[rows, best]

    if use_floor:
        floors = np.maximum(best_sim.min(axis=1), 0.0)
    else:
        floors = np.zeros(q.shape[0], dtype=np.float32)
    excess = np.maximum(best_sim - floors[:, None], 0.0)

    per_query_token = np.zeros((q.shape[0], n_candidates), dtype=np.float32)
    best_owner = owner[best]
    for qi in range(q.shape[0]):
        np.maximum.at(per_query_token[qi], best_owner[qi], excess[qi])
    return float(floors.mean()) + per_query_token.sum(axis=0) / float(q.shape[0])
