"""`TVR-Gate` routing decisions, computed from Stage-1 scores only (no gold labels, no tuning)."""
from __future__ import annotations

import numpy as np

from ._arrays import as_query_matrix, top_k_indices


def tvr_gate_margin(
    z_naive: np.ndarray,
    z_hl_pool: np.ndarray,
    top_m: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Decide per query whether Stage-2 should match `HL-Pool` tokens or `naive` tokens.

    `margin(q) = mean(z_hl_pool - z_naive)` over the `top_m` Stage-1 candidates
    (ranked by `TVR = max(z_naive, z_hl_pool)`). A positive margin means the context view
    is the stronger signal for this query, so route it to `HL-Tok`.

    Returns `(margins, route_to_hl)`; floats/bools for a single query, arrays for a batch.
    """
    z_n, was_1d = as_query_matrix(z_naive)
    z_hl, _ = as_query_matrix(z_hl_pool)

    candidates = top_k_indices(np.maximum(z_n, z_hl), top_m)
    rows = np.arange(z_n.shape[0])[:, None]
    margins = (z_hl[rows, candidates] - z_n[rows, candidates]).mean(axis=1)
    route_to_hl = margins > 0.0

    if was_1d:
        return float(margins[0]), bool(route_to_hl[0])  # type: ignore[return-value]
    return margins, route_to_hl


def confidence_gate_skip(stage1_scores: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """Return True for queries whose Stage-1 winner is clear (`top1 - top2 >= tau`).

    Those queries can skip Stage-2 entirely.
    """
    scores, was_1d = as_query_matrix(stage1_scores)
    if scores.shape[1] < 2:
        skip = np.ones(scores.shape[0], dtype=bool)
    else:
        rows = np.arange(scores.shape[0])[:, None]
        best_two = np.sort(scores[rows, top_k_indices(scores, 2)], axis=1)[:, ::-1]
        skip = (best_two[:, 0] - best_two[:, 1]) >= tau
    return bool(skip[0]) if was_1d else skip  # type: ignore[return-value]
