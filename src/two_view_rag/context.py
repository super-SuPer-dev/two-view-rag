"""Bounded-context (N2) sequence and text builders for Two-View RAG."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ChunkSpan:
    """Identifies a chunk inside its source document in token and/or char coordinates."""

    doc_id: str | int
    chunk_id: int
    token_start: int
    token_end: int
    char_start: int | None = None
    char_end: int | None = None


def build_hl_pool_sequence(
    doc_token_ids: Sequence[int],
    chunk_start: int,
    chunk_end: int,
    cls_id: int | None,
    sep_id: int | None,
    instr_ids: Sequence[int] = (),
    head_tokens: int = 128,
    margin_tokens: int = 32,
    max_length: int = 8192,
) -> tuple[list[int], int, int]:
    """Build the Head-Local Contextual Pooling (`HL-Pool`) sequence and chunk-only pooling span.

    Input format when left margin does not overlap the document head (`a > head_tokens`):
        [CLS] + instr + doc[:head_tokens] + [SEP] + doc[a:b] + [SEP]
    where `a = max(0, chunk_start - margin_tokens)` and `b = min(len(doc), chunk_end + margin_tokens)`.
    When `a <= head_tokens`, uses one contiguous slice `doc[0:b]` to avoid duplicating the head.

    Mean pooling is restricted to `[pool_start : pool_end]` (only the chunk's own tokens),
    preventing head tokens from diluting self-contained chunks.
    """
    n_doc = len(doc_token_ids)
    if not (0 <= chunk_start < chunk_end <= n_doc):
        raise ValueError(f"Invalid token span ({chunk_start}, {chunk_end}) for doc length {n_doc}.")

    prefix: list[int] = ([] if cls_id is None else [cls_id]) + list(instr_ids)
    pre_len = len(prefix)

    a = max(0, chunk_start - margin_tokens)
    b = min(n_doc, chunk_end + margin_tokens)

    if a <= head_tokens or head_tokens <= 0:
        body = list(doc_token_ids[0:b])
        pool_start = pre_len + chunk_start
        pool_end = pre_len + chunk_end
    else:
        sep_slice = [sep_id] if sep_id is not None else []
        body = list(doc_token_ids[0:head_tokens]) + sep_slice + list(doc_token_ids[a:b])
        offset = pre_len + head_tokens + len(sep_slice)
        pool_start = offset + (chunk_start - a)
        pool_end = offset + (chunk_end - a)

    suffix = [sep_id] if sep_id is not None else []
    seq = prefix + body + suffix

    if len(seq) > max_length:
        keep = max_length - len(suffix)
        seq = seq[:keep] + suffix
        pool_start = min(pool_start, max(0, keep - 1))
        pool_end = min(pool_end, keep)

    pool_end = max(pool_end, pool_start + 1)
    return seq, pool_start, pool_end


def build_hl_rerank_text(
    doc_text: str,
    char_start: int,
    char_end: int,
    head_chars: int = 512,
    margin_chars: int = 160,
    separator: str = "\n...\n",
) -> str:
    """Build `HL-Pool` passage text (`head + margin ± chunk`) for cross-encoders or LLMs.

    Cleanly merges when the left neighbor margin reaches or overlaps the document head.
    """
    n_chars = len(doc_text)
    if not (0 <= char_start <= char_end <= n_chars):
        raise ValueError(f"Invalid char span ({char_start}, {char_end}) for doc length {n_chars}.")

    a = max(0, char_start - margin_chars)
    b = min(n_chars, char_end + margin_chars)
    if a <= head_chars or head_chars <= 0:
        return doc_text[0:b]
    return doc_text[0:head_chars] + separator + doc_text[a:b]


# Legacy benchmark aliases
build_n2_sequence = build_hl_pool_sequence
build_n2_rerank_text = build_hl_rerank_text
