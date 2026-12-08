"""Build the bounded context of `HL-Pool` (document head + the chunk with a small margin).

Two forms of the same idea:
* `build_hl_pool_sequence` works on token ids, for the bi-encoder (pool only the chunk's own tokens).
* `build_hl_rerank_text` works on characters, for cross-encoders or LLM prompts.

In both, when the left margin already reaches into the document head, one contiguous slice
from the start of the document is used, so no text appears twice.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ChunkSpan:
    """Where a chunk sits inside its source document, in token and/or character coordinates."""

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
    """Build the `HL-Pool` input sequence and the span to mean-pool over.

    With `left = chunk_start - margin_tokens` and `right = chunk_end + margin_tokens` (clipped to the doc):

        left >  head_tokens:  [CLS] + instr + doc[:head_tokens] + [SEP] + doc[left:right] + [SEP]
        left <= head_tokens:  [CLS] + instr + doc[:right] + [SEP]          (head and window overlap)

    Returns `(sequence, pool_start, pool_end)`. `sequence[pool_start:pool_end]` is exactly the chunk's
    own tokens, so the head and margins shape the token states without diluting the pooled vector.
    """
    n_doc = len(doc_token_ids)
    if not (0 <= chunk_start < chunk_end <= n_doc):
        raise ValueError(f"Invalid token span ({chunk_start}, {chunk_end}) for doc length {n_doc}.")

    prefix: list[int] = ([] if cls_id is None else [cls_id]) + list(instr_ids)
    sep: list[int] = [] if sep_id is None else [sep_id]

    left = max(0, chunk_start - margin_tokens)
    right = min(n_doc, chunk_end + margin_tokens)

    if left <= head_tokens or head_tokens <= 0:
        body = list(doc_token_ids[0:right])
        body_offset = len(prefix)  # chunk token i sits at body_offset + i
        pool_start = body_offset + chunk_start
        pool_end = body_offset + chunk_end
    else:
        body = list(doc_token_ids[0:head_tokens]) + sep + list(doc_token_ids[left:right])
        window_offset = len(prefix) + head_tokens + len(sep)  # doc token `left` sits here
        pool_start = window_offset + (chunk_start - left)
        pool_end = window_offset + (chunk_end - left)

    seq = prefix + body + sep

    if len(seq) > max_length:
        keep = max_length - len(sep)
        seq = seq[:keep] + sep
        pool_start = min(pool_start, max(0, keep - 1))
        pool_end = min(pool_end, keep)

    pool_end = max(pool_end, pool_start + 1)  # never pool an empty span
    return seq, pool_start, pool_end


def build_hl_rerank_text(
    doc_text: str,
    char_start: int,
    char_end: int,
    head_chars: int = 512,
    margin_chars: int = 160,
    separator: str = "\n...\n",
) -> str:
    """Build the `HL-Pool` passage text (`head + separator + chunk ± margin`) for a cross-encoder or LLM."""
    n_chars = len(doc_text)
    if not (0 <= char_start <= char_end <= n_chars):
        raise ValueError(f"Invalid char span ({char_start}, {char_end}) for doc length {n_chars}.")

    left = max(0, char_start - margin_chars)
    right = min(n_chars, char_end + margin_chars)
    if left <= head_chars or head_chars <= 0:
        return doc_text[0:right]
    return doc_text[0:head_chars] + separator + doc_text[left:right]


# Legacy names (`N2` was the working name of `HL-Pool`), kept for backward compatibility.
build_n2_sequence = build_hl_pool_sequence
build_n2_rerank_text = build_hl_rerank_text
