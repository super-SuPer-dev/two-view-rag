"""High-level `TwoViewRetriever` API and simple boundary-aware chunkers."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .context import build_hl_rerank_text
from .fusion import tvr_score, tvr_score_sampled

Span = tuple[int, int]  # (char_start, char_end)

SEARCH_MODES = ("tvr", "naive", "hl_pool")


@dataclass(frozen=True)
class SearchResult:
    """One ranked hit returned by `TwoViewRetriever.search`."""

    doc_id: int
    chunk_id: int
    score: float
    text: str     # the chunk itself
    hl_text: str  # head + chunk ± margin, ready for a cross-encoder or an LLM prompt


# ---------------------------------------------------------------------- chunking


def _strip_span(text: str, start: int, end: int) -> Span:
    """Shrink `[start, end)` so it neither starts nor ends with whitespace."""
    segment = text[start:end]
    leading = len(segment) - len(segment.lstrip())
    trailing = len(segment) - len(segment.rstrip())
    return start + leading, end - trailing


def chunk_by_paragraphs(text: str, min_chars: int = 40) -> list[Span]:
    """Split on blank lines into `(char_start, char_end)` spans; fragments under `min_chars` join a neighbour."""
    if not text or not text.strip():
        return []

    paragraphs: list[Span] = []
    pos = 0
    for blank_line in re.finditer(r"\n\s*\n", text):
        if text[pos : blank_line.start()].strip():
            paragraphs.append(_strip_span(text, pos, blank_line.start()))
        pos = blank_line.end()
    if text[pos:].strip():
        paragraphs.append(_strip_span(text, pos, len(text)))

    if not paragraphs:
        return [(0, len(text))]

    # A short paragraph is merged forward into the next one; a short last paragraph merges backward.
    merged: list[Span] = []
    cur_start, cur_end = paragraphs[0]
    for next_start, next_end in paragraphs[1:]:
        if (cur_end - cur_start) < min_chars:
            cur_end = next_end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = next_start, next_end
    if (cur_end - cur_start) < min_chars and merged:
        merged[-1] = (merged[-1][0], cur_end)
    else:
        merged.append((cur_start, cur_end))
    return merged


def chunk_document(text: str, max_chars: int = 500, overlap_chars: int = 0) -> list[Span]:
    """Split into spans of at most `max_chars`, cutting at the latest natural boundary.

    Boundaries are tried in order: blank line, sentence end (`". "`), newline, space. A boundary is
    used only if it lies in the last two thirds of the window; otherwise the window is cut hard.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
    if not text or not text.strip():
        return []

    n = len(text)
    if n <= max_chars:
        return [_strip_span(text, 0, n)]

    spans: list[Span] = []
    start = 0
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        hard_end = min(n, start + max_chars)
        end = hard_end if hard_end == n else start + _best_cut(text[start:hard_end], max_chars)
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))

        if hard_end >= n:
            break
        start = max(start + 1, end - overlap_chars)
    return spans


def _best_cut(window: str, max_chars: int) -> int:
    """Offset inside `window` where a chunk should end (`len(window)` if no good boundary)."""
    for separator in ("\n\n", ". ", "\n", " "):
        pos = window.rfind(separator)
        if pos >= max_chars // 3:
            cut = pos + (1 if separator == ". " else 0)  # keep the full stop with its sentence
            if cut > 0:
                return cut
            break
    return len(window)


# ---------------------------------------------------------------------- retriever


@dataclass(frozen=True)
class _IndexedChunk:
    doc_id: int
    chunk_id: int
    text: str
    hl_text: str


class TwoViewRetriever:
    """Index documents and search them with `HL-Pool` + `TVR` in a few lines.

        retriever = TwoViewRetriever("jinaai/jina-embeddings-v3").index(docs)
        hits = retriever.search("question", top_k=3)
    """

    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v3",
        head_tokens: int = 128,
        margin_tokens: int = 32,
        local_files_only: bool = False,
        query_instruction: str = "",
        passage_instruction: str = "",
        encoder: Any | None = None,
    ):
        self.model_name = model_name
        self.head_tokens = head_tokens
        self.margin_tokens = margin_tokens
        self.local_files_only = local_files_only
        self.query_instruction = query_instruction
        self.passage_instruction = passage_instruction
        self._encoder = encoder  # any object with `encode_corpus_two_views` + `encode_queries`

        self._naive_embs: np.ndarray | None = None
        self._hl_embs: np.ndarray | None = None
        self._chunks: list[_IndexedChunk] = []

    def _get_encoder(self) -> Any:
        if self._encoder is None:
            from .encoder import TwoViewEncoder

            self._encoder = TwoViewEncoder(
                model_name=self.model_name,
                local_files_only=self.local_files_only,
                query_instruction=self.query_instruction,
                passage_instruction=self.passage_instruction,
            )
        return self._encoder

    def index(
        self,
        docs: Sequence[str],
        spans_per_doc: Sequence[Sequence[Span]] | None = None,
        chunk_chars: int = 500,
        overlap_chars: int = 0,
        head_chars: int = 512,
        margin_chars: int = 160,
        batch_size: int = 8,
    ) -> TwoViewRetriever:
        """Chunk the documents (unless `spans_per_doc` is given) and build both vector indexes.

        `head_chars` / `margin_chars` only shape `SearchResult.hl_text`; the vectors use
        `head_tokens` / `margin_tokens` from the constructor.
        """
        if spans_per_doc is None:
            spans_per_doc = [
                chunk_document(d, max_chars=chunk_chars, overlap_chars=overlap_chars) or ([(0, len(d))] if d else [])
                for d in docs
            ]
        elif len(spans_per_doc) != len(docs):
            raise ValueError("spans_per_doc length must match docs length.")
        spans_per_doc = [list(spans) for spans in spans_per_doc]

        encoded = self._get_encoder().encode_corpus_two_views(
            docs=docs,
            chunk_char_spans_per_doc=spans_per_doc,
            head_tokens=self.head_tokens,
            margin_tokens=self.margin_tokens,
            batch_size=batch_size,
        )
        self._naive_embs = encoded["naive_embs"]
        self._hl_embs = encoded["hl_pool_embs"]
        self._chunks = [
            _IndexedChunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                text=doc_text[start:end],
                hl_text=build_hl_rerank_text(doc_text, start, end, head_chars=head_chars, margin_chars=margin_chars),
            )
            for doc_id, (doc_text, spans) in enumerate(zip(docs, spans_per_doc))
            for chunk_id, (start, end) in enumerate(spans)
        ]
        return self

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "tvr",
        sample_k: int | None = None,
        pool_n: int = 100,
    ) -> list[SearchResult]:
        """Return the `top_k` chunks for `query`.

        `mode`: `"tvr"` (default, z-max of both views), `"naive"` or `"hl_pool"` (one view only).
        With `sample_k`, `"tvr"` uses the sampled z-statistics of `tvr_score_sampled` once the
        index holds more than `sample_k` chunks.
        """
        if self._naive_embs is None or self._hl_embs is None or not self._chunks:
            raise RuntimeError("Index is empty. Call `.index(docs)` before `.search(query)`.")
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unsupported search mode: {mode!r}. Use 'tvr', 'naive', or 'hl_pool'.")

        q_emb = self._get_encoder().encode_queries([query])[0]
        scores = self._score(self._naive_embs @ q_emb, self._hl_embs @ q_emb, mode, sample_k, pool_n)

        best = np.argsort(-scores, kind="stable")[: min(top_k, len(self._chunks))]
        return [
            SearchResult(
                doc_id=self._chunks[i].doc_id,
                chunk_id=self._chunks[i].chunk_id,
                score=float(scores[i]),
                text=self._chunks[i].text,
                hl_text=self._chunks[i].hl_text,
            )
            for i in best
        ]

    def _score(
        self,
        s_naive: np.ndarray,
        s_hl: np.ndarray,
        mode: str,
        sample_k: int | None,
        pool_n: int,
    ) -> np.ndarray:
        if mode == "naive":
            return s_naive
        if mode == "hl_pool":
            return s_hl
        if sample_k is not None and len(self._chunks) > sample_k:
            return tvr_score_sampled(s_naive, s_hl, sample_k=sample_k, pool_n=pool_n)
        return tvr_score(s_naive, s_hl)
