"""High-level `TwoViewRetriever` API and boundary-aware document chunking helpers."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

import numpy as np

from .context import build_hl_rerank_text
from .fusion import tvr_score, tvr_score_sampled


@dataclass(frozen=True)
class SearchResult:
    """Single ranked hit returned by `TwoViewRetriever.search`."""

    doc_id: int
    chunk_id: int
    score: float
    text: str
    hl_text: str


def chunk_by_paragraphs(text: str, min_chars: int = 40) -> list[tuple[int, int]]:
    """Split text on blank lines into `(char_start, char_end)` spans, merging tiny fragments."""
    if not text or not text.strip():
        return []
    raw_spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\n\s*\n", text):
        seg = text[pos : m.start()]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg) - len(seg.rstrip())
            raw_spans.append((pos + lead, m.start() - trail))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        seg = text[pos:]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        raw_spans.append((pos + lead, len(text) - trail))

    if not raw_spans:
        return [(0, len(text))]

    merged: list[tuple[int, int]] = []
    cur_s, cur_e = raw_spans[0]
    for nxt_s, nxt_e in raw_spans[1:]:
        if (cur_e - cur_s) < min_chars:
            cur_e = nxt_e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = nxt_s, nxt_e
    if (cur_e - cur_s) < min_chars and merged:
        prev_s, _ = merged[-1]
        merged[-1] = (prev_s, cur_e)
    else:
        merged.append((cur_s, cur_e))
    return merged


def chunk_document(text: str, max_chars: int = 500, overlap_chars: int = 0) -> list[tuple[int, int]]:
    """Split a document into clean `(char_start, char_end)` spans preferring natural boundaries."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError(f"overlap_chars must satisfy 0 <= overlap_chars < max_chars.")
    if not text or not text.strip():
        return []

    n = len(text)
    if n <= max_chars:
        lead = n - len(text.lstrip())
        trail = n - len(text.rstrip())
        return [(lead, n - trail)]

    spans: list[tuple[int, int]] = []
    start = 0
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        hard_end = min(n, start + max_chars)
        if hard_end < n:
            window = text[start:hard_end]
            split_at = -1
            for sep in ("\n\n", ". ", "\n", " "):
                pos = window.rfind(sep)
                if pos >= max_chars // 3:
                    split_at = pos + (1 if sep == ". " else 0)
                    break
            end = start + split_at if split_at > 0 else hard_end
        else:
            end = hard_end

        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))

        if hard_end >= n:
            break
        next_start = max(start + 1, end - overlap_chars)
        start = next_start
    return spans


class TwoViewRetriever:
    """High-level 4-line interface for indexing and searching documents with `HL-Pool` + `TVR`."""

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
        self._encoder = encoder

        self._naive_embs: np.ndarray | None = None
        self._hl_embs: np.ndarray | None = None
        self._records: list[tuple[int, int, str, str]] = []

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
        spans_per_doc: Sequence[Sequence[tuple[int, int]]] | None = None,
        chunk_chars: int = 500,
        overlap_chars: int = 0,
        head_chars: int = 512,
        margin_chars: int = 160,
        batch_size: int = 8,
    ) -> TwoViewRetriever:
        """Chunk documents (if spans are not supplied) and build `naive` + `HL-Pool` indexes."""
        if spans_per_doc is None:
            resolved_spans: list[list[tuple[int, int]]] = [
                chunk_document(d, max_chars=chunk_chars, overlap_chars=overlap_chars) or ([(0, len(d))] if d else [])
                for d in docs
            ]
        else:
            if len(spans_per_doc) != len(docs):
                raise ValueError("spans_per_doc length must match docs length.")
            resolved_spans = [list(s) for s in spans_per_doc]

        enc = self._get_encoder()
        encoded = enc.encode_corpus_two_views(
            docs=docs,
            chunk_char_spans_per_doc=resolved_spans,
            head_tokens=self.head_tokens,
            margin_tokens=self.margin_tokens,
            batch_size=batch_size,
        )
        self._naive_embs = encoded["naive_embs"]
        self._hl_embs = encoded["hl_pool_embs"]
        self._records = []
        for doc_id, (doc_text, spans) in enumerate(zip(docs, resolved_spans)):
            for chunk_id, (cs, ce) in enumerate(spans):
                hl_txt = build_hl_rerank_text(
                    doc_text, cs, ce, head_chars=head_chars, margin_chars=margin_chars
                )
                self._records.append((doc_id, chunk_id, doc_text[cs:ce], hl_txt))
        return self

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "tvr",
        sample_k: int | None = None,
        pool_n: int = 100,
    ) -> list[SearchResult]:
        """Search indexed chunks using `'tvr'` (default `z-max`), `'naive'`, or `'hl_pool'`."""
        if self._naive_embs is None or self._hl_embs is None or not self._records:
            raise RuntimeError("Index is empty. Call `.index(docs)` before `.search(query)`.")

        q_emb = self._get_encoder().encode_queries([query])[0]
        s_naive = self._naive_embs @ q_emb
        s_hl = self._hl_embs @ q_emb

        if mode == "naive":
            scores = s_naive
        elif mode == "hl_pool":
            scores = s_hl
        elif mode == "tvr":
            if sample_k is not None and len(self._records) > sample_k:
                scores = tvr_score_sampled(s_naive, s_hl, sample_k=sample_k, pool_n=pool_n)
            else:
                scores = tvr_score(s_naive, s_hl)
        else:
            raise ValueError(f"Unsupported search mode: {mode!r}. Use 'tvr', 'naive', or 'hl_pool'.")

        k_eff = min(top_k, len(self._records))
        top_idx = np.argsort(-scores, kind="stable")[:k_eff]
        return [
            SearchResult(
                doc_id=self._records[i][0],
                chunk_id=self._records[i][1],
                score=float(scores[i]),
                text=self._records[i][2],
                hl_text=self._records[i][3],
            )
            for i in top_idx
        ]
