"""Encode chunks in two views with one Hugging Face model.

* `naive`:   the chunk text alone, mean-pooled.
* `HL-Pool`: the chunk inside its bounded context (see `context.build_hl_pool_sequence`),
             mean-pooled over the chunk's own tokens only.

`torch` and `transformers` are imported when an encoder is created, so `import two_view_rag`
stays light for code that only needs the NumPy scoring functions.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import numpy as np

from .context import build_hl_pool_sequence

if TYPE_CHECKING:
    import torch

# Jina-v3 LoRA adapters chosen for each side of retrieval.
_JINA_ADAPTERS = {"query": "retrieval.query", "passage": "retrieval.passage"}


def _masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of the token states where `mask == 1`, one vector per row."""
    weights = mask.unsqueeze(-1).float()
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


def _span_mean(hidden: torch.Tensor, spans: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Mean of `hidden[row, start:end]` for each row's `(start, end)`, via a prefix sum."""
    import torch

    prefix = torch.cat([torch.zeros_like(hidden[:, :1]), hidden.cumsum(dim=1)], dim=1)
    rows = torch.arange(len(spans), device=hidden.device)
    starts = torch.tensor([s for s, _ in spans], device=hidden.device)
    ends = torch.tensor([e for _, e in spans], device=hidden.device)
    return (prefix[rows, ends] - prefix[rows, starts]) / (ends - starts).unsqueeze(-1)


def _normalized_token_rows(hidden: torch.Tensor, spans: Sequence[tuple[int, int]]) -> list[np.ndarray]:
    """L2-normalised token states `hidden[row, start:end]` as one float32 array per row."""
    import torch.nn.functional as F

    states = F.normalize(hidden, dim=-1).cpu().numpy()
    return [states[row, start:end].astype(np.float32) for row, (start, end) in enumerate(spans)]


def _char_span_to_token_span(offsets: Sequence[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    """First and one-past-last token whose characters overlap `[char_start, char_end)`."""
    overlapping = [i for i, (a, b) in enumerate(offsets) if b > char_start and a < char_end]
    if not overlapping:
        return 0, 1
    return overlapping[0], overlapping[-1] + 1


class TwoViewEncoder:
    """Encode queries, and chunks in both `naive` and `HL-Pool` views.

    Works with Jina-v3 (its `retrieval.query` / `retrieval.passage` adapters are selected
    automatically) and with standard mean-pooling encoders such as
    `intfloat/multilingual-e5-large`.
    """

    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v3",
        device: str | None = None,
        local_files_only: bool = False,
        query_instruction: str = "",
        passage_instruction: str = "",
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.q_instr = query_instruction
        self.d_instr = passage_instruction
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_name, trust_remote_code=True, local_files_only=local_files_only)
        self.model = model.to(self.device).eval()
        self._has_adapter = hasattr(self.model, "_adaptation_map")

    @property
    def _pad_id(self) -> int:
        return self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

    # ------------------------------------------------------------------ model calls

    def _forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, task: str) -> torch.Tensor:
        """Last hidden states `[batch, seq, dim]` as float32. `task` is `"query"` or `"passage"`."""
        torch = self._torch
        extra = {}
        adapter = _JINA_ADAPTERS["query" if task == "query" else "passage"]
        if self._has_adapter and adapter in self.model._adaptation_map:
            adapter_id = self.model._adaptation_map[adapter]
            extra["adapter_mask"] = torch.full(
                (input_ids.shape[0],), adapter_id, dtype=torch.int32, device=input_ids.device
            )
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, **extra)
        return out[0].float()

    def _pad(self, seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-pad token id lists into `(input_ids, attention_mask)` on the model device."""
        torch = self._torch
        max_len = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_len), self._pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    def _encode_texts(
        self,
        texts: Sequence[str],
        task: str,
        max_length: int,
        batch_size: int,
        return_tokens: bool,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Plain encoding: tokenize each text, mean-pool all its tokens, L2-normalise."""
        F = self._torch.nn.functional
        vectors, token_states = [], []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(
                list(texts[i : i + batch_size]),
                padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            )
            ids, mask = enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)
            hidden = self._forward(ids, mask, task=task)
            vectors.append(F.normalize(_masked_mean(hidden, mask), dim=-1).cpu().numpy())
            if return_tokens:
                lengths = mask.sum(dim=1).cpu().tolist()
                token_states += _normalized_token_rows(hidden, [(0, n) for n in lengths])
        return np.concatenate(vectors, axis=0), token_states

    def _encode_hl_sequences(
        self,
        seqs: list[list[int]],
        pool_spans: list[tuple[int, int]],
        batch_size: int,
        return_tokens: bool,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """`HL-Pool` encoding: run the whole context, mean-pool only `pool_spans`, L2-normalise."""
        F = self._torch.nn.functional
        vectors, token_states = [], []
        for i in range(0, len(seqs), batch_size):
            batch_spans = pool_spans[i : i + batch_size]
            ids, mask = self._pad(seqs[i : i + batch_size])
            hidden = self._forward(ids, mask, task="passage")
            vectors.append(F.normalize(_span_mean(hidden, batch_spans), dim=-1).cpu().numpy())
            if return_tokens:
                token_states += _normalized_token_rows(hidden, batch_spans)
        return np.concatenate(vectors, axis=0), token_states

    # ------------------------------------------------------------------ input building

    def _build_hl_inputs(
        self,
        docs: Sequence[str],
        chunk_char_spans_per_doc: Sequence[Sequence[tuple[int, int]]],
        head_tokens: int,
        margin_tokens: int,
        max_length: int,
    ) -> tuple[list[str], list[list[int]], list[tuple[int, int]]]:
        """Return `(chunk_texts, hl_sequences, hl_pool_spans)`, one entry per chunk in corpus order."""
        cls_id, sep_id = self.tok.cls_token_id, self.tok.sep_token_id
        instr_ids = self.tok(self.d_instr, add_special_tokens=False)["input_ids"] if self.d_instr else []

        chunk_texts: list[str] = []
        hl_seqs: list[list[int]] = []
        hl_spans: list[tuple[int, int]] = []
        for doc_text, spans in zip(docs, chunk_char_spans_per_doc):
            doc_enc = self.tok(doc_text, add_special_tokens=False, return_offsets_mapping=True)
            doc_ids, offsets = doc_enc["input_ids"], doc_enc["offset_mapping"]
            for char_start, char_end in spans:
                chunk_texts.append(doc_text[char_start:char_end] or " ")

                if not doc_ids:  # empty document: pool a single pad token
                    seq = ([cls_id] if cls_id is not None else []) + instr_ids + [self._pad_id]
                    seq += [sep_id] if sep_id is not None else []
                    pool_start = (1 if cls_id is not None else 0) + len(instr_ids)
                    hl_seqs.append(seq)
                    hl_spans.append((pool_start, pool_start + 1))
                    continue

                tok_start, tok_end = _char_span_to_token_span(offsets, char_start, char_end)
                seq, pool_start, pool_end = build_hl_pool_sequence(
                    doc_token_ids=doc_ids,
                    chunk_start=tok_start,
                    chunk_end=tok_end,
                    cls_id=cls_id,
                    sep_id=sep_id,
                    instr_ids=instr_ids,
                    head_tokens=head_tokens,
                    margin_tokens=margin_tokens,
                    max_length=max_length,
                )
                hl_seqs.append(seq)
                hl_spans.append((pool_start, pool_end))
        return chunk_texts, hl_seqs, hl_spans

    # ------------------------------------------------------------------ public API

    def encode_queries(
        self,
        queries: Sequence[str],
        max_length: int = 512,
        batch_size: int = 16,
        return_tokens: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
        """Encode queries into L2-normalised vectors (plus per-token states if `return_tokens`)."""
        if not queries:
            empty = np.empty((0, 0), dtype=np.float32)
            return (empty, []) if return_tokens else empty
        texts = [self.q_instr + q for q in queries]
        vectors, token_states = self._encode_texts(texts, "query", max_length, batch_size, return_tokens)
        return (vectors, token_states) if return_tokens else vectors

    def encode_corpus_two_views(
        self,
        docs: Sequence[str],
        chunk_char_spans_per_doc: Sequence[Sequence[tuple[int, int]]],
        head_tokens: int = 128,
        margin_tokens: int = 32,
        max_length: int = 8192,
        batch_size: int = 8,
        return_tokens: bool = False,
    ) -> dict:
        """Encode every chunk in the `naive` and `HL-Pool` views.

        Returns a dict with `naive_embs` and `hl_pool_embs` (`[n_chunks, dim]`, in corpus order),
        plus `naive_tokens` / `hl_pool_tokens` when `return_tokens`. The `n2_*` keys are legacy
        aliases of the `hl_pool_*` ones.
        """
        chunk_texts, hl_seqs, hl_spans = self._build_hl_inputs(
            docs, chunk_char_spans_per_doc, head_tokens, margin_tokens, max_length
        )

        if not chunk_texts:
            empty = np.empty((0, 0), dtype=np.float32)
            naive_vecs, hl_vecs = empty, empty
            naive_toks: list[np.ndarray] = []
            hl_toks: list[np.ndarray] = []
        else:
            naive_vecs, naive_toks = self._encode_texts(
                [self.d_instr + t for t in chunk_texts], "passage", max_length, batch_size, return_tokens
            )
            hl_vecs, hl_toks = self._encode_hl_sequences(hl_seqs, hl_spans, batch_size, return_tokens)

        out = {"naive_embs": naive_vecs, "hl_pool_embs": hl_vecs, "n2_embs": hl_vecs}
        if return_tokens:
            out.update(naive_tokens=naive_toks, hl_pool_tokens=hl_toks, n2_tokens=hl_toks)
        return out
