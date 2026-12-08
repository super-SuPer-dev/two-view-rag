"""Clean HuggingFace dual-view encoder (`naive` + `N2` bounded-context pooling)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .context import build_hl_pool_sequence


class TwoViewEncoder:
    """Encodes queries and documents into both `naive` and `N2` representations.

    Supports Jina-v3 task adapters (`retrieval.query` / `retrieval.passage`) as well as
    standard HuggingFace dense encoders (e.g., `intfloat/multilingual-e5-large`, `BAAI/bge-m3`).
    """

    def __init__(
        self,
        model_name: str = "jinaai/jina-embeddings-v3",
        device: str | None = None,
        local_files_only: bool = False,
        query_instruction: str = "",
        passage_instruction: str = "",
    ):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.q_instr = query_instruction
        self.d_instr = passage_instruction
        self.tok = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, local_files_only=local_files_only
        )
        self.model = (
            AutoModel.from_pretrained(
                model_name, trust_remote_code=True, local_files_only=local_files_only
            )
            .to(self.device)
            .eval()
        )
        self._has_adapter = hasattr(self.model, "_adaptation_map")

    @torch.no_grad()
    def _forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, task: str) -> torch.Tensor:
        kw = {}
        if self._has_adapter:
            adapter_key = "retrieval.query" if task == "query" else "retrieval.passage"
            if adapter_key in self.model._adaptation_map:
                tid = self.model._adaptation_map[adapter_key]
                kw["adapter_mask"] = torch.full(
                    (input_ids.shape[0],), tid, dtype=torch.int32, device=input_ids.device
                )
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **kw)
        return out[0].float()

    def _pad(self, seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def encode_queries(
        self,
        queries: Sequence[str],
        max_length: int = 512,
        batch_size: int = 16,
        return_tokens: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray]]:
        """Encode queries into L2-normalized vectors (and optionally normalized token states)."""
        embs = []
        tok_states: list[np.ndarray] = []
        for i in range(0, len(queries), batch_size):
            batch_q = [self.q_instr + q for q in queries[i : i + batch_size]]
            enc = self.tok(
                batch_q, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            inp = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            h = self._forward(inp, mask, task="query")
            m = mask.unsqueeze(-1).float()
            vec = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0), dim=-1)
            embs.append(vec.cpu().numpy())
            if return_tokens:
                h_norm = F.normalize(h, dim=-1).cpu().numpy()
                lens = mask.sum(dim=1).cpu().tolist()
                for row_idx, length in enumerate(lens):
                    tok_states.append(h_norm[row_idx, :length].astype(np.float32))
        mat = np.concatenate(embs, axis=0) if embs else np.empty((0, 0), dtype=np.float32)
        return (mat, tok_states) if return_tokens else mat

    @torch.no_grad()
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
        """Encode every chunk in both `naive` (chunk-only) and `N2` (bounded-context) views."""
        cls_id = self.tok.cls_token_id
        sep_id = self.tok.sep_token_id
        instr_ids = self.tok(self.d_instr, add_special_tokens=False)["input_ids"] if self.d_instr else []

        naive_texts: list[str] = []
        n2_seqs: list[list[int]] = []
        n2_spans: list[tuple[int, int]] = []

        for doc_text, spans in zip(docs, chunk_char_spans_per_doc):
            doc_enc = self.tok(doc_text, add_special_tokens=False, return_offsets_mapping=True)
            doc_ids = doc_enc["input_ids"]
            offsets = doc_enc["offset_mapping"]
            for cs, ce in spans:
                naive_texts.append(doc_text[cs:ce])
                tok_indices = [idx for idx, (a, b) in enumerate(offsets) if b > cs and a < ce]
                if not tok_indices:
                    ts, te = 0, min(1, len(doc_ids))
                else:
                    ts, te = tok_indices[0], tok_indices[-1] + 1
                seq, ps, pe = build_hl_pool_sequence(
                    doc_token_ids=doc_ids,
                    chunk_start=ts,
                    chunk_end=te,
                    cls_id=cls_id,
                    sep_id=sep_id,
                    instr_ids=instr_ids,
                    head_tokens=head_tokens,
                    margin_tokens=margin_tokens,
                    max_length=max_length,
                )
                n2_seqs.append(seq)
                n2_spans.append((ps, pe))

        # 1) Encode Naive view
        naive_vecs = []
        naive_toks: list[np.ndarray] = []
        for i in range(0, len(naive_texts), batch_size):
            batch_t = [self.d_instr + t for t in naive_texts[i : i + batch_size]]
            enc = self.tok(batch_t, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            inp = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            h = self._forward(inp, mask, task="passage")
            m = mask.unsqueeze(-1).float()
            vec = F.normalize((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0), dim=-1)
            naive_vecs.append(vec.cpu().numpy())
            if return_tokens:
                h_norm = F.normalize(h, dim=-1).cpu().numpy()
                lens = mask.sum(dim=1).cpu().tolist()
                for row_idx, length in enumerate(lens):
                    naive_toks.append(h_norm[row_idx, :length].astype(np.float32))

        # 2) Encode N2 view (mean-pooling ONLY the chunk's own token span `[ps:pe]`)
        n2_vecs = []
        n2_toks: list[np.ndarray] = []
        for i in range(0, len(n2_seqs), batch_size):
            bt_seqs = n2_seqs[i : i + batch_size]
            bt_spans = n2_spans[i : i + batch_size]
            inp, mask = self._pad(bt_seqs)
            h = self._forward(inp, mask, task="passage")
            cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(dim=1)], dim=1)
            rows = torch.arange(len(bt_seqs), device=h.device)
            s_t = torch.tensor([s for s, _ in bt_spans], device=h.device)
            e_t = torch.tensor([e for _, e in bt_spans], device=h.device)
            vec = F.normalize((cs[rows, e_t] - cs[rows, s_t]) / (e_t - s_t).unsqueeze(-1), dim=-1)
            n2_vecs.append(vec.cpu().numpy())
            if return_tokens:
                h_norm = F.normalize(h, dim=-1).cpu().numpy()
                for row_idx, (ps, pe) in enumerate(bt_spans):
                    n2_toks.append(h_norm[row_idx, ps:pe].astype(np.float32))

        hl_pool_arr = np.concatenate(n2_vecs, axis=0)
        out = {
            "naive_embs": np.concatenate(naive_vecs, axis=0),
            "hl_pool_embs": hl_pool_arr,
            "n2_embs": hl_pool_arr,
        }
        if return_tokens:
            out["naive_tokens"] = naive_toks
            out["hl_pool_tokens"] = n2_toks
            out["n2_tokens"] = n2_toks
        return out
