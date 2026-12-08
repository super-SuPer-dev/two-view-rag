"""Two-View Retrieval (`two-view-rag`).

Modules, in the order a query flows through them:
    context    build the `HL-Pool` bounded context (head + chunk ± margin)
    encoder    `TwoViewEncoder`: `naive` and `HL-Pool` vectors from one Hugging Face model
    fusion     `TVR` (z-max of both views) and `TVR-Rerank` (z-sum of cross-encoder logits)
    gate       `TVR-Gate` Stage-1 routing
    sq4        4-bit token store on disk for `TVR-Gate` Stage-2
    maxsim     Stage-2 sparse MaxSim scoring
    retriever  `TwoViewRetriever`, the high-level index + search API, and simple chunkers
"""
from .context import (
    ChunkSpan,
    build_hl_pool_sequence,
    build_hl_rerank_text,
    build_n2_rerank_text,
    build_n2_sequence,
)
from .encoder import TwoViewEncoder
from .fusion import (
    rerank_fuse,
    rrf_fuse,
    tvr_rerank_fuse,
    tvr_score,
    tvr_score_sampled,
    z_normalize,
    zmax_full,
    zmax_sampled,
)
from .gate import confidence_gate_skip, tvr_gate_margin
from .maxsim import sparse_maxsim_score
from .retriever import SearchResult, TwoViewRetriever, chunk_by_paragraphs, chunk_document
from .sq4 import DiskSQ4TokenStore, pack_uint4, sq4_dequantize_per_dim, sq4_quantize_per_dim, unpack_uint4

# Legacy name, kept for backward compatibility.
autogate_margin = tvr_gate_margin

__all__ = [
    "ChunkSpan",
    "DiskSQ4TokenStore",
    "SearchResult",
    "TwoViewEncoder",
    "TwoViewRetriever",
    "autogate_margin",
    "build_hl_pool_sequence",
    "build_hl_rerank_text",
    "build_n2_rerank_text",
    "build_n2_sequence",
    "chunk_by_paragraphs",
    "chunk_document",
    "confidence_gate_skip",
    "pack_uint4",
    "rerank_fuse",
    "rrf_fuse",
    "sparse_maxsim_score",
    "sq4_dequantize_per_dim",
    "sq4_quantize_per_dim",
    "tvr_gate_margin",
    "tvr_rerank_fuse",
    "tvr_score",
    "tvr_score_sampled",
    "unpack_uint4",
    "z_normalize",
    "zmax_full",
    "zmax_sampled",
]
