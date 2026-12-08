"""Two-View Retrieval (`two-view-rag`): `HL-Pool` + `TVR` (`z-max`) + `TVR-Rerank` + `TVR-Gate`."""
from .autogate import (
    DiskSQ4TokenStore,
    autogate_margin,
    confidence_gate_skip,
    pack_uint4,
    sparse_maxsim_score,
    sq4_dequantize_per_dim,
    sq4_quantize_per_dim,
    tvr_gate_margin,
    unpack_uint4,
)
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
from .retriever import (
    SearchResult,
    TwoViewRetriever,
    chunk_by_paragraphs,
    chunk_document,
)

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
