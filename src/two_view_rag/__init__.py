"""Two Views of a Chunk (`two-view-rag`): Bounded Context (N2) + z-max/z-sum RAG."""
from .autogate import (
    DiskSQ4TokenStore,
    autogate_margin,
    confidence_gate_skip,
    pack_uint4,
    sparse_maxsim_score,
    sq4_dequantize_per_dim,
    sq4_quantize_per_dim,
    unpack_uint4,
)
from .context import ChunkSpan, build_n2_rerank_text, build_n2_sequence
from .encoder import TwoViewEncoder
from .fusion import rerank_fuse, rrf_fuse, z_normalize, zmax_full, zmax_sampled

__all__ = [
    "ChunkSpan",
    "DiskSQ4TokenStore",
    "TwoViewEncoder",
    "autogate_margin",
    "build_n2_rerank_text",
    "build_n2_sequence",
    "confidence_gate_skip",
    "pack_uint4",
    "rerank_fuse",
    "rrf_fuse",
    "sparse_maxsim_score",
    "sq4_dequantize_per_dim",
    "sq4_quantize_per_dim",
    "unpack_uint4",
    "z_normalize",
    "zmax_full",
    "zmax_sampled",
]
