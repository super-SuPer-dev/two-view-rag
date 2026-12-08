"""Backward-compatible import path for the `TVR-Gate` pieces.

The code now lives in three smaller modules:
    `gate.py`    Stage-1 routing (`tvr_gate_margin`, `confidence_gate_skip`)
    `sq4.py`     SQ4 quantisation and `DiskSQ4TokenStore`
    `maxsim.py`  Stage-2 scoring (`sparse_maxsim_score`)
"""
from .gate import confidence_gate_skip, tvr_gate_margin
from .maxsim import sparse_maxsim_score
from .sq4 import DiskSQ4TokenStore, pack_uint4, sq4_dequantize_per_dim, sq4_quantize_per_dim, unpack_uint4

# Legacy name, kept for backward compatibility.
autogate_margin = tvr_gate_margin

__all__ = [
    "DiskSQ4TokenStore",
    "autogate_margin",
    "confidence_gate_skip",
    "pack_uint4",
    "sparse_maxsim_score",
    "sq4_dequantize_per_dim",
    "sq4_quantize_per_dim",
    "tvr_gate_margin",
    "unpack_uint4",
]
