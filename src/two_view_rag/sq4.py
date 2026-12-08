"""4-bit token storage for `TVR-Gate` Stage-2: per-dimension SQ4 quantisation and a flat on-disk store.

Layout on disk (one store = two files):
    `<name>.bin`        all token vectors, 4-bit codes, two codes packed per byte, read with `np.memmap`
    `<name>.meta.json`  dim, token count, per-chunk offsets, per-dimension `vmin` / `scale`

Only the candidate chunks of a query are read and dequantised, so GPU memory stays at the
2x single-vector cost of `naive` + `HL-Pool` (no token-level HNSW index).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

SQ4_LEVELS = 15  # codes 0..15


def sq4_quantize_per_dim(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric 4-bit quantisation, one `(vmin, scale)` per dimension.

    Returns `(codes uint8 in [0, 15], vmin, scale)`.
    """
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("tokens must be a non-empty 2D array [n_tokens, dim].")
    vmin = arr.min(axis=0)
    vmax = arr.max(axis=0)
    scale = np.maximum((vmax - vmin) / SQ4_LEVELS, 1e-8).astype(np.float32)
    codes = np.clip(np.rint((arr - vmin[None, :]) / scale[None, :]), 0, SQ4_LEVELS).astype(np.uint8)
    return codes, vmin.astype(np.float32), scale


def sq4_dequantize_per_dim(codes: np.ndarray, vmin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Turn SQ4 codes back into float32 vectors."""
    return codes.astype(np.float32) * scale[None, :] + vmin[None, :]


def pack_uint4(codes: np.ndarray) -> np.ndarray:
    """Pack `[N, D]` codes in `[0, 15]` into `[N, D // 2]` bytes (even column in the high nibble)."""
    arr = np.asarray(codes, dtype=np.uint8)
    if arr.shape[1] % 2 != 0:
        raise ValueError(f"Dimension must be even for bit-packing, got {arr.shape[1]}.")
    high = (arr[:, 0::2] & 0x0F) << 4
    low = arr[:, 1::2] & 0x0F
    return (high | low).astype(np.uint8)


def unpack_uint4(packed: np.ndarray, dim: int) -> np.ndarray:
    """Inverse of `pack_uint4`: `[N, D // 2]` bytes back to `[N, D]` codes."""
    arr = np.asarray(packed, dtype=np.uint8)
    codes = np.empty((arr.shape[0], dim), dtype=np.uint8)
    codes[:, 0::2] = (arr >> 4) & 0x0F
    codes[:, 1::2] = arr & 0x0F
    return codes


class DiskSQ4TokenStore:
    """Flat, bit-packed SQ4 token store read through `np.memmap`.

    Usage:
        store = DiskSQ4TokenStore("index_dir", name="hl_tokens")
        store.write(token_matrices)               # one [n_tokens, dim] array per chunk
        with store:
            tokens, owner = store.read_candidates([12, 7, 40])
            # tokens[owner == i] are the tokens of the i-th requested chunk
    """

    def __init__(self, directory: str | Path, name: str = "tokens"):
        self.directory = Path(directory)
        self.name = name
        self.bin_path = self.directory / f"{name}.bin"
        self.meta_path = self.directory / f"{name}.meta.json"
        self._mmap: np.memmap | None = None
        self._offsets: np.ndarray | None = None  # chunk i owns token rows offsets[i] : offsets[i + 1]
        self._vmin: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._dim = 0
        self._n_tokens = 0

    def write(self, chunk_tokens_list: Sequence[np.ndarray]) -> None:
        """Quantise every chunk's token matrix and write the `.bin` + `.meta.json` pair."""
        if not chunk_tokens_list:
            raise ValueError("chunk_tokens_list must not be empty.")
        self.close()
        self.directory.mkdir(parents=True, exist_ok=True)

        lengths = [int(tokens.shape[0]) for tokens in chunk_tokens_list]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        all_tokens = np.concatenate([np.asarray(t, dtype=np.float32) for t in chunk_tokens_list], axis=0)
        codes, vmin, scale = sq4_quantize_per_dim(all_tokens)
        self.bin_path.write_bytes(pack_uint4(codes).tobytes())

        meta = {
            "dim": int(all_tokens.shape[1]),
            "n_tokens": int(all_tokens.shape[0]),
            "offsets": offsets.tolist(),
            "vmin": vmin.tolist(),
            "scale": scale.tolist(),
        }
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def open(self) -> DiskSQ4TokenStore:
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self._dim = int(meta["dim"])
        self._n_tokens = int(meta["n_tokens"])
        self._offsets = np.asarray(meta["offsets"], dtype=np.int64)
        self._vmin = np.asarray(meta["vmin"], dtype=np.float32)
        self._scale = np.asarray(meta["scale"], dtype=np.float32)
        self._mmap = np.memmap(self.bin_path, dtype=np.uint8, mode="r", shape=(self._n_tokens, self._dim // 2))
        return self

    def read_candidates(self, chunk_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Read and dequantise the tokens of `chunk_ids` only.

        Returns `(tokens, owner)`: `owner[t]` is the position in `chunk_ids` that token `t` belongs to.
        """
        if self._mmap is None:
            self.open()
        assert self._mmap is not None and self._offsets is not None
        assert self._vmin is not None and self._scale is not None

        packed_rows, owners = [], []
        for position, chunk_id in enumerate(chunk_ids):
            start, end = int(self._offsets[chunk_id]), int(self._offsets[chunk_id + 1])
            packed_rows.append(self._mmap[start:end])
            owners.append(np.full(end - start, position, dtype=np.int64))

        codes = unpack_uint4(np.concatenate(packed_rows, axis=0), self._dim)
        return sq4_dequantize_per_dim(codes, self._vmin, self._scale), np.concatenate(owners, axis=0)

    def close(self) -> None:
        if self._mmap is not None and getattr(self._mmap, "_mmap", None) is not None:
            self._mmap._mmap.close()
        self._mmap = None

    def __enter__(self) -> DiskSQ4TokenStore:
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()
