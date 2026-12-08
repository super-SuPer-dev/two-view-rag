"""Auto-Gate Stage-2 router, Per-Dim SQ4 quantization, Disk mmap store, and sparse token matching."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np


def tvr_gate_margin(
    z_naive: np.ndarray,
    z_hl_pool: np.ndarray,
    top_m: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """`TVR-Gate`: compute Stage-1 context margin and boolean routing decision (`margin > 0 -> HL-Tok`).

    `margin(q) = mean(z_hl_pool[top_m] - z_naive[top_m])`, where `top_m` are the top-`top_m`
    candidates under Stage-1 `TVR = max(z_naive, z_hl_pool)`. Zero tuned parameters.
    """
    zn = np.asarray(z_naive, dtype=np.float64)
    z2 = np.asarray(z_hl_pool, dtype=np.float64)
    was_1d = zn.ndim == 1
    if was_1d:
        zn = zn[None, :]
        z2 = z2[None, :]
    zmax = np.maximum(zn, z2)
    m_eff = min(top_m, zmax.shape[1])
    top_idx = np.argpartition(-zmax, kth=m_eff - 1, axis=1)[:, :m_eff]
    rows = np.arange(zmax.shape[0])[:, None]
    margins = (z2[rows, top_idx] - zn[rows, top_idx]).mean(axis=1)
    route_n2 = margins > 0.0
    if was_1d:
        return float(margins[0]), bool(route_n2[0])  # type: ignore[return-value]
    return margins, route_n2


def confidence_gate_skip(stage1_scores: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """Return True for queries where `top1 - top2 >= tau` so Stage-2 can be skipped safely."""
    arr = np.asarray(stage1_scores, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[None, :]
    if arr.shape[1] < 2:
        out = np.ones(arr.shape[0], dtype=bool)
        return bool(out[0]) if was_1d else out  # type: ignore[return-value]
    top2_idx = np.argpartition(-arr, kth=1, axis=1)[:, :2]
    rows = np.arange(arr.shape[0])[:, None]
    top2_vals = np.sort(arr[rows, top2_idx], axis=1)[:, ::-1]
    skip = (top2_vals[:, 0] - top2_vals[:, 1]) >= tau
    return bool(skip[0]) if was_1d else skip  # type: ignore[return-value]


def sq4_quantize_per_dim(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymmetric per-dimension 4-bit scalar quantization into `uint8 [0..15]`."""
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("tokens must be a non-empty 2D array [n_tokens, dim].")
    vmin = arr.min(axis=0)
    vmax = arr.max(axis=0)
    scale = np.maximum((vmax - vmin) / 15.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint((arr - vmin[None, :]) / scale[None, :]), 0, 15).astype(np.uint8)
    return q, vmin.astype(np.float32), scale


def sq4_dequantize_per_dim(q_uint8: np.ndarray, vmin: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Reconstruct float32 token embeddings from `uint8 [0..15]` SQ4 codes."""
    return q_uint8.astype(np.float32) * scale[None, :] + vmin[None, :]


def pack_uint4(q_uint8: np.ndarray) -> np.ndarray:
    """Bit-pack `[N, D]` values in `[0..15]` (`D` even) into `[N, D // 2]` uint8 bytes."""
    arr = np.asarray(q_uint8, dtype=np.uint8)
    if arr.shape[1] % 2 != 0:
        raise ValueError(f"Dimension must be even for bit-packing, got {arr.shape[1]}.")
    hi = (arr[:, 0::2] & 0x0F) << 4
    lo = arr[:, 1::2] & 0x0F
    return (hi | lo).astype(np.uint8)


def unpack_uint4(packed: np.ndarray, dim: int) -> np.ndarray:
    """Unpack `[N, D // 2]` bit-packed uint8 bytes back into `[N, D]` values in `[0..15]`."""
    arr = np.asarray(packed, dtype=np.uint8)
    out = np.empty((arr.shape[0], dim), dtype=np.uint8)
    out[:, 0::2] = (arr >> 4) & 0x0F
    out[:, 1::2] = arr & 0x0F
    return out


class DiskSQ4TokenStore:
    """Flat bit-packed SQ4 token store on disk accessed via `np.memmap` (no token HNSW).

    Stores one flat binary file (`<name>.bin`) plus lightweight metadata (`<name>.meta.json`)
    keeping GPU VRAM constant at 2x single-vector while allowing sub-5ms Top-K loading.
    """

    def __init__(self, directory: str | Path, name: str = "tokens"):
        self.directory = Path(directory)
        self.name = name
        self.bin_path = self.directory / f"{name}.bin"
        self.meta_path = self.directory / f"{name}.meta.json"
        self._mmap: np.memmap | None = None
        self._offsets: np.ndarray | None = None
        self._vmin: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._dim: int = 0
        self._n_tokens: int = 0

    def write(self, chunk_tokens_list: Sequence[np.ndarray]) -> None:
        if not chunk_tokens_list:
            raise ValueError("chunk_tokens_list must not be empty.")
        self.close()
        self.directory.mkdir(parents=True, exist_ok=True)
        lengths = [int(t.shape[0]) for t in chunk_tokens_list]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])

        all_tok = np.concatenate([np.asarray(t, dtype=np.float32) for t in chunk_tokens_list], axis=0)
        q4, vmin, scale = sq4_quantize_per_dim(all_tok)
        packed = pack_uint4(q4)
        self.bin_path.write_bytes(packed.tobytes())

        meta = {
            "dim": int(all_tok.shape[1]),
            "n_tokens": int(all_tok.shape[0]),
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
        self._mmap = np.memmap(
            self.bin_path,
            dtype=np.uint8,
            mode="r",
            shape=(self._n_tokens, self._dim // 2),
        )
        return self

    def read_candidates(self, chunk_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """Read and dequantize tokens only for `chunk_ids`, returning `(H_cand, cand_local_ids)`."""
        if self._mmap is None:
            self.open()
        assert self._mmap is not None and self._offsets is not None
        assert self._vmin is not None and self._scale is not None

        packed_slices = []
        cand_ids_out = []
        for local_id, cid in enumerate(chunk_ids):
            a, b = int(self._offsets[cid]), int(self._offsets[cid + 1])
            packed_slices.append(self._mmap[a:b])
            cand_ids_out.append(np.full(b - a, local_id, dtype=np.int64))
        packed = np.concatenate(packed_slices, axis=0)
        q4 = unpack_uint4(packed, self._dim)
        dequant = sq4_dequantize_per_dim(q4, self._vmin, self._scale)
        return dequant, np.concatenate(cand_ids_out, axis=0)

    def close(self) -> None:
        if self._mmap is not None and getattr(self._mmap, "_mmap", None) is not None:
            self._mmap._mmap.close()
        self._mmap = None

    def __enter__(self) -> DiskSQ4TokenStore:
        return self.open()

    def __exit__(self, *_exc) -> None:
        self.close()


def sparse_maxsim_score(
    q_tokens: np.ndarray,
    cand_tokens_list: Sequence[np.ndarray],
    k: int = 64,
    use_floor: bool = True,
) -> np.ndarray:
    """BeyondFinal-style sparse token matching over candidate chunks `[M]`."""
    q = np.asarray(q_tokens, dtype=np.float32)
    m_cands = len(cand_tokens_list)
    if m_cands == 0:
        return np.empty(0, dtype=np.float32)

    tok_blocks = []
    mem_ids = []
    for li, doc_tok in enumerate(cand_tokens_list):
        arr = np.asarray(doc_tok, dtype=np.float32)
        tok_blocks.append(arr)
        mem_ids.append(np.full(arr.shape[0], li, dtype=np.int64))
    h_cand = np.concatenate(tok_blocks, axis=0)
    tok2mem = np.concatenate(mem_ids, axis=0)

    sim = q @ h_cand.T  # [n_q, N_tok]
    k_eff = min(k, h_cand.shape[0])
    top_i = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(q.shape[0])[:, None]
    best_vals = sim[rows, top_i]

    floors = np.maximum(best_vals.min(axis=1), 0.0) if use_floor else np.zeros(q.shape[0], dtype=np.float32)
    excess = np.maximum(best_vals - floors[:, None], 0.0)

    buf = np.zeros((q.shape[0], m_cands), dtype=np.float32)
    hit_mems = tok2mem[top_i]
    for qi in range(q.shape[0]):
        np.maximum.at(buf[qi], hit_mems[qi], excess[qi])
    return float(floors.mean()) + buf.sum(axis=0) / float(q.shape[0])


# Legacy alias
autogate_margin = tvr_gate_margin
