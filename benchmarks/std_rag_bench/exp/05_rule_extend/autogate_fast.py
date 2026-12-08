"""R72: ทดลองและเปรียบเทียบ 5 วิธีเร่งความเร็ว Auto-Gate Stage-2 อย่างเป็นระบบ (ออฟไลน์ 100%, Jina-v3)

ทดสอบครบทั้ง 6 ชุดข้อมูล (ConTEB 5 + NitiBench, MAXQ=3000) และจับเวลาจริง (RTX 5070 Ti + NVMe Disk) บน football และ niti:
  1) Disk_SQ4_mmap    : เก็บ SQ4 บน Disk แบบ flat binary (VRAM = 2×, ไม่มี HNSW), อ่านเฉพาะ K ชิ้น via memmap / seek+read
  2) Online_BF16_K20  : ไม่ใช้ Disk (2× ล้วน), เปิด BF16 autocast + ลด K=50 → K=20
  3) Confidence_Gated : ถ้า Stage-1 gap (top1 - top2) >= τ ข้าม Stage-2 ทันที (sweep τ ∈ {0.5, 1.0, 1.5, 2.0})
  4) Compact_N2       : ย่อหน้าต่าง N2 ตอน Rerank จาก (head 128 + ±32) เหลือ (head 64 + ±16) เพื่อลดความยาว O(L²)
  5) LRU_Hot_Cache    : จำลอง LRU Cache เก็บ SQ4 chunk tokens ใน RAM (10 / 25 / 50 MiB) บนสตรีมคำถามจริง (2,682 / 3,729 Qs)
  +  Combo_ZeroDisk   : รวมวิธีที่ไม่ใช้ Disk เพิ่ม (BF16 + Compact N2 64/±16 + K=20 + ConfGate τ=1.0)

รัน (จาก std_rag_bench/):
  ../paper_repro/.venv/Scripts/python.exe -u exp/05_rule_extend/autogate_fast.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

from collections import OrderedDict
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import n2_beyondfinal as n2bf  # noqa: E402
import n2_upgrades as n2up  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RES = HERE / "results"
TMP_MMAP = RES / "_tmp_sq4_mmap"
DEV = n2bf.DEV
LOG_FILE = RES / "autogate_fast_log.txt"
OUT_FILE = RES / "autogate_fast.json"

CONTEB5 = n2bf.CONTEB5
ALL6 = n2bf.ALL6
KS_FAST = (20, 50, 100)
TAUS = (0.5, 1.0, 1.5, 2.0)

T0 = time.time()
_log_lines = []


def log(msg: str):
    s = f"[{time.time() - T0:6.1f}s] {msg}"
    print(s, flush=True)
    _log_lines.append(s)


@torch.no_grad()
def rerank_sparse_scores(
    S_stage1: torch.Tensor,
    q_tok_list: list[torch.Tensor],
    H_mem_list: list[torch.Tensor],
    ks: tuple[int, ...] = KS_FAST,
    use_sq4: bool = False,
) -> dict:
    """Compute Stage-2 sparse token scores [Q, M] (outside Top-K = -1e9) cleanly for FP16 or Per-Dim SQ4."""
    Q, M = S_stage1.shape
    H_cat = torch.cat(H_mem_list, dim=0)
    lengths = [h.shape[0] for h in H_mem_list]
    offsets = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    if use_sq4:
        H_q4, smin, ssc = n2bf.quantize_sq4(H_cat)
        H_dev = H_q4.to(DEV)
        vmin_d = smin.to(DEV, dtype=torch.float16).unsqueeze(0)
        sc_d = ssc.to(DEV, dtype=torch.float16).unsqueeze(0)
        del H_q4, smin, ssc
    else:
        H_dev = H_cat.to(DEV, dtype=torch.float16)
        vmin_d = sc_d = None
    del H_cat

    max_k = min(max(ks), M)
    top_idx_np = S_stage1.topk(max_k, dim=1).indices.cpu().numpy()
    q_gpu = [q.to(DEV, dtype=torch.float16) for q in q_tok_list]

    out = {}
    for K_req in ks:
        K = min(K_req, M)
        S_sp = torch.full((Q, M), -1e9, dtype=torch.float32)
        for qi in range(Q):
            cands = top_idx_np[qi, :K]
            idx_chunks, mem_loc = [], []
            for li, mid in enumerate(cands):
                a, b = int(offsets[mid]), int(offsets[mid + 1])
                idx_chunks.append(torch.arange(a, b, dtype=torch.long))
                mem_loc.append(torch.full((b - a,), li, dtype=torch.long))
            t_idx = torch.cat(idx_chunks).to(DEV)
            l_map = torch.cat(mem_loc).to(DEV)

            blk = H_dev[t_idx]
            cand_H = (blk.to(torch.float16) * sc_d + vmin_d) if use_sq4 else blk
            hq = q_gpu[qi]
            sim = hq @ cand_H.T
            bv, bi = sim.topk(min(n2bf.TOPK, cand_H.shape[0]), dim=1)
            floors = bv.min(dim=1).values.float().clamp(min=0.0)
            excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
            buf = torch.zeros((hq.shape[0], K), device=DEV, dtype=torch.float32)
            buf.scatter_reduce_(1, l_map[bi], excess, reduce="amax", include_self=True)
            s_sp = float(floors.mean().item()) + buf.sum(dim=0) / float(hq.shape[0])
            S_sp[qi, torch.from_numpy(cands).long()] = s_sp.cpu()
        out[K_req] = S_sp

    del H_dev, q_gpu, vmin_d, sc_d
    torch.cuda.empty_cache()
    return out


def autogate_combine(
    S_zn2: torch.Tensor, route_n2: torch.Tensor,
    sp_naive_by_k: dict, sp_n2_by_k: dict, ks: tuple[int, ...] = KS_FAST,
) -> dict:
    """Apply Auto-Gate routing using precomputed Stage-2 sparse scores inside Top-K."""
    Q, M = S_zn2.shape
    out = {}
    for K_req in ks:
        K = min(K_req, M)
        cands = S_zn2.topk(K, dim=1).indices
        s1 = S_zn2.gather(1, cands)
        sp_n = sp_naive_by_k[K_req].gather(1, cands)
        sp_2 = sp_n2_by_k[K_req].gather(1, cands)
        z1 = (s1 - s1.mean(1, keepdim=True)) / s1.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        zn = (sp_n - sp_n.mean(1, keepdim=True)) / sp_n.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        z2 = (sp_2 - sp_2.mean(1, keepdim=True)) / sp_2.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        ag_vals = torch.where(route_n2.unsqueeze(1), 0.5 * z1 + 0.5 * z2, torch.maximum(z1, zn))
        S_ag = torch.full((Q, M), -1e9, dtype=torch.float32)
        S_ag.scatter_(1, cands, ag_vals)
        out[K_req] = S_ag
    return out


def eval_conf_gated(S_zn2: torch.Tensor, S_ag: torch.Tensor, labels, gold, kind: str, mkey: str) -> dict:
    """Sweep Stage-1 confidence gap τ = top1 - top2 (skip Stage-2 when gap >= τ)."""
    top2 = S_zn2.topk(min(2, S_zn2.shape[1]), dim=1).values
    gaps = top2[:, 0] - top2[:, 1]
    res = {}
    for tau in TAUS:
        skip = gaps >= tau
        S_mix = torch.where(skip.unsqueeze(1), S_zn2, S_ag)
        m = n2bf.eval_metrics(S_mix, labels, gold, kind)
        res[f"tau_{tau}"] = {
            "acc": m[mkey],
            "skip_pct": round(100.0 * float(skip.float().mean().item()), 1),
            "primary_arr": m["primary_arr"],
        }
    return res


# ---------------------------------------------------------------------------
# Latency Benchmarks: Disk SQ4 mmap & Online FP32 vs BF16 vs Compact N2
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_disk_sq4_mmap(
    sname: str, S_zn2: torch.Tensor, route_n2: torch.Tensor, H_q: list[torch.Tensor],
    H_naive: list[torch.Tensor], H_n2: list[torch.Tensor], n_queries: int = 100,
) -> dict:
    """Speedup #1: Write real Per-Dim SQ4 uint8 files on disk, time memmap + seek+read for Top-K candidates."""
    TMP_MMAP.mkdir(parents=True, exist_ok=True)
    Q_eval = min(n_queries, S_zn2.shape[0])
    d = 1024

    def _prep_view(tag: str, H_list: list[torch.Tensor]):
        H_cat = torch.cat(H_list, dim=0)
        q4, vmin, sc = n2bf.quantize_sq4(H_cat)
        lengths = np.array([h.shape[0] for h in H_list], dtype=np.int64)
        offsets = np.zeros(len(H_list) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        p = TMP_MMAP / f"{sname}_{tag}_sq4.bin"
        p.write_bytes(q4.numpy().tobytes())
        mm = np.memmap(p, dtype=np.uint8, mode="r", shape=(H_cat.shape[0], d))
        del H_cat, q4
        return p, mm, offsets, vmin.to(DEV, dtype=torch.float16).unsqueeze(0), sc.to(DEV, dtype=torch.float16).unsqueeze(0)

    pn, mm_n, off_n, vmin_n, sc_n = _prep_view("naive", H_naive)
    p2, mm_2, off_2, vmin_2, sc_2 = _prep_view("n2", H_n2)
    q_gpu = [q.to(DEV, dtype=torch.float16) for q in H_q[:Q_eval]]

    out = {
        "disk_sq4_naive_MiB": round(pn.stat().st_size / (1024.0 * 1024.0), 2),
        "disk_sq4_n2_MiB": round(p2.stat().st_size / (1024.0 * 1024.0), 2),
        "disk_sq4_both_MiB": round((pn.stat().st_size + p2.stat().st_size) / (1024.0 * 1024.0), 2),
    }

    for io_mode in ("memmap", "seek_read"):
        fn = open(pn, "rb") if io_mode == "seek_read" else None
        f2 = open(p2, "rb") if io_mode == "seek_read" else None
        out[io_mode] = {}
        try:
            for K in (20, 50):
                kk = min(K, S_zn2.shape[1])
                cands_all = S_zn2[:Q_eval].topk(kk, dim=1).indices.cpu().numpy()
                times_ms = []
                bytes_read = []
                for qi in range(Q_eval):
                    cands = cands_all[qi]
                    use_n2 = bool(route_n2[qi].item())
                    mm, offs, vmin_g, sc_g = (mm_2, off_2, vmin_2, sc_2) if use_n2 else (mm_n, off_n, vmin_n, sc_n)
                    fh = f2 if use_n2 else fn

                    if DEV == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()

                    slices = []
                    mem_ids = []
                    tot_tok = 0
                    if io_mode == "memmap":
                        for li, mid in enumerate(cands):
                            a, b = int(offs[mid]), int(offs[mid + 1])
                            slices.append(mm[a:b])
                            mem_ids.append(np.full(b - a, li, dtype=np.int64))
                            tot_tok += (b - a)
                        arr = np.concatenate(slices, axis=0)
                    else:
                        chunks_b = []
                        for li, mid in enumerate(cands):
                            a, b = int(offs[mid]), int(offs[mid + 1])
                            fh.seek(a * d)
                            chunks_b.append(fh.read((b - a) * d))
                            mem_ids.append(np.full(b - a, li, dtype=np.int64))
                            tot_tok += (b - a)
                        arr = np.frombuffer(b"".join(chunks_b), dtype=np.uint8).reshape(tot_tok, d)

                    bytes_read.append(tot_tok * d)
                    blk = torch.from_numpy(arr).to(DEV, non_blocking=False).to(torch.float16) * sc_g + vmin_g
                    l_map = torch.from_numpy(np.concatenate(mem_ids)).to(DEV)
                    hq = q_gpu[qi]
                    sim = hq @ blk.T
                    bv, bi = sim.topk(min(n2bf.TOPK, blk.shape[0]), dim=1)
                    floors = bv.min(dim=1).values.float().clamp(min=0.0)
                    excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
                    buf = torch.zeros((hq.shape[0], kk), device=DEV, dtype=torch.float32)
                    buf.scatter_reduce_(1, l_map[bi], excess, reduce="amax", include_self=True)
                    _ = buf.sum(dim=0)

                    if DEV == "cuda":
                        torch.cuda.synchronize()
                    if qi >= 5:
                        times_ms.append(1000.0 * (time.perf_counter() - t0))

                out[io_mode][f"K{K}"] = {
                    "p50_ms": round(float(np.median(times_ms)), 3),
                    "mean_ms": round(float(np.mean(times_ms)), 3),
                    "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
                    "avg_read_KB": round(float(np.mean(bytes_read)) / 1024.0, 1),
                }
        finally:
            if fn:
                fn.close()
            if f2:
                f2.close()

    del mm_n, mm_2, vmin_n, sc_n, vmin_2, sc_2, q_gpu
    gc.collect()
    shutil.rmtree(TMP_MMAP, ignore_errors=True)
    return out


@torch.no_grad()
def bench_online_modes(
    tok, model, S_zn2: torch.Tensor, route_n2: torch.Tensor, H_q_list: list[torch.Tensor],
    flat_texts: list[str], n2_128_seqs: list[list[int]], n2_128_spans: list[tuple[int, int]],
    n2_64_seqs: list[list[int]], n2_64_spans: list[tuple[int, int]], n_queries: int = 50,
) -> dict:
    """Measure real online forward + match latency for FP32 vs BF16, K=50 vs K=20, Naive vs N2(128) vs Compact(64)."""
    tid = model._adaptation_map["retrieval.passage"]
    pad_id = tok.pad_token_id
    n_instr = len(tok(n2bf.J3_D_INSTR, add_special_tokens=False)["input_ids"])
    M = S_zn2.shape[1]
    Q_eval = min(n_queries, S_zn2.shape[0])

    configs = [
        ("FP32_K50_naive", False, 50, "naive"),
        ("FP32_K50_n2_128", False, 50, "n2_128"),
        ("BF16_K50_naive", True, 50, "naive"),
        ("BF16_K50_n2_128", True, 50, "n2_128"),
        ("BF16_K20_naive", True, 20, "naive"),
        ("BF16_K20_n2_128", True, 20, "n2_128"),
        ("BF16_K50_n2_64", True, 50, "n2_64"),
        ("BF16_K20_n2_64", True, 20, "n2_64"),
    ]
    res = {}
    for cfg_name, use_bf16, K_req, mode in configs:
        kk = min(K_req, M)
        cands_all = S_zn2[:Q_eval].topk(kk, dim=1).indices.cpu().numpy()
        times_ms = []
        for qi in range(Q_eval):
            cands = cands_all[qi]
            if DEV == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if mode == "naive":
                    seqs = tok([n2bf.J3_D_INSTR + flat_texts[i] for i in cands], truncation=True, max_length=1024)["input_ids"]
                    L = max(len(x) for x in seqs)
                    inp = torch.full((kk, L), pad_id, dtype=torch.long)
                    msk = torch.zeros((kk, L), dtype=torch.long)
                    for r, sq in enumerate(seqs):
                        inp[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                        msk[r, : len(sq)] = 1
                    tok_vecs, tok_mids = [], []
                    bs = 64 if use_bf16 else 32
                    for s0 in range(0, kk, bs):
                        s1 = min(kk, s0 + bs)
                        am = torch.full((s1 - s0,), tid, dtype=torch.int32, device=DEV)
                        h = model(input_ids=inp[s0:s1].to(DEV), attention_mask=msk[s0:s1].to(DEV), adapter_mask=am)[0].float()
                        for r in range(s1 - s0):
                            sl = len(seqs[s0 + r])
                            cs = min(1 + n_instr, max(sl - 1, 1))
                            ce = max(cs + 1, sl - 1)
                            tok_vecs.append(F.normalize(h[r, cs:ce], dim=-1).half())
                            tok_mids.append(torch.full((ce - cs,), s0 + r, device=DEV, dtype=torch.long))
                else:
                    seqs_all, sps_all = (n2_128_seqs, n2_128_spans) if mode == "n2_128" else (n2_64_seqs, n2_64_spans)
                    seqs = [seqs_all[i] for i in cands]
                    sps = [sps_all[i] for i in cands]
                    tok_vecs, tok_mids = [], []
                    ord_idx = sorted(range(kk), key=lambda r: len(seqs[r]))
                    bs = 32 if use_bf16 else 16
                    for s0 in range(0, kk, bs):
                        sub = ord_idx[s0 : s0 + bs]
                        L = max(len(seqs[r]) for r in sub)
                        inp = torch.full((len(sub), L), pad_id, dtype=torch.long)
                        msk = torch.zeros((len(sub), L), dtype=torch.long)
                        for br, r in enumerate(sub):
                            sq = seqs[r]
                            inp[br, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                            msk[br, : len(sq)] = 1
                        am = torch.full((len(sub),), tid, dtype=torch.int32, device=DEV)
                        h = model(input_ids=inp.to(DEV), attention_mask=msk.to(DEV), adapter_mask=am)[0].float()
                        for br, r in enumerate(sub):
                            ps, pe = sps[r]
                            tok_vecs.append(F.normalize(h[br, ps:pe], dim=-1).half())
                            tok_mids.append(torch.full((pe - ps,), r, device=DEV, dtype=torch.long))

            cand_H = torch.cat(tok_vecs, dim=0)
            l_map = torch.cat(tok_mids, dim=0)
            hq = H_q_list[qi].to(DEV, dtype=torch.float16)
            sim = hq @ cand_H.T
            bv, bi = sim.topk(min(n2bf.TOPK, cand_H.shape[0]), dim=1)
            floors = bv.min(dim=1).values.float().clamp(min=0.0)
            excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
            buf = torch.zeros((hq.shape[0], kk), device=DEV, dtype=torch.float32)
            buf.scatter_reduce_(1, l_map[bi], excess, reduce="amax", include_self=True)
            _ = buf.sum(dim=0)

            if DEV == "cuda":
                torch.cuda.synchronize()
            if qi >= 5:
                times_ms.append(1000.0 * (time.perf_counter() - t0))

        res[cfg_name] = {
            "p50_ms": round(float(np.median(times_ms)), 1),
            "mean_ms": round(float(np.mean(times_ms)), 1),
        }

    # Weighted effective Auto-Gate latency using dataset N2 routing ratio
    p_n2 = float(route_n2.float().mean().item())
    res["effective_autogate_p50_ms"] = {
        "FP32_K50": round(p_n2 * res["FP32_K50_n2_128"]["p50_ms"] + (1 - p_n2) * res["FP32_K50_naive"]["p50_ms"], 1),
        "BF16_K50": round(p_n2 * res["BF16_K50_n2_128"]["p50_ms"] + (1 - p_n2) * res["BF16_K50_naive"]["p50_ms"], 1),
        "BF16_K20": round(p_n2 * res["BF16_K20_n2_128"]["p50_ms"] + (1 - p_n2) * res["BF16_K20_naive"]["p50_ms"], 1),
        "BF16_K50_compact64": round(p_n2 * res["BF16_K50_n2_64"]["p50_ms"] + (1 - p_n2) * res["BF16_K50_naive"]["p50_ms"], 1),
        "BF16_K20_compact64": round(p_n2 * res["BF16_K20_n2_64"]["p50_ms"] + (1 - p_n2) * res["BF16_K20_naive"]["p50_ms"], 1),
    }
    return res


def simulate_lru_cache(
    S_zn2: torch.Tensor, route_n2: torch.Tensor, H_naive: list[torch.Tensor], H_n2: list[torch.Tensor],
    online_lat: dict, caps_mib: tuple[int, ...] = (10, 25, 50), ks: tuple[int, ...] = (20, 50),
) -> dict:
    """Speedup #5: Exact byte-bounded LRU SQ4 hot-chunk cache simulation across shuffled real query stream."""
    Q, M = S_zn2.shape
    order = np.random.default_rng(0).permutation(Q)
    # SQ4 byte size per chunk (L tokens * 512 bytes + 4 bytes tok2mem overhead)
    chunk_bytes = {
        "naive": [h.shape[0] * 512 + h.shape[0] * 4 for h in H_naive],
        "n2": [h.shape[0] * 512 + h.shape[0] * 4 for h in H_n2],
    }
    p_n2 = float(route_n2.float().mean().item())
    # Per-chunk BF16 forward cost estimate from measured K=50 vs K=20 latency slope (marginal chunk cost)
    per_chunk_naive = (online_lat["BF16_K50_naive"]["p50_ms"] - online_lat["BF16_K20_naive"]["p50_ms"]) / 30.0
    per_chunk_n2 = (online_lat["BF16_K50_n2_128"]["p50_ms"] - online_lat["BF16_K20_n2_128"]["p50_ms"]) / 30.0
    per_chunk_ms = max(1.0, p_n2 * per_chunk_n2 + (1 - p_n2) * per_chunk_naive)

    res = {}
    for K in ks:
        kk = min(K, M)
        cands_all = S_zn2.topk(kk, dim=1).indices.cpu().numpy()
        res[f"K{K}"] = {}
        for cap_mib in caps_mib:
            cap_bytes = cap_mib * 1024 * 1024
            lru: OrderedDict[tuple[str, int], int] = OrderedDict()
            cur_bytes = 0
            total_lookups, chunk_hits, full_query_hits = 0, 0, 0
            for qi in order:
                view = "n2" if bool(route_n2[qi].item()) else "naive"
                cb_arr = chunk_bytes[view]
                q_hits = 0
                for mid in cands_all[qi]:
                    key = (view, int(mid))
                    total_lookups += 1
                    if key in lru:
                        lru.move_to_end(key)
                        chunk_hits += 1
                        q_hits += 1
                    else:
                        sz = cb_arr[int(mid)]
                        if sz <= cap_bytes:
                            while cur_bytes + sz > cap_bytes and lru:
                                _, old_sz = lru.popitem(last=False)
                                cur_bytes -= old_sz
                            lru[key] = sz
                            cur_bytes += sz
                if q_hits == kk:
                    full_query_hits += 1
            hit_rate = chunk_hits / max(total_lookups, 1)
            miss_chunks = (1.0 - hit_rate) * kk
            eff_ms = 1.0 + miss_chunks * per_chunk_ms  # 1 ms match/transfer + forward only miss chunks
            res[f"K{K}"][f"{cap_mib}MiB"] = {
                "chunk_hit_pct": round(100.0 * hit_rate, 1),
                "full_query_hit_pct": round(100.0 * full_query_hits / max(Q, 1), 1),
                "avg_miss_chunks": round(miss_chunks, 2),
                "est_effective_ms": round(eff_ms, 1),
            }
    return res


def main():
    log(f"Start R72: Systematic Benchmark of 5 Auto-Gate Speedups on {DEV}")
    tok = AutoTokenizer.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True)
    mod = AutoModel.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True).to(DEV).eval()

    out = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else {"title": "R72 Systematic Auto-Gate Speedup Benchmark", "datasets": {}, "latency": {}, "lru_cache": {}}
    out.setdefault("datasets", {})
    out.setdefault("latency", {})
    out.setdefault("lru_cache", {})

    try:
        for sname in ALL6:
            if sname in out["datasets"] and (sname not in ("football", "niti") or (sname in out["latency"] and sname in out["lru_cache"])):
                log(f"Skipping cached dataset: {sname}")
                continue
            t0 = time.time()
            docs, labels, queries, gold = n2bf.load_6set(sname)
            flat = [c for d in docs for c in d]
            kind = "mrr" if sname == "niti" else "ndcg"
            mkey = "MRR@10" if kind == "mrr" else "NDCG@10"

            log(f"\n=== Dataset: {sname} ({len(flat)} chunks, {len(queries)} queries) ===")
            Zq, Hq = n2bf.encode_jina3_with_tokens(tok, mod, queries, task="query", max_length=512)
            Zn, Hn = n2bf.encode_jina3_with_tokens(tok, mod, flat, task="passage", max_length=1024)
            Z2, H2, seq2_128, sp2_128 = n2bf.encode_jina3_n2_with_tokens(tok, mod, docs, H=128, m=32, max_length=8192)
            _, H2_64, seq2_64, sp2_64 = n2bf.encode_jina3_n2_with_tokens(tok, mod, docs, H=64, m=16, max_length=8192)

            Sn = (Zq.to(DEV, dtype=torch.float16) @ Zn.to(DEV, dtype=torch.float16).T).float().cpu()
            S2 = (Zq.to(DEV, dtype=torch.float16) @ Z2.to(DEV, dtype=torch.float16).T).float().cpu()
            S_zn2, zn_full, z2_full = n2up.zmax_with_branches(Sn, S2, K=1000, pool_n=100, seed=0)
            m_zn2 = n2bf.eval_metrics(S_zn2, labels, gold, kind)

            top10_idx = S_zn2.topk(min(10, S_zn2.shape[1]), dim=1).indices
            margins = (z2_full.gather(1, top10_idx) - zn_full.gather(1, top10_idx)).mean(dim=1)
            route_n2 = margins > 0.0
            n2_pct = round(100.0 * float(route_n2.float().mean().item()), 1)

            # Sparse scores inside K=(20, 50, 100) for NaiveTok, N2Tok(128), Compact(64), and SQ4
            sp_n_fp16 = rerank_sparse_scores(S_zn2, Hq, Hn, KS_FAST, use_sq4=False)
            sp_2_fp16 = rerank_sparse_scores(S_zn2, Hq, H2, KS_FAST, use_sq4=False)
            sp_n_sq4 = rerank_sparse_scores(S_zn2, Hq, Hn, KS_FAST, use_sq4=True)
            sp_2_sq4 = rerank_sparse_scores(S_zn2, Hq, H2, KS_FAST, use_sq4=True)
            sp_64_fp16 = rerank_sparse_scores(S_zn2, Hq, H2_64, (20, 50), use_sq4=False)

            ag_fp16 = autogate_combine(S_zn2, route_n2, sp_n_fp16, sp_2_fp16, KS_FAST)
            ag_sq4 = autogate_combine(S_zn2, route_n2, sp_n_sq4, sp_2_sq4, KS_FAST)
            ag_comp64 = autogate_combine(S_zn2, route_n2, sp_n_fp16, sp_64_fp16, (20, 50))

            m_fp16 = {f"K{k}": n2bf.eval_metrics(ag_fp16[k], labels, gold, kind) for k in KS_FAST}
            m_sq4 = {f"K{k}": n2bf.eval_metrics(ag_sq4[k], labels, gold, kind) for k in KS_FAST}
            m_c64 = {f"K{k}": n2bf.eval_metrics(ag_comp64[k], labels, gold, kind) for k in (20, 50)}

            # Speedup #3: Confidence-Gated at K=50 and K=20 (plus Combo ZeroDisk = Compact64 K=20 ConfGate tau=1.0)
            cg_k50 = eval_conf_gated(S_zn2, ag_fp16[50], labels, gold, kind, mkey)
            cg_k20 = eval_conf_gated(S_zn2, ag_fp16[20], labels, gold, kind, mkey)
            cg_combo = eval_conf_gated(S_zn2, ag_comp64[20], labels, gold, kind, mkey)

            log(
                f"  z(n,N2)={m_zn2[mkey]:.2f} | AG_FP16 K50={m_fp16['K50'][mkey]:.2f} K20={m_fp16['K20'][mkey]:.2f} | "
                f"AG_SQ4 K50={m_sq4['K50'][mkey]:.2f} K20={m_sq4['K20'][mkey]:.2f} | "
                f"Compact64 K50={m_c64['K50'][mkey]:.2f} K20={m_c64['K20'][mkey]:.2f}"
            )
            log(
                f"  ConfGate K50(tau=1.0)={cg_k50['tau_1.0']['acc']:.2f} (skip {cg_k50['tau_1.0']['skip_pct']}%) | "
                f"K20(tau=1.0)={cg_k20['tau_1.0']['acc']:.2f} | Combo_ZeroDisk(K20 Compact64 tau=1.0)={cg_combo['tau_1.0']['acc']:.2f}"
            )

            # Storage stats for Disk SQ4 vs 2x VRAM
            mib = 1024.0 * 1024.0
            n2_tok_cnt = sum(h.shape[0] for h in H2)
            nv_tok_cnt = sum(h.shape[0] for h in Hn)
            M_c = len(flat)
            vram_2x = round(2 * M_c * 1024 * 2 / mib, 2)
            disk_sq4_n2 = round(((n2_tok_cnt * 1024) // 2 + 2 * 1024 * 4 + n2_tok_cnt * 4) / mib, 2)
            disk_sq4_both = round((((n2_tok_cnt + nv_tok_cnt) * 1024) // 2 + 4 * 1024 * 4 + (n2_tok_cnt + nv_tok_cnt) * 4) / mib, 2)

            if sname in ("football", "niti"):
                disk_lat = bench_disk_sq4_mmap(sname, S_zn2, route_n2, Hq, Hn, H2, n_queries=100)
                onl_lat = bench_online_modes(tok, mod, S_zn2, route_n2, Hq, flat, seq2_128, sp2_128, seq2_64, sp2_64, n_queries=50)
                lru_res = simulate_lru_cache(S_zn2, route_n2, Hn, H2, onl_lat, caps_mib=(10, 25, 50), ks=(20, 50))
                out["latency"][sname] = {"disk_sq4": disk_lat, "online": onl_lat}
                out["lru_cache"][sname] = lru_res
                log(f"  Latency Disk SQ4 [{sname}] K20 memmap={disk_lat['memmap']['K20']['p50_ms']}ms / K50={disk_lat['memmap']['K50']['p50_ms']}ms | seek={disk_lat['seek_read']['K50']['p50_ms']}ms")
                log(f"  Latency Online [{sname}] effective={onl_lat['effective_autogate_p50_ms']}")
                log(f"  LRU Cache [{sname}] K20 50MiB={lru_res['K20']['50MiB']} | K50 50MiB={lru_res['K50']['50MiB']}")

            out["datasets"][sname] = {
                "metric": mkey,
                "n_chunks": M_c,
                "n_queries": len(queries),
                "n2_routed_pct": n2_pct,
                "storage": {"vram_2x_MiB": vram_2x, "disk_sq4_n2_MiB": disk_sq4_n2, "disk_sq4_both_MiB": disk_sq4_both},
                "baselines": {"z_n_N2": m_zn2[mkey]},
                "autogate_fp16": {k: m_fp16[k][mkey] for k in m_fp16},
                "autogate_sq4": {k: m_sq4[k][mkey] for k in m_sq4},
                "compact_n2_64": {k: m_c64[k][mkey] for k in m_c64},
                "conf_gated_K50": {t: {k: v for k, v in d.items() if k != "primary_arr"} for t, d in cg_k50.items()},
                "conf_gated_K20": {t: {k: v for k, v in d.items() if k != "primary_arr"} for t, d in cg_k20.items()},
                "combo_zerodisk_compact64_K20": {t: {k: v for k, v in d.items() if k != "primary_arr"} for t, d in cg_combo.items()},
                "CIs_95": {
                    "AG_SQ4_K50_minus_FP16": n2bf.bootstrap_ci(m_sq4["K50"]["primary_arr"] - m_fp16["K50"]["primary_arr"]),
                    "AG_K20_minus_K50": n2bf.bootstrap_ci(m_fp16["K20"]["primary_arr"] - m_fp16["K50"]["primary_arr"]),
                    "Compact64_K50_minus_Full128": n2bf.bootstrap_ci(m_c64["K50"]["primary_arr"] - m_fp16["K50"]["primary_arr"]),
                    "ConfGate_tau1_K50_minus_AG_K50": n2bf.bootstrap_ci(cg_k50["tau_1.0"]["primary_arr"] - m_fp16["K50"]["primary_arr"]),
                    "ComboZeroDisk_tau1_minus_zN2": n2bf.bootstrap_ci(cg_combo["tau_1.0"]["primary_arr"] - m_zn2["primary_arr"]),
                },
                "elapsed_sec": round(time.time() - t0, 1),
            }

            del Sn, S2, S_zn2, zn_full, z2_full, Zq, Zn, Z2, Hq, Hn, H2, H2_64, seq2_128, sp2_128, seq2_64, sp2_64
            gc.collect()
            torch.cuda.empty_cache()
            OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

        def _agg(keys_list):
            ds = out["datasets"]
            res_agg = {
                "z_n_N2": round(float(np.mean([ds[s]["baselines"]["z_n_N2"] for s in keys_list])), 2),
                "AG_FP16_K50": round(float(np.mean([ds[s]["autogate_fp16"]["K50"] for s in keys_list])), 2),
                "AG_FP16_K20": round(float(np.mean([ds[s]["autogate_fp16"]["K20"] for s in keys_list])), 2),
                "AG_FP16_K100": round(float(np.mean([ds[s]["autogate_fp16"]["K100"] for s in keys_list])), 2),
                "AG_SQ4_K50": round(float(np.mean([ds[s]["autogate_sq4"]["K50"] for s in keys_list])), 2),
                "AG_SQ4_K20": round(float(np.mean([ds[s]["autogate_sq4"]["K20"] for s in keys_list])), 2),
                "AG_SQ4_K100": round(float(np.mean([ds[s]["autogate_sq4"]["K100"] for s in keys_list])), 2),
                "Compact64_K50": round(float(np.mean([ds[s]["compact_n2_64"]["K50"] for s in keys_list])), 2),
                "Compact64_K20": round(float(np.mean([ds[s]["compact_n2_64"]["K20"] for s in keys_list])), 2),
            }
            for tau in TAUS:
                tk = f"tau_{tau}"
                res_agg[f"ConfGate_K50_{tk}_acc"] = round(float(np.mean([ds[s]["conf_gated_K50"][tk]["acc"] for s in keys_list])), 2)
                res_agg[f"ConfGate_K50_{tk}_skip"] = round(float(np.mean([ds[s]["conf_gated_K50"][tk]["skip_pct"] for s in keys_list])), 1)
                res_agg[f"ConfGate_K20_{tk}_acc"] = round(float(np.mean([ds[s]["conf_gated_K20"][tk]["acc"] for s in keys_list])), 2)
                res_agg[f"Combo_ZeroDisk_{tk}_acc"] = round(float(np.mean([ds[s]["combo_zerodisk_compact64_K20"][tk]["acc"] for s in keys_list])), 2)
            return res_agg

        # Effective latency summary for football and niti across all 5 speedups + combo
        lat_summary = {}
        for sname in ("football", "niti"):
            onl = out["latency"][sname]["online"]["effective_autogate_p50_ms"]
            dsk = out["latency"][sname]["disk_sq4"]
            skip_k50_t1 = out["datasets"][sname]["conf_gated_K50"]["tau_1.0"]["skip_pct"] / 100.0
            skip_k20_t1 = out["datasets"][sname]["conf_gated_K20"]["tau_1.0"]["skip_pct"] / 100.0
            lat_summary[sname] = {
                "baseline_FP32_K50_ms": onl["FP32_K50"],
                "speedup1_Disk_SQ4_mmap_K50_ms": dsk["memmap"]["K50"]["p50_ms"],
                "speedup1_Disk_SQ4_mmap_K20_ms": dsk["memmap"]["K20"]["p50_ms"],
                "speedup2_BF16_K50_ms": onl["BF16_K50"],
                "speedup2_BF16_K20_ms": onl["BF16_K20"],
                "speedup3_ConfGate_tau1_BF16_K50_eff_ms": round(0.5 * skip_k50_t1 + (1 - skip_k50_t1) * onl["BF16_K50"], 1),
                "speedup4_Compact64_BF16_K50_ms": onl["BF16_K50_compact64"],
                "speedup5_LRU50MiB_K20_est_ms": out["lru_cache"][sname]["K20"]["50MiB"]["est_effective_ms"],
                "speedup5_LRU50MiB_K50_est_ms": out["lru_cache"][sname]["K50"]["50MiB"]["est_effective_ms"],
                "combo_ZeroDisk_Compact64_K20_tau1_eff_ms": round(0.5 * skip_k20_t1 + (1 - skip_k20_t1) * onl["BF16_K20_compact64"], 1),
            }

        out["summary"] = {"conteb5_mean": _agg(CONTEB5), "all6_mean": _agg(ALL6), "latency_comparison_ms": lat_summary}
        out["total_elapsed_sec"] = round(time.time() - T0, 1)
        log(f"\nALL6 Mean Summary: {out['summary']['all6_mean']}")
        log(f"Latency Summary: {lat_summary}")

        OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        LOG_FILE.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
        log(f"Saved {OUT_FILE} and {LOG_FILE}")
    finally:
        shutil.rmtree(TMP_MMAP, ignore_errors=True)


if __name__ == "__main__":
    main()
