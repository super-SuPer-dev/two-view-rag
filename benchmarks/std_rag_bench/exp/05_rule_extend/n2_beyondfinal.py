"""R70: ผสาน N2 (head 128 + ±32) กับ Beyond the Final Embedding (2 ท่า, ไม่ train, ออฟไลน์ 100%)

ทดสอบ 2 แนวทางบน ConTEB 5 ชุด + NitiBench ด้วย jinaai/jina-embeddings-v3 (MAXQ=3000):
  - ท่า A (Two-Stage, พื้นที่เก็บแค่ 2× single-vector — ไม่เก็บ token index):
      ด่าน 1: ค้นด้วย z(naive, N2) ดึงผู้เข้ารอบ Top-K (K ∈ {20, 50, 100})
      ด่าน 2: จัดอันดับใหม่เฉพาะใน Top-K ด้วย sparse token matching แบบ Beyond Final (k=64 + floor t_i)
             ทดสอบทั้ง token ของ chunk เปล่า (H_naive) และ token จากหน้าต่าง N2 (H_n2)
             และเทียบวิธีรวมคะแนน (0.5*z_zN2 + 0.5*z_sp และ z-max(z_zN2, z_sp))
             พร้อมจับเวลาจริงของการคำนวณ token states สดต่อ query (online forward K ชิ้น) บน football และ niti
  - ท่า B (Full Token-Level N2-BF):
      แทนที่จะใช้ token จาก full-doc Late Chunking ให้ดึง token states ของแต่ละ chunk
      จากหน้าต่าง N2 (head 128 + ±32) แล้วทำ global sparse token matching + fusion (FP16 และ Per-Dim SQ4)

รัน (จาก std_rag_bench/):
  ../paper_repro/.venv/Scripts/python.exe -u exp/05_rule_extend/n2_beyondfinal.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parents[2]
DATA, RES = HERE / "data", HERE / "results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG_FILE = RES / "n2_beyondfinal_log.txt"
OUT_FILE = RES / "n2_beyondfinal.json"

JINA3_ID = "jinaai/jina-embeddings-v3"
J3_Q_INSTR = "Represent the query for retrieving evidence documents: "
J3_D_INSTR = "Represent the document for retrieval: "

CONTEB5 = ["football", "geography", "insurance", "covid-qa", "narrative-qa"]
ALL6 = CONTEB5 + ["niti"]
MAXQ = 3000
H_HEAD = 128
M_MARGIN = 32
TOPK = 64
ALPHA = 0.5
Q_TOK_BUDGET = 16384
SLICE_TOK = 32768
KS_RERANK = (20, 50, 100)

T0 = time.time()
_log_lines = []


def log(msg: str):
    s = f"[{time.time() - T0:6.1f}s] {msg}"
    print(s, flush=True)
    _log_lines.append(s)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": round(float(diff.mean()), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2)}


# ---------------------------------------------------------------------------
# Metrics & Dataset Loader
# ---------------------------------------------------------------------------
def eval_metrics(scores: torch.Tensor, labels: np.ndarray, gold: list[set], primary_kind: str = "ndcg") -> dict:
    top = scores.topk(min(10, scores.shape[1]), dim=1).indices.cpu().numpy()
    ndcgs, recalls, mrrs = [], [], []
    for r, g in zip(top, gold):
        g_size = max(1, len(g))
        hits = sum(1 for x in labels[r] if x in g)
        recalls.append(100.0 * min(hits, min(10, g_size)) / min(10, g_size))
        dcg = sum(1.0 / math.log2(rank + 1) for rank, x in enumerate(labels[r], 1) if x in g)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(10, g_size) + 1))
        ndcgs.append(100.0 * (dcg / idcg if idcg > 0 else 0.0))
        mrr = next((1.0 / rank for rank, x in enumerate(labels[r], 1) if x in g), 0.0)
        mrrs.append(100.0 * mrr)
    arr_n = np.array(ndcgs, dtype=np.float64)
    arr_r = np.array(recalls, dtype=np.float64)
    arr_m = np.array(mrrs, dtype=np.float64)
    return {
        "Recall@10": round(float(arr_r.mean()), 2),
        "NDCG@10": round(float(arr_n.mean()), 2),
        "MRR@10": round(float(arr_m.mean()), 2),
        "primary_arr": arr_m if primary_kind == "mrr" else arr_n,
        "recall_arr": arr_r,
    }


def recall_at_k(scores: torch.Tensor, labels: np.ndarray, gold: list[set], k: int) -> float:
    kk = min(k, scores.shape[1])
    top = scores.topk(kk, dim=1).indices.cpu().numpy()
    hits = [100.0 * min(sum(1 for x in labels[r] if x in g), min(kk, len(g))) / max(1, min(kk, len(g))) for r, g in zip(top, gold)]
    return round(float(np.mean(hits)), 2)


def load_6set(name: str):
    if name == "niti":
        N = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
        docs = [[s["text"] for s in law["sections"]] for law in N["laws"]]
        labels = np.array([s["idx"] for law in N["laws"] for s in law["sections"]], dtype=object)
        return docs, labels, [q["q"] for q in N["questions"]], [set(q["gold"]) for q in N["questions"]]
    D = json.loads((DATA / "conteb.json").read_text(encoding="utf-8"))[name]
    by: dict[str, list] = {}
    for r in D["docs"]:
        d, c = r["chunk_id"].rsplit("_", 1)
        by.setdefault(d, []).append((int(c), r["chunk_id"], r["chunk"]))
    docs, labels = [], []
    for items in by.values():
        items.sort()
        docs.append([ch for _, _, ch in items])
        labels += [cid for _, cid, _ in items]
    qs = D["queries"]
    if len(qs) > MAXQ:
        idx = np.random.default_rng(0).choice(len(qs), MAXQ, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return docs, np.array(labels, dtype=object), [q["query"] for q in qs], [{q["chunk_id"]} for q in qs]


# ---------------------------------------------------------------------------
# Jina-v3 Encoders: Standalone (Naive/Query) & N2 Window (head H + margin ±m)
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_jina3_with_tokens(tok, model, texts: list[str], task: str, max_length: int = 1024):
    """Returns (Z [N, d] FP16 CPU, list[Tensor[n_c, d] FP16 CPU])."""
    instr = J3_Q_INSTR if task == "query" else J3_D_INSTR
    n_instr = len(tok(instr, add_special_tokens=False)["input_ids"])
    tid = model._adaptation_map["retrieval.query" if task == "query" else "retrieval.passage"]
    pad_id = tok.pad_token_id

    ids_all = []
    for i in range(0, len(texts), 2048):
        ids_all.extend(tok([instr + t for t in texts[i : i + 2048]], truncation=True, max_length=max_length)["input_ids"])

    order = sorted(range(len(ids_all)), key=lambda idx: -len(ids_all[idx]))
    Z_out = torch.empty((len(texts), 1024), dtype=torch.float16)
    H_out = [None] * len(texts)
    budget = 16384
    batch, mx = [], 0

    def run_batch(b):
        L = max(len(ids_all[idx]) for idx in b)
        inp = torch.full((len(b), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, idx in enumerate(b):
            seq = ids_all[idx]
            inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[r, : len(seq)] = 1
        inp, mask = inp.to(DEV), mask.to(DEV)
        am = torch.full((len(b),), tid, dtype=torch.int32, device=DEV)
        h = model(input_ids=inp, attention_mask=mask, adapter_mask=am)[0].float()
        m = mask.unsqueeze(-1).float()
        z = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).half().cpu()
        for r, idx in enumerate(b):
            Z_out[idx] = z[r]
            seq_len = len(ids_all[idx])
            c_start = min(1 + n_instr, max(seq_len - 1, 1))
            c_end = max(c_start + 1, seq_len - 1)
            if c_start >= seq_len:
                tok_h = z[r : r + 1]
            else:
                tok_h = F.normalize(h[r, c_start:c_end], dim=-1).half().cpu()
                if tok_h.shape[0] == 0:
                    tok_h = z[r : r + 1]
            H_out[idx] = tok_h

    for idx in order:
        l = len(ids_all[idx])
        m = max(mx, l)
        if batch and (m * (len(batch) + 1) > budget or m * m * (len(batch) + 1) > 8192 * 8192):
            run_batch(batch)
            batch, mx = [idx], l
        else:
            batch.append(idx)
            mx = m
    if batch:
        run_batch(batch)
    return Z_out, H_out


def build_n2_sequences(tok, docs: list[list[str]], H: int = H_HEAD, m: int = M_MARGIN, max_length: int = 8192):
    """Build exact head_local N2 sequences and chunk token spans [(ps, pe), ...]."""
    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id
    instr_ids = tok(J3_D_INSTR, add_special_tokens=False)["input_ids"]
    pre = 1 + len(instr_ids)

    seqs, spans = [], []
    for doc_chunks in docs:
        chunk_toks = [tok.encode(c, add_special_tokens=False) for c in doc_chunks]
        doc_ids = [t for ct in chunk_toks for t in ct]
        pos = 0
        for ct in chunk_toks:
            s, e = pos, pos + len(ct)
            pos = e
            if len(doc_ids) == 0 or s == e:
                seq = [cls_id] + instr_ids + [sep_id]
                seqs.append(seq)
                spans.append((pre, pre))
                continue
            a, b = max(0, s - m), min(len(doc_ids), e + m)
            if a <= H:
                body = doc_ids[0:b]
                ps, pe = pre + s, pre + e
            else:
                body = doc_ids[0:H] + [sep_id] + doc_ids[a:b]
                ps, pe = pre + H + 1 + (s - a), pre + H + 1 + (e - a)
            seq = [cls_id] + instr_ids + body + [sep_id]
            if len(seq) > max_length:
                seq = seq[: max_length - 1] + [sep_id]
                ps = min(ps, max_length - 2)
                pe = min(pe, max_length - 1)
            seqs.append(seq)
            spans.append((ps, max(pe, ps + 1)))
    return seqs, spans


@torch.no_grad()
def encode_jina3_n2_with_tokens(tok, model, docs: list[list[str]], H: int = H_HEAD, m: int = M_MARGIN, max_length: int = 8192):
    """Run N2 forward passes and extract BOTH pooled Z_n2 and chunk content token states H_n2."""
    tid = model._adaptation_map["retrieval.passage"]
    pad_id = tok.pad_token_id
    seqs, spans = build_n2_sequences(tok, docs, H=H, m=m, max_length=max_length)

    order = sorted(range(len(seqs)), key=lambda idx: -len(seqs[idx]))
    Z_out = torch.empty((len(seqs), 1024), dtype=torch.float16)
    H_out = [None] * len(seqs)
    budget = 16384
    batch, mx = [], 0

    def run_batch(b):
        L = max(len(seqs[idx]) for idx in b)
        inp = torch.full((len(b), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, idx in enumerate(b):
            sq = seqs[idx]
            inp[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
            mask[r, : len(sq)] = 1
        inp, mask = inp.to(DEV), mask.to(DEV)
        am = torch.full((len(b),), tid, dtype=torch.int32, device=DEV)
        h = model(input_ids=inp, attention_mask=mask, adapter_mask=am)[0].float()
        for r, idx in enumerate(b):
            ps, pe = spans[idx]
            if pe <= ps:
                v = F.normalize(h[r, : mask[r].sum()].mean(0, keepdim=True), dim=-1).half().cpu()
                Z_out[idx] = v[0]
                H_out[idx] = v
            else:
                seg = h[r, ps:pe]
                Z_out[idx] = F.normalize(seg.mean(dim=0, keepdim=True), dim=-1)[0].half().cpu()
                H_out[idx] = F.normalize(seg, dim=-1).half().cpu()

    for idx in order:
        l = len(seqs[idx])
        mm = max(mx, l)
        if batch and (mm * (len(batch) + 1) > budget or mm * mm * (len(batch) + 1) > 8192 * 8192):
            run_batch(batch)
            batch, mx = [idx], l
        else:
            batch.append(idx)
            mx = mm
    if batch:
        run_batch(batch)
    return Z_out, H_out, seqs, spans


# ---------------------------------------------------------------------------
# Z-Max Stage 1 & Global / Top-K Sparse Token Scoring + SQ4
# ---------------------------------------------------------------------------
def zmax_sampled(Sn: torch.Tensor, S2: torch.Tensor, K: int = 1000, pool_n: int = 100, seed: int = 0) -> torch.Tensor:
    """Exact match to fusion_topn.py zmax_sampled (with M<=100 handling)."""
    M = Sn.shape[1]
    if M <= pool_n:
        zn = (Sn - Sn.mean(1, keepdim=True)) / (Sn.std(1, keepdim=True) + 1e-9)
        z2 = (S2 - S2.mean(1, keepdim=True)) / (S2.std(1, keepdim=True) + 1e-9)
        return torch.maximum(zn, z2)
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(M, generator=g)[: min(K, M)].to(Sn.device)

    def norm(S):
        smp = S[:, idx]
        return (S - smp.mean(1, keepdim=True)) / (smp.std(1, keepdim=True) + 1e-9)

    n = min(pool_n, M)
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(n, dim=1).indices, True)
    pool.scatter_(1, S2.topk(n, dim=1).indices, True)
    return torch.where(pool, torch.maximum(norm(Sn), norm(S2)), torch.full_like(Sn, -1e9))


def fuse_scores(S_a: torch.Tensor, S_b: torch.Tensor, alpha: float = ALPHA, mode: str = "avg") -> torch.Tensor:
    za = (S_a - S_a.mean(dim=1, keepdim=True)) / S_a.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
    zb = (S_b - S_b.mean(dim=1, keepdim=True)) / S_b.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
    if mode == "max":
        return torch.maximum(za, zb)
    return alpha * za + (1.0 - alpha) * zb


def quantize_sq4(H_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N_tok, d = H_all.shape
    vmin = torch.full((d,), float("inf"), dtype=torch.float32)
    vmax = torch.full((d,), float("-inf"), dtype=torch.float32)
    for s0 in range(0, N_tok, SLICE_TOK):
        blk = H_all[s0 : min(N_tok, s0 + SLICE_TOK)].float()
        vmin = torch.minimum(vmin, blk.min(dim=0).values)
        vmax = torch.maximum(vmax, blk.max(dim=0).values)
    scale = ((vmax - vmin) / 15.0).clamp(min=1e-6)
    q = torch.empty((N_tok, d), dtype=torch.uint8)
    for s0 in range(0, N_tok, SLICE_TOK):
        s1 = min(N_tok, s0 + SLICE_TOK)
        q[s0:s1] = torch.clamp(torch.round((H_all[s0:s1].float() - vmin) / scale), 0, 15).to(torch.uint8)
    return q, vmin.half(), scale.half()


def storage_mib(M: int, d: int, N_tok: int) -> dict:
    orig_b = M * d * 2
    n2_2x_b = 2 * M * d * 2
    full_b = N_tok * d * 2 + N_tok * 4 + M * d * 2
    sq4_b = (N_tok * d) // 2 + 2 * d * 4 + N_tok * 4 + M * d * 2
    mib = 1024.0 * 1024.0
    return {
        "orig_MiB": round(orig_b / mib, 2),
        "n2_2x_MiB": round(n2_2x_b / mib, 2),
        "full_fp16_MiB": round(full_b / mib, 2),
        "sq4_MiB": round(sq4_b / mib, 2),
        "sq4_savings_pct": round(100.0 * (1.0 - sq4_b / max(full_b, 1)), 1),
    }


@torch.no_grad()
def sparse_token_scores_exact(
    q_tok_list: list[torch.Tensor],
    H_all: torch.Tensor,
    tok2mem: torch.Tensor,
    M: int,
    topk: int = TOPK,
    sq4_params: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, float]:
    N_tok = H_all.shape[0]
    Q = len(q_tok_list)
    k_eff = min(topk, N_tok)
    n_q_list = [q.shape[0] for q in q_tok_list]
    sq4_min = sq4_params[0].to(DEV, dtype=torch.float16).unsqueeze(0) if sq4_params is not None else None
    sq4_scale = sq4_params[1].to(DEV, dtype=torch.float16).unsqueeze(0) if sq4_params is not None else None

    # Partition queries into contiguous batches so query tokens <= Q_TOK_BUDGET (~1 GiB max sim matrix)
    q_batches = []
    qb_start, cur_toks = 0, 0
    for qi, nq in enumerate(n_q_list):
        if qi > qb_start and cur_toks + nq > Q_TOK_BUDGET:
            q_batches.append((qb_start, qi))
            qb_start, cur_toks = qi, nq
        else:
            cur_toks += nq
    if qb_start < Q:
        q_batches.append((qb_start, Q))

    S_out = torch.empty((Q, M), dtype=torch.float32, device="cpu")
    if DEV == "cuda":
        torch.cuda.synchronize()
    t_s = time.perf_counter()

    for qb0, qb1 in q_batches:
        q_cat = torch.cat(q_tok_list[qb0:qb1], dim=0).to(DEV, dtype=torch.float16)
        nq_b = q_cat.shape[0]
        best_vals = torch.full((nq_b, k_eff), -1e4, device=DEV, dtype=torch.float16)
        best_idx = torch.zeros((nq_b, k_eff), device=DEV, dtype=torch.int64)
        for s0 in range(0, N_tok, SLICE_TOK):
            s1 = min(N_tok, s0 + SLICE_TOK)
            blk = H_all[s0:s1].to(DEV, dtype=torch.float16)
            if sq4_params is not None:
                blk = blk * sq4_scale + sq4_min
            sim = q_cat @ blk.T
            kk = min(k_eff, s1 - s0)
            v_loc, i_loc = sim.topk(kk, dim=1)
            comb_v = torch.cat([best_vals, v_loc], dim=1)
            comb_i = torch.cat([best_idx, i_loc + s0], dim=1)
            best_vals, pick = comb_v.topk(k_eff, dim=1)
            best_idx = comb_i.gather(1, pick)

        floors = best_vals.min(dim=1).values.float().clamp(min=0.0)
        hit_mems = tok2mem[best_idx]
        vals_f = best_vals.float()

        pos = 0
        for qi in range(qb0, qb1):
            nq = n_q_list[qi]
            t_q = floors[pos : pos + nq]
            m_q = hit_mems[pos : pos + nq]
            v_q = vals_f[pos : pos + nq]
            row = torch.full((M,), float(t_q.mean().item()), device=DEV, dtype=torch.float32)
            excess = (v_q - t_q.unsqueeze(1)).clamp(min=0.0)
            buf = torch.zeros((nq, M), device=DEV, dtype=torch.float32)
            buf.scatter_reduce_(1, m_q.long(), excess, reduce="amax", include_self=True)
            row += buf.sum(dim=0) / float(nq)
            S_out[qi] = row.cpu()
            pos += nq

        del q_cat, best_vals, best_idx, floors, hit_mems, vals_f
        torch.cuda.empty_cache()

    if DEV == "cuda":
        torch.cuda.synchronize()
    ms_per_q = 1000.0 * (time.perf_counter() - t_s) / max(Q, 1)
    return S_out, ms_per_q


@torch.no_grad()
def rerank_topk_sparse(
    S_stage1: torch.Tensor,
    q_tok_list: list[torch.Tensor],
    H_mem_list: list[torch.Tensor],
    ks: tuple[int, ...] = KS_RERANK,
    alpha: float = ALPHA,
) -> dict:
    """Method A: Re-rank Stage-1 Top-K candidates with BeyondFinal sparse token matching (no full token index)."""
    Q, M = S_stage1.shape
    H_all_gpu = torch.cat(H_mem_list, dim=0).to(DEV, dtype=torch.float16)
    lengths = [h.shape[0] for h in H_mem_list]
    offsets = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    max_k = min(max(ks), M)
    top_vals, top_idx = S_stage1.topk(max_k, dim=1)
    top_idx_np = top_idx.cpu().numpy()
    top_vals_gpu = top_vals.to(DEV, dtype=torch.float32)
    q_gpu = [q.to(DEV, dtype=torch.float16) for q in q_tok_list]

    out_scores = {}
    t_match_k50 = []
    for K_req in ks:
        K = min(K_req, M)
        S_avg = torch.full((Q, M), -1e9, dtype=torch.float32)
        S_zmax = torch.full((Q, M), -1e9, dtype=torch.float32)
        S_sp_only = torch.full((Q, M), -1e9, dtype=torch.float32)
        for qi in range(Q):
            cands = top_idx_np[qi, :K]
            # Build slice token indices on CPU cleanly and transfer once
            idx_chunks = []
            tok_mem_local = []
            for li, m_id in enumerate(cands):
                a, b = int(offsets[m_id]), int(offsets[m_id + 1])
                idx_chunks.append(torch.arange(a, b, dtype=torch.long))
                tok_mem_local.append(torch.full((b - a,), li, dtype=torch.long))
            t_idx = torch.cat(idx_chunks).to(DEV)
            l_map = torch.cat(tok_mem_local).to(DEV)

            if K_req == 50 and qi < 200:
                if DEV == "cuda":
                    torch.cuda.synchronize()
                ts = time.perf_counter()

            cand_H = H_all_gpu[t_idx]  # [N_cand_tok, d]
            hq = q_gpu[qi]  # [n_q, d]
            sim = hq @ cand_H.T  # [n_q, N_cand_tok]
            kk = min(TOPK, cand_H.shape[0])
            bv, bi = sim.topk(kk, dim=1)
            floors = bv.min(dim=1).values.float().clamp(min=0.0)
            hm = l_map[bi]
            excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
            buf = torch.zeros((hq.shape[0], K), device=DEV, dtype=torch.float32)
            buf.scatter_reduce_(1, hm, excess, reduce="amax", include_self=True)
            s_sp = float(floors.mean().item()) + buf.sum(dim=0) / float(hq.shape[0])

            s_s1 = top_vals_gpu[qi, :K]
            z1 = (s_s1 - s_s1.mean()) / s_s1.std(unbiased=False).clamp(min=1e-6)
            z2 = (s_sp - s_sp.mean()) / s_sp.std(unbiased=False).clamp(min=1e-6)
            c_idx_cpu = torch.from_numpy(cands).long()
            S_avg[qi, c_idx_cpu] = (alpha * z1 + (1.0 - alpha) * z2).cpu()
            S_zmax[qi, c_idx_cpu] = torch.maximum(z1, z2).cpu()
            S_sp_only[qi, c_idx_cpu] = s_sp.cpu()

            if K_req == 50 and qi < 200:
                if DEV == "cuda":
                    torch.cuda.synchronize()
                t_match_k50.append(1000.0 * (time.perf_counter() - ts))

        out_scores[K_req] = {"avg": S_avg, "zmax": S_zmax, "sparse_only": S_sp_only}

    del H_all_gpu, q_gpu, top_vals_gpu
    torch.cuda.empty_cache()
    match_ms = round(float(np.median(t_match_k50)), 3) if t_match_k50 else 0.0
    return out_scores, match_ms


@torch.no_grad()
def measure_online_rerank_latency(
    tok, model, S_stage1: torch.Tensor, H_q_list: list[torch.Tensor],
    flat_texts: list[str], n2_seqs: list[list[int]], n2_spans: list[tuple[int, int]],
    ks: tuple[int, ...] = (20, 50), n_queries: int = 50,
) -> dict:
    """Measure real production Method A latency: Stage-1 dot product + online Jina-v3 forward on K texts + sparse match."""
    tid = model._adaptation_map["retrieval.passage"]
    pad_id = tok.pad_token_id
    n_instr = len(tok(J3_D_INSTR, add_special_tokens=False)["input_ids"])
    M = S_stage1.shape[1]
    Q_eval = min(n_queries, S_stage1.shape[0])
    res = {}

    for mode in ("naive", "n2"):
        res[mode] = {}
        for K in ks:
            kk = min(K, M)
            cands_all = S_stage1[:Q_eval].topk(kk, dim=1).indices.cpu().numpy()
            # Warmup 3 queries
            times_ms = []
            for qi in range(Q_eval):
                cands = cands_all[qi]
                if DEV == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                if mode == "naive":
                    seqs = tok([J3_D_INSTR + flat_texts[i] for i in cands], truncation=True, max_length=1024)["input_ids"]
                    L = max(len(x) for x in seqs)
                    inp = torch.full((kk, L), pad_id, dtype=torch.long)
                    msk = torch.zeros((kk, L), dtype=torch.long)
                    for r, sq in enumerate(seqs):
                        inp[r, : len(sq)] = torch.tensor(sq, dtype=torch.long)
                        msk[r, : len(sq)] = 1
                    # Bucket <=32 chunks per forward pass
                    tok_vecs, tok_mids = [], []
                    for s0 in range(0, kk, 32):
                        s1 = min(kk, s0 + 32)
                        am = torch.full((s1 - s0,), tid, dtype=torch.int32, device=DEV)
                        h = model(input_ids=inp[s0:s1].to(DEV), attention_mask=msk[s0:s1].to(DEV), adapter_mask=am)[0].float()
                        for r in range(s1 - s0):
                            sl = len(seqs[s0 + r])
                            cs = min(1 + n_instr, max(sl - 1, 1))
                            ce = max(cs + 1, sl - 1)
                            tok_vecs.append(F.normalize(h[r, cs:ce], dim=-1).half())
                            tok_mids.append(torch.full((ce - cs,), s0 + r, device=DEV, dtype=torch.long))
                else:
                    seqs = [n2_seqs[i] for i in cands]
                    sps = [n2_spans[i] for i in cands]
                    tok_vecs, tok_mids = [], []
                    # Sort by length for compact batching
                    ord_idx = sorted(range(kk), key=lambda r: len(seqs[r]))
                    for s0 in range(0, kk, 16):
                        sub = ord_idx[s0 : s0 + 16]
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
                bv, bi = sim.topk(min(TOPK, cand_H.shape[0]), dim=1)
                floors = bv.min(dim=1).values.float().clamp(min=0.0)
                excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
                buf = torch.zeros((hq.shape[0], kk), device=DEV, dtype=torch.float32)
                buf.scatter_reduce_(1, l_map[bi], excess, reduce="amax", include_self=True)
                _ = buf.sum(dim=0)

                if DEV == "cuda":
                    torch.cuda.synchronize()
                if qi >= 3:
                    times_ms.append(1000.0 * (time.perf_counter() - t0))
            res[mode][f"K{K}_p50_ms"] = round(float(np.median(times_ms)), 1)
            res[mode][f"K{K}_mean_ms"] = round(float(np.mean(times_ms)), 1)
    return res


def main():
    log(f"Start R70: N2 + BeyondFinal Hybrids (Jina-v3, offline) on {DEV}")
    tok = AutoTokenizer.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True)
    mod = AutoModel.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True).to(DEV).eval()

    if OUT_FILE.exists():
        out = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        out.setdefault("datasets", {})
        out.setdefault("online_latency_ms", {})
    else:
        out = {
            "paper_combo": "Hybrid N2 (head 128 + margin ±32) + BeyondFinal (k=64, floor t_i, alpha=0.5)",
            "datasets": {},
            "online_latency_ms": {},
        }

    for sname in ALL6:
        if sname in out["datasets"] and (sname not in ("football", "niti") or sname in out["online_latency_ms"]):
            log(f"Skipping cached dataset: {sname}")
            continue
        t0 = time.time()
        docs, labels, queries, gold = load_6set(sname)
        flat = [c for d in docs for c in d]
        kind = "mrr" if sname == "niti" else "ndcg"
        mkey = "MRR@10" if kind == "mrr" else "NDCG@10"

        log(f"\n=== Dataset: {sname} ({len(flat)} chunks, {len(queries)} queries) ===")
        Zq, Hq = encode_jina3_with_tokens(tok, mod, queries, task="query", max_length=512)
        Zn, Hn = encode_jina3_with_tokens(tok, mod, flat, task="passage", max_length=1024)
        Z2, H2, n2_seqs, n2_spans = encode_jina3_n2_with_tokens(tok, mod, docs, H=H_HEAD, m=M_MARGIN, max_length=8192)

        # Stage-1 & baseline score matrices [Q, M]
        Sn = (Zq.to(DEV, dtype=torch.float16) @ Zn.to(DEV, dtype=torch.float16).T).float().cpu()
        S2 = (Zq.to(DEV, dtype=torch.float16) @ Z2.to(DEV, dtype=torch.float16).T).float().cpu()
        S_zn2 = zmax_sampled(Sn, S2, K=1000, pool_n=100, seed=0)

        m_naive = eval_metrics(Sn, labels, gold, kind)
        m_n2 = eval_metrics(S2, labels, gold, kind)
        m_zn2 = eval_metrics(S_zn2, labels, gold, kind)
        log(f"  Stage-1: Naive={m_naive[mkey]:.2f} | N2={m_n2[mkey]:.2f} | z(n,N2)={m_zn2[mkey]:.2f}")

        # Full R69 baseline (BF_Naive)
        M_chunks = len(flat)
        Hn_all = torch.cat(Hn, dim=0)
        tok2mem_n = torch.tensor([mi for mi, h in enumerate(Hn) for _ in range(h.shape[0])], dtype=torch.int32, device=DEV)
        S_sp_n, bf_n_ms = sparse_token_scores_exact(Hq, Hn_all, tok2mem_n, M_chunks, TOPK)
        S_bf_n = fuse_scores(Sn, S_sp_n, ALPHA, "avg")
        m_bf_n = eval_metrics(S_bf_n, labels, gold, kind)
        del tok2mem_n, Hn_all
        torch.cuda.empty_cache()

        # Method B: Full Token-Level N2-BF (using H_n2 contextualized by head 128 + ±32)
        H2_all = torch.cat(H2, dim=0)
        N_tok_n2 = H2_all.shape[0]
        tok2mem_2 = torch.tensor([mi for mi, h in enumerate(H2) for _ in range(h.shape[0])], dtype=torch.int32, device=DEV)
        S_sp_2, bf_2_ms = sparse_token_scores_exact(Hq, H2_all, tok2mem_2, M_chunks, TOPK)
        H2_sq4, smin2, ssc2 = quantize_sq4(H2_all)
        S_sp_2_sq4, bf_2_sq4_ms = sparse_token_scores_exact(Hq, H2_sq4, tok2mem_2, M_chunks, TOPK, sq4_params=(smin2, ssc2))
        del tok2mem_2, H2_all, H2_sq4, smin2, ssc2
        torch.cuda.empty_cache()

        S_n2bf_pool = fuse_scores(S2, S_sp_2, ALPHA, "avg")
        S_n2bf_zn2 = fuse_scores(S_zn2, S_sp_2, ALPHA, "avg")
        S_n2bf_zmax = fuse_scores(S_zn2, S_sp_2, ALPHA, "max")
        S_n2bf_sq4 = fuse_scores(S_zn2, S_sp_2_sq4, ALPHA, "avg")

        m_b_sp = eval_metrics(S_sp_2, labels, gold, kind)
        m_b_pool = eval_metrics(S_n2bf_pool, labels, gold, kind)
        m_b_zn2 = eval_metrics(S_n2bf_zn2, labels, gold, kind)
        m_b_zmax = eval_metrics(S_n2bf_zmax, labels, gold, kind)
        m_b_sq4 = eval_metrics(S_n2bf_sq4, labels, gold, kind)
        log(f"  Method B (Full N2-BF): Sparse={m_b_sp[mkey]:.2f} | +N2={m_b_pool[mkey]:.2f} | +z(n,N2)={m_b_zn2[mkey]:.2f} | zmax={m_b_zmax[mkey]:.2f} | SQ4={m_b_sq4[mkey]:.2f}")

        # Method A: Stage-1 z(n, N2) Top-K Rerank (with H_naive and H_n2)
        rerank_n, match_n_ms = rerank_topk_sparse(S_zn2, Hq, Hn, KS_RERANK, ALPHA)
        rerank_2, match_2_ms = rerank_topk_sparse(S_zn2, Hq, H2, KS_RERANK, ALPHA)

        method_a_res = {}
        eval_rr = {}
        for K in KS_RERANK:
            r_stage1_k = recall_at_k(S_zn2, labels, gold, K)
            m_rn_avg = eval_metrics(rerank_n[K]["avg"], labels, gold, kind)
            m_rn_zmax = eval_metrics(rerank_n[K]["zmax"], labels, gold, kind)
            m_rn_sp = eval_metrics(rerank_n[K]["sparse_only"], labels, gold, kind)
            m_r2_avg = eval_metrics(rerank_2[K]["avg"], labels, gold, kind)
            m_r2_zmax = eval_metrics(rerank_2[K]["zmax"], labels, gold, kind)
            m_r2_sp = eval_metrics(rerank_2[K]["sparse_only"], labels, gold, kind)
            method_a_res[f"K{K}"] = {
                "stage1_zN2_RecallAtK": r_stage1_k,
                "NaiveTok_avg": m_rn_avg[mkey],
                "NaiveTok_zmax": m_rn_zmax[mkey],
                "NaiveTok_sparseOnly": m_rn_sp[mkey],
                "N2Tok_avg": m_r2_avg[mkey],
                "N2Tok_zmax": m_r2_zmax[mkey],
                "N2Tok_sparseOnly": m_r2_sp[mkey],
            }
            if K == 50:
                eval_rr = {"rn_avg": m_rn_avg, "r2_avg": m_r2_avg}
            log(
                f"  Method A (K={K:3d}, R@K={r_stage1_k:5.1f}): "
                f"NaiveTok avg={m_rn_avg[mkey]:5.2f} zmax={m_rn_zmax[mkey]:5.2f} | "
                f"N2Tok avg={m_r2_avg[mkey]:5.2f} zmax={m_r2_zmax[mkey]:5.2f}"
            )

        # Online rerank latency on football and niti
        if sname in ("football", "niti"):
            lat = measure_online_rerank_latency(tok, mod, S_zn2, Hq, flat, n2_seqs, n2_spans, ks=(20, 50), n_queries=50)
            out["online_latency_ms"][sname] = lat
            log(f"  Online Rerank Latency [{sname}]: {lat}")

        stor = storage_mib(M_chunks, 1024, N_tok_n2)
        out["datasets"][sname] = {
            "metric": mkey,
            "n_chunks": M_chunks,
            "n_queries": len(queries),
            "n_tokens_n2_chunkspan": N_tok_n2,
            "baselines": {
                "Naive": m_naive[mkey],
                "N2": m_n2[mkey],
                "z_n_N2": m_zn2[mkey],
                "BF_Naive_FP16": m_bf_n[mkey],
            },
            "method_A_rerank_2x_storage": method_a_res,
            "method_B_full_N2_BF": {
                "N2_BF_SparseOnly": m_b_sp[mkey],
                "N2_BF_pool": m_b_pool[mkey],
                "N2_BF_zN2": m_b_zn2[mkey],
                "N2_BF_zmax": m_b_zmax[mkey],
                "N2_BF_SQ4": m_b_sq4[mkey],
            },
            "CIs_95": {
                "MethodA_K50_N2Tok_minus_zN2": bootstrap_ci(eval_rr["r2_avg"]["primary_arr"] - m_zn2["primary_arr"]),
                "MethodA_K50_N2Tok_minus_BFNaive": bootstrap_ci(eval_rr["r2_avg"]["primary_arr"] - m_bf_n["primary_arr"]),
                "MethodA_K50_NaiveTok_minus_zN2": bootstrap_ci(eval_rr["rn_avg"]["primary_arr"] - m_zn2["primary_arr"]),
                "MethodA_K50_NaiveTok_minus_BFNaive": bootstrap_ci(eval_rr["rn_avg"]["primary_arr"] - m_bf_n["primary_arr"]),
                "MethodB_N2BF_minus_zN2": bootstrap_ci(m_b_zn2["primary_arr"] - m_zn2["primary_arr"]),
                "MethodB_N2BF_minus_BFNaive": bootstrap_ci(m_b_zn2["primary_arr"] - m_bf_n["primary_arr"]),
            },
            "storage": stor,
            "search_ms_per_query": {
                "bf_naive_fp16_gpu": round(bf_n_ms, 3),
                "n2bf_fp16_gpu": round(bf_2_ms, 3),
                "n2bf_sq4_gpu": round(bf_2_sq4_ms, 3),
                "rerank_K50_match_only_naive_tok": match_n_ms,
                "rerank_K50_match_only_n2_tok": match_2_ms,
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }

        del Sn, S2, S_zn2, Zq, Zn, Z2, Hq, Hn, H2, n2_seqs, n2_spans
        gc.collect()
        torch.cuda.empty_cache()
        OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary averages across ConTEB 5 and All 6
    def _summary(keys_list):
        dsets = out["datasets"]
        return {
            "Naive": round(float(np.mean([dsets[s]["baselines"]["Naive"] for s in keys_list])), 2),
            "z_n_N2": round(float(np.mean([dsets[s]["baselines"]["z_n_N2"] for s in keys_list])), 2),
            "BF_Naive_FP16": round(float(np.mean([dsets[s]["baselines"]["BF_Naive_FP16"] for s in keys_list])), 2),
            "MethodA_K50_NaiveTok": round(float(np.mean([dsets[s]["method_A_rerank_2x_storage"]["K50"]["NaiveTok_avg"] for s in keys_list])), 2),
            "MethodA_K50_N2Tok": round(float(np.mean([dsets[s]["method_A_rerank_2x_storage"]["K50"]["N2Tok_avg"] for s in keys_list])), 2),
            "MethodA_K100_N2Tok": round(float(np.mean([dsets[s]["method_A_rerank_2x_storage"]["K100"]["N2Tok_avg"] for s in keys_list])), 2),
            "MethodB_N2_BF_Sparse": round(float(np.mean([dsets[s]["method_B_full_N2_BF"]["N2_BF_SparseOnly"] for s in keys_list])), 2),
            "MethodB_N2_BF_zN2": round(float(np.mean([dsets[s]["method_B_full_N2_BF"]["N2_BF_zN2"] for s in keys_list])), 2),
            "MethodB_N2_BF_SQ4": round(float(np.mean([dsets[s]["method_B_full_N2_BF"]["N2_BF_SQ4"] for s in keys_list])), 2),
        }

    out["summary"] = {
        "conteb5_mean": _summary(CONTEB5),
        "all6_mean": _summary(ALL6),
    }
    out["total_elapsed_sec"] = round(time.time() - T0, 1)
    log(f"\nALL6 Mean Summary: {out['summary']['all6_mean']}")

    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG_FILE.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
    log(f"Saved {OUT_FILE} and {LOG_FILE}")


if __name__ == "__main__":
    main()
