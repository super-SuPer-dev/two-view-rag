"""Clean implementation & reproduction of Beyond the Final Embedding: Retrieving Memories from Token-Level Evidence
(Luo et al., arXiv:2610.13277v3, 7 Nov 2026) — Training-free Mode (Eq. 1–3) + SQ4 Compression.

หลักการตาม paper (Section 3.1–3.3, Appendix A, Appendix E):
  1) ผ่าน encoder แช่แข็ง 1 ครั้งได้ทั้ง native pooled vector z (L2-norm) และ final-layer contextual token states H
     เฉพาะตำแหน่ง content tokens (ตัด prefix/instruction, padding และ special tokens ออก) แล้ว L2-norm เก็บเป็น FP16
  2) Global Sparse Token Matching (Eq. 2 — ใช้ exact top-k = 64 บน GPU แบบแบ่ง slice 65k tokens เพื่อไม่ให้เกิน VRAM):
     t_i = max(min_{h in R_i} (h_{q,i}^T h), 0)
     s_sparse(q, m) = (1/n_q) * sum_i max(t_i, max_{j: h_{m,j} in R_i} h_{q,i}^T h_{m,j})
  3) Local–Global Fusion (Eq. 3):
     z-score standardization ต่อ query บนแต่ละสาขา แล้วรวม s_fused = alpha * z_pool + (1 - alpha) * z_sparse (alpha = 0.5)
  4) SQ4 (4-bit Scalar Quantization) + วัด storage (MiB) และ latency (ms/query)

การทดลอง:
  - ส่วน A (เทียบผลใน paper Table 8–9): Qwen3-Embedding-8B (4-bit NF4) บน LMEB overlap sets ที่มีในเครื่อง
    คือ ESG-Reports (3,702 chunks, 36 Qs) และ COVID-QA (3,351 chunks, 1,111 Qs) พร้อม SQ4
  - ส่วน B (เทียบกับงานของเรา): jina-embeddings-v3 บน ConTEB 5 ชุด + NitiBench (MAXQ=3000)
    เทียบ Original (Naive), Sparse-only, BeyondFinal-TF (FP16), BeyondFinal-TF (SQ4)
    และทดสอบ Late-BF (ใช้ token states จาก Late Chunking บน insurance, football, niti)

รัน (จาก std_rag_bench/):
  .venv/Scripts/python.exe -u exp/05_rule_extend/beyondfinal_eval.py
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
LOG_FILE = RES / "beyondfinal_log.txt"
OUT_FILE = RES / "beyondfinal_repro.json"
ESG_CACHE = RES / "esg_cache.json"

ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
PART = ARGS.get("part", "all")  # qwen8b | jina3 | all

JINA3_ID = "jinaai/jina-embeddings-v3"
J3_Q_INSTR = "Represent the query for retrieving evidence documents: "
J3_D_INSTR = "Represent the document for retrieval: "

QWEN8B_ID = "Qwen/Qwen3-Embedding-8B"
QWEN_TASK = "Given a web search query, retrieve relevant passages that answer the query"

CONTEB5 = ["football", "geography", "insurance", "covid-qa", "narrative-qa"]
ALL6 = CONTEB5 + ["niti"]
MAXQ = 3000
TOPK = 64
ALPHA = 0.5
SLICE_TOK = 65536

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
# Metrics (Capped Recall@10, NDCG@10, MRR@10)
# ---------------------------------------------------------------------------
def eval_metrics(scores: torch.Tensor, labels: np.ndarray, gold: list[set], primary_kind: str = "ndcg") -> dict:
    """scores: [Q, M] float tensor on CPU/GPU."""
    top = scores.topk(min(10, scores.shape[1]), dim=1).indices.cpu().numpy()
    ndcgs, recalls, mrrs = [], [], []
    for r, g in zip(top, gold):
        g_size = max(1, len(g))
        # Recall@10 (capped at min(|g|, 10))
        hits = sum(1 for x in labels[r] if x in g)
        recalls.append(100.0 * min(hits, min(10, g_size)) / min(10, g_size))
        # NDCG@10
        dcg = sum(1.0 / math.log2(rank + 1) for rank, x in enumerate(labels[r], 1) if x in g)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(10, g_size) + 1))
        ndcgs.append(100.0 * (dcg / idcg if idcg > 0 else 0.0))
        # MRR@10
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


# ---------------------------------------------------------------------------
# Exact Eq. 2–3 Sparse Token Matching + SQ4 Compression
# ---------------------------------------------------------------------------
@torch.no_grad()
def sparse_token_scores_exact(
    q_tok_list: list[torch.Tensor],  # each FP16 [n_q, d] on CPU
    H_all: torch.Tensor,             # FP16 [N_tok, d] or uint8 if sq4
    tok2mem: torch.Tensor,           # int32 [N_tok] on GPU
    M: int,
    topk: int = TOPK,
    sq4_params: tuple[torch.Tensor, torch.Tensor] | None = None,
    use_floor: bool = True,
) -> tuple[torch.Tensor, float]:
    """Exact Global Sparse Token Matching (Eq. 2) on GPU, sliced over SLICE_TOK tokens.
    Returns (s_sparse [Q, M] on CPU, search_ms_per_query)."""
    N_tok = H_all.shape[0]
    Q = len(q_tok_list)
    k_eff = min(topk, N_tok)

    # Concatenate all query tokens to batch GPU matmul
    q_cat = torch.cat([q for q in q_tok_list], dim=0).to(DEV, dtype=torch.float16)  # [N_q_tot, d]
    n_q_list = [q.shape[0] for q in q_tok_list]
    N_q_tot = q_cat.shape[0]
    sq4_min = sq4_params[0].to(DEV, dtype=torch.float16).unsqueeze(0) if sq4_params is not None else None
    sq4_scale = sq4_params[1].to(DEV, dtype=torch.float16).unsqueeze(0) if sq4_params is not None else None

    def run_all_queries():
        best_vals = torch.full((N_q_tot, k_eff), -1e4, device=DEV, dtype=torch.float16)
        best_idx = torch.zeros((N_q_tot, k_eff), device=DEV, dtype=torch.int64)
        for s0 in range(0, N_tok, SLICE_TOK):
            s1 = min(N_tok, s0 + SLICE_TOK)
            if sq4_params is None:
                blk = H_all[s0:s1].to(DEV, dtype=torch.float16)
            else:
                blk = H_all[s0:s1].to(DEV, dtype=torch.float16) * sq4_scale + sq4_min
            sim = q_cat @ blk.T  # [N_q_tot, slice]
            kk = min(k_eff, s1 - s0)
            v_loc, i_loc = sim.topk(kk, dim=1)
            i_glob = i_loc + s0
            comb_v = torch.cat([best_vals, v_loc], dim=1)
            comb_i = torch.cat([best_idx, i_glob], dim=1)
            best_vals, pick = comb_v.topk(k_eff, dim=1)
            best_idx = comb_i.gather(1, pick)

        # Fallback floor t_i = [min_{h in R_i} h_q^T h]_+ (or 0 when use_floor=False ablation)
        if use_floor:
            floors = best_vals.min(dim=1).values.float().clamp(min=0.0)  # [N_q_tot]
        else:
            floors = torch.zeros(N_q_tot, device=DEV, dtype=torch.float32)
        hit_mems = tok2mem[best_idx]  # [N_q_tot, k_eff]
        vals_f = best_vals.float()

        # Aggregate exact Eq. 2 per query: base = mean_i t_i; excess sum / n_q
        S_out = torch.empty((Q, M), dtype=torch.float32, device="cpu")
        pos = 0
        for qi, nq in enumerate(n_q_list):
            t_q = floors[pos : pos + nq]              # [nq]
            m_q = hit_mems[pos : pos + nq]            # [nq, k_eff]
            v_q = vals_f[pos : pos + nq]              # [nq, k_eff]
            base = float(t_q.mean().item())
            row = torch.full((M,), base, device=DEV, dtype=torch.float32)

            # For each query token i, memory m gets max_{j in R_i: mem(j)=m} v - t_i (if > 0)
            excess = (v_q - t_q.unsqueeze(1)).clamp(min=0.0)  # [nq, k_eff]
            # Vectorize per-token scatter_reduce('amax') over unique hits using [nq, M] is tiny for Q<=3000 only if row-by-row:
            # Allocate a single [nq, M] zero buffer on GPU (~40*50000*4 = 8 MB) -> amax scatter is instant!
            buf = torch.zeros((nq, M), device=DEV, dtype=torch.float32)
            buf.scatter_reduce_(1, m_q.long(), excess, reduce="amax", include_self=True)
            row += buf.sum(dim=0) / float(nq)
            S_out[qi] = row.cpu()
            pos += nq
        return S_out

    # Warm-up + timed measurement
    if DEV == "cuda":
        torch.cuda.synchronize()
    t_s = time.perf_counter()
    S_sparse = run_all_queries()
    if DEV == "cuda":
        torch.cuda.synchronize()
    ms_per_q = 1000.0 * (time.perf_counter() - t_s) / max(Q, 1)
    return S_sparse, ms_per_q


def fuse_scores(S_pool: torch.Tensor, S_sparse: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    zp = (S_pool - S_pool.mean(dim=1, keepdim=True)) / S_pool.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
    zs = (S_sparse - S_sparse.mean(dim=1, keepdim=True)) / S_sparse.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
    return alpha * zp + (1.0 - alpha) * zs


def quantize_sq4(H_all: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-dimension asymmetric 4-bit scalar quantization (FAISS QT_4bit style) in [0, 15].
    Chunked over 65,536 rows to avoid large float32 CPU allocations. Returns (uint8_q, vmin_fp16, scale_fp16)."""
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
        blk = H_all[s0:s1].float()
        q[s0:s1] = torch.clamp(torch.round((blk - vmin) / scale), 0, 15).to(torch.uint8)
    return q, vmin.half(), scale.half()


def storage_mib(M: int, d: int, N_tok: int) -> dict:
    # Paper Appendix E counts: pooled vectors + token vectors + token-to-memory int32 IDs
    orig_b = M * d * 2  # FP16 single-vector
    full_b = N_tok * d * 2 + N_tok * 4 + M * d * 2
    sq4_b = (N_tok * d) // 2 + 2 * d * 4 + N_tok * 4 + M * d * 2
    mib = 1024.0 * 1024.0
    return {
        "orig_MiB": round(orig_b / mib, 2),
        "full_fp16_MiB": round(full_b / mib, 2),
        "sq4_MiB": round(sq4_b / mib, 2),
        "sq4_savings_pct": round(100.0 * (1.0 - sq4_b / max(full_b, 1)), 1),
    }


# ---------------------------------------------------------------------------
# Extract Pooled + Content Token States (Jina-v3 & Qwen3-8B)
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
            # [CLS] + n_instr prefix tokens ... content ... [SEP]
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


@torch.no_grad()
def encode_jina3_late_with_tokens(tok, model, docs: list[list[str]], max_length: int = 8192):
    """Extract Late Chunking chunk embeddings AND content token states from full-doc forward pass."""
    tid = model._adaptation_map["retrieval.passage"]
    pad_id, cls_id, sep_id = tok.pad_token_id, tok.cls_token_id, tok.sep_token_id
    instr_ids = tok(J3_D_INSTR, add_special_tokens=False)["input_ids"]
    pre_len = 1 + len(instr_ids)

    Z_list, H_list = [], []
    for doc_chunks in docs:
        # Tokenize chunks individually then concatenate with char boundaries tracked by chunk token lengths
        chunk_toks = [tok.encode(c, add_special_tokens=False) for c in doc_chunks]
        flat = [t for ct in chunk_toks for t in ct]
        # Build sliding macro-windows if > max_length - pre_len - 1
        win_cap = max_length - pre_len - 1
        if len(flat) <= win_cap:
            windows = [(0, len(flat))]
        else:
            ov = 256
            windows = []
            s = 0
            while s < len(flat):
                e = min(len(flat), s + win_cap)
                windows.append((s, e))
                if e == len(flat):
                    break
                s = e - ov

        doc_H = torch.empty((len(flat), 1024), dtype=torch.float32)
        filled = torch.zeros(len(flat), dtype=torch.bool)
        for ws, we in windows:
            seq = [cls_id] + instr_ids + flat[ws:we] + [sep_id]
            inp = torch.tensor([seq], dtype=torch.long, device=DEV)
            mask = torch.ones_like(inp)
            am = torch.tensor([tid], dtype=torch.int32, device=DEV)
            h = model(input_ids=inp, attention_mask=mask, adapter_mask=am)[0].float()[0]
            seg = h[pre_len : pre_len + (we - ws)].cpu()
            # Keep non-overlapping core from second window onward
            if ws == 0:
                doc_H[ws:we] = seg
                filled[ws:we] = True
            else:
                # only overwrite unfilled tail
                un = ~filled[ws:we]
                doc_H[ws:we][un] = seg[un]
                filled[ws:we] = True

        pos = 0
        for ct in chunk_toks:
            n = len(ct)
            if n == 0:
                v = torch.zeros(1024, dtype=torch.float16)
                v[0] = 1.0
                Z_list.append(v)
                H_list.append(v.unsqueeze(0))
                continue
            seg = doc_H[pos : pos + n]
            pos += n
            z = F.normalize(seg.mean(dim=0, keepdim=True), dim=-1)[0].half()
            tok_h = F.normalize(seg, dim=-1).half()
            Z_list.append(z)
            H_list.append(tok_h)
    return torch.stack(Z_list), H_list


@torch.inference_mode()
def encode_qwen8b_with_tokens(tok, model, texts: list[str], is_query: bool, max_length: int = 1024, max_btok: int = 6144):
    """Encode with Qwen3-Embedding-8B 4-bit: last valid token for z, content tokens (excl prefix/pad/EOS) for H."""
    assert tok.padding_side == "left", f"Expected left padding, got {tok.padding_side}"
    prefix = f"Instruct: {QWEN_TASK}\nQuery:" if is_query else ""
    prefix_len = len(tok.encode(prefix, add_special_tokens=False)) if prefix else 0
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    clean_texts = [prefix + t.replace("<|endoftext|>", "") for t in texts]
    est = [len(tok.encode(t, add_special_tokens=False)) + 2 for t in clean_texts]
    order = sorted(range(len(clean_texts)), key=lambda i: est[i])

    Z_out = torch.empty((len(texts), 4096), dtype=torch.float16)
    H_out = [None] * len(texts)

    batches, cur = [], []
    for idx in order:
        nxt = min(max_length, est[idx])
        if cur and (len(cur) >= 16 or (len(cur) + 1) * nxt > max_btok):
            batches.append(cur)
            cur = [idx]
        else:
            cur.append(idx)
    if cur:
        batches.append(cur)

    t0 = time.time()
    done = 0
    next_log = max(1, len(batches) // 5)
    for bi, idxs in enumerate(batches, 1):
        b = tok([clean_texts[i] for i in idxs], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(DEV)
        out = model(**b).last_hidden_state.float()  # [B, L, 4096], padding_side='left'
        z = F.normalize(out[:, -1], dim=-1).half().cpu()
        att = b["attention_mask"].cpu()
        ids_cpu = b["input_ids"].cpu()
        L = ids_cpu.shape[1]
        for r, idx in enumerate(idxs):
            Z_out[idx] = z[r]
            valid_start = int((att[r] == 0).sum().item())
            content_start = min(valid_start + prefix_len, L - 1)
            # Exclude trailing EOS/pad
            valid_end = L
            while valid_end > content_start and ids_cpu[r, valid_end - 1].item() in (eos_id, pad_id):
                valid_end -= 1
            if valid_end <= content_start:
                tok_h = z[r : r + 1]
            else:
                tok_h = F.normalize(out[r, content_start:valid_end], dim=-1).half().cpu()
            H_out[idx] = tok_h
        done += len(idxs)
        if len(idxs) and (bi % next_log == 0 or bi == len(batches)):
            dt = time.time() - t0
            log(f"    Qwen8B {'queries' if is_query else 'docs'}: {done}/{len(texts)} ({100*done/len(texts):4.1f}%) | {dt:.0f}s")
    return Z_out, H_out


def evaluate_beyondfinal(Z_q, H_q, Z_m, H_m, labels, gold, primary_kind="ndcg"):
    """Evaluate Original, Sparse-only, BeyondFinal-TF (FP16), and BeyondFinal-TF (SQ4)."""
    M, d = Z_m.shape
    H_all = torch.cat(H_m, dim=0)  # FP16 [N_tok, d] CPU
    N_tok = H_all.shape[0]
    tok2mem = torch.tensor([mi for mi, h in enumerate(H_m) for _ in range(h.shape[0])], dtype=torch.int32, device=DEV)

    # Pooled score timing & accuracy
    Z_m_gpu = Z_m.to(DEV, dtype=torch.float16)
    Z_q_gpu = Z_q.to(DEV, dtype=torch.float16)
    if DEV == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    S_pool = (Z_q_gpu @ Z_m_gpu.T).float().cpu()
    if DEV == "cuda":
        torch.cuda.synchronize()
    orig_ms_q = 1000.0 * (time.perf_counter() - t0) / max(len(H_q), 1)
    del Z_m_gpu, Z_q_gpu

    S_sparse, full_ms_q = sparse_token_scores_exact(H_q, H_all, tok2mem, M, TOPK, sq4_params=None, use_floor=True)
    S_fused = fuse_scores(S_pool, S_sparse, ALPHA)

    S_sparse_nf, _ = sparse_token_scores_exact(H_q, H_all, tok2mem, M, TOPK, sq4_params=None, use_floor=False)
    S_fused_nf = fuse_scores(S_pool, S_sparse_nf, ALPHA)

    H_sq4, sq4_min, sq4_sc = quantize_sq4(H_all)
    S_sparse_sq4, sq4_ms_q = sparse_token_scores_exact(H_q, H_sq4, tok2mem, M, TOPK, sq4_params=(sq4_min, sq4_sc), use_floor=True)
    S_fused_sq4 = fuse_scores(S_pool, S_sparse_sq4, ALPHA)

    m_orig = eval_metrics(S_pool, labels, gold, primary_kind)
    m_sp = eval_metrics(S_sparse, labels, gold, primary_kind)
    m_bf = eval_metrics(S_fused, labels, gold, primary_kind)
    m_nf = eval_metrics(S_fused_nf, labels, gold, primary_kind)
    m_sq4 = eval_metrics(S_fused_sq4, labels, gold, primary_kind)

    stor = storage_mib(M, d, N_tok)
    ci_prim = bootstrap_ci(m_bf["primary_arr"] - m_orig["primary_arr"])
    ci_rec = bootstrap_ci(m_bf["recall_arr"] - m_orig["recall_arr"])

    del tok2mem, H_all, H_sq4, sq4_min, sq4_sc
    torch.cuda.empty_cache()

    return {
        "n_memories": M,
        "n_queries": len(H_q),
        "n_tokens": N_tok,
        "avg_tok_per_mem": round(N_tok / max(M, 1), 1),
        "Original": {k: m_orig[k] for k in ("Recall@10", "NDCG@10", "MRR@10")},
        "SparseOnly": {k: m_sp[k] for k in ("Recall@10", "NDCG@10", "MRR@10")},
        "BeyondFinal_FP16": {k: m_bf[k] for k in ("Recall@10", "NDCG@10", "MRR@10")},
        "BeyondFinal_NoFloor": {k: m_nf[k] for k in ("Recall@10", "NDCG@10", "MRR@10")},
        "BeyondFinal_SQ4": {k: m_sq4[k] for k in ("Recall@10", "NDCG@10", "MRR@10")},
        "BF_minus_Orig_primary_CI": ci_prim,
        "BF_minus_Orig_recall_CI": ci_rec,
        "storage": stor,
        "search_ms_per_query": {
            "orig": round(orig_ms_q, 3),
            "full_fp16": round(full_ms_q, 3),
            "sq4": round(sq4_ms_q, 3),
        },
    }


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------
def load_esg():
    if ESG_CACHE.exists():
        c = json.loads(ESG_CACHE.read_text(encoding="utf-8"))
        return c["texts"], np.array(c["labels"], dtype=object), c["queries"], [set(g) for g in c["gold"]]
    import pandas as pd
    df_d = pd.read_parquet(DATA / "conteb/esg-reports_documents.parquet")
    df_q = pd.read_parquet(DATA / "conteb/esg-reports_queries.parquet")
    texts = df_d["chunk"].tolist()
    labels = df_d["chunk_id"].tolist()
    queries = df_q["query"].tolist()
    gold = [list(x) for x in df_q["chunk_ids"]]
    ESG_CACHE.write_text(json.dumps({"texts": texts, "labels": labels, "queries": queries, "gold": gold}, ensure_ascii=False), encoding="utf-8")
    return texts, np.array(labels, dtype=object), queries, [set(g) for g in gold]


def load_covid_qa():
    D = json.loads((DATA / "conteb.json").read_text(encoding="utf-8"))["covid-qa"]
    texts = [r["chunk"] for r in D["docs"]]
    labels = np.array([r["chunk_id"] for r in D["docs"]], dtype=object)
    queries = [q["query"] for q in D["queries"]]
    gold = [{q["chunk_id"]} for q in D["queries"]]
    return texts, labels, queries, gold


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


def main():
    log(f"Start R69 Beyond Final Embedding repro + 6-set comparison (part={PART}) on {DEV}")
    out = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else {}
    out["paper"] = "beyondfinal2026 (Luo et al., arXiv:2610.13277v3, 7 Nov 2026)"

    # ---------------- Part A: Qwen3-Embedding-8B (4-bit NF4) on ESG-Reports & COVID-QA ----------------
    if PART in ("all", "qwen8b"):
        from transformers import BitsAndBytesConfig
        log("Part A: Loading Qwen/Qwen3-Embedding-8B (4-bit NF4)...")
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        tok_q = AutoTokenizer.from_pretrained(QWEN8B_ID, padding_side="left", local_files_only=True)
        mod_q = AutoModel.from_pretrained(QWEN8B_ID, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True).eval()

        out["lmeb_qwen8b"] = {}
        for dname, loader in [("esg-reports", load_esg), ("covid-qa", load_covid_qa)]:
            t0 = time.time()
            texts, labels, queries, gold = loader()
            log(f"  Encoding {dname} ({len(texts)} chunks, {len(queries)} queries) with Qwen3-8B...")
            Z_q, H_q = encode_qwen8b_with_tokens(tok_q, mod_q, queries, is_query=True, max_length=512)
            Z_m, H_m = encode_qwen8b_with_tokens(tok_q, mod_q, texts, is_query=False, max_length=1024)
            res = evaluate_beyondfinal(Z_q, H_q, Z_m, H_m, labels, gold, "ndcg")
            res["elapsed_sec"] = round(time.time() - t0, 1)
            out["lmeb_qwen8b"][dname] = res
            log(
                f"  [Qwen3-8B {dname}] Orig R@10={res['Original']['Recall@10']:.1f}/N@10={res['Original']['NDCG@10']:.1f} -> "
                f"BF-TF R@10={res['BeyondFinal_FP16']['Recall@10']:.1f}/N@10={res['BeyondFinal_FP16']['NDCG@10']:.1f} "
                f"({res['BF_minus_Orig_primary_CI']['diff']:+.1f} N@10) | SQ4 R@10={res['BeyondFinal_SQ4']['Recall@10']:.1f}/N@10={res['BeyondFinal_SQ4']['NDCG@10']:.1f} | "
                f"MiB {res['storage']['orig_MiB']} -> {res['storage']['full_fp16_MiB']} (SQ4 {res['storage']['sq4_MiB']})"
            )

        out["qwen8b_elapsed_sec"] = round(time.time() - T0, 1)
        del mod_q, tok_q
        gc.collect()
        torch.cuda.empty_cache()
        OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- Part B: jina-embeddings-v3 on ConTEB 5 + NitiBench + ESG-Reports ----------------
    if PART in ("all", "jina3"):
        log("Part B: Loading jinaai/jina-embeddings-v3...")
        tok_j3 = AutoTokenizer.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True)
        mod_j3 = AutoModel.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True).to(DEV).eval()

        texts_esg, lab_esg, q_esg, g_esg = load_esg()
        Zq, Hq = encode_jina3_with_tokens(tok_j3, mod_j3, q_esg, task="query", max_length=512)
        Zm, Hm = encode_jina3_with_tokens(tok_j3, mod_j3, texts_esg, task="passage", max_length=1024)
        out["esg_reports_jina3"] = evaluate_beyondfinal(Zq, Hq, Zm, Hm, lab_esg, g_esg, "ndcg")
        log(
            f"  [Jina-v3 esg-reports] Orig N@10={out['esg_reports_jina3']['Original']['NDCG@10']:.1f} -> "
            f"BF-TF N@10={out['esg_reports_jina3']['BeyondFinal_FP16']['NDCG@10']:.1f}"
        )

        out["bench_6set_jina3"] = {}
        out["late_plus_bf_jina3"] = {}
        for sname in ALL6:
            t0 = time.time()
            docs, labels, queries, gold = load_6set(sname)
            flat = [c for d in docs for c in d]
            kind = "mrr" if sname == "niti" else "ndcg"
            Zq, Hq = encode_jina3_with_tokens(tok_j3, mod_j3, queries, task="query", max_length=512)
            Zm, Hm = encode_jina3_with_tokens(tok_j3, mod_j3, flat, task="passage", max_length=1024)
            res = evaluate_beyondfinal(Zq, Hq, Zm, Hm, labels, gold, kind)
            res["metric"] = "MRR@10" if kind == "mrr" else "NDCG@10"
            res["elapsed_sec"] = round(time.time() - t0, 1)
            out["bench_6set_jina3"][sname] = res
            mkey = res["metric"]
            log(
                f"  [Jina-v3 {sname:12s}] Orig={res['Original'][mkey]:5.1f} | Sparse={res['SparseOnly'][mkey]:5.1f} | "
                f"BF-FP16={res['BeyondFinal_FP16'][mkey]:5.1f} ({res['BF_minus_Orig_primary_CI']['diff']:+.1f}) | "
                f"BF-SQ4={res['BeyondFinal_SQ4'][mkey]:5.1f} | MiB {res['storage']['orig_MiB']} -> {res['storage']['full_fp16_MiB']} (SQ4 {res['storage']['sq4_MiB']})"
            )

            if sname in ("insurance", "football", "niti"):
                Zm_lc, Hm_lc = encode_jina3_late_with_tokens(tok_j3, mod_j3, docs, max_length=8192)
                res_lc = evaluate_beyondfinal(Zq, Hq, Zm_lc, Hm_lc, labels, gold, kind)
                res_lc["metric"] = mkey
                out["late_plus_bf_jina3"][sname] = res_lc
                log(
                    f"    └─ Late-BF [{sname:10s}] LateChunk={res_lc['Original'][mkey]:5.1f} | "
                    f"Late-Sparse={res_lc['SparseOnly'][mkey]:5.1f} | Late-BF={res_lc['BeyondFinal_FP16'][mkey]:5.1f}"
                )

        def _agg(keys_list, method_key):
            vals = []
            for s in keys_list:
                mname = "MRR@10" if s == "niti" else "NDCG@10"
                vals.append(out["bench_6set_jina3"][s][method_key][mname])
            return round(float(np.mean(vals)), 2)

        out["bench_6set_jina3"]["summary"] = {
            "conteb5_mean": {mk: _agg(CONTEB5, mk) for mk in ("Original", "SparseOnly", "BeyondFinal_FP16", "BeyondFinal_SQ4")},
            "all6_mean": {mk: _agg(ALL6, mk) for mk in ("Original", "SparseOnly", "BeyondFinal_FP16", "BeyondFinal_SQ4")},
        }
        log(f"  ALL6 Mean (Jina-v3): {out['bench_6set_jina3']['summary']['all6_mean']}")
        out["jina3_elapsed_sec"] = round(time.time() - T0, 1)
        del mod_j3, tok_j3
        gc.collect()
        torch.cuda.empty_cache()
        if ESG_CACHE.exists():
            ESG_CACHE.unlink()

    out["total_elapsed_sec"] = round(float(out.get("qwen8b_elapsed_sec", 0)) + float(out.get("jina3_elapsed_sec", 0)), 1)
    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    mode = "a" if PART == "jina3" and LOG_FILE.exists() else "w"
    with LOG_FILE.open(mode, encoding="utf-8") as lf:
        lf.write("\n".join(_log_lines) + "\n")
    log(f"Saved {OUT_FILE} and {LOG_FILE}")


if __name__ == "__main__":
    main()
