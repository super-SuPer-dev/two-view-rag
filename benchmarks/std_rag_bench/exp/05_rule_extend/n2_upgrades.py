"""R71: ทดสอบ 3 แนวทางอัปเกรด z(n, N2) แบบ Training-Free (ออฟไลน์ 100%, บน ConTEB 5 + NitiBench, Jina-v3)

ทดสอบ 3 วิธีแก้จุดอ่อนของ z(n, N2) (เรื่องโดน pooling กลืน และ trade-off ความเร็ว/พื้นที่):
  1) Sub-Chunk N2 (P ∈ {4, 8} เวกเตอร์ย่อยต่อ chunk):
     แบ่ง token states ของ N2 ภายในแต่ละ chunk ออกเป็น P ช่วงต่อเนื่องแล้ว mean-pool เป็น P เวกเตอร์ย่อย
     วัดทั้ง SubP_MaxP (whole-vector Z_q เทียบ U_n2 แล้ว max + z(n,N2)) และ SubP_BF (token matching + SQ4)
  2) Auto-Gate & DualTok Stage-2 (พื้นที่แค่ 2× เท่า z(n,N2)):
     ใช้ margin(q) = mean(z_n2[top10] - z_naive[top10]) จากด่าน 1 เลือกรัน N2Tok หรือ NaiveTok อัตโนมัติต่อคำถาม (ไม่มี gold leakage)
     เทียบกับ DualTok (คำนวณทั้งสอง view ใน Top-K แล้ว fuse)
  3) Pruned Token Bank + SQ4 (เก็บเฉพาะ Top-25% และ Top-15% คำเด่นต่อ chunk):
     ใช้ Anti-Centroid salience = -(h · mu_global) คัดคำที่มีความหมายเฉพาะตัวที่สุด เหลือไม่น้อยกว่า 4 คำ/chunk แล้วบีบ Per-Dim SQ4

รัน (จาก std_rag_bench/):
  ../paper_repro/.venv/Scripts/python.exe -u exp/05_rule_extend/n2_upgrades.py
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

import n2_beyondfinal as n2bf  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
RES = HERE / "results"
DEV = n2bf.DEV
LOG_FILE = RES / "n2_upgrades_log.txt"
OUT_FILE = RES / "n2_upgrades.json"

CONTEB5 = n2bf.CONTEB5
ALL6 = n2bf.ALL6
SLICE_TOK = 32768
T0 = time.time()
_log_lines = []


def log(msg: str):
    s = f"[{time.time() - T0:6.1f}s] {msg}"
    print(s, flush=True)
    _log_lines.append(s)


def zmax_with_branches(Sn: torch.Tensor, S2: torch.Tensor, K: int = 1000, pool_n: int = 100, seed: int = 0):
    """Same z(n, N2) as n2_beyondfinal.py, also returning per-branch z-scores for zero-leakage Auto-Gate."""
    M = Sn.shape[1]
    if M <= pool_n:
        zn = (Sn - Sn.mean(1, keepdim=True)) / (Sn.std(1, keepdim=True) + 1e-9)
        z2 = (S2 - S2.mean(1, keepdim=True)) / (S2.std(1, keepdim=True) + 1e-9)
        return torch.maximum(zn, z2), zn, z2
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(M, generator=g)[: min(K, M)].to(Sn.device)
    zn = (Sn - Sn[:, idx].mean(1, keepdim=True)) / (Sn[:, idx].std(1, keepdim=True) + 1e-9)
    z2 = (S2 - S2[:, idx].mean(1, keepdim=True)) / (S2[:, idx].std(1, keepdim=True) + 1e-9)
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(pool_n, dim=1).indices, True)
    pool.scatter_(1, S2.topk(pool_n, dim=1).indices, True)
    S_zn2 = torch.where(pool, torch.maximum(zn, z2), torch.full_like(Sn, -1e9))
    return S_zn2, zn, z2


def hybrid_storage_mib(M: int, d: int, N_extra: int, include_n2_base: bool = True) -> dict:
    """Storage of 2x single-vector base (if included) + sub-vectors or pruned tokens in FP16 vs SQ4."""
    mib = 1024.0 * 1024.0
    orig_b = M * d * 2
    base_b = (2 * M * d * 2) if include_n2_base else (M * d * 2)
    extra_fp16 = base_b + N_extra * d * 2 + N_extra * 4
    extra_sq4 = base_b + (N_extra * d) // 2 + 2 * d * 4 + N_extra * 4
    return {
        "orig_MiB": round(orig_b / mib, 2),
        "n2_2x_MiB": round((2 * orig_b) / mib, 2),
        "fp16_MiB": round(extra_fp16 / mib, 2),
        "sq4_MiB": round(extra_sq4 / mib, 2),
        "ratio_sq4_vs_orig": round(extra_sq4 / max(orig_b, 1), 2),
    }


def make_subchunks(H_mem_list: list[torch.Tensor], P: int) -> list[torch.Tensor]:
    """Split each chunk's N2 token states [L, d] into P contiguous mean-pooled sub-vectors."""
    sub_list = []
    for h in H_mem_list:
        L = h.shape[0]
        p_eff = min(P, L)
        parts = torch.tensor_split(h.float(), p_eff, dim=0)
        vecs = F.normalize(torch.stack([pt.mean(dim=0) for pt in parts], dim=0), dim=-1).half()
        sub_list.append(vecs)
    return sub_list


@torch.no_grad()
def eval_subchunks(
    Z_q: torch.Tensor, H_q: list[torch.Tensor], S_zn2: torch.Tensor,
    H2: list[torch.Tensor], P: int, labels, gold, kind: str, mkey: str,
) -> dict:
    """Evaluate Upgrade 1: Sub-Chunk N2 with MaxP (fast <1ms) and BeyondFinal sparse matching (FP16 & SQ4)."""
    M, d = S_zn2.shape[1], Z_q.shape[1]
    sub_list = make_subchunks(H2, P)
    U_all = torch.cat(sub_list, dim=0)
    N_sub = U_all.shape[0]
    sub2mem = torch.tensor([mi for mi, u in enumerate(sub_list) for _ in range(u.shape[0])], dtype=torch.int32, device=DEV)

    # Fast Whole-Query MaxP over sub-chunks: Z_q @ U_all.T -> amax per chunk
    if DEV == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    zq_g = Z_q.to(DEV, dtype=torch.float16)
    S_maxp = torch.full((Z_q.shape[0], M), -1e4, device=DEV, dtype=torch.float32)
    for s0 in range(0, N_sub, SLICE_TOK):
        s1 = min(N_sub, s0 + SLICE_TOK)
        sim = (zq_g @ U_all[s0:s1].to(DEV, dtype=torch.float16).T).float()
        S_maxp.scatter_reduce_(1, sub2mem[s0:s1].long().unsqueeze(0).expand(Z_q.shape[0], -1), sim, reduce="amax", include_self=True)
    if DEV == "cuda":
        torch.cuda.synchronize()
    maxp_ms = round(1000.0 * (time.perf_counter() - t0) / max(Z_q.shape[0], 1), 3)
    S_maxp_cpu = S_maxp.cpu()
    del zq_g, S_maxp

    # Sub-Chunk BeyondFinal (query tokens vs sub-vectors) in FP16 and Per-Dim SQ4
    S_sp_sub, bf_fp16_ms = n2bf.sparse_token_scores_exact(H_q, U_all, sub2mem, M, n2bf.TOPK)
    U_sq4, umin, usc = n2bf.quantize_sq4(U_all)
    S_sp_sq4, bf_sq4_ms = n2bf.sparse_token_scores_exact(H_q, U_sq4, sub2mem, M, n2bf.TOPK, sq4_params=(umin, usc))

    S_maxp_zn2 = n2bf.fuse_scores(S_zn2, S_maxp_cpu, n2bf.ALPHA, "avg")
    S_bf_fp16 = n2bf.fuse_scores(S_zn2, S_sp_sub, n2bf.ALPHA, "avg")
    S_bf_sq4 = n2bf.fuse_scores(S_zn2, S_sp_sq4, n2bf.ALPHA, "avg")

    m_maxp_raw = n2bf.eval_metrics(S_maxp_cpu, labels, gold, kind)
    m_maxp_zn2 = n2bf.eval_metrics(S_maxp_zn2, labels, gold, kind)
    m_bf_fp16 = n2bf.eval_metrics(S_bf_fp16, labels, gold, kind)
    m_bf_sq4 = n2bf.eval_metrics(S_bf_sq4, labels, gold, kind)

    del U_all, sub2mem, U_sq4, umin, usc
    torch.cuda.empty_cache()

    return {
        "metrics": {
            f"Sub{P}_MaxP_raw": m_maxp_raw[mkey],
            f"Sub{P}_MaxP_zN2": m_maxp_zn2[mkey],
            f"Sub{P}_BF_FP16": m_bf_fp16[mkey],
            f"Sub{P}_BF_SQ4": m_bf_sq4[mkey],
        },
        "arrays": {"bf_fp16": m_bf_fp16["primary_arr"], "bf_sq4": m_bf_sq4["primary_arr"], "maxp_zn2": m_maxp_zn2["primary_arr"]},
        "n_subvectors": N_sub,
        "storage": hybrid_storage_mib(M, d, N_sub, include_n2_base=True),
        "search_ms_per_query": {"maxp_gpu": maxp_ms, "bf_fp16_gpu": round(bf_fp16_ms, 3), "bf_sq4_gpu": round(bf_sq4_ms, 3)},
    }


def eval_autogate_and_dualtok(
    S_zn2: torch.Tensor, zn_full: torch.Tensor, z2_full: torch.Tensor,
    sp_naive_dict: dict, sp_n2_dict: dict, labels, gold, kind: str, mkey: str,
) -> dict:
    """Evaluate Upgrade 2: Zero-tuning Auto-Gate & DualTok Stage-2 Reranking inside K ∈ {50, 100}."""
    Q, M = S_zn2.shape
    top10_idx = S_zn2.topk(min(10, M), dim=1).indices
    margins = (z2_full.gather(1, top10_idx) - zn_full.gather(1, top10_idx)).mean(dim=1)
    route_n2 = margins > 0.0
    n2_pct = round(100.0 * float(route_n2.float().mean().item()), 1)

    res = {"n2_routed_pct": n2_pct, "by_K": {}, "arrays_K50": {}}
    for K_req in (50, 100):
        K = min(K_req, M)
        cands = S_zn2.topk(K, dim=1).indices
        s1 = S_zn2.gather(1, cands)
        sp_n = sp_naive_dict[K_req]["sparse_only"].gather(1, cands)
        sp_2 = sp_n2_dict[K_req]["sparse_only"].gather(1, cands)

        z1 = (s1 - s1.mean(1, keepdim=True)) / s1.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        zn = (sp_n - sp_n.mean(1, keepdim=True)) / sp_n.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)
        z2 = (sp_2 - sp_2.mean(1, keepdim=True)) / sp_2.std(1, unbiased=False, keepdim=True).clamp(min=1e-6)

        ag_scores = torch.where(route_n2.unsqueeze(1), 0.5 * z1 + 0.5 * z2, torch.maximum(z1, zn))
        dual_avg = 0.5 * z1 + 0.5 * torch.maximum(zn, z2)
        dual_zmax = torch.maximum(z1, torch.maximum(zn, z2))

        def _scatter(vals):
            S = torch.full((Q, M), -1e9, dtype=torch.float32)
            S.scatter_(1, cands, vals)
            return n2bf.eval_metrics(S, labels, gold, kind)

        m_ag = _scatter(ag_scores)
        m_da = _scatter(dual_avg)
        m_dz = _scatter(dual_zmax)
        res["by_K"][f"K{K_req}"] = {
            "AutoGate": m_ag[mkey],
            "DualTok_avg": m_da[mkey],
            "DualTok_zmax": m_dz[mkey],
        }
        if K_req == 50:
            res["arrays_K50"] = {"AutoGate": m_ag["primary_arr"], "DualTok_avg": m_da["primary_arr"], "DualTok_zmax": m_dz["primary_arr"]}
    return res


@torch.no_grad()
def eval_pruned_tokens(
    H_q: list[torch.Tensor], S_zn2: torch.Tensor, H2: list[torch.Tensor],
    keep_ratios: tuple[float, ...] = (0.25, 0.15), labels=None, gold=None, kind: str = "ndcg", mkey: str = "NDCG@10",
) -> dict:
    """Upgrade 3: Anti-Centroid salience token pruning + Per-Dim SQ4."""
    M, d = S_zn2.shape[1], H2[0].shape[1]
    # Compute global centroid incrementally in FP32
    tot_sum = torch.zeros(d, dtype=torch.float64)
    tot_cnt = 0
    for h in H2:
        tot_sum += h.float().sum(dim=0, dtype=torch.float64)
        tot_cnt += h.shape[0]
    mu = F.normalize((tot_sum / max(tot_cnt, 1)).float().unsqueeze(0), dim=-1)[0]

    res = {}
    for ratio in keep_ratios:
        tag = f"Pruned{int(round(ratio * 100))}"
        pruned_list = []
        for h in H2:
            L = h.shape[0]
            k_keep = min(L, max(4, math.ceil(ratio * L)))
            if k_keep == L:
                pruned_list.append(h)
                continue
            sal = -(h.float() @ mu)
            keep_idx = sal.topk(k_keep).indices.sort().values
            pruned_list.append(h[keep_idx])

        H_pr = torch.cat(pruned_list, dim=0)
        N_pr = H_pr.shape[0]
        tok2mem = torch.tensor([mi for mi, h in enumerate(pruned_list) for _ in range(h.shape[0])], dtype=torch.int32, device=DEV)
        H_sq4, smin, ssc = n2bf.quantize_sq4(H_pr)
        S_sp, sq4_ms = n2bf.sparse_token_scores_exact(H_q, H_sq4, tok2mem, M, n2bf.TOPK, sq4_params=(smin, ssc))
        S_fused = n2bf.fuse_scores(S_zn2, S_sp, n2bf.ALPHA, "avg")
        m_res = n2bf.eval_metrics(S_fused, labels, gold, kind)

        del H_pr, H_sq4, smin, ssc, tok2mem
        torch.cuda.empty_cache()

        res[tag] = {
            f"{tag}_SQ4": m_res[mkey],
            "primary_arr": m_res["primary_arr"],
            "n_tokens": N_pr,
            "retention_pct": round(100.0 * N_pr / max(tot_cnt, 1), 1),
            "storage": hybrid_storage_mib(M, d, N_pr, include_n2_base=True),
            "search_ms_per_query": round(sq4_ms, 3),
        }
    return res


def main():
    log(f"Start R71: Upgrading z(n, N2) with Sub-Chunk N2, Auto-Gate, and Pruned SQ4 on {DEV}")
    tok = AutoTokenizer.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True)
    mod = AutoModel.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True).to(DEV).eval()

    out = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else {"title": "R71 Upgrades to z(n, N2)", "datasets": {}}
    out.setdefault("datasets", {})

    for sname in ALL6:
        if sname in out["datasets"]:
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
        Z2, H2, _, _ = n2bf.encode_jina3_n2_with_tokens(tok, mod, docs, H=n2bf.H_HEAD, m=n2bf.M_MARGIN, max_length=8192)

        Sn = (Zq.to(DEV, dtype=torch.float16) @ Zn.to(DEV, dtype=torch.float16).T).float().cpu()
        S2 = (Zq.to(DEV, dtype=torch.float16) @ Z2.to(DEV, dtype=torch.float16).T).float().cpu()
        S_zn2, zn_full, z2_full = zmax_with_branches(Sn, S2, K=1000, pool_n=100, seed=0)

        m_naive = n2bf.eval_metrics(Sn, labels, gold, kind)
        m_zn2 = n2bf.eval_metrics(S_zn2, labels, gold, kind)
        log(f"  Baselines: Naive={m_naive[mkey]:.2f} | z(n,N2)={m_zn2[mkey]:.2f}")

        # Upgrade 1: Sub-Chunk N2 (P=4 and P=8)
        sub4 = eval_subchunks(Zq, Hq, S_zn2, H2, 4, labels, gold, kind, mkey)
        sub8 = eval_subchunks(Zq, Hq, S_zn2, H2, 8, labels, gold, kind, mkey)
        log(
            f"  [U1 Sub-Chunk] P=4 MaxP+zN2={sub4['metrics']['Sub4_MaxP_zN2']:.2f} BF_SQ4={sub4['metrics']['Sub4_BF_SQ4']:.2f} ({sub4['storage']['sq4_MiB']} MiB) | "
            f"P=8 MaxP+zN2={sub8['metrics']['Sub8_MaxP_zN2']:.2f} BF_SQ4={sub8['metrics']['Sub8_BF_SQ4']:.2f} ({sub8['storage']['sq4_MiB']} MiB)"
        )

        # Upgrade 2: Auto-Gate & DualTok Stage-2 (K in 50, 100)
        rr_n, _ = n2bf.rerank_topk_sparse(S_zn2, Hq, Hn, (50, 100), n2bf.ALPHA)
        rr_2, _ = n2bf.rerank_topk_sparse(S_zn2, Hq, H2, (50, 100), n2bf.ALPHA)
        m_r2_k50 = n2bf.eval_metrics(rr_2[50]["avg"], labels, gold, kind)
        ag = eval_autogate_and_dualtok(S_zn2, zn_full, z2_full, rr_n, rr_2, labels, gold, kind, mkey)
        log(
            f"  [U2 Gate/Dual] routed_N2={ag['n2_routed_pct']}% | K=50 N2Tok={m_r2_k50[mkey]:.2f} "
            f"AutoGate={ag['by_K']['K50']['AutoGate']:.2f} DualAvg={ag['by_K']['K50']['DualTok_avg']:.2f} DualZmax={ag['by_K']['K50']['DualTok_zmax']:.2f} | "
            f"K=100 AutoGate={ag['by_K']['K100']['AutoGate']:.2f} DualAvg={ag['by_K']['K100']['DualTok_avg']:.2f}"
        )

        # Upgrade 3: Pruned Token Bank + SQ4 (25% and 15%)
        pruned = eval_pruned_tokens(Hq, S_zn2, H2, (0.25, 0.15), labels, gold, kind, mkey)
        log(
            f"  [U3 Pruned SQ4] 25%={pruned['Pruned25']['Pruned25_SQ4']:.2f} ({pruned['Pruned25']['storage']['sq4_MiB']} MiB, {pruned['Pruned25']['retention_pct']}% tok) | "
            f"15%={pruned['Pruned15']['Pruned15_SQ4']:.2f} ({pruned['Pruned15']['storage']['sq4_MiB']} MiB, {pruned['Pruned15']['retention_pct']}% tok)"
        )

        out["datasets"][sname] = {
            "metric": mkey,
            "n_chunks": len(flat),
            "n_queries": len(queries),
            "baselines": {
                "Naive": m_naive[mkey],
                "z_n_N2": m_zn2[mkey],
                "R70_K50_N2Tok": m_r2_k50[mkey],
            },
            "U1_subchunk": {
                "P4": sub4["metrics"] | {"storage": sub4["storage"], "search_ms_per_query": sub4["search_ms_per_query"]},
                "P8": sub8["metrics"] | {"storage": sub8["storage"], "search_ms_per_query": sub8["search_ms_per_query"]},
            },
            "U2_autogate_dualtok": {"n2_routed_pct": ag["n2_routed_pct"]} | ag["by_K"],
            "U3_pruned_sq4": {
                k: {kk: vv for kk, vv in v.items() if kk != "primary_arr"} for k, v in pruned.items()
            },
            "CIs_95": {
                "Sub4_BF_SQ4_minus_zN2": n2bf.bootstrap_ci(sub4["arrays"]["bf_sq4"] - m_zn2["primary_arr"]),
                "Sub8_BF_SQ4_minus_zN2": n2bf.bootstrap_ci(sub8["arrays"]["bf_sq4"] - m_zn2["primary_arr"]),
                "AutoGate_K50_minus_zN2": n2bf.bootstrap_ci(ag["arrays_K50"]["AutoGate"] - m_zn2["primary_arr"]),
                "AutoGate_K50_minus_N2Tok": n2bf.bootstrap_ci(ag["arrays_K50"]["AutoGate"] - m_r2_k50["primary_arr"]),
                "DualTok_K50_minus_zN2": n2bf.bootstrap_ci(ag["arrays_K50"]["DualTok_avg"] - m_zn2["primary_arr"]),
                "DualTok_K50_minus_N2Tok": n2bf.bootstrap_ci(ag["arrays_K50"]["DualTok_avg"] - m_r2_k50["primary_arr"]),
                "Pruned25_SQ4_minus_zN2": n2bf.bootstrap_ci(pruned["Pruned25"]["primary_arr"] - m_zn2["primary_arr"]),
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }

        del Sn, S2, S_zn2, zn_full, z2_full, Zq, Zn, Z2, Hq, Hn, H2, rr_n, rr_2
        gc.collect()
        torch.cuda.empty_cache()
        OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def _agg(keys_list):
        ds = out["datasets"]
        return {
            "Naive": round(float(np.mean([ds[s]["baselines"]["Naive"] for s in keys_list])), 2),
            "z_n_N2": round(float(np.mean([ds[s]["baselines"]["z_n_N2"] for s in keys_list])), 2),
            "R70_K50_N2Tok": round(float(np.mean([ds[s]["baselines"]["R70_K50_N2Tok"] for s in keys_list])), 2),
            "Sub4_MaxP_zN2": round(float(np.mean([ds[s]["U1_subchunk"]["P4"]["Sub4_MaxP_zN2"] for s in keys_list])), 2),
            "Sub4_BF_FP16": round(float(np.mean([ds[s]["U1_subchunk"]["P4"]["Sub4_BF_FP16"] for s in keys_list])), 2),
            "Sub4_BF_SQ4": round(float(np.mean([ds[s]["U1_subchunk"]["P4"]["Sub4_BF_SQ4"] for s in keys_list])), 2),
            "Sub8_MaxP_zN2": round(float(np.mean([ds[s]["U1_subchunk"]["P8"]["Sub8_MaxP_zN2"] for s in keys_list])), 2),
            "Sub8_BF_FP16": round(float(np.mean([ds[s]["U1_subchunk"]["P8"]["Sub8_BF_FP16"] for s in keys_list])), 2),
            "Sub8_BF_SQ4": round(float(np.mean([ds[s]["U1_subchunk"]["P8"]["Sub8_BF_SQ4"] for s in keys_list])), 2),
            "AutoGate_K50": round(float(np.mean([ds[s]["U2_autogate_dualtok"]["K50"]["AutoGate"] for s in keys_list])), 2),
            "AutoGate_K100": round(float(np.mean([ds[s]["U2_autogate_dualtok"]["K100"]["AutoGate"] for s in keys_list])), 2),
            "DualTok_K50_avg": round(float(np.mean([ds[s]["U2_autogate_dualtok"]["K50"]["DualTok_avg"] for s in keys_list])), 2),
            "DualTok_K100_avg": round(float(np.mean([ds[s]["U2_autogate_dualtok"]["K100"]["DualTok_avg"] for s in keys_list])), 2),
            "Pruned25_SQ4": round(float(np.mean([ds[s]["U3_pruned_sq4"]["Pruned25"]["Pruned25_SQ4"] for s in keys_list])), 2),
            "Pruned15_SQ4": round(float(np.mean([ds[s]["U3_pruned_sq4"]["Pruned15"]["Pruned15_SQ4"] for s in keys_list])), 2),
        }

    out["summary"] = {"conteb5_mean": _agg(CONTEB5), "all6_mean": _agg(ALL6)}
    out["total_elapsed_sec"] = round(time.time() - T0, 1)
    log(f"\nALL6 Mean Summary: {out['summary']['all6_mean']}")

    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG_FILE.write_text("\n".join(_log_lines) + "\n", encoding="utf-8")
    log(f"Saved {OUT_FILE} and {LOG_FILE}")


if __name__ == "__main__":
    main()
