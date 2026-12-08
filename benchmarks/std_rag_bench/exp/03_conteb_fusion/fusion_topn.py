"""z-max แบบใช้ได้จริงกับคลังใหญ่: z-score จาก top-N ของแต่ละ index แทนทั้งคลัง

ต่อ query:
  1. ค้น top-N จาก index naive และ top-N จาก index N2
  2. ผู้สมัคร = union ของสองรายการ; คำนวณคะแนนทั้งสองแบบของผู้สมัคร (dot product กับเวกเตอร์ที่เก็บไว้)
  3. z ของแต่ละแบบใช้ mean / std ของ top-N ของแบบนั้นเอง แล้วเอา max ของสอง z
  ผู้สมัครที่ไม่อยู่ใน union จะไม่ถูกจัดอันดับ (เหมือนระบบจริง)
ใช้ embedding จาก results/emb_cache/ (ต้องรัน fusion3.py ก่อน)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion_topn.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402

CACHE = dq.RES / "emb_cache"
NS = [10, 20, 50, 100, 1000, "all"]
T0 = time.time()


def z_full(S):
    return (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)


def zmax_topn(Sn, S2, N):
    if N == "all":
        return torch.maximum(z_full(Sn), z_full(S2))
    N = min(N, Sn.shape[1])
    vn, in_ = Sn.topk(N, dim=1); v2, i2 = S2.topk(N, dim=1)
    zn = (Sn - vn.mean(1, keepdim=True)) / (vn.std(1, keepdim=True) + 1e-9)
    z2 = (S2 - v2.mean(1, keepdim=True)) / (v2.std(1, keepdim=True) + 1e-9)
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, in_, True); pool.scatter_(1, i2, True)
    return torch.where(pool, torch.maximum(zn, z2), torch.full_like(Sn, -1e9))


def zmax_sampled(Sn, S2, K, pool_n=100, per_query=True, seed=0):
    """ทางแก้ที่ใช้ได้จริง: ประมาณ mean / std จากตัวอย่างสุ่ม K ผู้สมัครของคลัง (เก็บไว้ล่วงหน้า)
    per_query=True : mean / std ต่อ query จากตัวอย่าง (ต้องคำนวณ K dot product ต่อ query ต่อ index)
    per_query=False: mean / std เดียวทั้ง index (คำนวณครั้งเดียวจากทุก query × ตัวอย่าง ไม่ขึ้นกับ query)
    ผู้สมัครที่จัดอันดับได้ = union ของ top-pool_n จากสอง index"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(Sn.shape[1], generator=g)[:min(K, Sn.shape[1])].to(Sn.device)

    def norm(S):
        smp = S[:, idx]
        if per_query:
            return (S - smp.mean(1, keepdim=True)) / (smp.std(1, keepdim=True) + 1e-9)
        return (S - smp.mean()) / (smp.std() + 1e-9)
    n = min(pool_n, Sn.shape[1])
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(n, dim=1).indices, True); pool.scatter_(1, S2.topk(n, dim=1).indices, True)
    return torch.where(pool, torch.maximum(norm(Sn), norm(S2)), torch.full_like(Sn, -1e9))


SAMPLED = [("สุ่ม200/q", 200, True), ("สุ่ม1000/q", 1000, True), ("สุ่ม1000/global", 1000, False)]


def chunk_rows(tag, niti):
    d = torch.load(CACHE / f"{tag}.pt")
    Q, En, E2 = d["Q"].to(dq.DEVICE), d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
    labels = np.array(d["labels"])
    Sn, S2 = Q @ En.T, Q @ E2.T

    def metric(S):
        top = S.topk(10, dim=1).indices.cpu().numpy()
        return float(np.mean([next(((1 / (i + 1)) if niti else (1 / math.log2(i + 2))
                                    for i, x in enumerate(labels[r]) if x in set(g)), 0.0) for r, g in zip(top, d["gold"])]))
    return Sn, S2, metric


def beir_rows(tag, dsn):
    d = torch.load(CACHE / f"{tag}.pt")
    ds = lc.get_dataset(dsn)
    qids = list(ds["queries"]); did = {x: i for i, x in enumerate(ds["doc_ids"])}
    Q, cdoc = d["Q"].to(dq.DEVICE), d["cdoc"].to(dq.DEVICE)

    def agg(S):
        D = torch.full((S.shape[0], d["n_docs"]), -1e9, device=dq.DEVICE).scatter_reduce(1, cdoc.expand(S.shape[0], -1), S, "amax")
        bad = D < -1e8
        D = torch.where(bad, D.masked_fill(bad, float("inf")).min(1, keepdim=True).values, D)
        for j, q in enumerate(qids):
            if q in did:
                D[j, did[q]] = D[j].min() - 1  # ไม่ให้เอกสารที่ id ซ้ำ query ถูกเลือก
        return D
    Dn, D2 = agg(Q @ d["En"].to(dq.DEVICE).T), agg(Q @ d["E2"].to(dq.DEVICE).T)

    def metric(S):
        top = S.topk(10, dim=1).indices.cpu().tolist()
        vals = []
        for j, q in enumerate(qids):
            rel = ds["qrels"].get(q, {})
            dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
            ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
            idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        return float(np.mean(vals))
    return Dn, D2, metric


ROWS = [("beir_NFCorpus_J2s_fixed", "NFCorpus"), ("beir_NFCorpus_J2s_sentences", "NFCorpus"),
        ("beir_SciFact_J2s_fixed", "SciFact"), ("beir_SciFact_J2s_sentences", "SciFact"), ("beir_SciFact_J3_fixed", "SciFact")] + \
       [(f"{s}_{k}", None) for k, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                                           ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                                           ("J3", ["football", "insurance", "covid-qa", "niti"])) for s in sets]

if __name__ == "__main__":
    cols = [f"N={N}" for N in NS] + [s[0] for s in SAMPLED]
    regrets = {c: [] for c in cols}
    out = {}
    print("  (คอลัมน์ N=… : z จาก top-N ของแต่ละ index / สุ่มK : z จากตัวอย่างสุ่ม K ตัว ผู้สมัคร = union top-100)")
    print(f"  {'แถว':28s} {'ดีกว่า':>7s} " + " ".join(f"{c:>9s}" for c in cols))
    for tag, dsn in ROWS:
        Sn, S2, metric = beir_rows(tag, dsn) if dsn else chunk_rows(tag, tag.startswith("niti"))
        best = max(metric(Sn), metric(S2))
        vals = {f"N={N}": metric(zmax_topn(Sn, S2, N)) for N in NS}
        vals |= {name: metric(zmax_sampled(Sn, S2, K, per_query=pq)) for name, K, pq in SAMPLED}
        for c in cols:
            regrets[c].append(100 * (best - vals[c]))
        out[tag] = {"best_of_two": round(100 * best, 2)} | {c: round(100 * v, 2) for c, v in vals.items()}
        print(f"  {tag:28s} {100 * best:7.1f} " + " ".join(f"{100 * vals[c]:9.1f}" for c in cols), flush=True)
    print(f"\n  {'เสียเฉลี่ย (จุด)':36s} " + " ".join(f"{np.mean(regrets[c]):9.2f}" for c in cols))
    print(f"  {'เสียมากสุด (จุด)':36s} " + " ".join(f"{np.max(regrets[c]):9.2f}" for c in cols))
    out["summary"] = {c: {"mean_regret": round(float(np.mean(regrets[c])), 2), "max_regret": round(float(np.max(regrets[c])), 2)}
                      for c in cols}
    (dq.RES / "fusion_topn.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
