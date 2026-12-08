"""[นอกแผน] O14: QESChunker (arXiv 2610.36557) เขียนใหม่ตาม paper — แบบไม่ซ้อน (exact DP) บน Qasper (ค้นภายใน paper)

paper ไม่ปล่อย code จึงเขียนตามสูตรใน §4–6 (อ่านจาก HTML v1):
  atom   : ประโยค (paper: "split on minimal punctuation" ไม่ได้นิยามละเอียด — เราใช้ประโยคภายใน paragraph)
  R_j    : atom ที่อยู่ใน paragraph เฉลยของคำถาม j;   H_j : top-κ atom ที่ใกล้คำถามที่สุด (κ = 5, embedding naive ของ atom)
  w(j,r) = 1 / (m |R_j|)  (m = จำนวนคำถามที่ใช้ fit)
  g(C)   = Σ_j [C ∩ H_j ≠ ∅] Σ_{r ∈ C ∩ R_j} w(j,r)  +  λ ρ(b_C);  λ = 0.01, ρ = 0.1 ถ้าจบ paragraph, 0.005 ถ้าจบประโยค
  DP     : f(i,k) = max_{t ∈ T(i)} f(t,k−1) + g([t+1,i]);  K = จำนวน paragraph ของ paper (ตรงตัว);
           T(i) = {i−Lmax ≤ t ≤ i−Lmin} ∪ {start(i)−1 ถ้า i จบ paragraph ที่ยาวกว่า Lmax};  Lmin / Lmax = percentile 10 / 90 ของความยาว paragraph (atom)

คำถามที่ใช้ fit ขอบ (paper ใช้คำถามสังเคราะห์จาก LLM qwen3.8-max n/5 ข้อต่อเอกสาร — **ผิดเงื่อนไข "ไม่ใช้ LLM" ของงานนี้** จึงไม่ทำ):
  QES-oracle : fit ด้วยคำถามทดสอบเอง (รู้เฉลย) = เพดานของการปรับขอบ — ใช้จริงไม่ได้
  QES-cv     : fit ด้วยคำถาม*อื่น*ของ paper เดียวกัน (ไม่เห็นคำถามที่ทดสอบ); paper ที่มีคำถามเดียว → เหลือแต่ prior
  QES-prior  : ไม่มีคำถามเลย (prior อย่างเดียว) — ตัวควบคุม
baseline: paragraph (ขอบจริง), sent×3 (กลุ่ม 3 ประโยค), equal-length (ยาวเท่ากันทุก chunk = ค่ากลางของ paragraph)
ทุก chunking ประเมินด้วย naive และ z(naive, N2) (N2 = หัว 64 + ±32; z ต่อ query จาก chunk ทั้งหมดใน paper)
ตัววัด: EvRecall@B (paragraph เฉลยถูกครอบ ≥ 50% เมื่อดึงข้อความได้ B คำ, แบบเดิมของงานนี้) และ Complete@B (เฉลยทุก paragraph ถูกครอบ)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/qes_chunker.py [J2s] [J3]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import head_local as hl  # noqa: E402
import size_sweep as ss  # noqa: E402

T0 = time.time()
KAPPA, LAM, RHO_P, RHO_S = 5, 0.01, 0.1, 0.005
BUDGETS = [100, 300]
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
docs, qs = ss.docs, ss.qs


# ------------------------------------------------------------------ atoms
def atomize(d):
    """atom = ประโยคภายใน paragraph → (char spans, paragraph id ของแต่ละ atom)"""
    spans, para = [], []
    for pi, (a, b) in enumerate(d["pr"]):
        s = a
        for m in SENT.finditer(d["text"], a, b):
            spans.append((s, m.start())); para.append(pi); s = m.end()
        spans.append((s, b)); para.append(pi)
    return spans, np.array(para)


ATOMS = [atomize(d) for d in docs]
plen = np.concatenate([np.bincount(p) for _, p in ATOMS])
LMIN, LMAX = int(np.percentile(plen, 10)), int(np.percentile(plen, 90))
LMIN = max(1, LMIN)


# ------------------------------------------------------------------ DP
def qes_partition(para, fit, K):
    """fit = list ของ (R mask, H mask) ต่อคำถาม; คืน list ของ (a, b) ช่วง atom [a, b) จำนวน K ช่วง"""
    n = len(para)
    pend = np.r_[para[1:] != para[:-1], True]                 # atom i (0-based) จบ paragraph
    pstart = np.r_[0, np.flatnonzero(para[1:] != para[:-1]) + 1]
    start_of = pstart[para]                                     # atom แรกของ paragraph ที่ atom i อยู่
    m = max(1, len(fit))
    P = [np.r_[0, np.cumsum(R)] for R, _ in fit]
    Hc = [np.r_[0, np.cumsum(H)] for _, H in fit]
    wj = [1.0 / (m * max(1, R.sum())) for R, _ in fit]

    def g(t, i):  # ช่วง atom (t, i] แบบ 1-based = [t, i) แบบ 0-based
        u = LAM * (RHO_P if pend[i - 1] else RHO_S)
        for Pj, Hj, w in zip(P, Hc, wj):
            if Hj[i] - Hj[t] > 0:
                u += w * (Pj[i] - Pj[t])
        return u
    NEG = -1e18
    f = np.full((n + 1, K + 1), NEG); f[0, 0] = 0.0
    arg = np.zeros((n + 1, K + 1), dtype=np.int64)
    for i in range(1, n + 1):
        T = set(range(max(0, i - LMAX), i - LMIN + 1))
        if pend[i - 1] and i - start_of[i - 1] > LMAX:
            T.add(int(start_of[i - 1]))
        for t in T:
            if t < 0 or t >= i:
                continue
            cand = f[t, :-1] + g(t, i)
            better = cand > f[i, 1:]
            f[i, 1:][better] = cand[better]; arg[i, 1:][better] = t
    exact = bool(f[n, K] > NEG / 2)
    k = K if exact else int(np.argmax(f[n]))                          # ถ้าแบ่ง K ช่วงตรงตัวไม่ได้ ใช้ k ที่ดีที่สุด
    out, i = [], n
    while i > 0:
        t = int(arg[i, k]); out.append((t, i)); i, k = t, k - 1
    return out[::-1], exact


def fit_masks(di, qids, Ea, Qe):
    para = ATOMS[di][1]
    out = []
    for qi in qids:
        R = np.isin(para, qs[qi]["gold"]).astype(np.int64)
        sim = Ea[di] @ Qe[qi]
        H = np.zeros(len(para), np.int64); H[np.argsort(-sim)[:KAPPA]] = 1
        out.append((R, H))
    return out


# ------------------------------------------------------------------ chunkings
def chunkings(Ea, Qe):
    """คืน {ชื่อ: {qi: list ของ char span}} — chunking อาจต่างกันต่อคำถาม (QES-cv)"""
    by_doc: dict = {}
    for qi, q in enumerate(qs):
        by_doc.setdefault(q["pid"], []).append(qi)
    C = {k: {} for k in ["paragraph", "sent×3", "equal-length", "QES-prior", "QES-oracle", "QES-cv"]}
    exact = {"QES-prior": [], "QES-oracle": [], "QES-cv": []}
    Lmed = int(np.median(plen))
    for di, qids in by_doc.items():
        sp, para = ATOMS[di]
        K = len(docs[di]["pr"])
        to_char = lambda part: [(sp[a][0], sp[b - 1][1]) for a, b in part]  # noqa: E731
        groups = lambda L: [(a, min(a + L, len(sp))) for a in range(0, len(sp), L)]  # noqa: E731
        base = {"paragraph": list(docs[di]["pr"]), "sent×3": to_char(groups(3)), "equal-length": to_char(groups(Lmed))}
        pr_part, ok = qes_partition(para, [], K); exact["QES-prior"].append(ok)
        or_part, ok = qes_partition(para, fit_masks(di, qids, Ea, Qe), K); exact["QES-oracle"].append(ok)
        for qi in qids:
            for k, v in base.items():
                C[k][qi] = v
            C["QES-prior"][qi] = to_char(pr_part)
            C["QES-oracle"][qi] = to_char(or_part)
            others = [x for x in qids if x != qi]
            cv_part, ok = qes_partition(para, fit_masks(di, others, Ea, Qe), K) if others else (pr_part, True)
            exact["QES-cv"].append(ok)
            C["QES-cv"][qi] = to_char(cv_part)
    return C, {k: float(np.mean(v)) for k, v in exact.items()}


# ------------------------------------------------------------------ encode + evaluate
def run(key):
    t0 = time.time()
    emb = hl.load(key)
    Qe = emb.encode([q["q"] for q in qs], task="query").numpy()
    Ea = []
    for di, d in enumerate(docs):
        Ea.append(emb.encode([d["text"][a:b] for a, b in ATOMS[di][0]], task="passage").numpy())
    C, exact = chunkings(Ea, Qe)
    print(f"  [{key}] atom = ประโยค, Lmin / Lmax = {LMIN} / {LMAX}; แบ่งได้ K ช่วงตรงตัว: {exact}  ({time.time() - t0:.0f}s)", flush=True)
    # encode ทุกช่วงที่ไม่ซ้ำกัน ต่อ paper (naive + N2) ครั้งเดียว
    us = [set() for _ in docs]
    for meth in C.values():
        for qi, v in meth.items():
            us[qs[qi]["pid"]].update(v)
    uniq = [sorted(u) for u in us]
    flat = [d["text"][a:b] for d, U in zip(docs, uniq) for a, b in U]
    En = emb.encode(flat, task="passage").numpy()
    ids, tsp = hl.tok_spans(emb, [d["text"] for d in docs], uniq)
    E2 = hl.head_local(emb, ids, tsp, 64 if key == "J2s" else 128, 32).numpy()
    idx, k = [], 0
    for U in uniq:
        idx.append({s: k + j for j, s in enumerate(U)}); k += len(U)
    print(f"  [{key}] encode {len(flat)} ช่วง ({time.time() - t0:.0f}s)", flush=True)
    R: dict = {}
    for meth, byq in C.items():
        for score in ("naive", "z(n,N2)"):
            rec = {B: [] for B in BUDGETS}; com = {B: [] for B in BUDGETS}; nch = []
            for qi, q in enumerate(qs):
                di, spans = q["pid"], byq[qi]
                rows = [idx[di][s] for s in spans]
                sn, s2 = En[rows] @ Qe[qi], E2[rows] @ Qe[qi]
                if score == "naive":
                    sc = sn
                else:
                    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
                    sc = np.maximum(z(sn), z(s2))
                order = np.argsort(-sc)
                for B in BUDGETS:
                    cov = ss.cover(docs[di], [spans[i] for i in order], B)
                    got = [cov[docs[di]["pr"][g][0]:docs[di]["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]
                    rec[B].append(np.mean(got)); com[B].append(float(all(got)))
                nch.append(len(spans))
            R[f"{meth}|{score}"] = {**{f"EvRecall@{B}": np.array(rec[B]) for B in BUDGETS},
                                    **{f"Complete@{B}": np.array(com[B]) for B in BUDGETS}, "chunks": float(np.mean(nch))}
    base = R["paragraph|naive"]["EvRecall@300"]
    print(f"\n== {key}: ×100; CI = เทียบ paragraph + naive (EvRecall@300)")
    print(f"  {'chunking | scoring':28s} {'chunk/paper':>11s} " + " ".join(f"{m:>13s}" for m in ["EvRecall@100", "EvRecall@300", "Complete@100", "Complete@300"]) + "   Δ@300 (CI)")
    out = {}
    for k_, v in R.items():
        lo, hi = bl.ci(v["EvRecall@300"] - base)
        print(f"  {k_:28s} {v['chunks']:11.1f} " + " ".join(f"{100 * v[m].mean():13.1f}" for m in ["EvRecall@100", "EvRecall@300", "Complete@100", "Complete@300"])
              + f"   {100 * (v['EvRecall@300'] - base).mean():+5.1f} ({100 * lo:+.1f}, {100 * hi:+.1f})", flush=True)
        out[k_] = {m: round(100 * float(v[m].mean()), 2) for m in ["EvRecall@100", "EvRecall@300", "Complete@100", "Complete@300"]} | {
            "chunks_per_paper": round(v["chunks"], 1), "d300_vs_paragraph_CI": [round(100 * lo, 2), round(100 * hi, 2)]}
    del emb; gc.collect(); torch.cuda.empty_cache()
    return out | {"_meta": {"Lmin": LMIN, "Lmax": LMAX, "exact_K": exact, "sec": round(time.time() - t0)}}


if __name__ == "__main__":
    f = dq.RES / "qes_chunker.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for key in (sys.argv[1:] or ["J2s"]):
        R[key] = run(key)
        f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
