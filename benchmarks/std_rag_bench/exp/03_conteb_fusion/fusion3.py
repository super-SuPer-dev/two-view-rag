"""N7: รวม naive + N2 แบบปรับสเกล (ไม่ train ไม่ใช้ LLM)

  max / sum : แบบเดิม (คะแนน cosine ตรงๆ)
  z-max     : z-score ต่อ query (ข้ามผู้สมัครทั้งหมด) ของแต่ละแบบ แล้ว max
  z-sum     : z-score ต่อ query แล้วรวม
  rrf       : 1/(60 + อันดับ naive) + 1/(60 + อันดับ N2)
BEIR: รวมที่ระดับเอกสาร (คะแนนเอกสารของแต่ละแบบ = max ของ chunk ก่อน แล้วค่อยปรับสเกล/รวม)
ตรวจสมมติฐานเรื่องสเกล: พิมพ์ค่าเฉลี่ยของคะแนนอันดับ 1 ของ naive และ N2

embedding เก็บไว้ที่ results/emb_cache/ เพื่อลองวิธีรวมอื่นได้โดยไม่ต้อง encode ใหม่
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion3.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import functools
import gc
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
import bounded_late as bl  # noqa: E402
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402

CACHE = dq.RES / "emb_cache"; CACHE.mkdir(parents=True, exist_ok=True)
T0 = time.time()
R = {}


def z(S):
    return (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)


def rrf(S, k=60):
    rank = S.argsort(1, descending=True).argsort(1).float()
    return 1.0 / (k + rank + 1)


def fused(Sn, S2):
    return {"naive": Sn, "N2": S2, "max": torch.maximum(Sn, S2), "sum": Sn + S2,
            "z-max": torch.maximum(z(Sn), z(S2)), "z-sum": z(Sn) + z(S2), "rrf": rrf(Sn) + rrf(S2)}


def report(name, M, Sn, S2):
    best = max(("naive", "N2"), key=lambda k: M[k].mean())
    line = f"  {name:26s} top1 naive {Sn.max(1).values.mean():.3f} / N2 {S2.max(1).values.mean():.3f} |"
    out = {}
    for k, v in M.items():
        lo, hi = bl.ci(v - M[best])
        mk = "" if k in ("naive", "N2") else ("*" if lo > 0 else ("-" if hi < 0 else "="))
        line += f" {k} {100 * v.mean():.1f}{mk}"
        out[k] = round(100 * float(v.mean()), 2)
    print(line, flush=True)
    R[name] = out


def cached(tag, fn):
    p = CACHE / f"{tag}.pt"
    if p.exists():
        return torch.load(p)
    obj = fn()
    torch.save(obj, p)
    return obj


# ---------------------------------------------------------------- ConTEB / NitiBench (ระดับ chunk)
def chunk_task(emb, key, name, H, ml):
    def make():
        if name == "niti":
            N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
            texts, csp = [], []
            for law in N["laws"]:
                t, pr = "", []
                for i, s in enumerate(law["sections"]):
                    if i:
                        t += "\n\n"
                    pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
                texts.append(t); csp.append(pr)
            labels = [s["idx"] for law in N["laws"] for s in law["sections"]]
            qtext, gold = [q["q"] for q in N["questions"]], [q["gold"] for q in N["questions"]]
        else:
            docs, qs = ce.build(name)
            texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
            labels = [c for d in docs for c in d["cids"]]
            qtext, gold = [q["query"] for q in qs], [[q["chunk_id"]] for q in qs]
        ids, tsp = hl.tok_spans(emb, texts, csp)
        return {"Q": emb.encode(qtext, task="query", max_length=ml),
                "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml),
                "E2": hl.head_local(emb, ids, tsp, H, 32, ml), "labels": labels, "gold": gold}
    d = cached(f"{name}_{key}", make)
    Q, En, E2 = d["Q"].to(dq.DEVICE), d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
    labels = np.array(d["labels"]); Sn, S2 = Q @ En.T, Q @ E2.T
    niti = name == "niti"
    M = {}
    for k, S in fused(Sn, S2).items():
        top = S.topk(10, dim=1).indices.cpu().numpy()
        M[k] = np.array([next(((1 / (i + 1)) if niti else (1 / math.log2(i + 2))
                               for i, x in enumerate(labels[r]) if x in set(g)), 0.0) for r, g in zip(top, d["gold"])])
    report(f"{'NitiBench' if niti else 'ConTEB ' + name} / {key}", M, Sn, S2)


# ---------------------------------------------------------------- BEIR (ระดับเอกสาร)
def beir_task(key, dsn, ck, H):
    def make():
        ds, emb = lc.get_dataset(dsn), lc.get_embedder(key)
        texts = lc.doc_texts(ds, emb.tok)
        encs = lc.encode_offsets(emb.tok, texts)
        tsp = [[(a, b) for a, b in (lc.chunk_fixed(e, 256) if ck == "fixed" else lc.chunk_sentences(e, 5)) if b > a] for e in encs]
        qids = list(ds["queries"])
        return {"Q": emb.encode([ds["queries"][q] for q in qids], "query"),
                "En": emb.encode(emb.tok.batch_decode([e.ids[a:b] for e, sp in zip(encs, tsp) for a, b in sp]), "passage"),
                "E2": hl.head_local(emb, [e.ids for e in encs], tsp, H, 32),
                "cdoc": torch.tensor([i for i, sp in enumerate(tsp) for _ in sp]), "n_docs": len(texts)}
    d = cached(f"beir_{dsn}_{key}_{ck}", make)
    ds = lc.get_dataset(dsn)
    qids = list(ds["queries"]); did = {x: i for i, x in enumerate(ds["doc_ids"])}
    Q, cdoc = d["Q"].to(dq.DEVICE), d["cdoc"].to(dq.DEVICE)
    agg = lambda S: torch.full((S.shape[0], d["n_docs"]), -1e9, device=dq.DEVICE).scatter_reduce(1, cdoc.expand(S.shape[0], -1), S, "amax")
    def fill(D):  # เอกสารที่ไม่มี chunk ได้ -1e9: แทนด้วยค่าต่ำสุดของแถว ไม่ให้ทำลาย z-score
        bad = D < -1e8
        return torch.where(bad, D.masked_fill(bad, float("inf")).min(1, keepdim=True).values, D)
    Dn, D2 = fill(agg(Q @ d["En"].to(dq.DEVICE).T)), fill(agg(Q @ d["E2"].to(dq.DEVICE).T))
    M = {}
    for k, S in fused(Dn, D2).items():
        S = S.clone()
        for j, q in enumerate(qids):
            if q in did:
                S[j, did[q]] = -1e18
        top = S.topk(10, dim=1).indices.cpu().tolist()
        vals = []
        for j, q in enumerate(qids):
            rel = ds["qrels"].get(q, {})
            dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
            ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
            idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        M[k] = np.array(vals)
    report(f"BEIR {dsn} {ck} / {key}", M, Dn, D2)


if __name__ == "__main__":
    print("(top1 = ค่าเฉลี่ยคะแนนอันดับ 1 / * - = เทียบตัวที่ดีกว่าระหว่าง naive กับ N2; คะแนน ×100)")
    print("== BEIR nDCG@10")
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"), ("J2s", "SciFact", "fixed"),
                         ("J2s", "SciFact", "sentences"), ("J3", "SciFact", "fixed")):
        beir_task(key, dsn, ck, 64 if key == "J2s" else 128)
    lc._EMB.clear(); gc.collect(); torch.cuda.empty_cache()
    print("\n== ConTEB nDCG@10 / NitiBench MRR@10")
    for key, H, ml, sets in (("J2s", 64, 8192, ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                             ("ME5", 64, 512, ["football", "geography", "insurance", "covid-qa", "niti"]),
                             ("J3", 128, 8192, ["football", "insurance", "covid-qa", "niti"])):
        emb = hl.load(key) if key != "ME5" else lc.Embedder("ME5")
        for s in sets:
            chunk_task(emb, key, s, H, ml); torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()
        (dq.RES / "fusion3.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    (dq.RES / "fusion3.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
