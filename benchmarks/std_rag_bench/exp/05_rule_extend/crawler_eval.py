"""งาน 5: ชุดที่ข้อมูลอยู่ chunk ข้างๆ จริง — CRAwLeR-DK (arXiv 2606.21676, CC0; กฎหมายเดนมาร์ก 7 ฉบับ, 7,743 chunk, 158 คำถาม)

ทุกคำถามถูกคัดให้ "ตัดสินจาก chunk เฉลยอย่างเดียวไม่ได้" ต้องใช้ chunk ที่ถูกอ้างถึง / chunk ข้างๆ ใน § เดียวกัน
(repo CRAwLeR-PL บน HF มีข้อมูลเดนมาร์กชุดเดียวกัน จึงใช้ DK อย่างเดียว)
เอกสาร = กฎหมาย (prefix ของ chunk_id ก่อน "_"), เรียงตาม chunk_idx, ต่อด้วย "\n"
โมเดล multilingual: J3 (H = 128), mE5 (H = 64, max 512 token); ค้นทั้งคลัง; nDCG@10 และ Recall@10 (เฉลยเดียว)
วิธี (ล็อกเหมือนเดิม): naive, ±32, N2, P-pool, P-text, z(n,N2), z(n,Pp,N2), head-min
[นอกแผน, สำรวจ] ±128 และ หัว + ±128 เพื่อดูว่าบริบทข้างๆ ที่กว้างขึ้นช่วยไหม (ไม่ใช้เลือกค่าที่รายงานเป็นวิธีหลัก)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/crawler_eval.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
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
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import head_rule as hr  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402
import threeway as tw  # noqa: E402

T0 = time.time()
C = json.loads((dq.DATA / "crawler.json").read_text(encoding="utf-8"))["macja/CRAwLeR-DK"]


def build():
    by: dict = {}
    for r in C["chunks"]:
        by.setdefault(r["chunk_id"].split("_", 1)[0], []).append(r)
    texts, csp, cids = [], [], []
    for doc, rows in by.items():
        rows.sort(key=lambda r: r["chunk_idx"])
        t, sp = "", []
        for r in rows:
            if t:
                t += "\n"
            sp.append((len(t), len(t) + len(r["chunk"]))); t += r["chunk"]; cids.append(r["chunk_id"])
        texts.append(t); csp.append(sp)
    return texts, csp, cids


def recall10(S, labels, gold):
    top = S.topk(10, dim=1).indices.cpu().numpy()
    return np.array([float(any(x in set(g) for x in labels[r])) for r, g in zip(top, gold)])


if __name__ == "__main__":
    texts, csp, cids = build()
    labels = np.array(cids)
    qs = C["queries"]
    gold = [[q["chunk_id"]] for q in qs]
    first = hr.first_from_cids(cids)
    print(f"CRAwLeR-DK: {len(texts)} เอกสาร, {len(cids)} chunk, {len(qs)} คำถาม; เฉลยเป็น chunk แรก {np.mean([g[0] in set(labels[first]) for g in gold]):.0%}")
    R = {}
    for key, H, ml in (("J3", 128, 8192), ("ME5", 64, 512)):
        t0 = time.time()
        emb = lc.Embedder(key) if key == "ME5" else hl.load(key)

        def make():
            ids, tsp = hl.tok_spans(emb, texts, csp)
            ct = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
            return {"Q": emb.encode([q["query"] for q in qs], task="query", max_length=ml),
                    "En": emb.encode(ct, task="passage", max_length=ml),
                    "M32": mt.margin_late(emb, ids, tsp, 32, ml), "M128": mt.margin_late(emb, ids, tsp, 128, ml),
                    "E2": hl.head_local(emb, ids, tsp, H, 32, ml), "EP0": hl.head_local(emb, ids, tsp, H, 0, ml),
                    "E2w": hl.head_local(emb, ids, tsp, H, 128, ml),
                    "EP": emb.encode(tw.prefixed_texts(emb.tok, ids, tsp, ct, H), task="passage", max_length=ml)}
        d = tw.cached(f"crawler_DK_{key}", make)
        Q = d["Q"].to(dq.DEVICE)
        S = {name: Q @ d[k].to(dq.DEVICE).T for name, k in (("naive", "En"), ("±32", "M32"), ("±128", "M128"), ("N2", "E2"),
                                                              ("P-pool", "EP0"), ("P-text", "EP"), ("หัว+±128", "E2w"))}
        S["z(n,N2)"] = tw.zmax_k([S["naive"], S["N2"]])
        S["z(n,Pp,N2)"] = tw.zmax_k([S["naive"], S["P-pool"], S["N2"]])
        S["head-min"] = hr.variants(S["naive"], S["N2"], first)["head-min"]
        M = {k: fr.rank_metric(v, labels, gold, "ndcg") for k, v in S.items()}
        Rc = {k: recall10(v, labels, gold) for k, v in S.items()}
        print(f"\n== {key} [{time.time() - t0:.0f}s]  (nDCG@10 / Recall@10 ×100; CI = เทียบ naive)")
        R[key] = {}
        for k in M:
            lo, hi = bl.ci(M[k] - M["naive"])
            print(f"  {k:11s} nDCG {100 * M[k].mean():5.1f}  R@10 {100 * Rc[k].mean():5.1f}  vs naive ({100 * lo:+.1f},{100 * hi:+.1f})")
            R[key][k] = {"ndcg10": round(100 * float(M[k].mean()), 2), "recall10": round(100 * float(Rc[k].mean()), 2),
                         "vs_naive_CI": [round(100 * lo, 2), round(100 * hi, 2)]}
        lo, hi = bl.ci(M["N2"] - M["P-pool"])
        print(f"  ±32 ช่วยเมื่อมีหัวแล้ว (N2 − P-pool): {100 * (M['N2'].mean() - M['P-pool'].mean()):+.1f} ({100 * lo:+.1f},{100 * hi:+.1f})")
        R[key]["N2_minus_Ppool_CI"] = [round(100 * lo, 2), round(100 * hi, 2)]
        del emb, S; gc.collect(); torch.cuda.empty_cache()
        (dq.RES / "crawler_eval.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
