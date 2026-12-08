"""ข้อมูลที่ขาดอยู่ chunk ข้างๆ บ่อยแค่ไหน และ ±32 ของ N2 ช่วยเมื่อไหร่ (ชุดที่ไม่ได้ใช้เลือกค่า)

ข้ออ้างหลักของ N2 เหนือ "หัวเอกสารเป็นข้อความ" มาจาก insurance ชุดเดียว [R27] จึงทดสอบกับ
  ConTEB held-out 8 ชุดจาก [R24] (us-presidents, scientists, companies, physicists, authors, dates, tech-qa, maritime-qa)
  + 2 ชุดที่ไม่เคยใช้: us_constitution (เอกสารเดียว 111 chunk แบบ insurance), esg-reports (30 รายงาน, เฉลยหลาย chunk)
วิธี (ค่าล็อกเหมือนเดิม: H = 64 (J2s) / 128 (J3), m = 32, z-max = สุ่ม 1,000 + union top-100)
  naive / ±32 (บริบทข้างๆ อย่างเดียว) / P-text (หัวเป็นข้อความ) / P-pool (หัว + chunk) / N2 (หัว + ±32)
  z(naive, N2), z(naive, P-text)
ตัวบ่งชี้ "ต้องใช้ข้อมูลข้างๆ": N2 − P-pool (ผลของ ±32 เมื่อมีหัวแล้ว) และ ±32 − naive
nDCG@10 แบบเฉลยหลาย chunk (relevance 0/1, IDCG จาก min(10, จำนวนเฉลย)); เฉลยเดียวเท่ากับตัววัดเดิม

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/neighbour_test.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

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
import fusion_topn as ft  # noqa: E402
import head_local as hl  # noqa: E402
import margin_test as mt  # noqa: E402
from prefix_baseline import prefixed_texts  # noqa: E402

T0 = time.time()
DATA = json.loads((dq.DATA / "conteb_heldout.json").read_text(encoding="utf-8"))
# us_constitution / esg-reports: แปลงจาก parquet (split test) เป็น data/conteb_extra.json ด้วย venv ของโฟลเดอร์นี้ (มี pyarrow)
DATA |= json.loads((dq.DATA / "conteb_extra.json").read_text(encoding="utf-8"))
ce.DATA = DATA
SETS = ["us_constitution", "esg-reports", "us-presidents", "scientists", "companies", "physicists", "authors",
        "dates", "tech-qa", "maritime-qa"]
KEYS = ["naive", "±32", "P-text", "P-pool", "N2", "z(n,N2)", "z(n,P-text)"]
R, ROWS = {}, []


def run(emb, key, name, H):
    docs, qs = ce.build(name)
    texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    cids = np.array([c for d in docs for c in d["cids"]])
    ids, tsp = hl.tok_spans(emb, texts, csp)
    ct = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
    Q = emb.encode([q["query"] for q in qs], task="query").to(dq.DEVICE)
    E = {"naive": emb.encode(ct, task="passage"), "±32": mt.margin_late(emb, ids, tsp, 32, 8192),
         "P-text": emb.encode(prefixed_texts(emb.tok, ids, tsp, ct, H), task="passage"),
         "P-pool": hl.head_local(emb, ids, tsp, H, 0), "N2": hl.head_local(emb, ids, tsp, H, 32)}
    S = {k: Q @ v.to(dq.DEVICE).T for k, v in E.items()}
    S["z(n,N2)"] = ft.zmax_sampled(S["naive"], S["N2"], 1000)
    S["z(n,P-text)"] = ft.zmax_sampled(S["naive"], S["P-text"], 1000)

    def ndcg(s):
        top = s.topk(min(10, s.shape[1]), dim=1).indices.cpu().numpy()
        out = []
        for r, q in zip(top, qs):
            g = set(q.get("gold", [q["chunk_id"]]))
            dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(cids[r]) if x in g)
            out.append(dcg / sum(1 / math.log2(i + 2) for i in range(min(10, len(g)))))
        return np.array(out)
    M = {k: ndcg(v) for k, v in S.items()}
    line = f"  {name:15s} {key:3s}"
    for k in KEYS:
        lo, hi = bl.ci(M[k] - M["N2"])
        mk = "" if k in ("naive", "N2") else ("+" if lo > 0 else ("-" if hi < 0 else "="))
        line += f" {k} {100 * M[k].mean():5.1f}{mk}"
    lo, hi = bl.ci(M["N2"] - M["P-pool"])
    line += f" | ±32 ช่วย (N2−P-pool) {100 * (M['N2'].mean() - M['P-pool'].mean()):+5.1f} ({100 * lo:+.1f},{100 * hi:+.1f})"
    print(line, flush=True)
    R[f"{name}/{key}"] = {k: round(100 * float(M[k].mean()), 2) for k in KEYS} | {
        "n_docs": len(docs), "n_chunks": len(cids), "n_q": len(qs),
        "N2_minus_Ppool_CI": [round(100 * lo, 2), round(100 * hi, 2)]}
    ROWS.append(R[f"{name}/{key}"])


if __name__ == "__main__":
    print("(nDCG@10 ×100; + / - / = เทียบ N2, 95% paired bootstrap)")
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        dq.fix_nomic_rotary(emb)
        for s in SETS:
            run(emb, key, s, H); torch.cuda.empty_cache()
            (dq.RES / "neighbour_test.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        del emb; gc.collect(); torch.cuda.empty_cache()
    best = [max(r["naive"], r["N2"]) for r in ROWS]
    print(f"\n{len(ROWS)} การทดลอง: ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด")
    R["summary"] = {}
    for k in KEYS:
        reg = [b - r[k] for b, r in zip(best, ROWS)]
        print(f"  {k:12s} {np.mean([r[k] for r in ROWS]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f}")
        R["summary"][k] = {"mean": round(float(np.mean([r[k] for r in ROWS])), 2),
                           "mean_regret": round(float(np.mean(reg)), 2), "max_regret": round(float(np.max(reg)), 2)}
    (dq.RES / "neighbour_test.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
