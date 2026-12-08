"""N1 ใน ROADMAP: ทดสอบบน ConTEB (Conti et al., 2025) ซึ่ง chunk "ต้องใช้บริบท"

ConTEB: chunk มาให้แล้ว (เช่น football / geography ซ่อนชื่อหัวข้อใน chunk, covid-qa ตัดทุก 1,000 ตัวอักษร)
ค้น chunk จากทั้งคลังของชุดนั้น เฉลย = chunk_id เดียว วัด nDCG@10 (ตามที่ ConTEB ใช้)

เทียบ: naive / ±32 / ±64 / ±128 / ±256 token / late ทั้งเอกสาร (ทั้งหมด ไม่ใช้ LLM ไม่ train)
คำถามคือ: ข้อแนะนำ "จำกัดบริบท" ของเรายังใช้ได้ไหม เมื่อข้อมูลที่ต้องใช้อยู่ไกล (เช่นชื่อคนอยู่ต้นเอกสาร)

ข้อมูล: data/conteb.json (แปลงจาก parquet ใน data/conteb/ ด้วย venv ของโฟลเดอร์นี้)
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/conteb_eval.py [J2s J3]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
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
import bounded_late as bl  # noqa: E402  (ci, tok_span)
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402

DATASETS = ["football", "geography", "covid-qa", "insurance", "narrative-qa", "mldr-conteb-eval"]
MARGINS = [32, 64, 128, 256]
MAXQ = 3000  # narrative-qa มี 27,953 คำถาม: สุ่ม 3,000 (seed 0) ให้เร็ว
T0 = time.time()
DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))


def build(name):
    docs: dict[str, list] = {}
    for r in DATA[name]["docs"]:
        d, c = r["chunk_id"].rsplit("_", 1)
        docs.setdefault(d, []).append((int(c), r["chunk_id"], r["chunk"]))
    out = []
    for d, items in docs.items():
        items.sort()
        text, spans, cids = "", [], []
        for _, cid, ch in items:
            if text:
                text += " "
            spans.append((len(text), len(text) + len(ch))); text += ch; cids.append(cid)
        out.append({"text": text, "spans": spans, "cids": cids})
    qs = DATA[name]["queries"]
    if len(qs) > MAXQ:
        idx = np.random.default_rng(0).choice(len(qs), MAXQ, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return out, qs


def ndcg(E, cids, Q, qs):
    top = (Q.to(dq.DEVICE) @ E.to(dq.DEVICE).T).topk(10, dim=1).indices.cpu().numpy()
    return np.array([next((1 / math.log2(i + 2) for i, x in enumerate(r) if cids[x] == q["chunk_id"]), 0.0)
                     for r, q in zip(top, qs)])


def run(key):
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    print(f"\n== {key} ({emb.name})  nDCG@10, diff เทียบ naive (* / - = มีนัยสำคัญ 95%)", flush=True)
    res = {}
    for name in DATASETS:
        t0 = time.time()
        docs, qs = build(name)
        cids = [c for d in docs for c in d["cids"]]
        enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in docs]
        ids = [e["input_ids"] for e in enc]
        tsp = [[bl.tok_span([a for a, _ in e["offset_mapping"]], a, b) for a, b in d["spans"]] for e, d in zip(enc, docs)]
        Q = emb.encode([q["query"] for q in qs], task="query")
        V = {"naive": emb.encode([d["text"][a:b] for d in docs for a, b in d["spans"]], task="passage")}
        for m in MARGINS:
            V[f"±{m}"] = mt.margin_late(emb, ids, tsp, m)
            torch.cuda.empty_cache()
        V["ทั้งเอกสาร"] = torch.from_numpy(np.concatenate(dq.late_pool(emb, [d["text"] for d in docs], [d["spans"] for d in docs])))
        torch.cuda.empty_cache()
        S = {k: ndcg(E, cids, Q, qs) for k, E in V.items()}
        line = f"  {name:16s} ({len(cids):6,d} chunk, {len(qs):5,d} q) "
        res[name] = {}
        for k, v in S.items():
            lo, hi = bl.ci(v - S["naive"])
            mk = "" if k == "naive" else ("*" if lo > 0 else ("-" if hi < 0 else ""))
            line += f"| {k} {100 * v.mean():5.2f}{mk} "
            res[name][k] = {"nDCG@10": round(100 * float(v.mean()), 2), "vs_naive_CI": [round(100 * lo, 2), round(100 * hi, 2)]}
        print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
    avg = {k: round(float(np.mean([res[d][k]["nDCG@10"] for d in DATASETS])), 2) for k in res[DATASETS[0]]}
    print("  ค่าเฉลี่ย 6 ชุด: " + " | ".join(f"{k} {v:.2f}" for k, v in avg.items()), flush=True)
    res["avg"] = avg
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    f = dq.RES / "conteb_eval.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for k in (sys.argv[1:] or ["J2s", "J3"]):
        R[k] = run(k)
        f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
