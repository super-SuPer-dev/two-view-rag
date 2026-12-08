"""งาน 6: โมเดลหลักที่แรงกว่า (mean pooling) — วิธีนี้ยังช่วยโมเดลที่แรงขึ้นไหม

โมเดล: multilingual-e5-large (ME5L, 560M, 512 token, multilingual) และ nomic-embed-text-v1.5 (Nom15, 137M, 8,192 token, อังกฤษ)
(ModernBERT-embed ใช้ไม่ได้ใน venv นี้ — transformers 4.43; ไม่แก้ venv ตามกติกา)
ค่าล็อก: H = 64 ทั้งคู่ (กฎเดิม: 64 สำหรับโมเดลเล็ก / 512 token), m = 32, z-max แบบสุ่ม 1,000 + union top-100
ชุด (ใช้ทั้งชุดเลือกค่าและ held-out ที่มีอยู่; ไม่มีการเลือกค่าใหม่):
  ConTEB football / geography / insurance / covid-qa (A), us-presidents / scientists / physicists / us_constitution (B),
  narrative_qa_non_0 (D), NitiBench (A, ME5L เท่านั้นเพราะเป็นภาษาไทย)
วิธี: naive, N2, P-pool, z(n, N2); รายงานเทียบกับ J3 / mE5-base จากผลเดิม

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/strong_models.py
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
import latechunk as lc  # noqa: E402
import threeway as tw  # noqa: E402

lc.MODELS["ME5L"] = dict(name="intfloat/multilingual-e5-large", q_instr="query: ", d_instr="passage: ")
lc.TOKEN_BUDGET["ME5L"] = 32768
lc.MODELS["Nom15"] = dict(name="nomic-ai/nomic-embed-text-v1.5", q_instr="search_query: ", d_instr="search_document: ")
lc.TOKEN_BUDGET["Nom15"] = 32768
ce = fr.ce
T0 = time.time()
ALL = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
ALL |= json.loads((dq.DATA / "conteb_heldout.json").read_text(encoding="utf-8"))
ALL |= json.loads((dq.DATA / "conteb_extra.json").read_text(encoding="utf-8"))
ALL |= json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
SETS = ["football", "geography", "insurance", "covid-qa", "us-presidents", "scientists", "physicists", "us_constitution",
        "narrative_qa_non_0:train"]
NITI = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))


def niti_docs():
    texts, csp = [], []
    for law in NITI["laws"]:
        t, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                t += "\n\n"
            pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
        texts.append(t); csp.append(pr)
    return texts, csp


def evaluate(d, labels, gold, kind):
    out: dict = {}
    for b in range(0, d["Q"].shape[0], 1000):
        Qb = d["Q"][b:b + 1000].to(dq.DEVICE)
        S = {k: Qb @ d[v].to(dq.DEVICE).T for k, v in (("naive", "En"), ("N2", "E2"), ("P-pool", "EP0"))}
        S["z(n,N2)"] = tw.zmax_k([S["naive"], S["N2"]])
        for k, s in S.items():
            out.setdefault(k, []).append(fr.rank_metric(s, labels, gold[b:b + 1000], kind))
        del S; torch.cuda.empty_cache()
    return {k: np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    ce.DATA = ALL
    R = {}
    for key, ml, sets in (("Nom15", 8192, SETS), ("ME5L", 512, SETS + ["niti"])):
        t0 = time.time()
        emb = lc.Embedder(key)
        if next(emb.model.parameters()).dtype == torch.float32:
            emb.model.half()
        dq.fix_nomic_rotary(emb)
        print(f"\n== {key} ({emb.name})  ×100; CI = z(n, N2) − naive", flush=True)
        for name in sets:
            if name == "niti":
                texts, csp = niti_docs()
                labels = np.array([s["idx"] for law in NITI["laws"] for s in law["sections"]])
                qtext, gold, kind = [q["q"] for q in NITI["questions"]], [q["gold"] for q in NITI["questions"]], "mrr"
            else:
                docs, qs = ce.build(name)
                texts, csp = [x["text"] for x in docs], [x["spans"] for x in docs]
                labels = np.array([c for x in docs for c in x["cids"]])
                qtext, gold, kind = [q["query"] for q in qs], [q.get("gold", [q["chunk_id"]]) for q in qs], "ndcg"

            def make():
                ids, tsp = hl.tok_spans(emb, texts, csp)
                return {"Q": emb.encode(qtext, task="query", max_length=ml),
                        "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml),
                        "E2": hl.head_local(emb, ids, tsp, 64, 32, ml), "EP0": hl.head_local(emb, ids, tsp, 64, 0, ml)}
            d = tw.cached(f"strong_{name.replace(':', '_')}_{key}", make)
            M = evaluate(d, labels, gold, kind)
            lo, hi = bl.ci(M["z(n,N2)"] - M["naive"])
            print(f"  {name:26s} " + " ".join(f"{k} {100 * v.mean():5.1f}" for k, v in M.items())
                  + f" | ({100 * lo:+.1f},{100 * hi:+.1f})", flush=True)
            R[f"{name}/{key}"] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()}
            torch.cuda.empty_cache()
            (dq.RES / "strong_models.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  [{key}: {time.time() - t0:.0f}s]", flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()
    for key in ("Nom15", "ME5L"):
        rows = [v for k, v in R.items() if k.endswith("/" + key)]
        best = [max(r["naive"], r["N2"]) for r in rows]
        print(f"\nสรุป {key} ({len(rows)}): " + " ".join(f"{k} {np.mean([r[k] for r in rows]):5.1f}" for k in rows[0])
              + f" | เสีย z(n,N2) {np.mean([b - r['z(n,N2)'] for b, r in zip(best, rows)]):.2f} / {np.max([b - r['z(n,N2)'] for b, r in zip(best, rows)]):.2f}"
              + f" | แย่กว่า naive สุด {min(r['z(n,N2)'] - r['naive'] for r in rows):+.1f}")
    print(f"รวม {time.time() - T0:.0f}s")
