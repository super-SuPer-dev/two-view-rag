"""ตรวจ content pooling: mean-pool เฉพาะ token เนื้อหา ไม่รวม instruction / [CLS] / [SEP]
(แนวเดียวกับ INSTRUCTOR, Su et al. 2022 ที่ตัด instruction ออกตอน pool) ไม่ใช้ LLM ไม่ train

4 แบบ: A เอกสารปกติ/query ปกติ, B เอกสาร content/query ปกติ, C ทั้งคู่ content, D เอกสารปกติ/query content
โมเดลที่มี instruction: jina-v3 (ยาว), nomic ("search_document: "), mE5 ("passage: ")

  BEIR NFCorpus, SciFact : เอกสารทั้งก้อนเป็น 1 ชิ้น (แบบมาตรฐาน), nDCG@10 + 95% CI ของ diff เทียบ A
  Qasper                 : jina-v3, paragraph ภายใน paper, MRR@10
  NitiBench              : jina-v3, มาตรา ค้นทั้งคลัง, MRR@10

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/content_pool.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/02_late_window/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402  (ci)
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402  (ME5)

T0 = time.time()


@torch.no_grad()
def encode(emb, texts, task, content, max_length=8192):
    """content=False: เหมือน Embedder.encode (mean ทุก token รวม instruction และ special)
    content=True : mean เฉพาะ token ของข้อความ (ตัด [CLS] + instruction ด้านหน้า และ [SEP] ท้ายสุด)"""
    if not content:
        return emb.encode(texts, task=task, max_length=max_length)
    instr = emb.q_instr if task == "query" else emb.d_instr
    n_i = len(emb.tok(instr, add_special_tokens=False)["input_ids"]) if instr else 0
    ids = []
    for i in range(0, len(texts), 4096):
        ids += emb.tok([instr + t for t in texts[i:i + 4096]], truncation=True, max_length=max_length)["input_ids"]
    out = None
    for b in emb._batches([len(x) for x in ids]):
        inp, mask = emb._pad([ids[i] for i in b])
        h = emb.forward(inp, mask, task)
        m = mask.clone().float()
        m[:, : 1 + n_i] = 0
        lens = mask.sum(1)
        m[torch.arange(len(b), device=m.device), lens - 1] = 0  # [SEP] ตัวสุดท้าย
        m = torch.where(m.sum(1, keepdim=True) > 0, m, mask.float())  # ข้อความว่าง: ใช้แบบปกติ
        e = F.normalize((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(texts), e.shape[1]))
        out[b] = e
    return out


VARIANTS = {"A": (False, False), "B": (True, False), "C": (True, True), "D": (False, True)}  # (doc content, query content)


def line(name, scores):
    base, s = scores["A"], f"  {name:34s} "
    for k, v in scores.items():
        lo, hi = bl.ci(v - base)
        star = "" if k == "A" else ("*" if lo > 0 else ("-" if hi < 0 else ""))
        s += f"{k} {v.mean():.4f}{star:1s} " + (f"({v.mean() - base.mean():+.4f}) " if k != "A" else "")
    print(s, flush=True)
    return {k: {"score": round(float(v.mean()), 4), "diff_CI": [round(x, 4) for x in bl.ci(v - base)]} for k, v in scores.items()}


def ndcg_per_query(D, Q, ds, qids):
    did = {d: i for i, d in enumerate(ds["doc_ids"])}
    S = Q.to(dq.DEVICE) @ D.to(dq.DEVICE).T
    for j, q in enumerate(qids):
        if q in did:
            S[j, did[q]] = -1e9
    top = S.topk(10, dim=1).indices.cpu().tolist()
    out = []
    for j, q in enumerate(qids):
        rel = ds["qrels"].get(q, {})
        dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
        ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
        idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
        out.append(dcg / idcg if idcg > 0 else 0.0)
    return np.array(out)


def beir(R):
    print("== BEIR nDCG@10 (เอกสารทั้งก้อน)  * / - = diff เทียบ A มีนัยสำคัญ")
    for key in ("J3", "Nom", "ME5"):
        emb = lc.Embedder(key)
        dq.fix_nomic_rotary(emb)
        ml = mt.MAXLEN.get(key, 8192)
        for dsn in ("NFCorpus", "SciFact"):
            t0 = time.time()
            ds = lc.get_dataset(dsn)
            texts = lc.doc_texts(ds, emb.tok)
            qids = list(ds["queries"]); qt = [ds["queries"][q] for q in qids]
            Dn, Dc = encode(emb, texts, "passage", False, ml), encode(emb, texts, "passage", True, ml)
            Qn, Qc = encode(emb, qt, "query", False, ml), encode(emb, qt, "query", True, ml)
            S = {k: ndcg_per_query(Dc if dc else Dn, Qc if qc else Qn, ds, qids) for k, (dc, qc) in VARIANTS.items()}
            R[f"beir_{dsn}_{key}"] = line(f"{dsn} / {key} ({len(qids)} q) [{time.time() - t0:.0f}s]", S)
            torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()


def qasper_j3(R):
    t0 = time.time()
    emb = lc.Embedder("J3")
    J = json.loads((dq.DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
    paras = [[p["text"] for p in x["paras"]] for x in J["papers"]]
    flat = [p for ps in paras for p in ps]
    qs = J["questions"]; qt = [q["q"] for q in qs]
    D = {c: bl.split(encode(emb, flat, "passage", c).numpy(), paras) for c in (False, True)}
    Qv = {c: encode(emb, qt, "query", c).numpy() for c in (False, True)}
    S = {}
    for k, (dc, qc) in VARIANTS.items():
        S[k] = np.array([next((1 / (i + 1) for i, x in enumerate(np.argsort(-(D[dc][q["pid"]] @ Qv[qc][j]))[:10])
                               if x in set(q["gold"])), 0.0) for j, q in enumerate(qs)])
    R["qasper_J3"] = line(f"\n== Qasper / J3 MRR@10 ภายใน paper [{time.time() - t0:.0f}s]", S)
    del emb; gc.collect(); torch.cuda.empty_cache()


def niti_j3(R):
    t0 = time.time()
    emb = lc.Embedder("J3")
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    secs = [s["text"] for law in N["laws"] for s in law["sections"]]
    gids = np.array([s["idx"] for law in N["laws"] for s in law["sections"]])
    qs = N["questions"]; qt = [q["q"] for q in qs]
    D = {c: encode(emb, secs, "passage", c) for c in (False, True)}
    Qv = {c: encode(emb, qt, "query", c) for c in (False, True)}
    S = {}
    for k, (dc, qc) in VARIANTS.items():
        top = (Qv[qc].to(dq.DEVICE) @ D[dc].to(dq.DEVICE).T).topk(10, dim=1).indices.cpu().numpy()
        S[k] = np.array([next((1 / (i + 1) for i, x in enumerate(gids[r]) if x in set(q["gold"])), 0.0) for r, q in zip(top, qs)])
    R["niti_J3"] = line(f"\n== NitiBench / J3 MRR@10 ค้นทั้งคลัง [{time.time() - t0:.0f}s]", S)
    del emb; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    R = {}
    beir(R); qasper_j3(R); niti_j3(R)
    (dq.RES / "content_pool.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
