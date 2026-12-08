"""Baseline ที่ขาด (REPORT 5.1): เอาหัวเอกสารต่อหน้า chunk เป็นข้อความ แล้ว embed แบบ naive (แบบ DAPR / title-chain)

แยกส่วนประกอบของ N2 (หัว H token + ±32, เฉลี่ยเฉพาะ token ของ chunk):
  P-text : ข้อความ = decode(token[0:min(H, s)]) + "\\n" + chunk  → encode ปกติ เฉลี่ยทุก token   (วิธีที่ใช้กันทั่วไป)
  P-pool : input เดียวกับ N2 แต่ m = 0 (หัว + chunk) เฉลี่ยเฉพาะ token ของ chunk               (N2 ไม่มีช่วงรอบตัว)
  N2     : หัว + ±32 เฉลี่ยเฉพาะ token ของ chunk (จาก results/emb_cache/)
  z-max(naive, X) : z-score ต่อ query จากตัวอย่างสุ่ม 1,000 + ผู้สมัคร union top-100 (เหมือน REPORT 4.3)
ชุดเดียวกับ fusion3.py (19 การทดลอง); naive / N2 ใช้ embedding ที่เก็บไว้ จึง encode เพิ่มแค่ P-text, P-pool
ค่า H เหมือน N2: 64 (J2s, mE5) / 128 (J3)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/prefix_baseline.py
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
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402,F401  (ลงทะเบียน ME5)

CACHE = dq.RES / "emb_cache"
T0 = time.time()
R, ROWS = {}, []


def prefixed_texts(tok, ids_list, tsp, chunk_texts, H):
    out, k = [], 0
    for ids, sp in zip(ids_list, tsp):
        for s, _ in sp:
            head = tok.decode(ids[0:min(H, s)]).strip()
            out.append(f"{head}\n{chunk_texts[k]}" if head else chunk_texts[k]); k += 1
    return out


def cached(tag, fn):
    p = CACHE / f"{tag}.pt"
    if p.exists():
        return torch.load(p)
    obj = fn(); torch.save(obj, p)
    return obj


def report(name, M):
    keys = ["naive", "N2", "P-text", "P-pool", "z(n,N2)", "z(n,P-text)"]
    line = f"  {name:26s}"
    for k in keys:
        lo, hi = bl.ci(M[k] - M["N2"])
        mk = "" if k in ("naive", "N2") else ("+" if lo > 0 else ("-" if hi < 0 else "="))
        line += f" {k} {100 * M[k].mean():5.1f}{mk}"
    print(line, flush=True)
    R[name] = {k: round(100 * float(M[k].mean()), 2) for k in keys}
    ROWS.append(R[name])


def fuse(S):
    S["z(n,N2)"] = ft.zmax_sampled(S["naive"], S["N2"], 1000)
    S["z(n,P-text)"] = ft.zmax_sampled(S["naive"], S["P-text"], 1000)
    return S


# ---------------------------------------------------------------- ConTEB / NitiBench (ระดับ chunk)
def chunk_task(emb, key, name, H, ml):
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
    else:
        docs, _ = ce.build(name)
        texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    base = torch.load(CACHE / f"{name}_{key}.pt")

    def make():
        ids, tsp = hl.tok_spans(emb, texts, csp)
        ct = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
        return {"EP": emb.encode(prefixed_texts(emb.tok, ids, tsp, ct, H), task="passage", max_length=ml),
                "EP0": hl.head_local(emb, ids, tsp, H, 0, ml)}
    d = cached(f"{name}_{key}_prefix", make)
    assert d["EP"].shape == base["En"].shape
    Q = base["Q"].to(dq.DEVICE)
    S = fuse({"naive": Q @ base["En"].to(dq.DEVICE).T, "N2": Q @ base["E2"].to(dq.DEVICE).T,
              "P-text": Q @ d["EP"].to(dq.DEVICE).T, "P-pool": Q @ d["EP0"].to(dq.DEVICE).T})
    labels, niti = np.array(base["labels"]), name == "niti"
    M = {}
    for k, s in S.items():
        top = s.topk(10, dim=1).indices.cpu().numpy()
        M[k] = np.array([next(((1 / (i + 1)) if niti else (1 / math.log2(i + 2))
                               for i, x in enumerate(labels[r]) if x in set(g)), 0.0) for r, g in zip(top, base["gold"])])
    report(f"{'NitiBench' if niti else 'ConTEB ' + name} / {key}", M)


# ---------------------------------------------------------------- BEIR (ระดับเอกสาร)
def beir_task(key, dsn, ck, H):
    base = torch.load(CACHE / f"beir_{dsn}_{key}_{ck}.pt")
    ds = lc.get_dataset(dsn)

    def make():
        emb = lc.get_embedder(key)
        texts = lc.doc_texts(ds, emb.tok)
        encs = lc.encode_offsets(emb.tok, texts)
        tsp = [[(a, b) for a, b in (lc.chunk_fixed(e, 256) if ck == "fixed" else lc.chunk_sentences(e, 5)) if b > a] for e in encs]
        ids = [e.ids for e in encs]
        ct = emb.tok.batch_decode([e.ids[a:b] for e, sp in zip(encs, tsp) for a, b in sp])
        return {"EP": emb.encode(prefixed_texts(emb.tok, ids, tsp, ct, H), "passage"),
                "EP0": hl.head_local(emb, ids, tsp, H, 0)}
    d = cached(f"beir_{dsn}_{key}_{ck}_prefix", make)
    assert d["EP"].shape == base["En"].shape
    qids = list(ds["queries"]); did = {x: i for i, x in enumerate(ds["doc_ids"])}
    Q, cdoc = base["Q"].to(dq.DEVICE), base["cdoc"].to(dq.DEVICE)

    def agg(E):
        D = torch.full((Q.shape[0], base["n_docs"]), -1e9, device=dq.DEVICE).scatter_reduce(
            1, cdoc.expand(Q.shape[0], -1), Q @ E.to(dq.DEVICE).T, "amax")
        bad = D < -1e8
        D = torch.where(bad, D.masked_fill(bad, float("inf")).min(1, keepdim=True).values, D)
        for j, q in enumerate(qids):
            if q in did:
                D[j, did[q]] = D[j].min() - 1
        return D
    S = fuse({"naive": agg(base["En"]), "N2": agg(base["E2"]), "P-text": agg(d["EP"]), "P-pool": agg(d["EP0"])})
    M = {}
    for k, s in S.items():
        top = s.topk(10, dim=1).indices.cpu().tolist()
        vals = []
        for j, q in enumerate(qids):
            rel = ds["qrels"].get(q, {})
            dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
            ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
            idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        M[k] = np.array(vals)
    report(f"BEIR {dsn} {ck} / {key}", M)


if __name__ == "__main__":
    print("(×100; + / - / = เทียบ N2 แบบ 95% paired bootstrap)")
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"), ("J2s", "SciFact", "fixed"),
                         ("J2s", "SciFact", "sentences"), ("J3", "SciFact", "fixed")):
        beir_task(key, dsn, ck, 64 if key == "J2s" else 128)
    lc._EMB.clear(); gc.collect(); torch.cuda.empty_cache()
    for key, H, ml, sets in (("J2s", 64, 8192, ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                             ("ME5", 64, 512, ["football", "geography", "insurance", "covid-qa", "niti"]),
                             ("J3", 128, 8192, ["football", "insurance", "covid-qa", "niti"])):
        emb = hl.load(key) if key != "ME5" else lc.Embedder("ME5")
        for s in sets:
            chunk_task(emb, key, s, H, ml); torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()
        (dq.RES / "prefix_baseline.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    keys = list(ROWS[0])
    best = [max(r["naive"], r["N2"]) for r in ROWS]
    print(f"\n{len(ROWS)} การทดลอง: ค่าเฉลี่ย / เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด")
    R["summary"] = {}
    for k in keys:
        reg = [b - r[k] for b, r in zip(best, ROWS)]
        print(f"  {k:12s} {np.mean([r[k] for r in ROWS]):5.1f} | เสีย {np.mean(reg):5.2f} / {np.max(reg):5.2f}")
        R["summary"][k] = {"mean": round(float(np.mean([r[k] for r in ROWS])), 2),
                           "mean_regret": round(float(np.mean(reg)), 2), "max_regret": round(float(np.max(reg)), 2)}
    (dq.RES / "prefix_baseline.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
