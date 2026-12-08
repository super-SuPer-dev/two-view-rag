"""ตรวจ max(naive, N2) เพิ่มเติม: BEIR, mE5, และ ConTEB ชุดที่เหลือกับ jina-v3

  BEIR (คะแนนเอกสาร = max ของ chunk): NFCorpus / SciFact × fixed 256 / sentences (J2s), SciFact (J3)
      เทียบ naive / N2 / max กับ late ทั้งเอกสาร (ค่าเดิมจาก paper_repro)
  mE5 (รับได้ 512 token): NitiBench + ConTEB football / geography / insurance / covid-qa
  J3: ConTEB geography / narrative-qa

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion2.py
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
import diag_late_qasper as dq  # noqa: E402
import fusion as fu  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402  (ลงทะเบียน ME5, STORED ค่า BEIR เดิม)

T0 = time.time()
R = {}


@torch.no_grad()
def beir(key, dsn, ck, H):
    t0 = time.time()
    ds, emb = lc.get_dataset(dsn), lc.get_embedder(key)
    texts = lc.doc_texts(ds, emb.tok)
    encs = lc.encode_offsets(emb.tok, texts)
    tsp = [[(a, b) for a, b in (lc.chunk_fixed(e, 256) if ck == "fixed" else lc.chunk_sentences(e, 5)) if b > a] for e in encs]
    cdoc = torch.tensor([i for i, sp in enumerate(tsp) for _ in sp], device=dq.DEVICE)
    En = emb.encode(emb.tok.batch_decode([e.ids[a:b] for e, sp in zip(encs, tsp) for a, b in sp]), "passage").to(dq.DEVICE)
    E2 = hl.head_local(emb, [e.ids for e in encs], tsp, H, 32).to(dq.DEVICE)
    qids = list(ds["queries"]); Q = emb.encode([ds["queries"][q] for q in qids], "query").to(dq.DEVICE)
    did = {d: i for i, d in enumerate(ds["doc_ids"])}
    scores = {"naive": [], "N2": [], "max": []}
    for a in range(0, len(qids), 64):
        q = Q[a:a + 64]
        agg = lambda S: torch.full((q.shape[0], len(texts)), -1e9, device=dq.DEVICE).scatter_reduce(1, cdoc.expand(q.shape[0], -1), S, "amax")
        Dn, D2 = agg(q @ En.T), agg(q @ E2.T)
        for name, D in (("naive", Dn), ("N2", D2), ("max", torch.maximum(Dn, D2))):
            D = D.clone()
            for j, qq in enumerate(qids[a:a + 64]):
                if qq in did:
                    D[j, did[qq]] = -1e18
            top = D.topk(10, dim=1).indices.cpu().tolist()
            for j, qq in enumerate(qids[a:a + 64]):
                rel = ds["qrels"].get(qq, {})
                dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
                ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
                idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
                scores[name].append(dcg / idcg if idcg > 0 else 0.0)
    S = {k: np.array(v) for k, v in scores.items()}
    full = mt.STORED[(dsn, key, ck)][1]
    lo, hi = bl.ci(S["max"] - S["naive"])
    print(f"  BEIR {dsn:9s} {key:3s} {ck:9s} naive {100 * S['naive'].mean():.2f} | N2 {100 * S['N2'].mean():.2f} | "
          f"max {100 * S['max'].mean():.2f} (vs naive {100 * lo:+.2f},{100 * hi:+.2f}) | late ทั้งเอกสาร {full:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    R[f"beir_{dsn}_{key}_{ck}"] = {k: round(100 * float(v.mean()), 2) for k, v in S.items()} | {"full_late": full}
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("== BEIR nDCG@10")
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"),
                         ("J2s", "SciFact", "fixed"), ("J2s", "SciFact", "sentences"),
                         ("J3", "SciFact", "fixed"), ("J3", "SciFact", "sentences")):
        beir(key, dsn, ck, 64 if key == "J2s" else 128)
    lc._EMB.clear(); gc.collect(); torch.cuda.empty_cache()
    (dq.RES / "fusion2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

    # mE5: จำกัด 512 token ทั้ง encode และ head_local
    print("\n== mE5 (512 token)  (* / - / = เทียบตัวที่ดีกว่าระหว่าง naive กับ N2)", flush=True)
    t0 = time.time()
    emb = lc.Embedder("ME5")
    emb.encode = functools.partial(emb.encode, max_length=512)
    orig_hl = hl.head_local
    hl.head_local = functools.partial(orig_hl, maxlen=512)
    for s in ["football", "geography", "insurance", "covid-qa"]:
        fu.conteb(emb, s, 64, R, "ME5"); torch.cuda.empty_cache()
    fu.niti(emb, 64, R, "ME5")
    hl.head_local = orig_hl
    print(f"  [ME5: {time.time() - t0:.0f}s]", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    (dq.RES / "fusion2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

    print("\n== J3 ConTEB ชุดที่เหลือ", flush=True)
    t0 = time.time()
    emb = hl.load("J3")
    for s in ["geography", "narrative-qa"]:
        fu.conteb(emb, s, 128, R, "J3"); torch.cuda.empty_cache()
    print(f"  [J3: {time.time() - t0:.0f}s]", flush=True)
    (dq.RES / "fusion2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
