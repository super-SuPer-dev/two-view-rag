"""ตรวจ interpolation e = a*naive + (1-a)*late บน BEIR (งานหา "เอกสารไหน" ที่ late ชนะ naive)

ใช้ harness เดิมของ ../paper_repro/latechunk.py (โหลดข้อมูล, chunker, nDCG@10 แบบ trec_eval)
คำนวณ naive กับ late ของ chunk ชุดเดียวกันครั้งเดียว แล้วไล่ a = 0 (late), .25, .5, .75, 1 (naive)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/beir_interp.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE.parent / "paper_repro"))
import latechunk as lc  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.85)
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
CONFIGS = [  # (dataset, model, chunker)
    ("NFCorpus", "J2s", "fixed"), ("NFCorpus", "J2s", "sentences"),
    ("SciFact", "J2s", "fixed"), ("SciFact", "J2s", "sentences"),
    ("FiQA", "J2s", "fixed"), ("FiQA", "J2s", "sentences"),
    ("SciFact", "J3", "fixed"), ("SciFact", "J3", "sentences"),
]


def embed_both(ds, emb, chunker):
    texts = lc.doc_texts(ds, emb.tok)
    encs = lc.encode_offsets(emb.tok, texts)
    spans = [lc.chunk_fixed(e, 256) if chunker == "fixed" else lc.chunk_sentences(e, 5) for e in encs]
    spans = [[(a, b) for a, b in sp if b > a] for sp in spans]
    per_doc = emb.late_chunking(texts, spans)
    late = torch.cat([p for p in per_doc if len(p)])
    late_doc = torch.cat([torch.full((len(p),), i, dtype=torch.long) for i, p in enumerate(per_doc)])
    # naive: เฉพาะ chunk ที่ late เก็บไว้ (late ตัด span ที่เกิน 8,192 token ทิ้ง) ให้เป็นชุดเดียวกัน
    flat_ids, naive_doc = [], []
    for i, (e, sp, p) in enumerate(zip(encs, spans, per_doc)):
        for a, b in sp[: len(p)]:
            flat_ids.append(e.ids[a:b]); naive_doc.append(i)
    naive = emb.encode(emb.tok.batch_decode(flat_ids), "passage")
    assert torch.equal(late_doc, torch.tensor(naive_doc)), "chunk ของ naive กับ late ไม่ตรงกัน"
    return naive, late, late_doc


def main():
    out = []
    for dsn, mk, ck in CONFIGS:
        t0 = time.time()
        ds, emb = lc.get_dataset(dsn), lc.get_embedder(mk)
        naive, late, cdoc = embed_both(ds, emb, ck)
        qids = list(ds["queries"])
        Q = emb.encode([ds["queries"][q] for q in qids], "query")
        row = {"dataset": dsn, "model": mk, "chunker": ck}
        for a in ALPHAS:
            E = F.normalize(a * naive + (1 - a) * late, dim=-1)
            row[f"a={a}"] = round(100 * lc.evaluate_ndcg(E, cdoc, ds["doc_ids"], Q, qids, ds["qrels"]), 2)
        out.append(row)
        print(f"  {dsn:9s} {mk:3s} {ck:9s} " + "  ".join(f"a={a}: {row[f'a={a}']:5.2f}" for a in ALPHAS)
              + f"   ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    (HERE / "results" / "beir_interp.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    print("nDCG@10 (a=0 คือ late, a=1 คือ naive)")
    main()
