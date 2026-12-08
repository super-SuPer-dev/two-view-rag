"""Late chunking แบบจำกัดบริบทด้วย margin: แต่ละ chunk เห็นข้อความ ±m token รอบตัวเอง

input ของแต่ละ chunk = [CLS] + instr + token[s-m : e+m] + [SEP] แล้ว mean-pool เฉพาะ token ของ chunk
(m = 0 ใกล้เคียง naive, m = ทั้งเอกสาร คือ late ปกติ) ไม่ใช้ LLM ไม่ train

  niti : NitiBench-CCL ค้นจากทั้ง 5,127 มาตรา (chunk = มาตรา, เอกสาร = ทั้งฉบับกฎหมาย) jina-v3 และ multilingual-e5-base
  beir : NFCorpus / SciFact ด้วย harness ของ paper_repro (nDCG@10) jina-v2-small และ jina-v3

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/margin_test.py [niti] [beir]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/02_late_window/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402  (เพดาน VRAM, fix_nomic_rotary, late_pool)
import latechunk as lc  # noqa: E402

lc.MODELS["ME5"] = dict(name="intfloat/multilingual-e5-base", q_instr="query: ", d_instr="passage: ")
lc.TOKEN_BUDGET["ME5"] = 65536
MAXLEN = {"ME5": 512}
RNG = np.random.default_rng(0)
T0 = time.time()


@torch.no_grad()
def margin_late(emb, doc_ids, chunk_spans, m, maxlen=8192):
    """doc_ids: token id ต่อเอกสาร (ไม่มี special) / chunk_spans: (s, e) token span ต่อเอกสาร
    m: margin ต่อข้าง (int) หรือฟังก์ชัน ความยาว chunk -> margin
    คืน tensor (n_chunk รวม, dim) เรียงตามเอกสารแล้วตาม chunk"""
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre, room = 1 + len(instr), maxlen - 2 - len(instr)
    seqs, pos = [], []
    for ids, spans in zip(doc_ids, chunk_spans):
        for s, e in spans:
            e = min(e, s + room)  # chunk ยาวเกิน model ได้: ตัดท้าย chunk
            mm = int(m(e - s)) if callable(m) else m  # m เป็นฟังก์ชันของความยาว chunk ได้ (adaptive)
            left = min(mm, s, (room - (e - s)) // 2)
            right = min(mm, len(ids) - e, room - (e - s) - left)
            a = s - left
            seqs.append([cls] + instr + ids[a:e + right] + [sep])
            pos.append((pre + left, pre + left + (e - s)))
    out = None
    for b in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in b])
        h = emb.forward(inp, mask)
        cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
        s = torch.tensor([pos[i][0] for i in b], device=h.device); e = torch.tensor([pos[i][1] for i in b], device=h.device)
        r = torch.arange(len(b), device=h.device)
        v = F.normalize((cs[r, e] - cs[r, s]) / (e - s).unsqueeze(-1), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(seqs), v.shape[1]))
        out[b] = v
    return out


def boot(d):
    v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
    return np.percentile(v, [2.5, 97.5])


# ---------------------------------------------------------------------------
def run_niti(key, margins):
    t0 = time.time()
    emb = lc.Embedder(key)
    dq.fix_nomic_rotary(emb)
    ml = MAXLEN.get(key, 8192)
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    doc_ids, spans, gids = [], [], []
    for law in N["laws"]:
        text, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(s["text"]))); text += s["text"]
            gids.append(s["idx"])
        enc = emb.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        st = [a for a, _ in enc["offset_mapping"]]
        sp = []
        for a, b in pr:
            i = bisect.bisect_left(st, a)
            sp.append((i, max(bisect.bisect_left(st, b), i + 1)))
        doc_ids.append(enc["input_ids"]); spans.append(sp)
    gids = np.array(gids)
    qs = N["questions"]
    Q = emb.encode([q["q"] for q in qs], task="query", max_length=ml).to(dq.DEVICE)
    secs = [s["text"] for law in N["laws"] for s in law["sections"]]
    variants = {"naive": emb.encode(secs, task="passage", max_length=ml)}
    for m in margins:
        variants[f"±{m}"] = margin_late(emb, doc_ids, spans, m, ml)
        torch.cuda.empty_cache()
    print(f"\n== NitiBench-CCL / {key} ({emb.name})  {len(qs)} คำถาม, {len(gids)} มาตรา  [{time.time() - t0:.0f}s]")
    res, base = {}, None
    for name, E in variants.items():
        top = (Q @ E.to(dq.DEVICE).T).topk(10, dim=1).indices.cpu().numpy()
        mrr = np.array([next((1 / (i + 1) for i, x in enumerate(gids[row]) if x in set(q["gold"])), 0.0)
                        for row, q in zip(top, qs)])
        h1 = np.array([float(gids[row[0]] in set(q["gold"])) for row, q in zip(top, qs)])
        if base is None:
            base = mrr
        lo, hi = boot(mrr - base)
        res[name] = {"MRR@10": round(float(mrr.mean()), 4), "HR@1": round(float(h1.mean()), 4),
                     "diff_CI": [round(float(lo), 4), round(float(hi), 4)]}
        star = "" if name == "naive" else ("*" if lo > 0 else ("-" if hi < 0 else ""))
        print(f"  {name:6s} MRR@10 {mrr.mean():.3f}  HR@1 {h1.mean():.3f}  vs naive {mrr.mean() - base.mean():+.3f} "
              f"({lo:+.3f},{hi:+.3f}){star}", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
STORED = {  # naive / late ทั้งเอกสาร จาก paper_repro (ตรวจซ้ำแล้วใน beir_interp.py ว่าตรงกัน)
    ("NFCorpus", "J2s", "fixed"): (23.60, 30.07), ("NFCorpus", "J2s", "sentences"): (28.22, 30.05),
    ("SciFact", "J2s", "fixed"): (64.20, 66.10), ("SciFact", "J2s", "sentences"): (64.71, 65.23),
    ("SciFact", "J3", "fixed"): (71.83, 73.37), ("SciFact", "J3", "sentences"): (71.24, 73.10),
}


def run_beir(margins):
    out = {}
    for (dsn, key, ck), (nv, lt) in STORED.items():
        t0 = time.time()
        ds, emb = lc.get_dataset(dsn), lc.get_embedder(key)
        texts = lc.doc_texts(ds, emb.tok)
        encs = lc.encode_offsets(emb.tok, texts)
        spans = [[(a, b) for a, b in (lc.chunk_fixed(e, 256) if ck == "fixed" else lc.chunk_sentences(e, 5)) if b > a]
                 for e in encs]
        cdoc = torch.tensor([i for i, sp in enumerate(spans) for _ in sp])
        qids = list(ds["queries"]); Q = emb.encode([ds["queries"][q] for q in qids], "query")
        row = {"naive": nv, "full": lt}
        for m in margins:
            E = margin_late(emb, [e.ids for e in encs], spans, m)
            row[f"±{m}"] = round(100 * lc.evaluate_ndcg(E, cdoc, ds["doc_ids"], Q, qids, ds["qrels"]), 2)
            torch.cuda.empty_cache()
        out[f"{dsn}/{key}/{ck}"] = row
        print(f"  {dsn:9s} {key:3s} {ck:9s} naive {nv:5.2f} | " + " ".join(f"{k} {row[k]:5.2f}" for k in row if k.startswith("±"))
              + f" | full {lt:5.2f}   ({time.time() - t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    args = sys.argv[1:] or ["niti", "beir"]
    f = dq.RES / "margin_test.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "niti" in args:
        R["niti_J3"] = run_niti("J3", [32, 64, 128, 256, 512]); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
        R["niti_ME5"] = run_niti("ME5", [32, 64, 128]); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    if "beir" in args:
        print("\n== BEIR nDCG@10 (late ±m token รอบ chunk)")
        R["beir"] = run_beir([32, 64, 128, 256]); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
