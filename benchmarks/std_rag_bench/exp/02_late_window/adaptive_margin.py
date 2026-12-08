"""Adaptive margin: ให้บริบทแต่ละ chunk ตามความยาวของมัน (ไม่ใช้ LLM ไม่ train)

กฎ T: เติมบริบทจนความยาวรวม (chunk + บริบท) = T token
       margin ต่อข้าง = max(0, (T - ความยาว chunk) / 2)
       chunk สั้นได้บริบทมาก, chunk ที่ยาวถึง T แล้วไม่ได้บริบทเลย (= naive)
เทียบกับ naive และ margin คงที่ ±64 / ±128

  Qasper   : jina-v2-small, nomic / chunk = fixed 64 token และ paragraph (ยาวไม่เท่ากัน) / EvRecall@300 คำ ภายใน paper
  NitiBench: multilingual-e5-base / chunk = มาตรา / MRR@10 ค้นทั้ง 5,127 มาตรา
  BEIR     : jina-v2-small / NFCorpus, SciFact / fixed 256 และ sentences / nDCG@10

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/adaptive_margin.py [qasper niti beir]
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

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402  (margin_late รองรับ margin เป็นฟังก์ชัน, ลงทะเบียน ME5)
import size_sweep as ss  # noqa: E402  (Qasper docs, qs, evidence_recall)

RNG = np.random.default_rng(0)
T0 = time.time()


def T(t):
    return lambda n: max(0, (t - n) // 2)


SETTINGS = {"±64": 64, "±128": 128, "T128": T(128), "T256": T(256), "T512": T(512)}


def ci(d):
    v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return lo, hi, ("*" if lo > 0 else ("-" if hi < 0 else ""))


def split(E, spans):
    out, k = [], 0
    for sp in spans:
        out.append(E[k:k + len(sp)]); k += len(sp)
    return out


def run_qasper(key):
    t0 = time.time()
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    res = {}
    for ck in ("fixed64", "paragraph"):
        if ck == "fixed64":
            tsp = [[(i, min(i + 64, len(x))) for i in range(0, len(x), 64)] for x in ids]
        else:
            tsp = []
            for e, d in zip(enc, ss.docs):
                st = [a for a, _ in e["offset_mapping"]]
                tsp.append([(bisect.bisect_left(st, a), max(bisect.bisect_left(st, b), bisect.bisect_left(st, a) + 1))
                            for a, b in d["pr"]])
        csp = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tsp)]
        lens = np.array([b - a for sp in tsp for a, b in sp])
        naive = split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp], task="passage").numpy(), csp)
        base = ss.evidence_recall(csp, naive, Q, 300)
        line = f"  {key:3s} {ck:9s} (ยาว median {int(np.median(lens))} token) naive {base.mean():.3f} |"
        res[ck] = {"naive": round(float(base.mean()), 4)}
        for name, m in SETTINGS.items():
            E = split(mt.margin_late(emb, ids, tsp, m).numpy(), csp)
            r = ss.evidence_recall(csp, E, Q, 300)
            lo, hi, star = ci(r - base)
            res[ck][name] = {"score": round(float(r.mean()), 4), "diff_CI": [round(float(lo), 4), round(float(hi), 4)]}
            line += f" {name} {r.mean():.3f}{star}"
            torch.cuda.empty_cache()
        print(line, flush=True)
    print(f"      ({time.time() - t0:.0f}s)", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


def run_niti(key="ME5"):
    t0 = time.time()
    emb = lc.Embedder(key)
    ml = mt.MAXLEN.get(key, 8192)
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    ids, spans, gids = [], [], []
    for law in N["laws"]:
        text, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(s["text"]))); text += s["text"]; gids.append(s["idx"])
        e = emb.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        st = [a for a, _ in e["offset_mapping"]]
        spans.append([(bisect.bisect_left(st, a), max(bisect.bisect_left(st, b), bisect.bisect_left(st, a) + 1)) for a, b in pr])
        ids.append(e["input_ids"])
    gids = np.array(gids); qs = N["questions"]
    lens = np.array([b - a for sp in spans for a, b in sp])
    Q = emb.encode([q["q"] for q in qs], task="query", max_length=ml).to(dq.DEVICE)

    def mrr(E):
        top = (Q @ E.to(dq.DEVICE).T).topk(10, dim=1).indices.cpu().numpy()
        return np.array([next((1 / (i + 1) for i, x in enumerate(gids[r]) if x in set(q["gold"])), 0.0) for r, q in zip(top, qs)])

    base = mrr(emb.encode([s["text"] for law in N["laws"] for s in law["sections"]], task="passage", max_length=ml))
    line = f"  {key} มาตรา (ยาว median {int(np.median(lens))} token, สั้นกว่า 128: {(lens < 128).mean():.0%}) naive {base.mean():.3f} |"
    res = {"naive": round(float(base.mean()), 4)}
    for name, m in SETTINGS.items():
        r = mrr(mt.margin_late(emb, ids, spans, m, ml))
        lo, hi, star = ci(r - base)
        res[name] = {"score": round(float(r.mean()), 4), "diff_CI": [round(float(lo), 4), round(float(hi), 4)]}
        line += f" {name} {r.mean():.3f}{star}"
        torch.cuda.empty_cache()
    print(line + f"   ({time.time() - t0:.0f}s)", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


def run_beir():
    prev = json.loads((dq.RES / "margin_test.json").read_text(encoding="utf-8"))["beir"]
    res = {}
    for (dsn, key, ck), (nv, lt) in mt.STORED.items():
        if key != "J2s":
            continue
        t0 = time.time()
        ds, emb = lc.get_dataset(dsn), lc.get_embedder(key)
        texts = lc.doc_texts(ds, emb.tok)
        encs = lc.encode_offsets(emb.tok, texts)
        spans = [[(a, b) for a, b in (lc.chunk_fixed(e, 256) if ck == "fixed" else lc.chunk_sentences(e, 5)) if b > a]
                 for e in encs]
        cdoc = torch.tensor([i for i, sp in enumerate(spans) for _ in sp])
        lens = np.array([b - a for sp in spans for a, b in sp])
        qids = list(ds["queries"]); Q = emb.encode([ds["queries"][q] for q in qids], "query")
        row = {"naive": nv, "±128": prev[f"{dsn}/{key}/{ck}"]["±128"], "full": lt}
        for name in ("T256", "T512"):
            E = mt.margin_late(emb, [e.ids for e in encs], spans, SETTINGS[name])
            row[name] = round(100 * lc.evaluate_ndcg(E, cdoc, ds["doc_ids"], Q, qids, ds["qrels"]), 2)
        res[f"{dsn}/{ck}"] = row
        print(f"  {dsn:9s} {ck:9s} (ยาว median {int(np.median(lens))}) naive {nv:.2f} | ±128 {row['±128']:.2f} "
              f"T256 {row['T256']:.2f} T512 {row['T512']:.2f} | full {lt:.2f}   ({time.time() - t0:.0f}s)", flush=True)
    return res


if __name__ == "__main__":
    args = sys.argv[1:] or ["qasper", "niti", "beir"]
    f = dq.RES / "adaptive_margin.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "qasper" in args:
        print("== Qasper EvRecall@300 คำ (* ดีกว่า naive อย่างมีนัยสำคัญ, - แย่กว่า)")
        for k in ("J2s", "Nom"):
            R[f"qasper_{k}"] = run_qasper(k); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    if "niti" in args:
        print("\n== NitiBench MRR@10")
        R["niti_ME5"] = run_niti(); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    if "beir" in args:
        print("\n== BEIR nDCG@10 (jina-v2-small)")
        R["beir"] = run_beir(); f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
