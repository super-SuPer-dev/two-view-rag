"""[นอกแผน] O15 ขั้น 2: ใส่วิธีของเราใน pipeline RAG มาตรฐาน — hybrid (BM25 + dense) → RRF → cross-encoder reranker → top-5

pipeline มาตรฐาน (ตั้งก่อนรัน):
  BM25 (bm25s, k1 = 1.5, b = 0.75; อังกฤษ: ตัด stopword, ไทย: pythainlp newmm, เดนมาร์ก: regex)  top-100
  dense = jina-v3 (cache เดิม)                                                                  top-100
  RRF (k = 60) → top-50 → reranker BAAI/bge-reranker-v2-m3 (fp16, max 512 token) → ลำดับสุดท้าย
แบบที่เทียบ:
  D-naive / D-z          : dense อย่างเดียว (naive / z(naive, N2) ของเรา)
  H-naive / H-z          : BM25 + dense → RRF (ยังไม่ rerank)
  STD                    : H-naive → rerank (chunk อย่างเดียว)         ← pipeline มาตรฐาน
  STD+ours               : H-z → rerank (chunk อย่างเดียว)             ← สลับ dense เป็นวิธีของเรา
  STD+ctxR               : H-naive → rerank (หัวเอกสาร + chunk)         ← หลักของเรากับ reranker อย่างเดียว
  STD+ours+ctxR          : H-z → rerank (หัวเอกสาร + chunk)            ← ใช้ทั้งสองจุด
  (หัวเอกสาร = 128 token แรกของเอกสารตาม J3 tokenizer ตัดไม่ให้ทับ chunk — แบบ P-text ที่ใช้กับ API ทั่วไปได้)
  STD+zR / STD+ours+zR   : z-max ที่ reranker — z-score ต่อ query (บนผู้สมัคร 50 ตัว) ของ logit reranker แบบ chunk อย่างเดียวและแบบหัว + chunk แล้ว max
                           [ออกแบบหลังเห็นผลรอบแรก: ctxR ได้มากบนชุด entity แต่ทำร้าย mldr / squad — การแลกแบบเดียวกับที่ z-max แก้ที่ระดับ embedding]
รอบสอง [R49] — ให้ reranker เห็นช่วงรอบตัว ±32 token (เพราะ insurance พังทุกแบบที่ rerank ในรอบแรก):
  nb  = 32 token ก่อน + chunk + 32 token หลัง (ข้อความต่อเนื่อง);  n2 = หัวเอกสาร 128 token + nb (คู่ข้อความของ N2)
  STD+nbR / STD+ours+nbR / STD+ours+N2R : rerank ด้วยข้อความแบบนั้นอย่างเดียว
  STD+zN2R / STD+ours+zN2R              : z-max ของคะแนน reranker แบบ chunk กับแบบ n2  ← แบบหลักที่ล็อกก่อนรัน (คู่ของ z(naive, N2))
  STD+ours+zR3                          : z-max สามทาง chunk / หัว + chunk / nb (สำรวจ)
  ข้อความยาวเกิน 512 token ของ reranker ถูกตัดท้าย (ส่วนขวาของ nb หายก่อน) — นับสัดส่วนไว้ใน log
ตัววัด: nDCG@10, MRR@10, Hit@1, Recall@5 (×100) ต่อชุด; paired bootstrap 95% CI ของส่วนต่างต่อชุด
ผล: results/std_pipeline2.json (รอบแรก results/std_pipeline.json เก็บไว้เทียบว่าแบบเดิมได้เลขเท่าเดิม); คะแนน reranker เก็บที่ emb_cache/stdpipe_rr_<tag>.pkl

ใช้: .venv/Scripts/python.exe exp/07_std_pipeline/std_pipeline.py   (venv ของโฟลเดอร์นี้: bm25s, pythainlp, sentence-transformers)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import math
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import run_bench as rb  # noqa: E402

RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"
T0 = time.time()
RRF_K, POOL, RERANK_N = 60, 100, 50
CONFIGS = ["D-naive", "D-z", "H-naive", "H-z", "STD", "STD+ours", "STD+ctxR", "STD+ours+ctxR", "STD+zR", "STD+ours+zR",
           "STD+nbR", "STD+ours+nbR", "STD+ours+N2R", "STD+zN2R", "STD+ours+zN2R", "STD+ours+zR3"]
E2E_CONFIGS = ["D-naive", "D-z", "STD", "STD+ours", "STD+ctxR", "STD+ours+ctxR", "STD+zR", "STD+ours+zR",
               "STD+ours+nbR", "STD+ours+N2R", "STD+ours+zN2R", "STD+ours+zR3"]
PAIRS = [("STD+ours", "STD"), ("STD+ctxR", "STD"), ("STD+ours+ctxR", "STD"), ("STD+zR", "STD"), ("STD+ours+zR", "STD"),
         ("STD+nbR", "STD"), ("STD+ours+nbR", "STD"), ("STD+ours+N2R", "STD"), ("STD+zN2R", "STD"), ("STD+ours+zN2R", "STD"),
         ("STD+ours+zR3", "STD"), ("STD+ours+zN2R", "STD+ours+zR"), ("STD+ours+zR3", "STD+ours+zR"), ("STD", "D-z")]
MET = ["nDCG@10", "MRR@10", "Hit@1", "Recall@5"]
RNG = np.random.default_rng(0)


def tok_da(t):
    return re.findall(r"[a-z0-9æøå]+", t.lower())


TOK = {"en": rb.tok_en, "th": rb.tok_th, "da": tok_da}


def metrics(ranked, labels, gold):
    g = set(gold)
    hit = [labels[i] in g for i in ranked[:10]]
    first = next((k for k, h in enumerate(hit) if h), None)
    dcg = sum(1 / math.log2(k + 2) for k, h in enumerate(hit) if h)
    idcg = sum(1 / math.log2(k + 2) for k in range(min(10, len(g))))
    return {"nDCG@10": dcg / idcg, "MRR@10": 0.0 if first is None else 1 / (first + 1), "Hit@1": float(hit[0]) if hit else 0.0,
            "Recall@5": len({labels[i] for i in ranked[:5]} & g) / len(g)}


def rrf(lists):
    sc: dict = {}
    for lst in lists:
        for r, i in enumerate(lst):
            sc[i] = sc.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    return [i for i, _ in sorted(sc.items(), key=lambda x: -x[1])]


class Reranker:
    def __init__(self):
        self.m = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
        self.cache: dict = {}
        self.n_long = self.n_all = 0

    def count_long(self, reqs):
        """นับคู่ (query, passage) ที่ยาวเกิน 512 token ของ reranker (ถูกตัดท้าย)"""
        todo = [(q, p) for k, q, p in dict((r[0], r) for r in reqs).values() if k not in self.cache]
        for b in range(0, len(todo), 4096):
            part = todo[b:b + 4096]
            L = self.m.tokenizer([q for q, _ in part], [p for _, p in part], truncation=False)["input_ids"]
            self.n_long += sum(len(x) > 512 for x in L); self.n_all += len(L)

    def score(self, reqs):
        """reqs = list ของ (key, query, passage); คะแนนเก็บ cache ตาม key"""
        todo = [(k, q, p) for k, q, p in dict((r[0], r) for r in reqs).values() if k not in self.cache]
        todo.sort(key=lambda x: len(x[1]) + len(x[2]))
        for b in range(0, len(todo), 2048):
            part = todo[b:b + 2048]
            s = self.m.predict([(q, p) for _, q, p in part], batch_size=64, show_progress_bar=False)
            for (k, _, _), v in zip(part, s):
                self.cache[k] = float(v)
        return [self.cache[r[0]] for r in reqs]


def run_task(obj, rr, rr_file):
    # key = (ลำดับคำถาม, ลำดับ chunk, ชนิดข้อความ) ซ้ำกันข้ามชุด — ต้องเริ่ม cache ใหม่ทุกชุด (รอบแรกลืมล้าง ผลเพี้ยนทั้งหมด)
    rr.cache = pickle.loads(rr_file.read_bytes()) if rr_file.exists() else {}
    rr.n_long = rr.n_all = 0
    chunks, prefix, labels = obj["chunks"], obj["prefix"], obj["labels"]
    TEXT = {"c": lambda c: chunks[c], "h": lambda c: prefix[c] + "\n" + chunks[c], "nb": lambda c: obj["nb"][c], "n2": lambda c: obj["n2"][c]}

    def kind(k, c):  # ข้อความที่เท่ากับ chunk เฉยๆ ใช้คะแนนเดียวกัน
        if k == "h" and not prefix[c]:
            return "c"
        if k in ("nb", "n2") and TEXT[k](c) == chunks[c]:
            return "c"
        return k

    def rerank_scores(base, kinds):
        reqs = [((qi, c, kind(k, c)), obj["qtexts"][qi], TEXT[kind(k, c)](c))
                for qi, lst in enumerate(lists[base]) for c in lst[:RERANK_N] for k in kinds]
        rr.count_long(reqs)
        rr.score(reqs)
        return {k: [np.array([rr.cache[(qi, c, kind(k, c))] for c in lst[:RERANK_N]]) for qi, lst in enumerate(lists[base])] for k in kinds}

    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in chunks], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    dn, dz = obj["dense"]["naive"][0], obj["dense"]["z"][0]
    lists = {"D-naive": [list(r) for r in dn], "D-z": [list(r) for r in dz]}
    lists["H-naive"] = [rrf([list(b), list(d)]) for b, d in zip(bidx, dn)]
    lists["H-z"] = [rrf([list(b), list(d)]) for b, d in zip(bidx, dz)]
    S = {b: rerank_scores(b, ["c", "h", "nb", "n2"]) for b in ("H-naive", "H-z")}
    rr_file.write_bytes(pickle.dumps(rr.cache))
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731  sigmoid → logit
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731

    def order(base, score_fn):
        out = []
        for qi, lst in enumerate(lists[base]):
            cand = lst[:RERANK_N]
            sc = score_fn(qi)
            out.append([cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:])
        return out

    for name, base, k in (("STD", "H-naive", "c"), ("STD+ours", "H-z", "c"), ("STD+ctxR", "H-naive", "h"), ("STD+ours+ctxR", "H-z", "h"),
                          ("STD+nbR", "H-naive", "nb"), ("STD+ours+nbR", "H-z", "nb"), ("STD+ours+N2R", "H-z", "n2")):
        lists[name] = order(base, lambda qi, b=base, k=k: S[b][k][qi])
    for name, base, ks in (("STD+zR", "H-naive", ("c", "h")), ("STD+ours+zR", "H-z", ("c", "h")),
                           ("STD+zN2R", "H-naive", ("c", "n2")), ("STD+ours+zN2R", "H-z", ("c", "n2")),
                           ("STD+ours+zR3", "H-z", ("c", "h", "nb"))):
        lists[name] = order(base, lambda qi, b=base, ks=ks: np.max([z(lg(S[b][k][qi])) for k in ks], axis=0))
    per = {c: {m: np.array([metrics(r, labels, g)[m] for r, g in zip(lists[c], obj["gold"])]) for m in MET} for c in CONFIGS}
    top5 = {c: {int(obj["qids"][qi]): [int(i) for i in lists[c][qi][:5]] for qi in range(len(obj["qids"])) if obj["qids"][qi] in set(obj["e2e_qids"])}
            for c in E2E_CONFIGS} if obj["e2e_qids"] else None
    return per, top5


def ci(d):
    v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
    return np.percentile(v, [2.5, 97.5])


def main():
    out_f, top_f = RES / "std_pipeline2.json", RES / "std_pipeline2_top5.json"
    R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    TOP = json.loads(top_f.read_text(encoding="utf-8")) if top_f.exists() else {}
    rr = None
    files = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    for f in files:
        obj = pickle.loads(f.read_bytes())
        key = f"{obj['grp']}|{obj['name']}"
        if key in R:
            continue
        rr = rr or Reranker()
        t0 = time.time()
        per, top5 = run_task(obj, rr, CACHE / f"stdpipe_rr_{f.stem[len('stdpipe_'):]}.pkl")
        row = {c: {m: round(100 * float(v.mean()), 2) for m, v in per[c].items()} for c in CONFIGS}
        row["frac_trunc"] = round(rr.n_long / max(1, rr.n_all), 4)
        for a, b in PAIRS:
            d = per[a]["nDCG@10"] - per[b]["nDCG@10"]
            lo, hi = ci(d)
            row[f"{a} − {b}"] = [round(100 * float(d.mean()), 2), round(100 * lo, 2), round(100 * hi, 2)]
        R[key] = row | {"n_q": len(obj["qtexts"])}
        if top5:
            TOP[obj["name"]] = top5
            top_f.write_text(json.dumps(TOP, ensure_ascii=False), encoding="utf-8")
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {key:34s} " + " ".join(f"{c} {row[c]['nDCG@10']:5.1f}" for c in CONFIGS) + f"  ตัดท้าย {100 * row['frac_trunc']:.1f}% [{time.time() - t0:.0f}s]", flush=True)
    keys = list(R)
    print(f"\n== ค่าเฉลี่ย {len(keys)} ชุด (×100)")
    print(f"  {'':15s}" + "".join(f"{m:>10s}" for m in MET))
    for c in CONFIGS:
        print(f"  {c:15s}" + "".join(f"{np.mean([R[k][c][m] for k in keys]):10.1f}" for m in MET))
    for a, b in PAIRS:
        d = [R[k][f"{a} − {b}"] for k in keys]
        print(f"\n  {a} − {b} (nDCG@10): เฉลี่ย {np.mean([x[0] for x in d]):+.2f} | ดีขึ้นมีนัยสำคัญ {sum(x[1] > 0 for x in d)} / แย่ลงมีนัยสำคัญ {sum(x[2] < 0 for x in d)} / {len(d)} ชุด"
              f" | แย่สุด {min(x[0] for x in d):+.1f} ({keys[int(np.argmin([x[0] for x in d]))]}) | ดีสุด {max(x[0] for x in d):+.1f} ({keys[int(np.argmax([x[0] for x in d]))]})")
    print(f"\nรวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
