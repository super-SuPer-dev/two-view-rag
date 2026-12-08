"""[นอกแผน] TODO #4 / #5 (สำรวจ ไม่ได้ล็อก): วิธีรวมคะแนน reranker แบบอื่นนอกจาก z-max — ใช้คะแนนที่เก็บไว้ใน [R49] ไม่ใช้ GPU

ที่มา: stage_diag.py พบว่าบน football ผู้สมัครครบแล้ว (gold ใน top-50 ของ H-z 99%) แต่ z-max ที่ reranker เลือก chunk ผิด
เพราะคะแนน chunk อย่างเดียวให้ chunk สถิติของนักเตะคนอื่นสูง — ลองวิธีรวมที่ไม่ให้คะแนนเดียวชนะขาด:
  zmax(c,h) = zR [R48], zmax(c,n2) = zN2R, zmax(c,h,nb) = zR3 [R49]
  zsum(...) = ผลรวม z-score (z-sum แบบเดียวกับที่ระดับ embedding [R22])
  rrf(...)  = RRF (k = 60) ของลำดับที่แต่ละคะแนนให้
ทุกแบบใช้ผู้สมัครจาก H-z (dense = z(naive, N2) + BM25 → RRF top-50) เหมือน STD+ours+*
ตัววัด nDCG@10 (×100) ต่อชุด; เทียบ STD+ours+zR ด้วย paired bootstrap 95% CI

ใช้: .venv/Scripts/python.exe exp/07_std_pipeline/rerank_fusion.py          (คะแนน reranker max_length 512 ของ [R49])
     .venv/Scripts/python.exe exp/07_std_pipeline/rerank_fusion.py 1024     (คะแนนที่ให้ใหม่ด้วย rerank_long.py สำหรับคู่ที่ยาวเกิน 512)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import run_bench as rb  # noqa: E402
from stage_diag import KINDS, kind, lg, z  # noqa: E402
from std_pipeline import POOL, RERANK_N, TOK, metrics, rrf  # noqa: E402

CACHE = HERE / "results" / "emb_cache"
RNG = np.random.default_rng(0)
SUF = sys.argv[1] if len(sys.argv) > 1 else ""   # "" = 512, "1024" = rerank_long.py
FUS = {"zmax(c,h)": ("max", ["c", "h"]), "zmax(c,n2)": ("max", ["c", "n2"]), "zmax(c,h,nb)": ("max", ["c", "h", "nb"]),
       "zsum(c,h)": ("sum", ["c", "h"]), "zsum(c,n2)": ("sum", ["c", "n2"]), "zsum(c,h,nb)": ("sum", ["c", "h", "nb"]),
       "rrf(c,h)": ("rrf", ["c", "h"]), "rrf(c,h,nb)": ("rrf", ["c", "h", "nb"]), "h": ("one", ["h"]), "c": ("one", ["c"])}
REF = "zmax(c,h)"


def fuse(how, S):
    if how == "one":
        return S[0]
    if how == "max":
        return np.max([z(s) for s in S], axis=0)
    if how == "sum":
        return np.sum([z(s) for s in S], axis=0)
    r = np.zeros(len(S[0]))
    for s in S:
        rank = np.empty(len(s)); rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
        r += 1.0 / (60 + rank + 1)
    return r


def run(f):
    obj = pickle.loads(f.read_bytes())
    rr = pickle.loads((CACHE / f"stdpipe_rr{SUF}_{f.stem[len('stdpipe_'):]}.pkl").read_bytes())
    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    hz = [rrf([list(b), list(d)]) for b, d in zip(bidx, obj["dense"]["z"][0])]
    per = {m: [] for m in FUS}
    for qi, lst in enumerate(hz):
        cand = lst[:RERANK_N]
        S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in KINDS}
        for m, (how, ks) in FUS.items():
            sc = fuse(how, [S[k] for k in ks])
            ranked = [cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:]
            per[m].append(metrics(ranked, obj["labels"], obj["gold"][qi])["nDCG@10"])
    per = {m: np.array(v) for m, v in per.items()}
    row = {"key": f"{obj['grp']}|{obj['name']}"} | {m: round(100 * float(v.mean()), 2) for m, v in per.items()}
    for m in FUS:
        if m != REF:
            d = per[m] - per[REF]
            b = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
            row[f"{m} − {REF}"] = [round(100 * float(d.mean()), 2), round(100 * float(np.percentile(b, 2.5)), 2), round(100 * float(np.percentile(b, 97.5)), 2)]
    return row


def main():
    files = [f for f in sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size) if not f.stem.startswith("stdpipe_rr")]
    R = []
    for f in files:
        r = run(f); R.append(r)
        print(f"  {r['key']:32s} " + " ".join(f"{m} {r[m]:5.1f}" for m in FUS), flush=True)
    (HERE / "results" / f"rerank_fusion{SUF}.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n== ค่าเฉลี่ย {len(R)} ชุด (nDCG@10), เทียบ {REF} (= STD+ours+zR)")
    for m in FUS:
        line = f"  {m:14s} {np.mean([r[m] for r in R]):5.1f}"
        if m != REF:
            d = [r[f"{m} − {REF}"] for r in R]
            worst = int(np.argmin([x[0] for x in d]))
            line += (f"  | {np.mean([x[0] for x in d]):+5.2f}, ดีขึ้น {sum(x[1] > 0 for x in d):2d} / แย่ลง {sum(x[2] < 0 for x in d):2d}"
                     f", แย่สุด {d[worst][0]:+.1f} ({R[worst]['key']})")
        print(line)


if __name__ == "__main__":
    main()
