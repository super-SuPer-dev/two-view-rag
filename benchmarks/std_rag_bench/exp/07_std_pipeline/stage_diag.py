"""[นอกแผน] TODO #4: แยกว่า pipeline มาตรฐานเสียที่ขั้นไหน — หาผู้สมัคร (BM25 + dense → RRF top-50) หรือ rerank [R48, R49]

ใช้ cache ทั้งหมด (ไม่ใช้ GPU): stdpipe_<tag>.pkl (dense top-100) + stdpipe_rr_<tag>.pkl (คะแนน reranker ที่เก็บไว้ใน [R49]); BM25 คำนวณใหม่ (เร็ว)
ต่อชุด ต่อแหล่งผู้สมัคร (D-z top-50 / H-naive top-50 / H-z top-50):
  cand@50 = สัดส่วนคำถามที่มี gold อย่างน้อย 1 ชิ้นในผู้สมัคร 50 ตัว (เพดานของ rerank)
  แล้วในคำถามที่ gold อยู่ในผู้สมัคร: Hit@1 เมื่อเรียงด้วยคะแนนแต่ละแบบ — dense (ลำดับเดิม), c (chunk), h (หัว + chunk), nb (±32), n2 (หัว + ±32), zR = z(c, h), zN2R = z(c, n2)
หมายเหตุ: การ rerank แบบ dense ใช้ได้เฉพาะ D-z (ลำดับ dense ของมันเอง); สำหรับ H-* ใช้ลำดับ RRF

ใช้: .venv/Scripts/python.exe exp/07_std_pipeline/stage_diag.py [ชื่อชุด ...]   (ไม่ใส่ = ทุกชุด)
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
from std_pipeline import POOL, RERANK_N, TOK, rrf  # noqa: E402

CACHE = HERE / "results" / "emb_cache"
KINDS = ["c", "h", "nb", "n2"]


def lg(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def kind(obj, k, c):  # เหมือน std_pipeline.run_task
    if k == "h" and not obj["prefix"][c]:
        return "c"
    if k in ("nb", "n2") and obj[k][c] == obj["chunks"][c]:
        return "c"
    return k


def analyse(f):
    obj = pickle.loads(f.read_bytes())
    tag = f.stem[len("stdpipe_"):]
    rr = pickle.loads((CACHE / f"stdpipe_rr_{tag}.pkl").read_bytes())
    labels, gold = obj["labels"], obj["gold"]
    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    dn, dz = obj["dense"]["naive"][0], obj["dense"]["z"][0]
    src = {"D-z": [list(r) for r in dz], "H-naive": [rrf([list(b), list(d)]) for b, d in zip(bidx, dn)],
           "H-z": [rrf([list(b), list(d)]) for b, d in zip(bidx, dz)]}
    out = {"key": f"{obj['grp']}|{obj['name']}", "n_q": len(gold)}
    for s, lists in src.items():
        has, hit = [], {m: [] for m in ["order", "c", "h", "nb", "n2", "zR", "zN2R"]}
        for qi, lst in enumerate(lists):
            cand = lst[:RERANK_N]
            g = set(gold[qi])
            isg = np.array([labels[c] in g for c in cand])
            has.append(bool(isg.any()))
            if not isg.any():
                continue
            missing = [c for c in cand for k in KINDS if (qi, c, kind(obj, k, c)) not in rr]
            if missing:  # D-z top-50 อาจมีผู้สมัครที่ไม่เคยถูก rerank ใน [R49] (ซึ่ง rerank แค่ H-naive / H-z)
                for m in hit:
                    if m != "order":
                        hit[m].append(np.nan)
                hit["order"].append(float(isg[0]))
                continue
            S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in KINDS}
            S["zR"] = np.maximum(z(S["c"]), z(S["h"]))
            S["zN2R"] = np.maximum(z(S["c"]), z(S["n2"]))
            hit["order"].append(float(isg[0]))
            for m in ["c", "h", "nb", "n2", "zR", "zN2R"]:
                hit[m].append(float(isg[int(np.argmax(S[m]))]))
        out[s] = {"cand@50": round(100 * float(np.mean(has)), 1)} | {
            f"Hit@1|{m}": (round(100 * float(np.nanmean(v)), 1) if v and not np.all(np.isnan(v)) else None) for m, v in hit.items()}
        out[s]["n_unscored"] = int(sum(np.isnan(x) for x in hit["c"])) if hit["c"] else 0
    return out


def main():
    want = set(sys.argv[1:])
    files = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    files = [f for f in files if not f.stem.startswith("stdpipe_rr")]
    res = []
    for f in files:
        obj_name = pickle.loads(f.read_bytes())["name"] if want else None
        if want and obj_name not in want:
            continue
        r = analyse(f)
        res.append(r)
        print(f"  {r['key']:32s} cand@50  D-z {r['D-z']['cand@50']:5.1f}  H-naive {r['H-naive']['cand@50']:5.1f}  H-z {r['H-z']['cand@50']:5.1f}"
              f" | Hit@1 (ใน H-z ที่มี gold) dense/RRF {r['H-z']['Hit@1|order']}, c {r['H-z']['Hit@1|c']}, h {r['H-z']['Hit@1|h']},"
              f" nb {r['H-z']['Hit@1|nb']}, n2 {r['H-z']['Hit@1|n2']}, zR {r['H-z']['Hit@1|zR']}, zN2R {r['H-z']['Hit@1|zN2R']}"
              f" | D-z ลำดับ dense {r['D-z']['Hit@1|order']}", flush=True)
    if not want:
        (HERE / "results" / "stage_diag.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        keys = ["D-z", "H-naive", "H-z"]
        print("\n== เฉลี่ย cand@50: " + ", ".join(f"{k} {np.mean([r[k]['cand@50'] for r in res]):.1f}" for k in keys))


if __name__ == "__main__":
    main()
