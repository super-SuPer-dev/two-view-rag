"""[นอกแผน] TODO #7: ยืนยันการรวมคะแนน reranker กับ reranker ตัวที่สอง — ล็อกก่อนรัน [R53]

ทำไม: zsum(c, n2) [R51] เลือกจาก 10 แบบบน 22 ชุดเดียวกับที่รายงานผล (selection bias) และ zR / zN2R ทดสอบกับ bge-reranker-v2-m3 ตัวเดียว
reranker ตัวที่สอง: Alibaba-NLP/gte-multilingual-reranker-base (306M, Apache-2.0, ต่าง family จาก bge = xlm-roberta; รองรับไทย / เดนมาร์ก)
  ตั้งให้เหมือน bge ทุกอย่าง: fp16, max_length 512, sigmoid → logit → z-score ต่อ query บนผู้สมัคร 50 ตัว
pipeline / ผู้สมัคร / ข้อความ c, h, n2 = ของ [R48, R49] ทุกอย่าง (stdpipe_<tag>.pkl); เปลี่ยนแค่ reranker

---- ล็อกก่อนรัน (commit ก่อนให้คะแนนด้วย gte) ----
แบบที่วัด (ทุกแบบใช้ reranker ตัวเดียวกันทั้งหมด):
  STD             = H-naive → rerank chunk
  STD+ours        = H-z → rerank chunk
  STD+ours+zR     = H-z → zmax(c, h)        [R48]
  STD+ours+zN2R   = H-z → zmax(c, n2)       [R49 แบบที่ล็อก]
  STD+ours+zsumN2 = H-z → zsum(c, n2)       [R51 แบบหลัก — ทดสอบที่นี่]
สมมติฐานหลัก (ตัวชี้วัด nDCG@10, 22 ชุด, paired bootstrap 95% CI ต่อชุด, ส่วนต่างเฉลี่ย ×100):
  H1  STD+ours+zsumN2 − STD > 0 โดยเฉลี่ย และจำนวนชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ
  H2  STD+ours+zsumN2 − STD+ours+zR > 0 โดยเฉลี่ย และจำนวนชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ
  ผ่านทั้งสอง = "ยืนยันกับ reranker ตัวที่สอง"; ผ่านแค่ H1 = "วิธีของเราช่วยแต่ zsum ไม่ดีกว่า zmax(c,h)"; ไม่ผ่าน H1 = "ไม่ยืนยัน"
รองลงมา (รายงาน ไม่ใช้ตัดสิน): zN2R / zR / STD+ours เทียบ STD, zN2R เทียบ zR; football / insurance / ชุดไทย ต่อชุด
ผล bge คำนวณใหม่จากคะแนนที่เก็บไว้ด้วยโค้ดเดียวกันนี้ (ต้องตรงกับ [R49, R51]) เพื่อวางคู่กัน
-------------------------------------------------

ใช้:  .venv/Scripts/python.exe exp/07_std_pipeline/rerank_confirm.py score   (GPU: คะแนน gte → emb_cache/stdpipe_rrgte_<tag>.pkl; ทำต่อจากที่ค้างได้)
      .venv/Scripts/python.exe exp/07_std_pipeline/rerank_confirm.py eval    (CPU: → results/rerank_confirm.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import run_bench as rb  # noqa: E402
from stage_diag import kind, lg, z  # noqa: E402
from std_pipeline import MET, POOL, RERANK_N, TOK, metrics, rrf  # noqa: E402

RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"
GTE = "Alibaba-NLP/gte-multilingual-reranker-base"
RR = {"bge": "stdpipe_rr_", "gte": "stdpipe_rrgte_"}
CFG = {"STD": ("H-naive", "one", ("c",)), "STD+ours": ("H-z", "one", ("c",)), "STD+ours+zR": ("H-z", "max", ("c", "h")),
       "STD+ours+zN2R": ("H-z", "max", ("c", "n2")), "STD+ours+zsumN2": ("H-z", "sum", ("c", "n2"))}
PAIRS = [("STD+ours+zsumN2", "STD"), ("STD+ours+zsumN2", "STD+ours+zR"),            # H1, H2
         ("STD+ours+zN2R", "STD"), ("STD+ours+zR", "STD"), ("STD+ours", "STD"), ("STD+ours+zN2R", "STD+ours+zR")]
RNG = np.random.default_rng(0)


def files():
    fs = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    return [f for f in fs if not f.stem.startswith("stdpipe_rr")]


def candidates(obj):
    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    dn, dz = obj["dense"]["naive"][0], obj["dense"]["z"][0]
    return {"H-naive": [rrf([list(b), list(d)]) for b, d in zip(bidx, dn)], "H-z": [rrf([list(b), list(d)]) for b, d in zip(bidx, dz)]}


def text(obj, k, c):
    return {"c": obj["chunks"][c], "h": obj["prefix"][c] + "\n" + obj["chunks"][c], "n2": obj["n2"][c]}[k]


def needed(obj, H):
    """คู่ที่ต้องให้คะแนน: chunk บนผู้สมัครทั้งสองแบบ, h / n2 บนผู้สมัคร H-z เท่านั้น"""
    keys = set()
    for base, kinds in (("H-naive", ("c",)), ("H-z", ("c", "h", "n2"))):
        for qi, lst in enumerate(H[base]):
            for c in lst[:RERANK_N]:
                keys |= {(qi, c, kind(obj, k, c)) for k in kinds}
    return keys


def score():
    import torch
    from sentence_transformers import CrossEncoder
    m = CrossEncoder(GTE, max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    T0 = time.time()
    for f in files():
        tag = f.stem[len("stdpipe_"):]
        out_f = CACHE / f"{RR['gte']}{tag}.pkl"
        obj = pickle.loads(f.read_bytes())
        cache = pickle.loads(out_f.read_bytes()) if out_f.exists() else {}
        todo = sorted(needed(obj, candidates(obj)) - set(cache), key=lambda k: len(obj["qtexts"][k[0]]) + len(text(obj, k[2], k[1])))
        t0 = time.time()
        for b in range(0, len(todo), 4096):
            part = todo[b:b + 4096]
            s = m.predict([(obj["qtexts"][qi], text(obj, k, c)) for qi, c, k in part], batch_size=64, show_progress_bar=False)
            cache.update({key: float(v) for key, v in zip(part, s)})
        out_f.write_bytes(pickle.dumps(cache))
        print(f"  {obj['grp']}|{obj['name']:28s} {len(todo):7d} คู่ [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)


def ci(d):
    v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
    return np.percentile(v, [2.5, 97.5])


def evaluate():
    R = {}
    for f in files():
        tag = f.stem[len("stdpipe_"):]
        obj = pickle.loads(f.read_bytes())
        H = candidates(obj)
        key = f"{obj['grp']}|{obj['name']}"
        R[key] = {}
        for rname, pre in RR.items():
            rr = pickle.loads((CACHE / f"{pre}{tag}.pkl").read_bytes())
            per = {}
            for cfg, (base, how, ks) in CFG.items():
                ranked = []
                for qi, lst in enumerate(H[base]):
                    cand = lst[:RERANK_N]
                    S = [lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in ks]
                    sc = S[0] if how == "one" else (np.max if how == "max" else np.sum)([z(s) for s in S], axis=0)
                    ranked.append([cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:])
                per[cfg] = {m: np.array([metrics(r, obj["labels"], g)[m] for r, g in zip(ranked, obj["gold"])]) for m in MET}
            row = {c: {m: round(100 * float(v.mean()), 2) for m, v in per[c].items()} for c in CFG}
            for a, b in PAIRS:
                d = per[a]["nDCG@10"] - per[b]["nDCG@10"]
                lo, hi = ci(d)
                row[f"{a} − {b}"] = [round(100 * float(d.mean()), 2), round(100 * lo, 2), round(100 * hi, 2)]
            R[key][rname] = row
        print(f"  {key:34s} " + " | ".join(f"{r} " + " ".join(f"{R[key][r][c]['nDCG@10']:5.1f}" for c in CFG) for r in RR), flush=True)
    keys = list(R)
    summ = {}
    for r in RR:
        print(f"\n== {r}: ค่าเฉลี่ย {len(keys)} ชุด (nDCG@10)")
        summ[r] = {c: round(float(np.mean([R[k][r][c]["nDCG@10"] for k in keys])), 2) for c in CFG}
        for c in CFG:
            print(f"  {c:16s} {summ[r][c]:6.2f}")
        for a, b in PAIRS:
            d = [R[k][r][f"{a} − {b}"] for k in keys]
            up, dn = int(sum(x[1] > 0 for x in d)), int(sum(x[2] < 0 for x in d))
            summ[r][f"{a} − {b}"] = {"mean": round(float(np.mean([x[0] for x in d])), 2), "sig_up": up, "sig_down": dn}
            print(f"  {a} − {b}: เฉลี่ย {np.mean([x[0] for x in d]):+.2f} | ดีขึ้นมีนัยสำคัญ {up} / แย่ลง {dn} | แย่สุด {min(x[0] for x in d):+.1f}"
                  f" ({keys[int(np.argmin([x[0] for x in d]))]})")
        h = [summ[r][f"{a} − {b}"] for a, b in PAIRS[:2]]
        ok = [x["mean"] > 0 and x["sig_up"] > x["sig_down"] for x in h]
        summ[r]["verdict"] = "ยืนยัน (H1 + H2)" if all(ok) else ("H1 เท่านั้น" if ok[0] else "ไม่ยืนยัน H1")
        print(f"  ผลตัดสิน: H1 {'ผ่าน' if ok[0] else 'ไม่ผ่าน'}, H2 {'ผ่าน' if ok[1] else 'ไม่ผ่าน'} → {summ[r]['verdict']}")
    (RES / "rerank_confirm.json").write_text(json.dumps({"per_set": R, "summary": summ}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"score": score, "eval": evaluate}[sys.argv[1]]()
