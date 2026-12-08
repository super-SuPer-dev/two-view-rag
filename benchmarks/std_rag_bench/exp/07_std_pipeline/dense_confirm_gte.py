"""[นอกแผน] TODO #24: ยืนยันแบบประหยัด (dense N2 ล้วน) กับ reranker ตัวที่สอง gte-multilingual-reranker-base — ล็อกก่อนรัน [R56]

ทำไม: [R54] พบว่าใน pipeline (BM25 + dense → RRF → reranker สองมุม) dense N2 ล้วนไม่แพ้ z(naive, N2) ซึ่งประหยัดกว่า
  (embedding ชุดเดียว) แต่ทดสอบกับ bge-reranker-v2-m3 ตัวเดียว
reranker: Alibaba-NLP/gte-multilingual-reranker-base ตั้งเหมือน [R53] ทุกอย่าง (fp16, max_length 512, sigmoid → logit → z-score บนผู้สมัคร 50 ตัว)
ผู้สมัคร / ข้อความ = ของ [R54] (เปลี่ยนแค่ reranker); คะแนน gte เดิม (stdpipe_rrgte_<tag>.pkl) ใช้ซ้ำ ให้คะแนนใหม่เฉพาะคู่ที่ขาด

---- ล็อกก่อนรัน (commit ก่อนให้คะแนน) ----
ตัวชี้วัด nDCG@10 (×100), 22 ชุด; d = N2 ล้วน − z(naive, N2) ต่อคำถาม
ค่าเฉลี่ยข้ามชุด = เฉลี่ยของค่าเฉลี่ยต่อชุด; 95% CI ของค่านั้นจาก paired bootstrap (10,000 รอบ สุ่มคำถามภายในแต่ละชุด)
"ไม่ด้อยกว่า" (non-inferiority) ใช้ขอบ δ = 0.5 จุด (ราวหนึ่งในสามของกำไร z − naive ที่ zsum ใน [R54] ซึ่งคือ 1.48)
  H1 (หลัก)   zsum(c,n2): ขอบล่างของ CI ของค่าเฉลี่ย d > −δ
  G  (กันพัง) zsum(c,n2): ไม่มีชุดใดที่ d < −2.0 และ CI ของชุดนั้นอยู่ใต้ศูนย์ทั้งช่วง
  H2          มุมมอง c (pipeline มาตรฐานที่เปลี่ยนแค่ dense): ขอบล่างของ CI ของค่าเฉลี่ย d > −δ
ผลตัดสิน: H1 และ G ผ่าน = "ยืนยันแบบประหยัดกับ reranker ตัวที่สอง"; นอกนั้น = "ไม่ยืนยัน"; H2 รายงานแยก
รองลงมา (รายงาน ไม่ใช้ตัดสิน): z − naive และ N2 − naive ที่ทั้งสองมุมมอง, ชุดคลัง > 100 chunk, ค่า bge คำนวณด้วยโค้ดเดียวกันวางคู่
ข้อจำกัดที่รู้ก่อนรัน: ผู้สมัครชุดเดียวกับที่ใช้กับ bge และ 22 ชุดเดิม — ยืนยันข้าม reranker ไม่ใช่ข้ามข้อมูล
-------------------------------------------------

ใช้ (.venv ของโฟลเดอร์นี้):
  python exp/07_std_pipeline/dense_confirm_gte.py count   (CPU: นับคู่ที่ขาด → results/dense_confirm_gte_count.json)
  python exp/07_std_pipeline/dense_confirm_gte.py score   (GPU → emb_cache/dcgte_rr_<tag>.pkl; ทำต่อจากที่ค้างได้)
  python exp/07_std_pipeline/dense_confirm_gte.py eval    (CPU → results/dense_confirm_gte.json)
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
from dense_ablation import SMALL, candidates, load, tasks  # noqa: E402
from rerank_confirm import GTE, text  # noqa: E402
from rerank_fusion import fuse  # noqa: E402
from stage_diag import kind, lg  # noqa: E402
from std_pipeline import RERANK_N, metrics  # noqa: E402

RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"
DENSE = ["naive", "z", "n2only"]
VIEWS = {"c": ("one", ["c"]), "zsum(c,n2)": ("sum", ["c", "n2"])}
PAIRS = [("n2only", "z"), ("z", "naive"), ("n2only", "naive")]
DELTA, GUARD, BOOT = 0.5, 2.0, 10000


def lists_of(tag, obj):
    n2 = pickle.loads((CACHE / f"dabl_{tag}.pkl").read_bytes())["n2only"]
    return candidates(obj, {"naive": obj["dense"]["naive"][0], "z": obj["dense"]["z"][0], "n2only": n2})


def gte_cache(tag):
    return load(CACHE / f"dcgte_rr_{tag}.pkl", {}) | load(CACHE / f"stdpipe_rrgte_{tag}.pkl", {})  # คะแนนเดิมมาก่อน


def missing(obj, H, have):
    keys = {(qi, int(c), kind(obj, k, c)) for d in DENSE for qi, lst in enumerate(H[d]) for c in lst[:RERANK_N] for k in ("c", "n2")}
    return keys - set(have)


def count():
    T0, rows = time.time(), {}
    for tag, obj in tasks():
        miss = missing(obj, lists_of(tag, obj), gte_cache(tag))
        rows[f"{obj['grp']}|{obj['name']}"] = len(miss)
        print(f"  {obj['grp']}|{obj['name']:30s} ต้องให้คะแนน {len(miss):7d} คู่", flush=True)
    out = {"per_set": rows, "total_missing": sum(rows.values())}
    (RES / "dense_confirm_gte_count.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {out['total_missing']} คู่ [{time.time() - T0:.0f}s]")


def score():
    import torch
    from sentence_transformers import CrossEncoder
    m = CrossEncoder(GTE, max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    T0, n = time.time(), 0
    for tag, obj in tasks():
        out_f = CACHE / f"dcgte_rr_{tag}.pkl"
        new = load(out_f, {})
        todo = sorted(missing(obj, lists_of(tag, obj), gte_cache(tag)),
                      key=lambda k: (len(obj["qtexts"][k[0]]) + len(text(obj, k[2], k[1])), k))
        t0 = time.time()
        for b in range(0, len(todo), 4096):
            part = todo[b:b + 4096]
            s = m.predict([(obj["qtexts"][qi], text(obj, k, c)) for qi, c, k in part], batch_size=64, show_progress_bar=False)
            new.update({key: float(v) for key, v in zip(part, s)})
            out_f.write_bytes(pickle.dumps(new))
        n += len(todo)
        print(f"  {obj['grp']}|{obj['name']:30s} {len(todo):7d} คู่ [{time.time() - t0:.0f}s, สะสม {n} คู่ {time.time() - T0:.0f}s]", flush=True)
    print(f"เสร็จ {n} คู่ รวม {time.time() - T0:.0f}s")


def evaluate():
    rng = np.random.default_rng(0)
    mean = lambda x: round(float(np.mean(x)), 4)  # noqa: E731
    per = {}  # per[rr][ชุด][(dense, view)] = nDCG@10 ต่อคำถาม
    n_chunks = {}
    for tag, obj in tasks():
        H = lists_of(tag, obj)
        key = f"{obj['grp']}|{obj['name']}"
        n_chunks[key] = len(obj["chunks"])
        caches = {"gte": gte_cache(tag),
                  "bge": load(CACHE / f"dabl_rr_{tag}.pkl", {}) | load(CACHE / f"stdpipe_rr_{tag}.pkl", {})}
        for rname, rr in caches.items():
            P = per.setdefault(rname, {}).setdefault(key, {})
            for d in DENSE:
                acc = {v: [] for v in VIEWS}
                for qi, lst in enumerate(H[d]):
                    cand = lst[:RERANK_N]
                    S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in ("c", "n2")}
                    for v, (how, ks) in VIEWS.items():
                        sc = fuse(how, [S[k] for k in ks])
                        ranked = [cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:]
                        acc[v].append(metrics(ranked, obj["labels"], obj["gold"][qi])["nDCG@10"])
                for v, a in acc.items():
                    P[(d, v)] = np.array(a)
        print(f"  {key:34s} " + " | ".join(f"{r} " + " ".join(f"{d} {100 * per[r][key][(d, 'zsum(c,n2)')].mean():5.1f}" for d in DENSE) for r in caches), flush=True)

    keys = list(per["gte"])
    groups = {"all": keys, "large": [k for k in keys if n_chunks[k] > SMALL]}
    R = {"delta": DELTA, "guard": GUARD, "per_set": {}, "summary": {}}
    for rname in ("gte", "bge"):
        P = per[rname]
        R["per_set"][rname] = {k: {"n_q": len(P[k][("z", "c")]), "n_chunks": n_chunks[k],
                                   "level": {f"{d}|{v}": round(100 * float(P[k][(d, v)].mean()), 4) for d in DENSE for v in VIEWS}} for k in keys}
        out = R["summary"][rname] = {}
        for label, ks in groups.items():
            g = out[label] = {"n_sets": len(ks), "level": {f"{d}|{v}": mean([R["per_set"][rname][k]["level"][f"{d}|{v}"] for k in ks]) for d in DENSE for v in VIEWS},
                              "diff": {}}
            for a, b in PAIRS:
                for v in VIEWS:
                    boot = np.zeros(BOOT)
                    rows = {}
                    for k in ks:
                        d = P[k][(a, v)] - P[k][(b, v)]
                        bs = np.concatenate([d[rng.integers(0, len(d), (1000, len(d)))].mean(1) for _ in range(BOOT // 1000)])
                        boot += bs
                        lo, hi = np.percentile(bs, [2.5, 97.5])
                        rows[k] = [round(100 * float(d.mean()), 4), round(100 * float(lo), 4), round(100 * float(hi), 4)]
                    boot /= len(ks)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    vals = list(rows.values())
                    worst, best = int(np.argmin([x[0] for x in vals])), int(np.argmax([x[0] for x in vals]))
                    g["diff"][f"{a} − {b}|{v}"] = {
                        "mean": mean([x[0] for x in vals]), "ci_lo": round(100 * float(lo), 4), "ci_hi": round(100 * float(hi), 4),
                        "sig_up": int(sum(x[1] > 0 for x in vals)), "sig_down": int(sum(x[2] < 0 for x in vals)),
                        "worst": vals[worst][0], "worst_set": ks[worst], "best": vals[best][0], "best_set": ks[best], "per_set": rows}
    for rname in ("gte", "bge"):
        D = R["summary"][rname]["all"]["diff"]
        main, c = D["n2only − z|zsum(c,n2)"], D["n2only − z|c"]
        broke = [k for k, x in main["per_set"].items() if x[0] < -GUARD and x[2] < 0]
        h1, guard, h2 = bool(main["ci_lo"] > -DELTA), not broke, bool(c["ci_lo"] > -DELTA)
        R["summary"][rname]["verdict"] = {"H1": h1, "G": guard, "H2": h2, "broken_sets": broke,
                                          "result": "ยืนยัน" if h1 and guard else "ไม่ยืนยัน"}

    # ตรวจกับผล gte ที่เคยรายงาน [R53]
    old = json.loads((RES / "rerank_confirm.json").read_text(encoding="utf-8"))["per_set"]
    known = {"STD": "naive|c", "STD+ours": "z|c", "STD+ours+zsumN2": "z|zsum(c,n2)"}
    diffs = [abs(R["per_set"][r][k]["level"][x] - old[k][r][n]["nDCG@10"]) for r in ("gte", "bge") for k in keys for n, x in known.items()]
    R["check"] = {"rerank_confirm": {"n": len(diffs), "max_abs": round(max(diffs), 4), "mean_abs": mean(diffs)}}

    (RES / "dense_confirm_gte.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for rname in ("gte", "bge"):
        for label in groups:
            g = R["summary"][rname][label]
            print(f"\n== {rname} / {label}: {g['n_sets']} ชุด")
            print("  level:", g["level"])
            for p, x in g["diff"].items():
                print(f"  {p:28s} เฉลี่ย {x['mean']:+6.2f} (CI {x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}) | ดีขึ้น {x['sig_up']:2d} / แย่ลง {x['sig_down']:2d}"
                      f" | แย่สุด {x['worst']:+.2f} ({x['worst_set']})")
        print(f"  ผลตัดสิน {rname}: {R['summary'][rname]['verdict']}")
    print(f"\n  ตรวจกับ [R53]: {R['check']}\nเขียน results/dense_confirm_gte.json")


if __name__ == "__main__":
    {"count": count, "score": score, "eval": evaluate}[sys.argv[1]]()
