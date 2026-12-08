"""[นอกแผน] TODO #22: ablation ของ dense ใน pipeline มาตรฐาน — naive / z(naive, N2) / N2 ล้วน คูณกับทุกมุมมองของ reranker [R54]

ทำไม: [R48, R49, R51] เทียบ dense แค่ naive กับ z(naive, N2) และแบบรวมคะแนนส่วนใหญ่ (zR3, zsum, rrf) ใช้ dense แบบ z อย่างเดียว
  จึงบอกไม่ได้ว่า (ก) ในแบบที่ดีที่สุด dense ของเรายังจำเป็นไหม (ข) z-max ดีกว่าใช้ N2 ล้วนเป็น dense ไหมเมื่ออยู่ใน pipeline
pipeline / ข้อความ / reranker (bge-reranker-v2-m3, fp16, max 512) / คำถาม / BM25 / RRF = ของ [R48, R49] ทุกอย่าง; เปลี่ยนแค่รายการ dense top-100
  naive  = ของเดิม (H-naive)        z = z(naive, N2) ของเดิม (H-z)
  n2only = Q @ E2 (embedding N2 ตัวเดียวกับที่ใช้ใน z) top-100 — ใหม่
คะแนน reranker: ใช้ที่เก็บไว้ (stdpipe_rr_<tag>.pkl) และให้คะแนนใหม่เฉพาะคู่ของผู้สมัคร n2only ที่ยังไม่เคยให้ (dabl_rr_<tag>.pkl; ไม่เขียนทับของเดิม)

---- ล็อกก่อนรัน (commit ก่อนคำนวณผลของแบบใหม่) ----
ตัวชี้วัด nDCG@10, 22 ชุด, paired bootstrap 95% CI ต่อชุด (1,000 รอบ), ส่วนต่างเฉลี่ย ×100
คำถามหลัก 4 ข้อ ดูที่มุมมอง reranker สองแบบ: c (มาตรฐาน) และ zsum(c,n2) (แบบหลักของงาน)
  Q1  z − naive   ที่ c                Q2  z − naive   ที่ zsum(c,n2)
  Q3  z − n2only  ที่ c                Q4  z − n2only  ที่ zsum(c,n2)
เกณฑ์ต่อข้อ: "z ดีกว่า" = ส่วนต่างเฉลี่ย > 0 และชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ;
  "z แย่กว่า" = ส่วนต่างเฉลี่ย < 0 และชุดที่แย่ลงมีนัยสำคัญ > ชุดที่ดีขึ้น; นอกนั้น = "ไม่ต่างชัดเจน"
รองลงมา (รายงาน ไม่ใช้ตัดสิน): n2only − naive, มุมมองอื่นทั้งหมด, cand@50, ผลก่อน rerank (D-* / H-*)
ข้อจำกัดที่รู้ก่อนรัน: 22 ชุดเดิม และ zsum(c,n2) เลือกมาบนผู้สมัครของ z [R51] จึงเอนเข้าข้าง z — ไม่ใช่การยืนยันบนข้อมูลใหม่
ตรวจความถูกต้อง: ช่องที่เคยรายงานแล้วต้องตรงกับ std_pipeline2.json / rerank_fusion.json; naive top-100 ที่คำนวณใหม่ต้องตรงกับที่เก็บไว้
-------------------------------------------------

ใช้ (.venv ของโฟลเดอร์นี้):
  python exp/07_std_pipeline/dense_ablation.py eval cache   (CPU: naive / z จาก cache → results/dense_ablation_cache.json)
  python exp/07_std_pipeline/dense_ablation.py cand         (GPU สั้นๆ: n2only top-100 + นับคู่ที่ต้องให้คะแนน → results/dense_ablation_cand.json)
  python exp/07_std_pipeline/dense_ablation.py score        (GPU: ให้คะแนนคู่ที่ขาด; ทำต่อจากที่ค้างได้)
  python exp/07_std_pipeline/dense_ablation.py eval all     (CPU: สามแบบ → results/dense_ablation.json)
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
from rerank_fusion import fuse  # noqa: E402
from stage_diag import KINDS, kind, lg  # noqa: E402
from std_pipeline import MET, POOL, RERANK_N, TOK, metrics, rrf  # noqa: E402

RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"
VIEWS = {"c": ("one", ["c"]), "h": ("one", ["h"]), "nb": ("one", ["nb"]), "n2": ("one", ["n2"]),
         "zmax(c,h)": ("max", ["c", "h"]), "zmax(c,n2)": ("max", ["c", "n2"]), "zmax(c,h,nb)": ("max", ["c", "h", "nb"]),
         "zsum(c,h)": ("sum", ["c", "h"]), "zsum(c,n2)": ("sum", ["c", "n2"]), "zsum(c,h,nb)": ("sum", ["c", "h", "nb"]),
         "rrf(c,h)": ("rrf", ["c", "h"]), "rrf(c,h,nb)": ("rrf", ["c", "h", "nb"])}
SMALL = 100  # ใช้เฉพาะการวิเคราะห์เพิ่มหลังเห็นผล (2 เท่าของผู้สมัคร 50 ตัว)
PRIMARY = [("Q1", "z", "naive", "c"), ("Q2", "z", "naive", "zsum(c,n2)"), ("Q3", "z", "n2only", "c"), ("Q4", "z", "n2only", "zsum(c,n2)")]
# ช่องที่เคยรายงานใน std_pipeline2.json: ชื่อเดิม → (dense, มุมมอง)
KNOWN = {"STD": ("naive", "c"), "STD+ctxR": ("naive", "h"), "STD+nbR": ("naive", "nb"), "STD+zR": ("naive", "zmax(c,h)"),
         "STD+zN2R": ("naive", "zmax(c,n2)"), "STD+ours": ("z", "c"), "STD+ours+ctxR": ("z", "h"), "STD+ours+nbR": ("z", "nb"),
         "STD+ours+N2R": ("z", "n2"), "STD+ours+zR": ("z", "zmax(c,h)"), "STD+ours+zN2R": ("z", "zmax(c,n2)"),
         "STD+ours+zR3": ("z", "zmax(c,h,nb)")}


def tasks():
    fs = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    for f in fs:
        if not f.stem.startswith("stdpipe_rr"):
            yield f.stem[len("stdpipe_"):], pickle.loads(f.read_bytes())


def load(p, default):
    return pickle.loads(p.read_bytes()) if p.exists() else default


def candidates(obj, dense_idx):
    """dense_idx: {ชื่อแบบ: รายการ dense top-100 ต่อคำถาม} → ลำดับ RRF กับ BM25"""
    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    return {k: [rrf([list(b), list(d)]) for b, d in zip(bidx, v)] for k, v in dense_idx.items()}


def missing(obj, H, have):
    keys = {(qi, c, kind(obj, k, c)) for qi, lst in enumerate(H) for c in lst[:RERANK_N] for k in KINDS}
    return keys - set(have)


def cand():
    import torch
    T0, rows = time.time(), {}
    for tag, obj in tasks():
        d = torch.load(CACHE / f"{tag}.pt")
        Q = d["Q"][obj["qids"]].cuda()
        top = {}
        for name, emb in (("naive", "En"), ("n2only", "E2")):
            E = d[emb].cuda()
            idx = [(Q[b:b + 250] @ E.T).topk(min(POOL, E.shape[0]), dim=1).indices.cpu().numpy() for b in range(0, len(Q), 250)]
            top[name] = np.concatenate(idx)
            del E
        torch.cuda.empty_cache()
        old = obj["dense"]["naive"][0]
        same = float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(top["naive"], old)]))
        (CACHE / f"dabl_{tag}.pkl").write_bytes(pickle.dumps({"n2only": top["n2only"]}))
        H = candidates(obj, {"n2only": top["n2only"]})["n2only"]
        have = set(load(CACHE / f"stdpipe_rr_{tag}.pkl", {})) | set(load(CACHE / f"dabl_rr_{tag}.pkl", {}))
        miss = missing(obj, H, have)
        rows[f"{obj['grp']}|{obj['name']}"] = {"n_q": len(obj["qids"]), "naive_recompute_overlap": round(same, 6),
                                              "missing_pairs": len(miss), "missing_by_kind": {k: sum(m[2] == k for m in miss) for k in KINDS}}
        print(f"  {obj['grp']}|{obj['name']:30s} ต้องให้คะแนน {len(miss):7d} คู่ | naive ตรงของเดิม {same:.4f}", flush=True)
    total = {k: sum(r["missing_by_kind"][k] for r in rows.values()) for k in KINDS}
    out = {"per_set": rows, "total_missing": sum(total.values()), "total_by_kind": total,
           "min_naive_overlap": min(r["naive_recompute_overlap"] for r in rows.values())}
    (RES / "dense_ablation_cand.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวมคู่ที่ต้องให้คะแนน {out['total_missing']} {total} | naive overlap ต่ำสุด {out['min_naive_overlap']} [{time.time() - T0:.0f}s]")


def score():
    import torch
    from sentence_transformers import CrossEncoder
    m = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    T0, n = time.time(), 0
    for tag, obj in tasks():
        out_f = CACHE / f"dabl_rr_{tag}.pkl"
        new = load(out_f, {})
        H = candidates(obj, {"n2only": pickle.loads((CACHE / f"dabl_{tag}.pkl").read_bytes())["n2only"]})["n2only"]
        text = {"c": lambda c: obj["chunks"][c], "h": lambda c: obj["prefix"][c] + "\n" + obj["chunks"][c],
                "nb": lambda c: obj["nb"][c], "n2": lambda c: obj["n2"][c]}
        have = set(load(CACHE / f"stdpipe_rr_{tag}.pkl", {})) | set(new)
        todo = sorted(missing(obj, H, have), key=lambda k: (len(obj["qtexts"][k[0]]) + len(text[k[2]](k[1])), k))
        t0 = time.time()
        for b in range(0, len(todo), 2048):
            part = todo[b:b + 2048]
            s = m.predict([(obj["qtexts"][qi], text[k](c)) for qi, c, k in part], batch_size=64, show_progress_bar=False)
            new.update({key: float(v) for key, v in zip(part, s)})
            out_f.write_bytes(pickle.dumps(new))
        n += len(todo)
        print(f"  {obj['grp']}|{obj['name']:30s} {len(todo):7d} คู่ [{time.time() - t0:.0f}s, สะสม {n} คู่ {time.time() - T0:.0f}s]", flush=True)
    print(f"เสร็จ {n} คู่ รวม {time.time() - T0:.0f}s")


def evaluate(mode):
    dense_names = ["naive", "z"] + (["n2only"] if mode == "all" else [])
    rng = np.random.default_rng(0)
    R = {}
    for tag, obj in tasks():
        rr = load(CACHE / f"stdpipe_rr_{tag}.pkl", {})
        dense = {"naive": obj["dense"]["naive"][0], "z": obj["dense"]["z"][0]}
        if mode == "all":
            rr = load(CACHE / f"dabl_rr_{tag}.pkl", {}) | rr  # คะแนนเดิมมาก่อน
            dense["n2only"] = pickle.loads((CACHE / f"dabl_{tag}.pkl").read_bytes())["n2only"]
        H = candidates(obj, dense)
        key = f"{obj['grp']}|{obj['name']}"
        per, row = {}, {"n_q": len(obj["qids"]), "n_chunks": len(obj["chunks"]), "cand@50": {}, "before_rerank": {}}
        for dn in dense_names:
            acc = {v: [] for v in VIEWS}
            pre = {"D": [], "H": []}
            hit = []
            for qi, lst in enumerate(H[dn]):
                cands, gold = lst[:RERANK_N], obj["gold"][qi]
                hit.append(float(any(obj["labels"][c] in set(gold) for c in cands)))
                pre["D"].append(metrics(list(dense[dn][qi]), obj["labels"], gold)["nDCG@10"])
                pre["H"].append(metrics(lst, obj["labels"], gold)["nDCG@10"])
                S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in cands]) for k in KINDS}
                for v, (how, ks) in VIEWS.items():
                    sc = fuse(how, [S[k] for k in ks])
                    ranked = [cands[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:]
                    acc[v].append(metrics(ranked, obj["labels"], gold))
            per[dn] = {v: {m: np.array([x[m] for x in a]) for m in MET} for v, a in acc.items()}
            row[dn] = {v: {m: round(100 * float(per[dn][v][m].mean()), 4) for m in MET} for v in VIEWS}
            row["cand@50"][dn] = round(100 * float(np.mean(hit)), 4)
            row["before_rerank"][dn] = {k: round(100 * float(np.mean(x)), 4) for k, x in pre.items()}
        row["diff"] = {}
        pairs = [("z", "naive")] + ([("z", "n2only"), ("n2only", "naive")] if mode == "all" else [])
        for a, b in pairs:
            row["diff"][f"{a} − {b}"] = {}
            for v in VIEWS:
                d = per[a][v]["nDCG@10"] - per[b][v]["nDCG@10"]
                boot = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                row["diff"][f"{a} − {b}"][v] = [round(100 * float(d.mean()), 4), round(100 * float(lo), 4), round(100 * float(hi), 4)]
        R[key] = row
        print(f"  {key:34s} " + " | ".join(f"{dn} c {row[dn]['c']['nDCG@10']:5.1f} zsum {row[dn]['zsum(c,n2)']['nDCG@10']:5.1f}" for dn in dense_names), flush=True)

    keys = list(R)
    mean = lambda x: round(float(np.mean(x)), 4)  # noqa: E731
    S = {"n_sets": len(keys), "mean": {}, "diff": {}, "cand@50": {}, "before_rerank": {}}
    for dn in dense_names:
        S["mean"][dn] = {v: {m: mean([R[k][dn][v][m] for k in keys]) for m in MET} for v in VIEWS}
        S["cand@50"][dn] = mean([R[k]["cand@50"][dn] for k in keys])
        S["before_rerank"][dn] = {x: mean([R[k]["before_rerank"][dn][x] for k in keys]) for x in ("D", "H")}
    for p in R[keys[0]]["diff"]:
        S["diff"][p] = {}
        for v in VIEWS:
            d = [R[k]["diff"][p][v] for k in keys]
            worst, best = int(np.argmin([x[0] for x in d])), int(np.argmax([x[0] for x in d]))
            S["diff"][p][v] = {"mean": mean([x[0] for x in d]), "sig_up": int(sum(x[1] > 0 for x in d)), "sig_down": int(sum(x[2] < 0 for x in d)),
                               "worst": d[worst][0], "worst_set": keys[worst], "best": d[best][0], "best_set": keys[best]}
    S["primary"] = {}
    for q, a, b, v in PRIMARY:
        if f"{a} − {b}" in S["diff"]:
            x = S["diff"][f"{a} − {b}"][v]
            verdict = ("z ดีกว่า" if x["mean"] > 0 and x["sig_up"] > x["sig_down"]
                       else "z แย่กว่า" if x["mean"] < 0 and x["sig_down"] > x["sig_up"] else "ไม่ต่างชัดเจน")
            S["primary"][q] = {"pair": f"{a} − {b}", "view": v, "verdict": verdict} | x

    # วิเคราะห์เพิ่มหลังเห็นผล (ไม่อยู่ในเกณฑ์ที่ล็อก): คลังเล็กมาก ผู้สมัคร 50 ตัวครอบคลุมเกือบทั้งคลัง dense จึงแทบไม่มีผล
    big = [k for k in keys if R[k]["n_chunks"] > SMALL]
    S["posthoc_large_corpus"] = {"min_chunks_exclusive": SMALL, "n_sets": len(big), "n_small": len(keys) - len(big), "primary": {}}
    for q, a, b, v in PRIMARY:
        if f"{a} − {b}" in S["diff"]:
            d = [R[k]["diff"][f"{a} − {b}"][v] for k in big]
            S["posthoc_large_corpus"]["primary"][q] = {"pair": f"{a} − {b}", "view": v, "mean": mean([x[0] for x in d]),
                                                       "sig_up": int(sum(x[1] > 0 for x in d)), "sig_down": int(sum(x[2] < 0 for x in d))}

    # ตรวจกับผลที่เคยรายงาน
    old = json.loads((RES / "std_pipeline2.json").read_text(encoding="utf-8"))
    d1 = [abs(R[k][dn][v]["nDCG@10"] - old[k][name]["nDCG@10"]) for k in keys for name, (dn, v) in KNOWN.items()]
    fus = {r["key"]: r for r in json.loads((RES / "rerank_fusion.json").read_text(encoding="utf-8"))}
    d2 = [abs(R[k]["z"][v]["nDCG@10"] - fus[k][v]) for k in keys for v in VIEWS if v in fus[k]]
    S["check"] = {"std_pipeline2": {"n": len(d1), "max_abs": round(max(d1), 4), "mean_abs": mean(d1)},
                  "rerank_fusion": {"n": len(d2), "max_abs": round(max(d2), 4), "mean_abs": mean(d2)}}

    name = "dense_ablation.json" if mode == "all" else "dense_ablation_cache.json"
    (RES / name).write_text(json.dumps({"per_set": R, "summary": S}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n== ค่าเฉลี่ย {len(keys)} ชุด (nDCG@10)")
    print(f"  {'มุมมอง':14s}" + "".join(f"{dn:>9s}" for dn in dense_names))
    for v in VIEWS:
        print(f"  {v:14s}" + "".join(f"{S['mean'][dn][v]['nDCG@10']:9.2f}" for dn in dense_names))
    print("  cand@50       " + "".join(f"{S['cand@50'][dn]:9.2f}" for dn in dense_names))
    for p, by in S["diff"].items():
        print(f"\n  {p}")
        for v, x in by.items():
            print(f"    {v:14s} เฉลี่ย {x['mean']:+6.2f} | ดีขึ้น {x['sig_up']:2d} / แย่ลง {x['sig_down']:2d} | แย่สุด {x['worst']:+.1f} ({x['worst_set']})")
    for q, x in S["primary"].items():
        print(f"  {q} {x['pair']} ที่ {x['view']}: {x['mean']:+.2f} (ดีขึ้น {x['sig_up']} / แย่ลง {x['sig_down']}) → {x['verdict']}")
    print(f"  คลัง > {SMALL} chunk: {S['posthoc_large_corpus']}")
    print(f"  ตรวจกับผลเดิม: {S['check']}")
    print(f"  เขียน results/{name}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "eval":
        evaluate(sys.argv[2])
    else:
        {"cand": cand, "score": score}[cmd]()
