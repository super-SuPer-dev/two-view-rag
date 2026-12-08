"""[นอกแผน] TODO #23: ตรวจคำอธิบายของ [R54] — "BM25 และ reranker ที่เห็น chunk เปล่า ทำหน้าที่แทนมุม naive อยู่แล้ว" [R55]

ที่มา: [R54] ใน pipeline มาตรฐาน dense N2 ล้วนไม่แพ้ z(naive, N2) ทั้งที่ dense อย่างเดียว z สูงกว่า (68.1 vs 66.8) — คำอธิบายข้างบนยังไม่เคยทดสอบ
ข้อสังเกตก่อนทดสอบ: reranker ทิ้งลำดับของ dense ดังนั้นหลัง rerank ผลของ dense ผ่านได้ทางเดียวคือ chunk ไหนติดผู้สมัคร
  และ [R54] มุมมอง h / n2 (ไม่มี chunk เปล่า, มี BM25) ช่องว่าง z − N2 ก็ใกล้ศูนย์แล้ว

ออกแบบ: ผู้สมัคร D = dense อย่างเดียว (ถอด BM25), H = BM25 + dense → RRF; dense = z หรือ n2only (ชุดเดียวกับ [R54])
  มุมมองจัดอันดับ: none (ลำดับของผู้สมัครเอง), c, n2, zsum(c,n2), zmax(c,n2); rerank top-K, K = 10 / 20 / 50 (ที่เหลือคงลำดับเดิม)
  "ช่องว่าง" g(แหล่ง, มุมมอง, K) = nDCG@10 ของ z − ของ n2only ต่อคำถาม

---- ล็อกก่อนรัน (commit ก่อนคำนวณ) ----
22 ชุด, paired bootstrap 95% CI ต่อชุด (1,000 รอบ), ส่วนต่างเฉลี่ย ×100
"ผ่าน" = ค่าเฉลี่ย > 0 และชุดที่ CI อยู่เหนือศูนย์ > ชุดที่ CI อยู่ใต้ศูนย์
  P1 (BM25 แทน naive):       g(D, c, 50) − g(H, c, 50) > 0          = ถอด BM25 แล้วช่องว่างกว้างขึ้น
  P2 (chunk เปล่าแทน naive): g(D, n2, 50) − g(D, c, 50) > 0         = ถอดมุมมอง chunk แล้วช่องว่างกว้างขึ้น (ไม่มี BM25)
  P3 (ถอดทั้งสอง):           g(D, n2, 50) > 0                        = ช่องว่างกลับมา
  การตัดสิน: ส่วน BM25 ได้รับการสนับสนุนเมื่อ P1 ผ่าน; ส่วน reranker ได้รับการสนับสนุนเมื่อ P2 ผ่าน
รองลงมา (รายงาน ไม่ใช้ตัดสิน):
  คำอธิบายคู่แข่ง "rerank ต้องการแค่ recall ของผู้สมัคร และ N2 หาผู้สมัครได้เท่า z อยู่แล้ว": cand@10 / 20 / 50 ของ D และ H, g ที่ K = 10 / 20
  กลไกรายคำถาม: คำถามที่ผู้สมัคร 50 ตัวของ dense naive มีเฉลยแต่ของ N2 ล้วนไม่มี (naive มีอะไรให้ช่วย) มีสัดส่วนเท่าไร
    และในนั้น BM25 top-50 / ผู้สมัคร H-n2only มีเฉลยกี่ข้อ
  ชุดที่คลัง > 100 chunk (กำหนดไว้ก่อนรันรอบนี้ ใช้เกณฑ์เดียวกับ [R54])
ที่เห็นมาแล้วก่อนล็อก (ไม่ใช่การทดสอบแบบไม่เห็นผล): g(D, none) กับ g(H, none) เฉพาะค่าเฉลี่ย [R54], g ของ H ทุกมุมมองที่ K = 50, cand@50 ของ D-z
-------------------------------------------------

ใช้ (.venv ของโฟลเดอร์นี้):
  python exp/07_std_pipeline/dense_role.py count   (CPU: นับคู่ของผู้สมัคร D ที่ต้องให้คะแนน → results/dense_role_count.json)
  python exp/07_std_pipeline/dense_role.py score   (GPU: คะแนน bge → emb_cache/drole_rr_<tag>.pkl; ทำต่อจากที่ค้างได้)
  python exp/07_std_pipeline/dense_role.py eval    (CPU: → results/dense_role.json)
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
from dense_ablation import SMALL, load, tasks  # noqa: E402
from rerank_fusion import fuse  # noqa: E402
from stage_diag import kind, lg  # noqa: E402
from std_pipeline import POOL, RERANK_N, TOK, metrics, rrf  # noqa: E402

RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"
DENSE = ["z", "n2only"]
VIEWS = {"c": ("one", ["c"]), "n2": ("one", ["n2"]), "zsum(c,n2)": ("sum", ["c", "n2"]), "zmax(c,n2)": ("max", ["c", "n2"])}
KS = [10, 20, 50]
NEED = ["c", "n2"]


def lists_of(tag, obj):
    """คืน (bm25 top-100, {แหล่ง: {dense: รายการผู้สมัครต่อคำถาม}}, dense naive)"""
    tok = TOK[obj["lang"]]
    bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
    n2 = pickle.loads((CACHE / f"dabl_{tag}.pkl").read_bytes())["n2only"]
    dense = {"z": obj["dense"]["z"][0], "n2only": n2, "naive": obj["dense"]["naive"][0]}
    L = {"D": {d: [[int(c) for c in v] for v in dense[d]] for d in dense},
         "H": {d: [rrf([list(b), list(v)]) for b, v in zip(bidx, dense[d])] for d in dense}}
    return bidx, L


def cached(tag):
    out = {}
    for pre in ("drole_rr_", "dabl_rr_", "stdpipe_rr_"):  # คะแนนเดิมมาก่อน (ตัวหลังเขียนทับ)
        out.update(load(CACHE / f"{pre}{tag}.pkl", {}))
    return out


def missing(obj, L, have):
    keys = {(qi, int(c), kind(obj, k, c)) for d in DENSE for src in ("D", "H") for qi, lst in enumerate(L[src][d])
            for c in lst[:RERANK_N] for k in NEED}
    return keys - set(have)


def count():
    T0, rows = time.time(), {}
    for tag, obj in tasks():
        _, L = lists_of(tag, obj)
        miss = missing(obj, L, cached(tag))
        rows[f"{obj['grp']}|{obj['name']}"] = len(miss)
        print(f"  {obj['grp']}|{obj['name']:30s} ต้องให้คะแนน {len(miss):7d} คู่", flush=True)
    out = {"per_set": rows, "total_missing": sum(rows.values())}
    (RES / "dense_role_count.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {out['total_missing']} คู่ [{time.time() - T0:.0f}s]")


def score():
    import torch
    from sentence_transformers import CrossEncoder
    m = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16})
    T0, n = time.time(), 0
    for tag, obj in tasks():
        out_f = CACHE / f"drole_rr_{tag}.pkl"
        new = load(out_f, {})
        _, L = lists_of(tag, obj)
        text = {"c": lambda c: obj["chunks"][c], "n2": lambda c: obj["n2"][c]}
        todo = sorted(missing(obj, L, cached(tag)), key=lambda k: (len(obj["qtexts"][k[0]]) + len(text[k[2]](k[1])), k))
        t0 = time.time()
        for b in range(0, len(todo), 2048):
            part = todo[b:b + 2048]
            s = m.predict([(obj["qtexts"][qi], text[k](c)) for qi, c, k in part], batch_size=64, show_progress_bar=False)
            new.update({key: float(v) for key, v in zip(part, s)})
            out_f.write_bytes(pickle.dumps(new))
        n += len(todo)
        print(f"  {obj['grp']}|{obj['name']:30s} {len(todo):7d} คู่ [{time.time() - t0:.0f}s, สะสม {n} คู่ {time.time() - T0:.0f}s]", flush=True)
    print(f"เสร็จ {n} คู่ รวม {time.time() - T0:.0f}s")


def evaluate():
    rng = np.random.default_rng(0)
    mean = lambda x: round(float(np.mean(x)), 4)  # noqa: E731

    def ci(d):
        boot = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return [round(100 * float(d.mean()), 4), round(100 * float(lo), 4), round(100 * float(hi), 4)]

    R = {}
    for tag, obj in tasks():
        bidx, L = lists_of(tag, obj)
        rr = cached(tag)
        labels, golds, nq = obj["labels"], obj["gold"], len(obj["qids"])
        has = lambda lst, g, k: any(labels[c] in set(g) for c in lst[:k])  # noqa: E731
        per, cand = {}, {}
        for src in ("D", "H"):
            for d in DENSE:
                for K in KS:
                    cand[f"{src}|{d}|{K}"] = round(100 * float(np.mean([has(L[src][d][i], golds[i], K) for i in range(nq)])), 4)
                per[(src, d, "none", 50)] = np.array([metrics(L[src][d][i], labels, golds[i])["nDCG@10"] for i in range(nq)])
                acc = {(v, K): [] for v in VIEWS for K in KS}
                for qi, lst in enumerate(L[src][d]):
                    top = lst[:RERANK_N]
                    S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in top]) for k in NEED}
                    for v, (how, ks) in VIEWS.items():
                        for K in KS:  # z-score ภายในผู้สมัคร K ตัว
                            sc = fuse(how, [S[k][:K] for k in ks])
                            ranked = [top[j] for j in np.argsort(-sc, kind="stable")] + lst[len(sc):]
                            acc[(v, K)].append(metrics(ranked, labels, golds[qi])["nDCG@10"])
                for (v, K), a in acc.items():
                    per[(src, d, v, K)] = np.array(a)
        gkeys = [(src, v, K) for src in ("D", "H") for v, K in [("none", 50)] + [(v, K) for v in VIEWS for K in KS]]
        gap = {k: per[(k[0], "z", k[1], k[2])] - per[(k[0], "n2only", k[1], k[2])] for k in gkeys}
        contrasts = {"P1": gap[("D", "c", 50)] - gap[("H", "c", 50)], "P2": gap[("D", "n2", 50)] - gap[("D", "c", 50)],
                     "P3": gap[("D", "n2", 50)]}
        # กลไกรายคำถาม
        lost = [i for i in range(nq) if has(L["D"]["naive"][i], golds[i], 50) and not has(L["D"]["n2only"][i], golds[i], 50)]
        mech = {"n_q": nq, "n_lost": len(lost), "frac_lost": round(100 * len(lost) / nq, 4),
                "lost_bm25_has": sum(has([int(c) for c in bidx[i]], golds[i], 50) for i in lost),
                # เพิ่มหลังเห็นผล: ค่าฐานไว้เทียบ — BM25 มีเฉลยใน top-50 กี่ข้อจากทุกคำถาม และจากคำถามในชุดที่มีข้อ "lost"
                "all_bm25_has": sum(has([int(c) for c in bidx[i]], golds[i], 50) for i in range(nq)),
                "lost_Hn2_has": sum(has(L["H"]["n2only"][i], golds[i], 50) for i in lost),
                "n_gained": sum(has(L["D"]["n2only"][i], golds[i], 50) and not has(L["D"]["naive"][i], golds[i], 50) for i in range(nq))}
        key = f"{obj['grp']}|{obj['name']}"
        R[key] = {"n_q": nq, "n_chunks": len(obj["chunks"]), "cand": cand, "mechanism": mech,
                  "level": {"|".join(map(str, k)): round(100 * float(v.mean()), 4) for k, v in per.items()},
                  "gap": {"|".join(map(str, k)): ci(v) for k, v in gap.items()},
                  "contrast": {k: ci(v) for k, v in contrasts.items()}}
        print(f"  {key:34s} " + " ".join(f"{k} {R[key]['contrast'][k][0]:+6.2f}" for k in contrasts) + f" | lost {len(lost)}/{nq}", flush=True)

    keys = list(R)
    big = [k for k in keys if R[k]["n_chunks"] > SMALL]

    def agg(ks, group, name):
        d = [R[k][group][name] for k in ks]
        up, dn = int(sum(x[1] > 0 for x in d)), int(sum(x[2] < 0 for x in d))
        m = mean([x[0] for x in d])
        return {"mean": m, "sig_up": up, "sig_down": dn, "pass": bool(m > 0 and up > dn)}

    S = {}
    for label, ks in (("all", keys), ("large", big)):
        S[label] = {"n_sets": len(ks),
                    "contrast": {c: agg(ks, "contrast", c) for c in R[keys[0]]["contrast"]},
                    "gap": {g: agg(ks, "gap", g) for g in R[keys[0]]["gap"]},
                    "level": {x: mean([R[k]["level"][x] for k in ks]) for x in R[keys[0]]["level"]},
                    "cand": {x: mean([R[k]["cand"][x] for k in ks]) for x in R[keys[0]]["cand"]}}
        lost = sum(R[k]["mechanism"]["n_lost"] for k in ks)
        S[label]["mechanism"] = {
            "frac_lost_mean": mean([R[k]["mechanism"]["frac_lost"] for k in ks]), "n_q": sum(R[k]["n_q"] for k in ks), "n_lost": lost,
            "n_gained": sum(R[k]["mechanism"]["n_gained"] for k in ks),
            "lost_bm25_has": sum(R[k]["mechanism"]["lost_bm25_has"] for k in ks),
            "lost_Hn2_has": sum(R[k]["mechanism"]["lost_Hn2_has"] for k in ks)}
        m = S[label]["mechanism"]
        w = [(R[k]["mechanism"]["n_lost"], R[k]["mechanism"]["all_bm25_has"] / R[k]["n_q"]) for k in ks]
        m["rescue_bm25_pct"] = round(100 * m["lost_bm25_has"] / max(1, lost), 4)
        m["base_bm25_pct"] = round(100 * sum(R[k]["mechanism"]["all_bm25_has"] for k in ks) / m["n_q"], 4)
        m["base_bm25_pct_matched"] = round(100 * sum(n * p for n, p in w) / max(1, lost), 4)  # ถ่วงตามจำนวนข้อ lost ของแต่ละชุด
    S["verdict"] = {"BM25": "สนับสนุน" if S["all"]["contrast"]["P1"]["pass"] else "ไม่สนับสนุน",
                    "reranker_chunk": "สนับสนุน" if S["all"]["contrast"]["P2"]["pass"] else "ไม่สนับสนุน",
                    "gap_returns": "กลับมา" if S["all"]["contrast"]["P3"]["pass"] else "ไม่กลับมา"}
    (RES / "dense_role.json").write_text(json.dumps({"per_set": R, "summary": S}, indent=1, ensure_ascii=False), encoding="utf-8")
    for label in ("all", "large"):
        s = S[label]
        print(f"\n== {label}: {s['n_sets']} ชุด")
        for c, x in s["contrast"].items():
            print(f"  {c}: {x}")
        for g, x in s["gap"].items():
            print(f"  g {g:22s} เฉลี่ย {x['mean']:+6.2f} | ดีขึ้น {x['sig_up']:2d} / แย่ลง {x['sig_down']:2d}")
        print("  level:", s["level"])
        print("  cand:", s["cand"])
        print("  mechanism:", s["mechanism"])
    print(f"\nผลตัดสิน: {S['verdict']}\nเขียน results/dense_role.json")


if __name__ == "__main__":
    {"count": count, "score": score, "eval": evaluate}[sys.argv[1]]()
