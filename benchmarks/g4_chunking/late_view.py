"""[ปิดช่องโหว่ 2026-12] มุมมองที่สองควรเป็น N2 หรือ late chunking: เทียบ z(n, N2) กับ z(n, late) — ล็อกก่อนรัน

ทำไม: วิธีหลักเก็บ embedding สองมุมมอง (naive และ N2) แล้วรวมด้วย z-max; คำถามที่กรรมการจะถามคือ "ทำไมไม่ใช้ late chunking
  (อ่านทั้งเอกสาร) เป็นมุมมองที่สอง" — [G4 chunk_robust] วัด late เดี่ยว ๆ แต่ไม่เคยรวม late กับ naive
ข้อมูล / โมเดล / การตัด = ของ [G4 chunk_robust] การตัด orig: 6 ชุด (ConTEB insurance, football, geography, covid-qa, narrative-qa
  + NitiBench), jina-embeddings-v3, late = late_pool ของ [G1 diag_late_qasper] (เอกสารยาวใช้หน้าต่างเลื่อนตามเดิม)

---- ล็อกก่อนรัน (commit ก่อนรัน run) ----
แบบที่วัด: naive, late, N2, z(n, late), z(n, N2), z(n, N2, late)   (z = threeway.zmax_k: สุ่ม 1,000 ตัวหา z-score + union top-100)
ตัววัดหลัก: nDCG@10 ×100 ต่อคำถาม (NitiBench ใช้ MRR ตามผลเดิม); ตัววัดรอง: coverage ที่ budget B ของ chunk_robust
สมมติฐาน (δ = 1.0 จุด):
  H1 (หลัก)  z(n, N2) ดีกว่า z(n, late): ส่วนต่างเฉลี่ย 6 ชุด > 0 และขอบล่าง 95% CI > 0
  H2         z(n, N2) ดีกว่า z(n, late) บนชุดขาดบริบท (football, geography, insurance): ส่วนต่างเฉลี่ย 3 ชุด ขอบล่าง CI > 0
  H3         เพิ่ม late เป็นมุมมองที่สามไม่คุ้ม: z(n, N2, late) − z(n, N2) ขอบบน 95% CI < +δ
  CI ของค่าเฉลี่ยหลายชุด: bootstrap 1,000 รอบ (seed 0) สุ่มคำถามใหม่ภายในทุกชุดแล้วเฉลี่ยค่าเฉลี่ยรายชุด; CI รายชุด: paired bootstrap
ผลตัดสิน:
  H1 ผ่าน และ H3 ผ่าน → "N2 เป็นมุมมองที่สองที่ดีกว่า late และเพิ่ม late ไม่คุ้ม"
  H1 ผ่าน และ H3 ไม่ผ่าน → "N2 ดีกว่า late แต่ late ยังเติมได้อีก (ควรพิจารณาสามมุมมอง)"
  H1 ไม่ผ่าน → "late เป็นมุมมองที่สองได้ไม่แพ้ N2"
คาดไว้ก่อนรัน: H1 ผ่าน (late เดี่ยวบนชุดขาดบริบทได้ coverage 63 เทียบ N2 92), H2 ผ่าน, H3 ผ่าน
ข้อจำกัดที่รู้ก่อนรัน: 6 ชุดนี้ใช้พัฒนา N2 (ได้เปรียบ N2); โมเดลเดียว; late ของเอกสารที่ยาวเกินหน้าต่างใช้หน้าต่างเลื่อน
ตรวจ: coverage B ของ naive / late / N2 ต้องต่างจาก chunk_robust_<ชุด>.json (orig) ไม่เกิน 0.5 จุด
-------------------------------------------------

ใช้:
  python benchmarks/run_experiments.py script late_view run     (env jina, GPU → results/late_view_<ชุด>.json ต่อคำถาม; ทำต่อจากที่ค้างได้)
  python benchmarks/run_experiments.py script late_view eval    (CPU → results/late_view.json)
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import RESULTS_DIR  # noqa: E402
from benchmarks.g4_chunking import chunk_robust as cr  # noqa: E402

RES = RESULTS_DIR
VIEWS = {"naive": ["naive"], "late": ["late"], "N2": ["N2"],
         "z(n,late)": ["naive", "late"], "z(n,N2)": ["naive", "N2"], "z(n,N2,late)": ["naive", "N2", "late"]}
DELTA = 1.0
PAIRS = {"H1": ("z(n,N2)", "z(n,late)"), "H3": ("z(n,N2,late)", "z(n,N2)")}
SECONDARY = [("z(n,late)", "naive"), ("z(n,N2)", "naive"), ("late", "naive"), ("N2", "late")]


def per_query_rank(top, ids, gold, kind):
    out = []
    for r, g in zip(top, gold):
        g = set(g)
        if kind == "mrr":
            out.append(next((1 / (i + 1) for i, x in enumerate(r) if ids[x] in g), 0.0))
        else:
            out.append(sum(1 / math.log2(i + 2) for i, x in enumerate(r) if ids[x] in g) / sum(1 / math.log2(i + 2) for i in range(min(10, len(g)))))
    return out


def run():
    import torch
    from benchmarks.g1_late_chunking import diag_late_qasper as dq
    from benchmarks.g2_hl_pool_tvr import head_local as hl
    from benchmarks.g2_hl_pool_tvr import threeway as tw
    emb = hl.load("J3")
    T0 = time.time()
    for name in cr.SETS:
        out_f = RES / f"late_view_{name}.json"
        if out_f.exists():
            continue
        t0 = time.time()
        texts, orig, ids, qtexts, gold, thai, kind = cr.load_set(name)
        D = cr.docs_of(texts, emb.tok, thai)
        ev = cr.evidence(orig, ids, gold)
        B = 5 * float(np.mean([b - a for s in orig for a, b in s]))
        flat = [(i, a, b) for i, s in enumerate(orig) for a, b in s]
        Q = emb.encode(qtexts, task="query").to(dq.DEVICE)
        tok_ids, tsp = hl.tok_spans(emb, texts, orig)
        V = {"naive": emb.encode([D[i].text[a:b] for i, a, b in flat], task="passage"),
             "late": torch.from_numpy(np.concatenate(dq.late_pool(emb, texts, orig))).float(),
             "N2": hl.head_local(emb, tok_ids, tsp, cr.HEAD, cr.MARGIN)}
        S = {m: Q @ v.to(dq.DEVICE).float().T for m, v in V.items()}
        R = {"kind": kind, "n_q": len(qtexts), "n_chunks": len(flat), "rank": {}, "cov": {}}
        keep = [i for i, e in enumerate(ev) if e]
        for m, vs in VIEWS.items():
            M = S[vs[0]] if len(vs) == 1 else tw.zmax_k([S[v] for v in vs])
            top = M.topk(min(cr.TOPK, len(flat)), dim=1).indices.cpu().numpy()
            R["rank"][m] = per_query_rank(top[:, :10], ids, gold, kind)
            R["cov"][m] = [cr.coverage([flat[j] for j in top[i]], ev[i], max(1, int(round(B)))) for i in keep]
        out_f.write_text(json.dumps(R), encoding="utf-8")
        del V, S, Q
        torch.cuda.empty_cache()
        print(f"  {name:12s} " + " ".join(f"{m} {100 * np.mean(R['rank'][m]):5.1f}" for m in VIEWS)
              + f" [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)


def macro(diffs, rng, n=1000):
    boots = np.mean([d[rng.integers(0, len(d), (n, len(d)))].mean(1) for d in diffs], axis=0)
    return [round(100 * float(np.mean([d.mean() for d in diffs])), 2)] + [round(100 * float(x), 2) for x in np.percentile(boots, [2.5, 97.5])]


def evaluate():
    rng = np.random.default_rng(0)
    P = {s: json.loads((RES / f"late_view_{s}.json").read_text(encoding="utf-8")) for s in cr.SETS}
    A = {s: {m: np.array(P[s]["rank"][m]) for m in VIEWS} for s in cr.SETS}
    C = {s: {m: np.array(P[s]["cov"][m]) for m in VIEWS} for s in cr.SETS}
    R = {"per_set": {}, "summary": {}, "delta": DELTA}
    for s in cr.SETS:
        row = R["per_set"][s] = {"metric": "MRR@10" if P[s]["kind"] == "mrr" else "nDCG@10", "n_q": P[s]["n_q"],
                                 "score": {m: round(100 * float(A[s][m].mean()), 2) for m in VIEWS},
                                 "coverage_B": {m: round(100 * float(C[s][m].mean()), 2) for m in VIEWS}}
        for a, b in list(PAIRS.values()) + SECONDARY:
            d = A[s][a] - A[s][b]
            lo, hi = np.percentile(d[rng.integers(0, len(d), (1000, len(d)))].mean(1), [2.5, 97.5])
            row[f"{a} − {b}"] = [round(100 * float(d.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]
    S = R["summary"]
    S["level"] = {m: round(float(np.mean([R["per_set"][s]["score"][m] for s in cr.SETS])), 2) for m in VIEWS}
    S["level_missing"] = {m: round(float(np.mean([R["per_set"][s]["score"][m] for s in cr.MISSING])), 2) for m in VIEWS}
    S["coverage_B"] = {m: round(float(np.mean([R["per_set"][s]["coverage_B"][m] for s in cr.SETS])), 2) for m in VIEWS}
    for a, b in list(PAIRS.values()) + SECONDARY:
        S[f"{a} − {b}"] = {"all": macro([A[s][a] - A[s][b] for s in cr.SETS], rng),
                           "missing": macro([A[s][a] - A[s][b] for s in cr.MISSING], rng),
                           "sig_up": sum(R["per_set"][s][f"{a} − {b}"][1] > 0 for s in cr.SETS),
                           "sig_down": sum(R["per_set"][s][f"{a} − {b}"][2] < 0 for s in cr.SETS)}
    h1, h3 = S["z(n,N2) − z(n,late)"], S["z(n,N2,late) − z(n,N2)"]
    S["H1"] = bool(h1["all"][0] > 0 and h1["all"][1] > 0)
    S["H2"] = bool(h1["missing"][1] > 0)
    S["H3"] = bool(h3["all"][2] < DELTA)
    R["verdict"] = ("late เป็นมุมมองที่สองได้ไม่แพ้ N2" if not S["H1"] else
                    "N2 เป็นมุมมองที่สองที่ดีกว่า late และเพิ่ม late ไม่คุ้ม" if S["H3"] else
                    "N2 ดีกว่า late แต่ late ยังเติมได้อีก (ควรพิจารณาสามมุมมอง)")
    diffs = {}
    for s in cr.SETS:
        old = json.loads((RES / f"chunk_robust_{s}.json").read_text(encoding="utf-8"))["configs"]["orig"]["methods"]
        for m in ("naive", "late", "N2"):
            diffs[f"{s}/{m}"] = round(R["per_set"][s]["coverage_B"][m] - old[m]["B"], 3)
    R["check_vs_chunk_robust"] = {"max_abs": max(abs(v) for v in diffs.values()), "per": diffs}
    (RES / "late_view.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{'ชุด':14s}" + "".join(f"{m:>14s}" for m in VIEWS))
    for s in cr.SETS:
        print(f"{s:14s}" + "".join(f"{R['per_set'][s]['score'][m]:14.1f}" for m in VIEWS))
    print(f"{'เฉลี่ย 6 ชุด':14s}" + "".join(f"{S['level'][m]:14.1f}" for m in VIEWS))
    print(f"{'ชุดขาดบริบท':14s}" + "".join(f"{S['level_missing'][m]:14.1f}" for m in VIEWS))
    for a, b in list(PAIRS.values()) + SECONDARY:
        x = S[f"{a} − {b}"]
        print(f"  {a} − {b}: ทุกชุด {x['all']} | ขาดบริบท {x['missing']} | ดีขึ้น {x['sig_up']} / แย่ลง {x['sig_down']}")
    print(f"  H1 {S['H1']}, H2 {S['H2']}, H3 {S['H3']} → {R['verdict']} | ตรวจ max |Δcoverage| {R['check_vs_chunk_robust']['max_abs']}")


if __name__ == "__main__":
    {"run": run, "eval": evaluate}[sys.argv[1]]()
