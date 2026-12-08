"""[นอกแผน] TODO #28 ต่อ: จับเวลา "โหมดเบา" จริง (BM25 + dense z(naive, N2) → rerank chunk เปล่า → LLM)

ทำไม: [R58] ไม่ได้วัดแบบนี้; proposal ใช้ค่าประมาณจากการแทนเวลาขั้น dense ผู้ใช้ขอให้วัดจริงก่อนนำไปแสดง

---- ล็อกก่อนรัน (commit ก่อนจับเวลา) ----
วิธีวัด = ของ [R58] ทุกอย่าง (ใช้โค้ดเดียวกันจาก latency_bench.py; เครื่องเดียวกัน ทีละคำถาม 22 ชุด ชุดละ ≤ 40 ข้อ, warm-up 3, สุ่มลำดับ, 2 รอบ,
  reranker bge และ gte ที่ 512 token) ต่างกันแค่ชุดของแบบที่วัดในรอบเดียวกัน:
  STD      = BM25 + dense naive → RRF → rerank chunk
  z-1view  = BM25 + dense z(naive, N2) → RRF → rerank chunk          ← โหมดเบา
  z-2view  = BM25 + dense z(naive, N2) → RRF → rerank zsum           ← โหมดเต็ม (วัดซ้ำเพื่อเทียบกับ [R58])
LLM (reranker bge, top-5 รอบ 1, qwen3.8-27b ผ่าน 127.0.0.1, ตั้งค่าเดิม): football / covid-qa / NitiBench / insurance ชุดละ 30 ข้อ
  สองแบบ: STD และ z-1view ส่ง chunk เปล่า (240 คำขอ สุ่มลำดับรวม)
คาดและเกณฑ์:
  L1  ก่อนถึง LLM: |มัธยฐานของ (z-1view − STD) รายคำถาม| < 5 ms ทั้งสอง reranker = "เวลาค้นแทบเท่าเดิม" (ขอบเดียวกับ P2 ของ [R58])
  C   ครบวงจร (bge): มัธยฐานของ (z-1view − STD) รายคำถาม / มัธยฐานเวลา STD < 10%  (เกณฑ์เดียวกับ [R58])
  คาดว่าผ่านทั้งสองข้อ
รายงานประกอบ: p50 / p95 ต่อขั้น, เวลาถึง token แรก, จำนวน token, p50 ของ STD / z-2view เทียบ [R58]
ตรวจ: ผู้สมัคร dense และคะแนน reranker ตรงกับ cache เดิม, top-5 ตรงกับที่คำนวณจากคะแนนที่เก็บไว้
-----------------------------------------

ใช้ (จาก std_rag_bench/):
  ../paper_repro/.venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py encode   (GPU)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py retrieve                (GPU; ไม่ให้ LM Studio โหลดโมเดลค้างไว้)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py llm                     (LM Studio server เปิดอยู่)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_light.py eval                    (CPU → results/latency_light.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import sys

import numpy as np

import latency_bench as lb

LIGHT, STD, FULL = "z-1view", "STD", "z-2view"
lb.CFG = {STD: ("naive", ("c",)), LIGHT: ("z", ("c",)), FULL: ("z", ("c", "n2"))}
lb.LLM_VARIANTS = ((STD, "chunk"), (LIGHT, "chunk"))
_dump, _load = lb.dump, lb.load
_ren = lambda n: n.replace("latency_bench", "latency_light")  # noqa: E731  ไฟล์ผลแยกจาก R58 ทั้งหมด
lb.dump = lambda name, obj: _dump(_ren(name), obj)
lb.load = lambda name: _load(_ren(name))


def check_top5():
    """top-5 ที่ได้ตอนจับเวลา (bge, รอบ 1) ตรงกับที่คำนวณจากผู้สมัครและคะแนนที่เก็บไว้ของ [R49, R53] ไหม"""
    from rerank_confirm import candidates
    from stage_diag import kind, lg, z
    from std_pipeline import RERANK_N
    top5 = lb.load("latency_bench_top5.json")
    hit: dict = {c: [] for c in lb.CFG}
    for f in lb.files():
        obj = pickle.loads(f.read_bytes())
        key, tag = f"{obj['grp']}|{obj['name']}", f.stem[len("stdpipe_"):]
        H = candidates(obj)
        rr = pickle.loads((lb.CACHE / f"{lb.CACHE_PRE['bge']}{tag}.pkl").read_bytes())
        for cfg, (dk, kinds) in lb.CFG.items():
            for qi, row in top5[key].items():
                q = int(qi)
                cand = H["H-naive" if dk == "naive" else "H-z"][q][:RERANK_N]
                S = [lg([rr[(q, c, kind(obj, k, c))] for c in cand]) for k in kinds]
                final = S[0] if len(S) == 1 else np.sum([z(x) for x in S], axis=0)
                old = [int(cand[j]) for j in np.argsort(-final, kind="stable")[:5]]
                hit[cfg].append(old == row[cfg])
    return {c: {"n": len(v), "exact_pct": round(100 * float(np.mean(v)), 2)} for c, v in hit.items()}


def evaluate():
    enc = {p: lb.load(f"latency_bench_encode_p{p}.json") for p in lb.PASSES}
    raw = {p: lb.load(f"latency_bench_raw_p{p}.json") for p in lb.PASSES}
    recs = []
    for p in lb.PASSES:
        for x in raw[p]["records"]:
            e = enc[p]["ms"][x["set"]][str(x["qi"])]
            recs.append(x | {"pass": p, "encode": e, "total": e + sum(x[s] for s in lb.STAGES)})
    R = {"n_sets": len({x["set"] for x in recs}), "n_queries": len({(x["set"], x["qi"]) for x in recs}), "check": raw[1]["check"],
         "encode_cos_min": min(enc[p]["cos_min_vs_cache"] for p in lb.PASSES), "retrieval": {}, "llm": {}, "e2e": {}}
    perq = {}
    for rr in lb.RERANKERS:
        R["retrieval"][rr] = {}
        for cfg in lb.CFG:
            sub = [x for x in recs if x["rr"] == rr and x["cfg"] == cfg]
            row = {s: lb.stats([x[s] for x in sub]) for s in ("encode", *lb.STAGES, "total")}
            row["pairs_mean"] = round(float(np.mean([x["pairs"] for x in sub])), 1)
            row["p50_by_pass"] = {str(p): round(float(np.median([x["total"] for x in sub if x["pass"] == p])), 2) for p in lb.PASSES}
            acc: dict = {}
            for x in sub:
                acc.setdefault((x["set"], x["qi"]), []).append(x["total"])
            perq[(rr, cfg)] = {k: float(np.mean(v)) for k, v in acc.items()}
            R["retrieval"][rr][cfg] = row
        for cfg in (LIGHT, FULL):
            R["retrieval"][rr][f"{cfg} − STD"] = lb.paired(perq[(rr, cfg)], perq[(rr, STD)])
    L = lb.load("latency_bench_llm.json")
    e2e = {}
    for cfg, ctx in lb.LLM_VARIANTS:
        sub = [x for x in L if x["cfg"] == cfg and x["ctx"] == ctx]
        R["llm"][cfg] = {"total": lb.stats([x["total"] for x in sub]), "prompt_tokens_p50": float(np.median([x["prompt_tokens"] for x in sub])),
                         "completion_tokens_p50": float(np.median([x["completion_tokens"] for x in sub])),
                         "empty": sum(not x["answer"] for x in sub), "reasoning_chars": sum(x["reasoning_chars"] for x in sub)}
        e2e[cfg] = {(x["set"], x["qi"]): perq[("bge", cfg)][(x["set"], x["qi"])] + x["total"] for x in sub}
        first = [perq[("bge", cfg)][(x["set"], x["qi"])] + x["ttft"] for x in sub if x["ttft"] is not None]
        R["e2e"][cfg] = {"total": lb.stats(list(e2e[cfg].values())), "first_token": lb.stats(first)}
    d = lb.paired(e2e[LIGHT], e2e[STD])
    d["pct_of_std"] = round(100 * d["median"] / float(np.median(list(e2e[STD].values()))), 2)
    R["e2e"][f"{LIGHT} − STD"] = d
    old = json.loads((lb.RES / "latency_bench.json").read_text(encoding="utf-8"))["retrieval"]
    R["vs_R58"] = {rr: {c: {"now_p50": R["retrieval"][rr][c]["total"]["p50"], "R58_p50": old[rr][c]["total"]["p50"],
                            "ratio": round(R["retrieval"][rr][c]["total"]["p50"] / old[rr][c]["total"]["p50"], 3)} for c in (STD, FULL)}
                   for rr in lb.RERANKERS}
    R["check_top5"] = check_top5()
    med = {rr: R["retrieval"][rr][f"{LIGHT} − STD"]["median"] for rr in lb.RERANKERS}
    R["verdict"] = {"L1": {"median_ms": med, "pass": all(abs(v) < 5 for v in med.values())},
                    "C": {"pct": d["pct_of_std"], "pass": d["pct_of_std"] < 10}}
    (lb.RES / "latency_light.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for rr in lb.RERANKERS:
        print(f"== {rr} (ms, p50 / p95)")
        for cfg in lb.CFG:
            r = R["retrieval"][rr][cfg]
            print(f"  {cfg:9s} " + " ".join(f"{s} {r[s]['p50']:.2f}" for s in ("encode", *lb.STAGES))
                  + f" | รวม {r['total']['p50']:.1f} / {r['total']['p95']:.1f} | คู่เฉลี่ย {r['pairs_mean']} | รอบ {r['p50_by_pass']}")
        for cfg in (LIGHT, FULL):
            print(f"  {cfg} − STD: " + json.dumps(R["retrieval"][rr][f"{cfg} − STD"], ensure_ascii=False))
    print("== LLM", json.dumps(R["llm"], ensure_ascii=False))
    print("== ครบวงจร", json.dumps(R["e2e"], ensure_ascii=False))
    print("== เทียบ R58", json.dumps(R["vs_R58"], ensure_ascii=False))
    print("== ตรวจ", json.dumps(R["check"]), "top5", json.dumps(R["check_top5"]), "encode cos min", R["encode_cos_min"])
    print("== ผลตัดสิน", json.dumps(R["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    {"encode": lb.encode, "retrieve": lb.retrieve, "llm": lb.llm, "eval": evaluate}[sys.argv[1]]()
