"""[นอกแผน] O15 ขั้น 3: ส่ง top-5 ของแต่ละ pipeline ให้ LLM ตอบ (ชุดละ 120 คำถามเดียวกับ [G5 e2e_big]: football, covid-qa, NitiBench)

ผู้ตอบ / prompt เหมือน [G5 e2e_rag, e2e_big] ทุกอย่าง (qwen3.8-27b, temperature 0, ปิด reasoning, ตอบสั้นหรือ "ไม่ทราบ"; ส่ง ttl ให้ LM Studio ปล่อย GPU)
context ที่ส่งให้ LLM = ข้อความ chunk อย่างเดียวทุกแบบ (หัวเอกสารใช้แค่ใน reranker ของแบบ ctxR) — ต่างกันแค่ chunk ไหนถูกเลือก
แบบ: D-naive / D-z (เท่ากับ [G5 e2e_big] — ใช้คำตอบเดิมเป็น cache), STD, STD+ours, STD+ctxR, STD+ours+ctxR, STD+zR, STD+ours+zR
ให้คะแนนด้วย std_pipeline_score.py

ใช้: python benchmarks/run_experiments.py script std_pipeline_e2e
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.g1_late_chunking import diag_late_qasper as dq  # noqa: E402
from benchmarks.g5_e2e_llm import e2e_big  # noqa: E402,F401  (ติด ttl ให้ requests.post)
from benchmarks.g5_e2e_llm import e2e_rag as er  # noqa: E402
import torch  # noqa: E402

CONFIGS = ["D-naive", "D-z", "STD", "STD+ours", "STD+ctxR", "STD+ours+ctxR", "STD+zR", "STD+ours+zR"]
NAME = {"football": "football", "covid-qa": "covid-qa", "NitiBench": "niti"}
# รอบสอง [G3 std_pipeline รอบ 2] (python benchmarks/run_experiments.py script std_pipeline_e2e 2): ส่งเฉพาะแบบ ±32 หลักสองแบบ; แบบเดิมคัดลอกคำตอบรอบแรก (top-5 ของแบบเดิมเปลี่ยนแค่ 3 จาก 2,880 ลำดับ)
ROUND2 = len(sys.argv) > 1 and sys.argv[1] == "2"
NEW = ["STD+ours+zN2R", "STD+ours+zR3"]


def main_round2():
    T0 = time.time()
    TOP = json.loads((dq.RES / "std_pipeline2_top5.json").read_text(encoding="utf-8"))
    prev = json.loads((dq.RES / "std_pipeline_answers.json").read_text(encoding="utf-8"))
    TOP1 = json.loads((dq.RES / "std_pipeline_top5.json").read_text(encoding="utf-8"))
    out_f = dq.RES / "std_pipeline2_answers.json"
    out = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    for disp, name in NAME.items():
        if name in out:
            continue
        lang = "th" if name == "niti" else "en"
        texts, qtexts = er.chunk_texts(name)
        labels = torch.load(dq.RES / "emb_cache" / f"{name}_J3.pt")["labels"]
        d = torch.load(dq.RES / "emb_cache" / f"{name}_J3.pt")
        rows, t0, calls = [], time.time(), 0
        P = {r["q"]: r for r in prev[name]}
        for qi_s in sorted(TOP[disp]["STD"], key=int):
            q = qtexts[int(qi_s)]; gold = set(d["gold"][int(qi_s)])
            r = dict(P[q])
            for cfg in CONFIGS:  # คำตอบรอบแรกเป็น cache ตาม context
                er._cache[(lang, q, tuple(texts[i] for i in TOP1[disp][cfg][qi_s]))] = P[q][cfg]["answer"]
            for cfg in NEW:
                top = TOP[disp][cfg][qi_s]
                n0 = len(er._cache)
                r[cfg] = {"gold_in_top5": bool({labels[i] for i in top} & gold), "answer": er.ask(lang, q, [texts[i] for i in top])}
                calls += len(er._cache) > n0
            rows.append(r)
            if len(rows) % 20 == 0:
                print(f"  {disp}: {len(rows)}/{len(TOP[disp]['STD'])} (เรียก LLM ใหม่ {calls}) [{time.time() - t0:.0f}s]", flush=True)
        out[name] = rows
        out_f.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {disp:10s} {len(rows)} คำถาม, เรียก LLM ใหม่ {calls} ครั้ง [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


def main():
    if ROUND2:
        return main_round2()
    T0 = time.time()
    TOP = json.loads((dq.RES / "std_pipeline_top5.json").read_text(encoding="utf-8"))
    old = json.loads((dq.RES / "e2e_big_answers.json").read_text(encoding="utf-8"))
    out_f = dq.RES / "std_pipeline_answers.json"
    out = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    for disp, name in NAME.items():
        if name in out:
            continue
        lang = "th" if name == "niti" else "en"
        texts, qtexts = er.chunk_texts(name)
        d = torch.load(dq.RES / "emb_cache" / f"{name}_J3.pt")
        labels = d["labels"]
        tops = TOP[disp]
        prev = {r["q"]: r for r in old[name]}
        rows, t0, calls = [], time.time(), 0
        for qi_s in sorted(tops["STD"], key=int):
            qi = int(qi_s); q = qtexts[qi]; gold = set(d["gold"][qi])
            # ใช้คำตอบของ [G5 e2e_big] เป็น cache (retrieval แบบ dense เหมือนกันทุกประการ)
            for cfg, om in (("D-naive", "naive"), ("D-z", "z-max")):
                ctx = [texts[i] for i in tops[cfg][qi_s]]
                er._cache[(lang, q, tuple(ctx))] = prev[q][om]["answer"]
            r = {"q": q, "gold_chunks": [texts[i] for i, l in enumerate(labels) if l in gold][:2]}
            for cfg in CONFIGS:
                top = tops[cfg][qi_s]
                ctx = [texts[i] for i in top]
                n0 = len(er._cache)
                r[cfg] = {"gold_in_top5": bool({labels[i] for i in top} & gold), "answer": er.ask(lang, q, ctx)}
                calls += len(er._cache) > n0
            rows.append(r)
            if len(rows) % 20 == 0:
                print(f"  {disp}: {len(rows)}/{len(tops['STD'])} (เรียก LLM ใหม่ {calls}) [{time.time() - t0:.0f}s]", flush=True)
        out[name] = rows
        out_f.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {disp:10s} {len(rows)} คำถาม, เรียก LLM ใหม่ {calls} ครั้ง [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
