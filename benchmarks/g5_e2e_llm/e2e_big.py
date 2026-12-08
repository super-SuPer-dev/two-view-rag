"""งาน 8: ประเมินครบวงจรเพิ่ม — คำถามใหม่ที่ไม่ซ้ำกับ 60 ข้อเดิม [G5 e2e_rag], วัดอัตโนมัติเท่านั้น

เหมือน e2e_rag.py ทุกอย่าง (jina-v3 cache, top-5, qwen3.8-27b, temperature 0, ปิด reasoning, ตอบสั้นหรือ "ไม่ทราบ")
ต่างที่: สุ่มใหม่ชุดละ 120 คำถาม (seed 1) โดยตัด 60 ข้อเดิมออก; ส่ง ttl ให้ LM Studio ปล่อยโมเดลออกจาก GPU เองเมื่อว่าง
ตัววัด: gold ใน top-5, อัตราตอบไม่ทราบ, token F1 เทียบคำตอบอ้างอิง (covid-qa, NitiBench)
        football ไม่มีคำตอบอ้างอิง → "support F1" = token F1 ระหว่างคำตอบกับ chunk เฉลย (ตัวแทนหยาบของความถูก; ตอบไม่ทราบ = 0)
LLM ใช้เป็นผู้ตอบในการประเมินเท่านั้น

ใช้: python benchmarks/run_experiments.py script e2e_big   (แล้ว python benchmarks/run_experiments.py script e2e_big_score)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.g1_late_chunking import diag_late_qasper as dq  # noqa: E402
from benchmarks.g5_e2e_llm import e2e_rag as er  # noqa: E402
from benchmarks.g2_hl_pool_tvr import fusion_topn as ft  # noqa: E402

N_NEW, K = 120, 5
_orig_post = er.requests.post


def post_with_ttl(url, json=None, **kw):  # noqa: A002
    json = dict(json or {}); json["ttl"] = 600
    return _orig_post(url, json=json, **kw)


er.requests.post = post_with_ttl

if __name__ == "__main__":
    T0 = time.time()
    old = json.loads((dq.RES / "e2e_answers.json").read_text(encoding="utf-8"))
    out = {}
    for name in ["football", "covid-qa", "niti"]:
        d = torch.load(dq.RES / "emb_cache" / f"{name}_J3.pt")
        texts, qtexts = er.chunk_texts(name)
        labels = np.array(d["labels"])
        Q, En, E2 = d["Q"].to(dq.DEVICE), d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
        Sn, S2 = Q @ En.T, Q @ E2.T
        Sz = ft.zmax_sampled(Sn, S2, 1000)
        used = {r["q"] for r in old[name]}
        pool = [i for i in range(len(qtexts)) if qtexts[i] not in used]
        sel = sorted(np.random.default_rng(1).choice(pool, min(N_NEW, len(pool)), replace=False).tolist())
        lang = "th" if name == "niti" else "en"
        rows, t0 = [], time.time()
        for qi in sel:
            gold = set(d["gold"][qi])
            r = {"q": qtexts[qi], "gold_chunks": [texts[i] for i, l in enumerate(labels) if l in gold][:2]}
            for meth, S in (("naive", Sn), ("N2", S2), ("z-max", Sz)):
                top = S[qi].topk(K).indices.cpu().tolist()
                ctx = [texts[i] for i in top]
                r[meth] = {"gold_in_top5": bool(set(labels[top].tolist()) & gold), "answer": er.ask(lang, qtexts[qi], ctx)}
            rows.append(r)
            if len(rows) % 20 == 0:
                print(f"  {name}: {len(rows)}/{len(sel)} [{time.time() - t0:.0f}s]", flush=True)
        out[name] = rows
        (dq.RES / "e2e_big_answers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {name:9s} {len(sel)} คำถาม [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")
