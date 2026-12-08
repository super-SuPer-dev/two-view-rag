"""ประเมินแบบครบวงจร (end-to-end RAG): retrieval ต่างกัน → คำตอบของ LLM ต่างกันไหม

retrieval: jina-v3 จาก results/emb_cache/ (naive / N2 / z-max ตัวอย่างสุ่ม 1,000) → top-5 chunk
generation: qwen3.8-27b ผ่าน LM Studio (localhost:1234), temperature 0, ปิด reasoning, ตอบสั้นจาก context เท่านั้น
ชุด: ConTEB football (chunk ขาดบริบท), ConTEB covid-qa, NitiBench (chunk ครบในตัว) สุ่มชุดละ 60 คำถาม (seed 0)
ถ้า top-5 ของสองวิธีเหมือนกัน (เรียงตามอันดับ) จะใช้คำตอบเดียวกัน
ผลดิบเก็บที่ results/e2e_answers.json สำหรับให้คะแนน (e2e_score.py) และตรวจด้วยคน

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_rag.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/04_e2e/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_topn as ft  # noqa: E402

N_Q, K = 60, 5
URL, MODEL = "http://localhost:1234/v1/chat/completions", "qwen3.8-27b"
SYS = {"en": "Answer the question using only the provided context. Answer in one or two short sentences. "
             "If the context does not contain the answer, reply exactly: unknown",
       "th": "ตอบคำถามโดยใช้เฉพาะข้อมูลใน context ที่ให้มาเท่านั้น ตอบเป็นภาษาไทยสั้นๆ 1-2 ประโยค "
             "ถ้า context ไม่มีคำตอบ ให้ตอบว่า ไม่ทราบ"}
_cache: dict = {}


def ask(lang, question, contexts):
    key = (lang, question, tuple(contexts))
    if key in _cache:
        return _cache[key]
    ctx = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    body = {"model": MODEL, "temperature": 0, "max_tokens": 160, "reasoning_effort": "none",
            "messages": [{"role": "system", "content": SYS[lang]},
                         {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]}
    for _ in range(3):
        try:
            ans = requests.post(URL, json=body, timeout=600).json()["choices"][0]["message"]["content"].strip()
            break
        except Exception as e:  # noqa: BLE001
            ans = f"[error {e}]"; time.sleep(2)
    _cache[key] = ans
    return ans


def chunk_texts(name):
    if name == "niti":
        N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
        return [s["text"] for law in N["laws"] for s in law["sections"]], [q["q"] for q in N["questions"]]
    docs, qs = ce.build(name)
    return [t for d in docs for t in [d["text"][a:b] for a, b in d["spans"]]], [q["query"] for q in qs]


if __name__ == "__main__":
    T0 = time.time()
    out = {}
    for name in ["football", "covid-qa", "niti"]:
        d = torch.load(dq.RES / "emb_cache" / f"{name}_J3.pt")
        texts, qtexts = chunk_texts(name)
        labels = np.array(d["labels"])
        assert len(texts) == len(labels) and len(qtexts) == len(d["gold"])
        Q, En, E2 = d["Q"].to(dq.DEVICE), d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
        Sn, S2 = Q @ En.T, Q @ E2.T
        Sz = ft.zmax_sampled(Sn, S2, 1000)
        sel = sorted(np.random.default_rng(0).choice(len(qtexts), N_Q, replace=False).tolist())
        lang = "th" if name == "niti" else "en"
        rows = []
        t0 = time.time()
        for qi in sel:
            gold = set(d["gold"][qi]) if name == "niti" else set(d["gold"][qi])
            gold_text = [texts[i] for i, l in enumerate(labels) if l in gold][:2]
            r = {"q": qtexts[qi], "gold_chunks": gold_text}
            for meth, S in (("naive", Sn), ("N2", S2), ("z-max", Sz)):
                top = S[qi].topk(K).indices.cpu().tolist()
                ctx = [texts[i] for i in top]
                r[meth] = {"gold_in_top5": bool(set(labels[top].tolist()) & gold), "contexts": ctx,
                           "answer": ask(lang, qtexts[qi], ctx)}
            rows.append(r)
        out[name] = rows
        n_calls = len({k for k in _cache if k[1] in {r['q'] for r in rows}})
        print(f"  {name:9s} {N_Q} คำถาม, เรียก LLM {n_calls} ครั้ง  [{time.time() - t0:.0f}s]", flush=True)
        (dq.RES / "e2e_answers.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
