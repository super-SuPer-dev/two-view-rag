"""[นอกแผน] TODO #30: คุมการตัด chunk — ที่ N2 ชนะ naive บน football มาจาก chunk หัวข้อ / ว่าง ที่ถูกตัดแยกไว้หรือเปล่า

ทำไม: ดูรูป [R59] แล้วพบว่า chunk ของ football จำนวนมากเป็นหัวข้อสั้นๆ ("Porto (2):") หรือว่าง; จากข้อมูลล้วน (ยังไม่คำนวณผลค้น):
  football หัวข้อ / ว่าง 2,243 / 6,259 chunk (35.8%) และคำถาม 258 / 2,682 ข้อมีเฉลยอยู่ใน chunk แบบนั้น; geography 2.2%; ชุด ConTEB อื่น ≤ 0.1%
  ถ้า naive แพ้เพราะ chunk เหล่านี้ การรวมหัวข้อกับเนื้อหา (ไม่ใช้บริบทตอน encode) น่าจะพอแก้ได้

---- ล็อกก่อนรัน (commit ก่อน encode) ----
การตัด 3 แบบ (ใช้กับทั้ง naive และ N2; รวมภายในเอกสารเดียวกันเท่านั้น):
  orig = ของชุดข้อมูล
  R1   = "หัวข้อ" คือ chunk ที่ strip แล้วว่าง หรือ ลงท้าย ':' และยาว ≤ 80 ตัวอักษร → ต่อไปข้างหน้ารวมกับ chunk เนื้อหาถัดไป
         (หัวข้อซ้อนกันรวมทั้งหมด; หัวข้อค้างท้ายเอกสารรวมกับ chunk ก่อนหน้า)            ← แบบหลัก
  R2   = R1 + chunk ที่สั้นกว่า 40 ตัวอักษรทุกแบบ                                          ← ตรวจความไว
เฉลย: chunk ที่รวมแล้วรับ chunk id ของทุกชิ้นที่ประกอบ; ถูกถ้ามี id ใดตรงเฉลย; IDCG = จำนวน chunk (หลังรวม) ที่มีเฉลย
ชุด / โมเดล: ConTEB football × jina-v3 (ตัวตัดสิน), jina-v2-small, mE5-base; geography × 3 โมเดลเดียวกัน (รายงานประกอบ)
N2 = หัว H + ±32 เฉลี่ยเฉพาะ chunk (H = 128 สำหรับ J3, 64 อื่นๆ; mE5 จำกัด 512 token) = ค่าเดิมของงาน; nDCG@10 ค้นทั้งคลัง
ตรวจ: orig ที่ encode ใหม่ต้องได้ nDCG@10 ต่างจากผลเดิม (fusion.json / fusion2.json) ไม่เกิน 0.5 จุด
เกณฑ์ตัดสิน (football × J3, R1):
  closed = (naive_R1 − naive_orig) / (N2_orig − naive_orig)
    closed < 1/3  → "ประโยชน์ของ N2 ไม่ได้มาจาก chunk หัวข้อเป็นหลัก"
    closed > 2/3  → "ประโยชน์ส่วนใหญ่มาจากการตัด chunk"
    ระหว่างนั้น    → "มาจากทั้งสองส่วน"
  และรายงานว่า N2_R1 − naive_R1 > 0 อย่างมีนัยสำคัญหรือไม่ (paired bootstrap 95% ต่อคำถาม)
คาดไว้ก่อนรัน: closed < 1/3 และ N2_R1 ยังชนะ naive_R1 (เพราะ chunk ยังไม่มีชื่อนักเตะซึ่งอยู่ต้นเอกสาร)
ข้อจำกัดที่รู้ก่อนรัน: รวมแล้วคลังเล็กลง ผู้แข่งน้อยลง (กระทบทั้งสองวิธี); กฎหัวข้อออกแบบจากการดูข้อมูลชุดนี้
-----------------------------------------

ใช้ (จาก std_rag_bench/): ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/heading_merge.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import functools
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402

lc.MODELS["ME5"] = dict(name="intfloat/multilingual-e5-base", q_instr="query: ", d_instr="passage: ")
lc.TOKEN_BUDGET["ME5"] = 65536
SETS = ("football", "geography")
MODELS = (("J3", 128, 8192), ("J2s", 64, 8192), ("ME5", 64, 512))
RULES = ("orig", "R1", "R2")
MARGIN = 32
RNG = np.random.default_rng(0)


def is_head(c, rule):
    c = c.strip()
    h = c == "" or (c.endswith(":") and len(c) <= 80)
    return h or (rule == "R2" and len(c) < 40)


def merge(text, spans, cids, rule):
    """(ช่วง chunk ใหม่, รายการ id ต่อ chunk) ของเอกสารเดียว"""
    if rule == "orig":
        return list(spans), [[c] for c in cids]
    out, ids, start, held = [], [], None, []
    for (a, b), c in zip(spans, cids):
        if is_head(text[a:b], rule):
            start = a if start is None else start
            held.append(c)
            continue
        out.append((a if start is None else start, b)); ids.append(held + [c])
        start, held = None, []
    if held:  # หัวข้อค้างท้ายเอกสาร
        if out:
            out[-1] = (out[-1][0], spans[-1][1]); ids[-1] = ids[-1] + held
        else:
            out, ids = [(start, spans[-1][1])], [held]
    return out, ids


def ndcg(Q, E, ids, gold):
    top = (Q.to(dq.DEVICE).float() @ E.to(dq.DEVICE).float().T).topk(min(10, len(E)), dim=1).indices.cpu().numpy()
    out = []
    for r, g in zip(top, gold):
        n_rel = sum(1 for x in ids if g & set(x))
        dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(r) if g & set(ids[c]))
        out.append(dcg / sum(1 / math.log2(i + 2) for i in range(min(10, n_rel))))
    return np.array(out)


def ci(d):
    m = d[RNG.integers(0, len(d), (2000, len(d)))].mean(1)
    return [round(100 * float(d.mean()), 2), round(100 * float(np.percentile(m, 2.5)), 2), round(100 * float(np.percentile(m, 97.5)), 2)]


def main():
    data = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    old = {}
    for f in ("fusion.json", "fusion2.json"):
        old.update(json.loads((dq.RES / f).read_text(encoding="utf-8")))
    out_f = dq.RES / "heading_merge.json"
    R = {}
    T0 = time.time()
    for key, H, ml in MODELS:
        emb = lc.Embedder(key) if key == "ME5" else hl.load(key)
        if key == "ME5" and next(emb.model.parameters()).dtype == torch.float32:
            emb.model.half()
        enc = functools.partial(emb.encode, max_length=ml)
        for name in SETS:
            ce.DATA = data
            docs, qs = ce.build(name)
            texts = [d["text"] for d in docs]
            gold = [set(q.get("gold", [q["chunk_id"]])) for q in qs]
            Q = enc([q["query"] for q in qs], task="query")
            head_ids = {c for d in docs for (a, b), c in zip(d["spans"], d["cids"]) if is_head(d["text"][a:b], "R1")}
            gh = np.array([bool(g & head_ids) for g in gold])
            row, per = {"n_q": len(qs), "n_q_gold_in_heading": int(gh.sum())}, {}
            for rule in RULES:
                merged = [merge(d["text"], d["spans"], d["cids"], rule) for d in docs]
                csp, ids = [m[0] for m in merged], [x for m in merged for x in m[1]]
                assert sorted(c for x in ids for c in x) == sorted(c for d in docs for c in d["cids"]), (name, rule)
                En = enc([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage")
                tok_ids, tsp = hl.tok_spans(emb, texts, csp)
                E2 = hl.head_local(emb, tok_ids, tsp, H, MARGIN, ml)
                per[rule] = {"naive": ndcg(Q, En, ids, gold), "N2": ndcg(Q, E2, ids, gold)}
                row[rule] = {"n_chunks": len(ids), **{m: round(100 * float(v.mean()), 2) for m, v in per[rule].items()},
                             "N2 − naive": ci(per[rule]["N2"] - per[rule]["naive"]),
                             "gold_heading": {m: round(100 * float(v[gh].mean()), 2) if gh.any() else None for m, v in per[rule].items()},
                             "gold_other": {m: round(100 * float(v[~gh].mean()), 2) for m, v in per[rule].items()}}
                torch.cuda.empty_cache()
            for rule in ("R1", "R2"):
                for m in ("naive", "N2"):
                    row[rule][f"{m} − orig"] = ci(per[rule][m] - per["orig"][m])
                o = row["orig"]
                row[rule]["closed"] = round((row[rule]["naive"] - o["naive"]) / (o["N2"] - o["naive"]), 3)
            ref = old.get(f"{name}_{key}")
            row["check_vs_old"] = None if ref is None else {m: round(row["orig"][m] - ref[m], 2) for m in ("naive", "N2")}
            R[f"{name}/{key}"] = row
            out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  {name:10s} {key:4s} " + " | ".join(f"{r}: n={row[r]['n_chunks']} naive {row[r]['naive']:.1f} N2 {row[r]['N2']:.1f}" for r in RULES)
                  + f" | closed R1 {row['R1']['closed']:+.2f} R2 {row['R2']['closed']:+.2f} | ต่างจากผลเดิม {row['check_vs_old']} [{time.time() - T0:.0f}s]", flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()
    m = R["football/J3"]
    c = m["R1"]["closed"]
    R["verdict"] = {"closed": c, "label": "ไม่ได้มาจาก chunk หัวข้อเป็นหลัก" if c < 1 / 3 else ("ส่วนใหญ่มาจากการตัด chunk" if c > 2 / 3 else "มาจากทั้งสองส่วน"),
                    "N2_still_better": m["R1"]["N2 − naive"][1] > 0, "prediction_pass": bool(c < 1 / 3 and m["R1"]["N2 − naive"][1] > 0),
                    "repro_max_abs": max(abs(v) for r in R.values() if isinstance(r, dict) and r.get("check_vs_old") for v in r["check_vs_old"].values())}
    out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ผลตัดสิน:", json.dumps(R["verdict"], ensure_ascii=False), f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
