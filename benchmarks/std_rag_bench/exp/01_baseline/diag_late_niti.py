"""ตรวจว่า late chunking บน NitiBench แย่ลงเพราะตัวแนวคิด หรือเพราะกฎหมายยาวเกิน 8,192 token (long late chunking)

แบ่งกฎหมายเป็น 2 กลุ่มตามความยาว (สั้น = ทั้งฉบับเข้า window เดียวได้, ยาว = ต้องใช้ long late chunking)
แล้วค้นเฉพาะในคลังของกลุ่มนั้น (ไม่ให้สองกลุ่มแย่งอันดับกัน) โดยใช้คำถามที่เฉลยอยู่ในกลุ่มนั้น 4 แบบ
  naive          : embed แต่ละมาตราแยก (มาตรฐาน)
  late-self      : late chunking แต่ "เอกสาร" คือมาตราเดียว (ไม่มีบริบทเพิ่ม) -> ควรได้ใกล้ naive
                   ใช้ตรวจว่าโค้ด late chunking ไม่มี bug
  late-law       : late chunking ทั้งฉบับ (แบบใน chunking_bench.py)
  late-neighbors : late chunking ทีละมาตรา แต่ใส่มาตราก่อนหน้าและถัดไปเป็นบริบท (บริบทแคบ)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_niti.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -I ไม่ใส่โฟลเดอร์ของสคริปต์ให้
import chunking_bench as cb  # noqa: E402

J = json.loads((cb.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
laws = []
for law in J["laws"]:
    text, ranges, gids = "", [], []
    for i, s in enumerate(law["sections"]):
        if i:
            text += "\n\n"
        ranges.append((len(text), len(text) + len(s["text"]))); gids.append(s["idx"])
        text += s["text"]
    d = {"law": law["law"], "text": text, "pr": ranges, "gid": gids, "secs": [s["text"] for s in law["sections"]]}
    d["ntok"] = len(cb.tok_offsets(d))
    laws.append(d)
sec2law = {g: li for li, d in enumerate(laws) for g in d["gid"]}
qs = J["questions"]
Qall = cb.EMB.encode([q["q"] for q in qs], task="query").numpy()


def as_docs(texts):
    out = []
    for t in texts:
        out.append({"text": t, "pr": [(0, len(t))]})
    return out


def evaluate(E, gids, qidx):
    """E: (n_sec, dim) ตามลำดับ gids, ค้นเฉพาะในกลุ่ม"""
    M = torch.from_numpy(E).to(cb.DEVICE)
    Q = torch.from_numpy(Qall[qidx]).to(cb.DEVICE)
    top = (Q @ M.T).topk(min(10, M.shape[0]), dim=1).indices.cpu().numpy()
    g = np.array(gids)
    hr1, hr10, mrr = [], [], []
    for row, qi in zip(top, qidx):
        ranked = g[row].tolist(); gold = set(qs[qi]["gold"])
        hr1.append(ranked[0] in gold); hr10.append(bool(set(ranked) & gold))
        mrr.append(next((1 / (i + 1) for i, s in enumerate(ranked) if s in gold), 0.0))
    return np.mean(hr1), np.mean(hr10), np.mean(mrr)


results = {}
for group, cond in (("short (<= 8,192 token)", lambda d: d["ntok"] <= cb.MAXTOK),
                    ("long (> 8,192 token)", lambda d: d["ntok"] > cb.MAXTOK)):
    G = [d for d in laws if cond(d)]
    gids = [g for d in G for g in d["gid"]]
    gset = set(gids)
    qidx = [i for i, q in enumerate(qs) if all(g in gset for g in q["gold"])]
    secs = [s for d in G for s in d["secs"]]
    print(f"\n== {group}: {len(G)} ฉบับ, {len(gids):,} มาตรา, {len(qidx):,} คำถาม", flush=True)
    rows = {}
    t0 = time.time()
    rows["naive"] = cb.EMB.encode(secs, task="passage").numpy()
    # late-self: แต่ละมาตราเป็นเอกสารของตัวเอง span เดียวครอบทั้งข้อความ
    D = as_docs(secs)
    rows["late-self"] = np.concatenate(cb.embed_late(D, [d["pr"] for d in D]))
    # late-law: ทั้งฉบับ
    rows["late-law"] = np.concatenate(cb.embed_late(G, [d["pr"] for d in G]))
    # late-neighbors: มาตราก่อน + มาตรานี้ + มาตราถัดไป แล้ว pool เฉพาะช่วงของมาตรานี้
    nb_docs, nb_spans = [], []
    for d in G:
        S = d["secs"]
        for i in range(len(S)):
            pre = S[i - 1] + "\n\n" if i > 0 else ""
            post = "\n\n" + S[i + 1] if i + 1 < len(S) else ""
            t = pre + S[i] + post
            nb_docs.append({"text": t}); nb_spans.append([(len(pre), len(pre) + len(S[i]))])
    rows["late-neighbors"] = np.concatenate(cb.embed_late(nb_docs, nb_spans))
    print(f"  embed ทั้งหมด {time.time() - t0:.0f}s")
    results[group] = {}
    for name, E in rows.items():
        h1, h10, m = evaluate(E, gids, qidx)
        results[group][name] = {"HR@1": round(float(h1), 4), "HR@10": round(float(h10), 4), "MRR@10": round(float(m), 4)}
        print(f"  {name:16s} HR@1={h1:.3f} HR@10={h10:.3f} MRR@10={m:.3f}", flush=True)
    # ความคล้ายเฉลี่ยระหว่างมาตราติดกันในฉบับเดียวกัน: ถ้า late ทำให้ embedding คล้ายกันจะเห็นค่าสูงขึ้น
    for name, E in rows.items():
        sims, k = [], 0
        for d in G:
            n = len(d["gid"]); X = E[k:k + n]; k += n
            if n > 1:
                sims.append(float((X[:-1] * X[1:]).sum(1).mean()))
        results[group][name]["adj_cos"] = round(float(np.mean(sims)), 4)
        print(f"  {name:16s} cos(มาตราติดกัน) เฉลี่ย = {np.mean(sims):.3f}")

(cb.RES / "diag_late_niti.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
