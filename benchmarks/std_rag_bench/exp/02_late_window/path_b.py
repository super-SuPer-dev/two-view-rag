"""ทาง B ใน ROADMAP: เอกสารที่ไม่มีโครงสร้าง

จำลองด้วย Qasper โดย "ไม่ใช้ข้อมูล paragraph" ทั้งตอนตัด chunk และตอนให้บริบท (ใช้แค่ตอนวัดผล)
tokenizer ของ jina-v2 / nomic ไม่สร้าง token ให้ขึ้นบรรทัด จึงเท่ากับลบการแบ่ง paragraph ออกจากข้อความ

chunk : fixed 64 token, กลุ่มละ 3 ประโยค (ตัดประโยคด้วย regex บนข้อความทั้งก้อน)
บริบท : naive / ±64 / ±128 / ทั้งเอกสาร /
        ภายในหน่วยเทียม = ตัดกลุ่มประโยคตรงที่ประโยคติดกันต่างกันมาก (1 - cos > percentile 80 ของเอกสาร)
                         ใช้ embedding ของโมเดลเดียวกัน ไม่ใช้ LLM ไม่ train /
        ภายใน paragraph จริง (oracle, ใช้เทียบเท่านั้น)
เพดาน : paragraph-naive บนเอกสารที่มีโครงสร้าง

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/path_b.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/02_late_window/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402
import size_sweep as ss  # noqa: E402

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])")
T0 = time.time()


def sentences(text):
    out, cur = [], 0
    for piece in SENT.split(text):
        i = text.find(piece, cur)
        i = cur if i < 0 else i
        if piece.strip():
            out.append((i, i + len(piece)))
        cur = i + len(piece)
    return out


def run(key):
    t0 = time.time()
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]
    starts = [[a for a, _ in e["offset_mapping"]] for e in enc]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    ev = lambda csp, E: ss.evidence_recall(csp, E, Q, 300)

    # เพดาน: paragraph-naive บนเอกสารที่มีโครงสร้าง
    p_csp = [d["pr"] for d in ss.docs]
    ceiling = ev(p_csp, bl.split(emb.encode([d["text"][a:b] for d in ss.docs for a, b in d["pr"]], task="passage").numpy(), p_csp))
    para_u = [[bl.tok_span(st, a, b) for a, b in d["pr"]] for st, d in zip(starts, ss.docs)]  # oracle

    # ประโยค + หน่วยเทียม
    sents = [sentences(d["text"]) for d in ss.docs]
    SE = bl.split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, sents) for a, b in sp], task="passage").numpy(), sents)
    pseudo_u, n_units = [], 0
    for st, sp, E in zip(starts, sents, SE):
        if len(sp) < 2:
            pseudo_u.append([bl.tok_span(st, sp[0][0], sp[-1][1])] if sp else [(0, max(1, len(st)))]); continue
        d = 1 - (E[:-1] * E[1:]).sum(1)
        cut = set(np.where(d > np.percentile(d, 80))[0] + 1)
        groups, cur = [], [0]
        for i in range(1, len(sp)):
            if i in cut:
                groups.append(cur); cur = []
            cur.append(i)
        groups.append(cur)
        pseudo_u.append([bl.tok_span(st, sp[g[0]][0], sp[g[-1]][1]) for g in groups]); n_units += len(groups)
    print(f"\n== {key}: เพดาน paragraph-naive (มีโครงสร้าง) {ceiling.mean():.3f}  |  หน่วยเทียม {n_units:,} หน่วย "
          f"(paragraph จริง {sum(len(u) for u in para_u):,})  [{time.time() - t0:.0f}s]", flush=True)

    chunkings = {
        "fixed64": [[(i, min(i + 64, len(x))) for i in range(0, len(x), 64)] for x in ids],
        "sent×3": [[bl.tok_span(st, sp[i][0], sp[min(i + 3, len(sp)) - 1][1]) for i in range(0, len(sp), 3)]
                   for st, sp in zip(starts, sents)],
    }
    res = {"ceiling_paragraph_naive": round(float(ceiling.mean()), 4)}
    for ck, tsp in chunkings.items():
        csp = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tsp)]
        V = {"naive": bl.split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp], task="passage").numpy(), csp),
             "±64": bl.split(mt.margin_late(emb, ids, tsp, 64).numpy(), csp),
             "±128": bl.split(mt.margin_late(emb, ids, tsp, 128).numpy(), csp),
             "ทั้งเอกสาร": dq.late_pool(emb, [d["text"] for d in ss.docs], csp),
             "หน่วยเทียม": bl.split(bl.unit_late(emb, ids, tsp, pseudo_u).numpy(), csp),
             "paragraph จริง (oracle)": bl.split(bl.unit_late(emb, ids, tsp, para_u).numpy(), csp)}
        torch.cuda.empty_cache()
        S = {k: ev(csp, E) for k, E in V.items()}
        print(f"  {ck:8s} ({sum(len(s) for s in tsp):,} chunk)", flush=True)
        res[ck] = {}
        for k, v in S.items():
            lo, hi = bl.ci(v - S["naive"]); clo, chi = bl.ci(v - ceiling)
            pct = v.mean() / ceiling.mean() * 100
            print(f"    {k:24s} {v.mean():.3f}  vs naive {v.mean() - S['naive'].mean():+.3f} ({lo:+.3f},{hi:+.3f})"
                  f"{'*' if lo > 0 else ('-' if hi < 0 else ' ')}   = {pct:5.1f}% ของเพดาน ({clo:+.3f},{chi:+.3f})", flush=True)
            res[ck][k] = {"score": round(float(v.mean()), 4), "vs_naive_CI": [round(lo, 4), round(hi, 4)],
                          "pct_ceiling": round(float(pct), 1), "vs_ceiling_CI": [round(clo, 4), round(chi, 4)]}
    print(f"  ({time.time() - t0:.0f}s)", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    R = {k: run(k) for k in ("J2s", "Nom")}
    (dq.RES / "path_b.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
