"""แยกผลของทาง A ตามความยาวของหน่วยโครงสร้างที่เป็นเฉลย (สถานการณ์ 2 ใน ROADMAP)

สมมติฐาน: ประโยชน์ของ "แบ่งหน่วยย่อย + late ภายในหน่วย" มาจากหน่วยที่ยาว
เทียบต่อคำถาม 3 แบบ
  unit-naive  : หน่วยทั้งก้อน embed แยก (เพดาน F8)
  split-naive : หน่วยแบ่งย่อย embed แยก
  split-late  : หน่วยแบ่งย่อย + late บริบทภายในหน่วย (ทาง A)
หน่วยที่สั้นกว่าขนาดแบ่ง จะไม่ถูกแบ่ง (split = หน่วยเดิม) จึงควรต่างจาก unit-naive น้อยมาก (ใช้ตรวจความถูกต้อง)

Qasper   : J2s, nomic / หน่วย = paragraph แบ่ง ≤64 token / EvRecall@300 / ความยาว = paragraph เฉลยที่ยาวที่สุด
NitiBench: mE5, jina-v3 / หน่วย = มาตรา แบ่ง ≤128 token / MRR@10 ค้นทั้งคลัง / ความยาว = มาตราเฉลย

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/length_breakdown.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/02_late_window/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import gc
import json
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

BUCKETS = [(0, 64), (65, 128), (129, 256), (257, 512), (513, 10 ** 9)]
T0 = time.time()


def bucket_name(a, b):
    return f">{a - 1}" if b > 10 ** 8 else f"{a}-{b}"


def report(title, lens, S, unit_size):
    print(f"\n{title}  (หน่วยยาวกว่า {unit_size} token ถูกแบ่งย่อย)")
    print(f"  {'ความยาวเฉลย':>12s} {'n':>5s}  {'unit-naive':>10s} {'split-naive':>11s} {'split-late':>10s}  "
          f"{'late − unit-naive (95% CI)':>30s}")
    out = {}
    for a, b in BUCKETS:
        m = (lens >= a) & (lens <= b)
        if m.sum() < 5:
            continue
        u, sn, sl = (S[k][m] for k in ("unit-naive", "split-naive", "split-late"))
        lo, hi = bl.ci(sl - u)
        star = "*" if lo > 0 else ("-" if hi < 0 else " ")
        print(f"  {bucket_name(a, b):>12s} {m.sum():5d}  {u.mean():10.3f} {sn.mean():11.3f} {sl.mean():10.3f}  "
              f"{sl.mean() - u.mean():+.3f} ({lo:+.3f}, {hi:+.3f}){star}")
        out[bucket_name(a, b)] = {"n": int(m.sum()), "unit_naive": round(float(u.mean()), 4),
                                  "split_naive": round(float(sn.mean()), 4), "split_late": round(float(sl.mean()), 4),
                                  "late_minus_unit_CI": [round(lo, 4), round(hi, 4)]}
    lo, hi = bl.ci(S["split-late"] - S["unit-naive"])
    print(f"  {'รวม':>12s} {len(lens):5d}  {S['unit-naive'].mean():10.3f} {S['split-naive'].mean():11.3f} "
          f"{S['split-late'].mean():10.3f}  {S['split-late'].mean() - S['unit-naive'].mean():+.3f} ({lo:+.3f}, {hi:+.3f})", flush=True)
    return out


def qasper(key):
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]
    para_u = [[bl.tok_span([a for a, _ in e["offset_mapping"]], a, b) for a, b in d["pr"]] for e, d in zip(enc, ss.docs)]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    p_csp = [d["pr"] for d in ss.docs]
    tsp = [[(i, min(i + 64, b)) for a, b in pu for i in range(a, b, 64)] for pu in para_u]
    csp = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tsp)]
    S = {"unit-naive": ss.evidence_recall(p_csp, bl.split(emb.encode([d["text"][a:b] for d in ss.docs for a, b in d["pr"]],
                                                                    task="passage").numpy(), p_csp), Q, 300),
         "split-naive": ss.evidence_recall(csp, bl.split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp],
                                                                   task="passage").numpy(), csp), Q, 300),
         "split-late": ss.evidence_recall(csp, bl.split(bl.unit_late(emb, ids, tsp, para_u).numpy(), csp), Q, 300)}
    lens = np.array([max(para_u[q["pid"]][g][1] - para_u[q["pid"]][g][0] for g in q["gold"]) for q in ss.qs])
    del emb; gc.collect(); torch.cuda.empty_cache()
    return report(f"== Qasper / {key}  EvRecall@300 แยกตามความยาว paragraph เฉลย (token)", lens, S, 64)


def niti(key):
    emb = lc.Embedder(key)
    ml = mt.MAXLEN.get(key, 8192)
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    texts, ids, units, starts, gid_of = [], [], [], [], []
    for law in N["laws"]:
        text, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(s["text"]))); text += s["text"]
        e = emb.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        st = [a for a, _ in e["offset_mapping"]]
        texts.append(text); ids.append(e["input_ids"]); starts.append(st)
        units.append([bl.tok_span(st, a, b) for a, b in pr]); gid_of.append([s["idx"] for s in law["sections"]])
    qs = N["questions"]
    Q = emb.encode([q["q"] for q in qs], task="query", max_length=ml).to(dq.DEVICE)

    def mrr(E, owner):
        top = (Q @ E.to(dq.DEVICE).T).topk(300, dim=1).indices.cpu().numpy()
        return np.array([next((1 / (i + 1) for i, x in enumerate(list(dict.fromkeys(owner[r].tolist()))[:10])
                               if x in set(q["gold"])), 0.0) for r, q in zip(top, qs)])

    sec_owner = np.array([g for gl in gid_of for g in gl])
    tsp = [[(i, min(i + 128, b)) for a, b in us for i in range(a, b, 128)] for us in units]
    owner = np.array([gl[max(0, bisect.bisect_right([a for a, _ in us], (s + e) // 2) - 1)]
                      for us, gl, sp in zip(units, gid_of, tsp) for s, e in sp])
    csp = [[(st[a], st[b] if b < len(st) else len(t)) for a, b in sp] for t, st, sp in zip(texts, starts, tsp)]
    S = {"unit-naive": mrr(emb.encode([s["text"] for law in N["laws"] for s in law["sections"]], task="passage",
                                      max_length=ml), sec_owner),
         "split-naive": mrr(emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage",
                                       max_length=ml), owner),
         "split-late": mrr(bl.unit_late(emb, ids, tsp, units, ml), owner)}
    slen = {g: b - a for us, gl in zip(units, gid_of) for (a, b), g in zip(us, gl)}
    lens = np.array([slen[q["gold"][0]] for q in qs])
    del emb; gc.collect(); torch.cuda.empty_cache()
    note = " (mE5 รับได้ 512 token: unit-naive ของมาตราที่ยาวกว่านี้ถูกตัดท้าย)" if ml < 8192 else ""
    return report(f"== NitiBench / {key}  MRR@10 แยกตามความยาวมาตราเฉลย (token){note}", lens, S, 128)


if __name__ == "__main__":
    R = {"qasper_J2s": qasper("J2s"), "qasper_Nom": qasper("Nom"), "niti_ME5": niti("ME5"), "niti_J3": niti("J3")}
    (dq.RES / "length_breakdown.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
