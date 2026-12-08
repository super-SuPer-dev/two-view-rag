"""Control ของทาง A (ROADMAP): แยกผลของ "บริบท" ออกจากผลของ "วิธี pool" และ "การแบ่ง"

  unit-naive        หน่วยทั้งก้อน, embed ปกติ (pool รวม instruction + [CLS]/[SEP])       = เพดานเดิม
  unit-content      หน่วยทั้งก้อน, ไม่มีบริบทเพิ่ม, pool เฉพาะ token เนื้อหา             = control (ก)
  split-naive       แบ่งย่อย, embed แยก ปกติ
  split-content     แบ่งย่อย, ไม่มีบริบท, pool เฉพาะเนื้อหา
  split-late        แบ่งย่อย + บริบททั้งหน่วย, pool เฉพาะเนื้อหา                          = ทาง A เดิม
  split-late∩±m     แบ่งย่อย + บริบทในหน่วยแต่ไม่เกิน ±m token                           = control (ข)

ผลของ pool    = unit-content − unit-naive
ผลของบริบท    = split-late − split-content (pool เหมือนกัน ต่างแค่บริบท)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/controls.py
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
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402
import size_sweep as ss  # noqa: E402

T0 = time.time()
ORDER = ["unit-naive", "unit-content", "split-naive", "split-content", "split-late", "split-late∩±m"]


@torch.no_grad()
def bounded_margin(emb, ids_list, chunks_list, units_list, m, maxlen=8192):
    """บริบท = [max(ต้นหน่วย, s-m), min(ท้ายหน่วย, e+m)] ต่อ chunk, pool เฉพาะ token ของ chunk"""
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre, room = 1 + len(instr), maxlen - 2 - len(instr)
    seqs, pos = [], []
    for ids, chunks, units in zip(ids_list, chunks_list, units_list):
        ust = [a for a, _ in units]
        for s, e in chunks:
            ua, ub = units[max(0, bisect.bisect_right(ust, (s + e) // 2) - 1)]
            e = min(e, s + room)
            a, b = min(s, max(ua, s - m)), max(e, min(ub, e + m))
            if b - a > room:  # ตัดบริบทให้พอดีโมเดล โดยแบ่งสองข้างเท่าๆ กัน
                extra = room - (e - s)
                a = max(a, s - extra // 2); b = min(b, e + (extra - (s - a)))
            seqs.append([cls] + instr + ids[a:b] + [sep]); pos.append((pre + s - a, pre + e - a))
    out = None
    for bt in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in bt])
        h = emb.forward(inp, mask)
        cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
        r = torch.arange(len(bt), device=h.device)
        s = torch.tensor([pos[i][0] for i in bt], device=h.device); e = torch.tensor([max(pos[i][1], pos[i][0] + 1) for i in bt], device=h.device)
        v = F.normalize((cs[r, e] - cs[r, s]) / (e - s).unsqueeze(-1), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(seqs), v.shape[1]))
        out[bt] = v
    return out


def summarize(title, S, lens, cut):
    print(f"\n{title}")
    base = S["unit-naive"]
    short, long_ = lens <= cut, lens > cut
    print(f"  {'แบบ':16s} {'รวม':>7s} {'vs unit-naive (CI)':>24s}   {'หน่วยสั้น':>9s} {'หน่วยยาว':>9s}   (สั้น ≤{cut} token: {short.sum()} ข้อ, ยาว: {long_.sum()} ข้อ)")
    out = {}
    for k in ORDER:
        lo, hi = bl.ci(S[k] - base)
        star = "" if k == "unit-naive" else ("*" if lo > 0 else ("-" if hi < 0 else ""))
        print(f"  {k:16s} {S[k].mean():7.3f} {S[k].mean() - base.mean():+8.3f} ({lo:+.3f},{hi:+.3f}){star:1s}   "
              f"{S[k][short].mean():9.3f} {S[k][long_].mean():9.3f}")
        out[k] = {"all": round(float(S[k].mean()), 4), "vs_unit_naive_CI": [round(lo, 4), round(hi, 4)],
                  "short": round(float(S[k][short].mean()), 4), "long": round(float(S[k][long_].mean()), 4)}
    for name, a, b in (("ผลของ pool    (unit-content − unit-naive)", "unit-content", "unit-naive"),
                       ("ผลของบริบท   (split-late − split-content)", "split-late", "split-content"),
                       ("ผลของบริบท±m (split-late∩±m − split-content)", "split-late∩±m", "split-content")):
        d = S[a] - S[b]
        lo, hi = bl.ci(d); slo, shi = bl.ci(d[short]); llo, lhi = bl.ci(d[long_])
        print(f"  {name}: รวม {d.mean():+.3f} ({lo:+.3f},{hi:+.3f})  สั้น {d[short].mean():+.3f} ({slo:+.3f},{shi:+.3f})  "
              f"ยาว {d[long_].mean():+.3f} ({llo:+.3f},{lhi:+.3f})")
        out[name.split("(")[0].strip()] = {"all": [round(float(d.mean()), 4), round(lo, 4), round(hi, 4)],
                                           "short": [round(float(d[short].mean()), 4), round(slo, 4), round(shi, 4)],
                                           "long": [round(float(d[long_].mean()), 4), round(llo, 4), round(lhi, 4)]}
    return out


def qasper(key, m=64):
    t0 = time.time()
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]
    pu = [[bl.tok_span([a for a, _ in e["offset_mapping"]], a, b) for a, b in d["pr"]] for e, d in zip(enc, ss.docs)]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    p_csp = [d["pr"] for d in ss.docs]
    tsp = [[(i, min(i + 64, b)) for a, b in u for i in range(a, b, 64)] for u in pu]
    csp = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tsp)]
    ev = lambda sp, E: ss.evidence_recall(sp, bl.split(E, sp), Q, 300)
    S = {"unit-naive": ev(p_csp, emb.encode([d["text"][a:b] for d in ss.docs for a, b in d["pr"]], task="passage").numpy()),
         "unit-content": ev(p_csp, bl.unit_late(emb, ids, pu, pu).numpy()),
         "split-naive": ev(csp, emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp], task="passage").numpy()),
         "split-content": ev(csp, bl.unit_late(emb, ids, tsp, tsp).numpy()),
         "split-late": ev(csp, bl.unit_late(emb, ids, tsp, pu).numpy()),
         "split-late∩±m": ev(csp, bounded_margin(emb, ids, tsp, pu, m).numpy())}
    lens = np.array([max(pu[q["pid"]][g][1] - pu[q["pid"]][g][0] for g in q["gold"]) for q in ss.qs])
    del emb; gc.collect(); torch.cuda.empty_cache()
    return summarize(f"== Qasper / {key}  EvRecall@300 (paragraph แบ่ง ≤64, m=±{m})  [{time.time() - t0:.0f}s]", S, lens, 64)


def niti(key, m=128):
    t0 = time.time()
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
    S = {"unit-naive": mrr(emb.encode([s["text"] for law in N["laws"] for s in law["sections"]], task="passage", max_length=ml), sec_owner),
         "unit-content": mrr(bl.unit_late(emb, ids, units, units, ml), sec_owner),
         "split-naive": mrr(emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml), owner),
         "split-content": mrr(bl.unit_late(emb, ids, tsp, tsp, ml), owner),
         "split-late": mrr(bl.unit_late(emb, ids, tsp, units, ml), owner),
         "split-late∩±m": mrr(bounded_margin(emb, ids, tsp, units, m, ml), owner)}
    slen = {g: b - a for us, gl in zip(units, gid_of) for (a, b), g in zip(us, gl)}
    lens = np.array([slen[q["gold"][0]] for q in qs])
    del emb; gc.collect(); torch.cuda.empty_cache()
    return summarize(f"== NitiBench / {key}  MRR@10 (มาตราแบ่ง ≤128, m=±{m})  [{time.time() - t0:.0f}s]", S, lens, 128)


if __name__ == "__main__":
    R = {"qasper_J2s": qasper("J2s"), "qasper_Nom": qasper("Nom"), "niti_ME5": niti("ME5"), "niti_J3": niti("J3")}
    (dq.RES / "controls.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
