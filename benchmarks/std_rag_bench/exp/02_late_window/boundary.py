"""ตัวหาขอบหน่วย (ไม่ใช้ LLM ไม่ train) สำหรับเอกสารที่ไม่มีโครงสร้าง แล้วใช้เป็นขอบเขตบริบทของ late chunking

ขั้น 1: วัดตัวหาขอบเทียบขอบ paragraph จริงของ Qasper (ระดับประโยค)
        Pk, WindowDiff (ต่ำ = ดี; k = ครึ่งหนึ่งของความยาว paragraph เฉลี่ยในหน่วยประโยค) และ boundary F1
ขั้น 2: เอาตัวที่ดีที่สุด 2 ตัว + "ทุก 4 ประโยค" ไปใช้กับ late ที่จำกัดบริบทในหน่วย (fixed64, sent×3)
        เทียบ ±64 และ paragraph จริง (oracle)

ตัวหาขอบ
  adjacent pXX  : ตัดเมื่อ 1 - cos(ประโยค i-1, i) > percentile XX ของเอกสาร
  tiling-kK     : TextTiling (Hearst 1997) แบบ embedding: ความคล้ายของค่าเฉลี่ย K ประโยคก่อน/หลังจุดตัด,
                  depth = (ยอดซ้าย - ค่า) + (ยอดขวา - ค่า), ตัดเมื่อ depth > mean - std/2 (เกณฑ์ดั้งเดิม)
  tiling-kK-n4  : TextTiling แต่เลือกจุดที่ depth สูงสุดให้ได้หน่วยละ ~4 ประโยค
  every4        : ทุก 4 ประโยค (ไม่ใช้ความหมาย)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/boundary.py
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
import path_b as pb  # noqa: E402  (sentences)
import size_sweep as ss  # noqa: E402

T0 = time.time()
SENTS = [pb.sentences(d["text"]) for d in ss.docs]
# paragraph จริงของแต่ละประโยค (จุดกึ่งกลาง)
PARA = []
for d, sp in zip(ss.docs, SENTS):
    st = [a for a, _ in d["pr"]]
    PARA.append(np.array([max(0, bisect.bisect_right(st, (a + b) // 2) - 1) for a, b in sp]))


def depth_scores(sim):
    """TextTiling depth: สำหรับแต่ละ gap ไต่ซ้าย/ขวาไปหายอดที่สูงขึ้นเรื่อยๆ"""
    n = len(sim); dep = np.zeros(n)
    for i in range(n):
        l = i
        while l > 0 and sim[l - 1] >= sim[l]:
            l -= 1
        r = i
        while r < n - 1 and sim[r + 1] >= sim[r]:
            r += 1
        dep[i] = (sim[l] - sim[i]) + (sim[r] - sim[i])
    return dep


def detect(E, name):
    """คืน set ของ index ประโยคที่เริ่มหน่วยใหม่ (1..n-1)"""
    n = len(E)
    if n < 2:
        return set()
    if name == "every4":
        return set(range(4, n, 4))
    if name.startswith("adjacent"):
        d = 1 - (E[:-1] * E[1:]).sum(1)
        return set((np.where(d > np.percentile(d, int(name[-2:])))[0] + 1).tolist())
    k = int(name.split("-k")[1][0])
    sim = np.empty(n - 1)
    for g in range(1, n):
        L = E[max(0, g - k):g].mean(0); R = E[g:g + k].mean(0)
        sim[g - 1] = L @ R / (np.linalg.norm(L) * np.linalg.norm(R) + 1e-9)
    dep = depth_scores(sim)
    if name.endswith("-n4"):
        m = max(0, round(n / 4) - 1)
        return set((np.argsort(-dep)[:m] + 1).tolist())
    return set((np.where(dep > dep.mean() - dep.std() / 2)[0] + 1).tolist())


def seg_metrics(pred_list):
    """Pk, WindowDiff, boundary P/R/F1 รวมทุกเอกสาร"""
    pk_err = wd_err = tot = tp = fp = fn = 0
    seg_lens = [np.mean(np.bincount(p)[np.bincount(p) > 0]) for p in PARA if len(p)]
    k = max(2, int(round(np.mean(seg_lens) / 2)))
    for gold_p, pred in zip(PARA, pred_list):
        n = len(gold_p)
        if n < 2:
            continue
        gold = set((np.where(gold_p[1:] != gold_p[:-1])[0] + 1).tolist())
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        gb = np.zeros(n, int); pbd = np.zeros(n, int)
        gb[list(gold)] = 1; pbd[list(pred)] = 1
        cg, cp = np.cumsum(gb), np.cumsum(pbd)
        for i in range(n - k):
            ng, npd = cg[i + k] - cg[i], cp[i + k] - cp[i]
            pk_err += (ng > 0) != (npd > 0); wd_err += ng != npd; tot += 1
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return {"Pk": pk_err / tot, "WD": wd_err / tot, "P": P, "R": R, "F1": 2 * P * R / max(P + R, 1e-9),
            "units": int(sum(len(p) + 1 for p in pred_list)), "k": k}


DETECTORS = ["adjacent p50", "adjacent p60", "adjacent p70", "adjacent p80",
             "tiling-k2", "tiling-k3", "tiling-k2-n4", "tiling-k3-n4", "every4"]


def run(key, pick=None):
    t0 = time.time()
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    SE = bl.split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, SENTS) for a, b in sp], task="passage").numpy(), SENTS)
    n_gold = sum(len(set(p.tolist())) for p in PARA)
    print(f"\n== {key}: ขั้น 1 คุณภาพตัวหาขอบ (paragraph จริง {n_gold:,} หน่วย)  [{time.time() - t0:.0f}s]", flush=True)
    print(f"  {'ตัวหาขอบ':14s} {'หน่วย':>7s} {'Pk':>6s} {'WD':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    seg, preds = {}, {}
    for name in DETECTORS:
        preds[name] = [detect(E, name) for E in SE]
        m = seg_metrics(preds[name]); seg[name] = {k: round(float(v), 4) for k, v in m.items()}
        print(f"  {name:14s} {m['units']:7,d} {m['Pk']:6.3f} {m['WD']:6.3f} {m['P']:6.3f} {m['R']:6.3f} {m['F1']:6.3f}", flush=True)
    semantic = [n for n in DETECTORS if n != "every4"]
    pick = pick or sorted(semantic, key=lambda n: seg[n]["WD"])[:2] + ["every4"]
    print(f"  → ใช้ใน retrieval: {pick} (2 ตัวที่ WindowDiff ต่ำสุด + every4)", flush=True)

    # ขั้น 2: retrieval
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]; starts = [[a for a, _ in e["offset_mapping"]] for e in enc]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()

    def units_from(pred_list):
        out = []
        for st, sp, cut in zip(starts, SENTS, pred_list):
            if not sp:
                out.append([(0, max(1, len(st)))]); continue
            b = [0] + sorted(cut) + [len(sp)]
            out.append([bl.tok_span(st, sp[b[i]][0], sp[b[i + 1] - 1][1]) for i in range(len(b) - 1)])
        return out

    unit_sets = {n: units_from(preds[n]) for n in pick}
    unit_sets["paragraph จริง (oracle)"] = [[bl.tok_span(st, a, b) for a, b in d["pr"]] for st, d in zip(starts, ss.docs)]
    chunkings = {
        "fixed64": [[(i, min(i + 64, len(x))) for i in range(0, len(x), 64)] for x in ids],
        "sent×3": [[bl.tok_span(st, sp[i][0], sp[min(i + 3, len(sp)) - 1][1]) for i in range(0, len(sp), 3)]
                   for st, sp in zip(starts, SENTS)]}
    ret = {}
    print(f"  ขั้น 2 EvRecall@300 (* ดีกว่า ±64 อย่างมีนัยสำคัญ, - แย่กว่า)", flush=True)
    for ck, tsp in chunkings.items():
        csp = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tsp)]
        S = {"naive": ss.evidence_recall(csp, bl.split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp],
                                                                task="passage").numpy(), csp), Q, 300),
             "±64": ss.evidence_recall(csp, bl.split(mt.margin_late(emb, ids, tsp, 64).numpy(), csp), Q, 300)}
        for n, U in unit_sets.items():
            S[n] = ss.evidence_recall(csp, bl.split(bl.unit_late(emb, ids, tsp, U).numpy(), csp), Q, 300)
            torch.cuda.empty_cache()
        line = f"  {ck:8s} "
        ret[ck] = {}
        for n, v in S.items():
            lo, hi = bl.ci(v - S["±64"])
            mk = "" if n in ("naive", "±64") else ("*" if lo > 0 else ("-" if hi < 0 else ""))
            line += f"| {n} {v.mean():.3f}{mk} "
            ret[ck][n] = {"score": round(float(v.mean()), 4), "vs_pm64_CI": [round(lo, 4), round(hi, 4)]}
        print(line, flush=True)
    print(f"  ({time.time() - t0:.0f}s)", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return {"segmentation": seg, "picked": pick, "retrieval": ret}


if __name__ == "__main__":
    R = {"J2s": run("J2s")}
    R["Nom"] = run("Nom", pick=R["J2s"]["picked"])  # ใช้ตัวหาขอบชุดเดียวกันทั้งสองโมเดล
    (dq.RES / "boundary.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
