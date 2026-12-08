"""[นอกแผน] TODO #1: ทำไมคำตอบ covid-qa แย่ลงเมื่อใส่วิธีของเราใน pipeline มาตรฐาน ทั้งที่ gold ใน top-5 เท่าเดิม [R48, R49]

ใช้ข้อมูลที่เก็บไว้แล้ว (ไม่เรียก LLM / GPU): คำตอบ results/std_pipeline2_answers.json, top-5 results/std_pipeline2_top5.json,
chunk / เฉลยจาก results/emb_cache/stdpipe_covid-qa_J3.pkl, คำตอบอ้างอิง data/e2e_refs.json
เทียบ STD กับแบบที่ใส่วิธีของเรา ต่อคำถาม:
  - ส่วนต่าง F1 กระจุกในไม่กี่ข้อหรือกระจายทั่วไป
  - top-5 ต่างกันอย่างไร: ชุดเดียวกันแต่ลำดับต่าง / chunk เปลี่ยน; ตำแหน่ง gold ใน top-5; จำนวนเอกสารใน top-5
  - คำตอบต่างกันอย่างไร: ตอบไม่ทราบ, ความยาวคำตอบ (token F1 ลงโทษคำตอบยาว)
  - ความแปรปรวนของ LLM เอง: ข้อที่ top-5 เหมือนกันทุกตัวแต่คำตอบต่าง (ควรเป็น 0 เพราะ temperature 0 + cache ตาม context)

ใช้: .venv/Scripts/python.exe exp/07_std_pipeline/covid_drop.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(0)


def toks(s):  # เหมือน std_pipeline_score.py (ภาษาอังกฤษ)
    return re.findall(r"[a-z0-9]+", s.lower())


def f1(p, r):
    p, r = toks(p), toks(r)
    c = sum((Counter(p) & Counter(r)).values())
    if not p or not r or c == 0:
        return 0.0
    P, R = c / len(p), c / len(r)
    return 2 * P * R / (P + R)


def prec_rec(p, r):
    p, r = toks(p), toks(r)
    c = sum((Counter(p) & Counter(r)).values())
    return (c / len(p) if p else 0.0), (c / len(r) if r else 0.0)


def unknown(a):
    return bool(re.search(r"\bunknown\b|ไม่ทราบ", a.lower()))


def ci(x):
    b = [RNG.choice(x, len(x)).mean() for _ in range(2000)]
    return np.percentile(b, [2.5, 97.5])


def main():
    A = json.loads((HERE / "results" / "std_pipeline2_answers.json").read_text(encoding="utf-8"))["covid-qa"]
    T = json.loads((HERE / "results" / "std_pipeline2_top5.json").read_text(encoding="utf-8"))["covid-qa"]
    T1 = json.loads((HERE / "results" / "std_pipeline_top5.json").read_text(encoding="utf-8"))["covid-qa"]
    REF = json.loads((HERE / "data" / "e2e_refs.json").read_text(encoding="utf-8"))["covid-qa"]
    o = pickle.loads((HERE / "results" / "emb_cache" / "stdpipe_covid-qa_J3.pkl").read_bytes())
    labels, doc_of, chunks = o["labels"], o["doc_of"], o["chunks"]
    pos = {q: i for i, q in enumerate(o["qids"])}
    # แถวในไฟล์คำตอบเรียงตาม qid ของ top-5 (std_pipeline_e2e.py) — ใช้ลำดับแทนการจับคู่ด้วยข้อความ (คำถามซ้ำกันได้)
    keys = sorted(T["STD"], key=int)
    assert len(keys) == len(A) and all(o["qtexts"][pos[int(k)]] == r["q"] for k, r in zip(keys, A))
    for k, r in zip(keys, A):
        r["_qid"] = k
    # คำตอบของแบบเดิมมาจาก [R48] ซึ่งใช้ top-5 ของรอบแรก
    TOPS = {c: (T1 if c in T1 else T)[c] for c in ["STD", "STD+ours", "STD+ctxR", "STD+zR", "STD+ours+zR", "STD+ours+zN2R", "STD+ours+zR3"]}
    rows = [r for r in A if r["q"] in REF]
    print(f"covid-qa: {len(rows)} คำถามที่มีคำตอบอ้างอิง, {len(set(doc_of))} เอกสาร, {len(chunks)} chunk\n")

    def info(r, cfg):
        q = r["_qid"]
        top = TOPS[cfg][q]
        gold = set(o["gold"][pos[int(q)]])
        gpos = next((k + 1 for k, c in enumerate(top) if labels[c] in gold), 0)
        gdocs = {doc_of[c] for c in range(len(labels)) if labels[c] in gold}
        a = r[cfg]["answer"]
        p, rc = prec_rec(a, REF[r["q"]])
        return {"top": top, "gpos": gpos, "ndoc": len({doc_of[c] for c in top}), "n_golddoc": sum(doc_of[c] in gdocs for c in top),
                "f1": f1(a, REF[r["q"]]), "P": p, "R": rc, "unk": unknown(a), "len": len(toks(a)), "ans": a}

    base = "STD"
    OUT = {"n": len(rows), "n_docs": len(set(doc_of)), "n_chunks": len(chunks), "base": base}
    for cfg in ["STD+ours", "STD+ours+zR", "STD+ours+zN2R", "STD+ours+zR3"]:
        I0 = [info(r, base) for r in rows]; I1 = [info(r, cfg) for r in rows]
        d = np.array([b["f1"] - a["f1"] for a, b in zip(I0, I1)])
        J = OUT[cfg] = {}
        same_set = [set(a["top"]) == set(b["top"]) for a, b in zip(I0, I1)]
        same_seq = [a["top"] == b["top"] for a, b in zip(I0, I1)]
        diff_ans = [a["ans"] != b["ans"] for a, b in zip(I0, I1)]
        lo, hi = ci(d)
        print(f"== {cfg} − {base}: F1 {d.mean():+.3f} ({lo:+.3f}, {hi:+.3f})")
        J["f1_diff"] = [float(d.mean()), float(lo), float(hi)]
        J["top5_same_order"] = int(sum(same_seq))
        J["top5_same_set_diff_order"] = int(sum(s and not q for s, q in zip(same_set, same_seq)))
        J["top5_chunk_changed"] = int(sum(not s for s in same_set))
        J["answers_differ"] = int(sum(diff_ans))
        J["better"], J["worse"] = int((d > 0.05).sum()), int((d < -0.05).sum())
        print(f"   top-5 เหมือนกันทั้งลำดับ {sum(same_seq)} | ชุดเดียวกันแต่ลำดับต่าง {sum(s and not q for s, q in zip(same_set, same_seq))}"
              f" | chunk ต่าง {sum(not s for s in same_set)} / {len(rows)}")
        print(f"   คำตอบต่างกัน {sum(diff_ans)} ข้อ: ดีขึ้น {int((d > 0.05).sum())} / แย่ลง {int((d < -0.05).sum())} / ใกล้เคียง {int(sum(diff_ans) - (d > 0.05).sum() - (d < -0.05).sum())}")
        for name, m in (("ลำดับเหมือนกันทุกตัว", same_seq), ("ชุดเดียวกัน ลำดับต่าง", [s and not q for s, q in zip(same_set, same_seq)]),
                        ("chunk ต่าง", [not s for s in same_set])):
            m = np.array(m)
            if m.any():
                print(f"     {name:22s} n={m.sum():3d}  ส่วนต่าง F1 รวม {d[m].sum():+.2f} (เฉลี่ย {d[m].mean():+.3f})")
                J.setdefault("by_top5", {})[name] = {"n": int(m.sum()), "sum": float(d[m].sum()), "mean": float(d[m].mean())}
        # ส่วนต่างกระจุกแค่ไหน
        srt = np.sort(d)
        print(f"   ผลรวมส่วนต่าง {d.sum():+.2f}: 5 ข้อที่แย่สุดรวม {srt[:5].sum():+.2f}, 5 ข้อที่ดีสุดรวม {srt[-5:].sum():+.2f}")
        J["sum"], J["worst5_sum"], J["best5_sum"] = float(d.sum()), float(srt[:5].sum()), float(srt[-5:].sum())
        # ลักษณะคำตอบ
        for nm, I in ((base, I0), (cfg, I1)):
            g = np.array([x["gpos"] for x in I])
            print(f"   {nm:14s} ไม่ทราบ {np.mean([x['unk'] for x in I]):.3f} | ยาว {np.mean([x['len'] for x in I]):5.1f} token"
                  f" | precision {np.mean([x['P'] for x in I]):.3f} recall {np.mean([x['R'] for x in I]):.3f}"
                  f" | gold อันดับ 1 {np.mean(g == 1):.2f}, เฉลี่ยตำแหน่ง (ที่เจอ) {g[g > 0].mean():.2f}"
                  f" | เอกสารใน top-5 {np.mean([x['ndoc'] for x in I]):.2f}, chunk จากเอกสารเฉลย {np.mean([x['n_golddoc'] for x in I]):.2f}")
            J.setdefault("answers", {})["base" if I is I0 else "cfg"] = {
                "unknown": float(np.mean([x["unk"] for x in I])), "len": float(np.mean([x["len"] for x in I])),
                "precision": float(np.mean([x["P"] for x in I])), "recall": float(np.mean([x["R"] for x in I])),
                "gold_rank1": float(np.mean(g == 1)), "gold_pos_mean": float(g[g > 0].mean()),
                "docs_in_top5": float(np.mean([x["ndoc"] for x in I])), "golddoc_chunks_in_top5": float(np.mean([x["n_golddoc"] for x in I]))}
        # แยกว่าเสียเพราะคำตอบยาว / ลังเล (precision) หรือเพราะคำตอบที่ถูกหายไป (recall)
        for k in ("P", "R"):
            dk = np.array([b[k] - a[k] for a, b in zip(I0, I1)]); l2, h2 = ci(dk)
            print(f"   ส่วนต่าง {'precision' if k == 'P' else 'recall   '} {dk.mean():+.3f} ({l2:+.3f}, {h2:+.3f})")
            J["precision_diff" if k == "P" else "recall_diff"] = [float(dk.mean()), float(l2), float(h2)]
        multi = lambda I: np.mean([len(set(re.findall(r"\[(\d)\]", x["ans"]))) >= 2 for x in I])  # noqa: E731
        print(f"   คำตอบที่อ้าง context ≥ 2 อัน (ลังเลระหว่างหลายแหล่ง): {base} {multi(I0):.3f} → {cfg} {multi(I1):.3f}")
        J["multi_context"] = [float(multi(I0)), float(multi(I1))]
        cont = lambda I, rs: np.mean([x["R"] >= 0.8 for x in I])  # noqa: E731
        print(f"   คำตอบครอบคลุมคำตอบอ้างอิง ≥ 80% ของ token: {base} {cont(I0, rows):.3f} → {cfg} {cont(I1, rows):.3f}")
        J["covers_ref80"] = [float(cont(I0, rows)), float(cont(I1, rows))]
        sg = [(b["f1"] > a["f1"] + 0.05, b["f1"] < a["f1"] - 0.05) for a, b in zip(I0, I1)]
        up, dn = sum(x[0] for x in sg), sum(x[1] for x in sg)
        from math import comb
        p_sign = min(1.0, 2 * sum(comb(up + dn, k) for k in range(0, min(up, dn) + 1)) / 2 ** (up + dn)) if up + dn else 1.0
        print(f"   sign test (ดีขึ้น {up} / แย่ลง {dn}): p = {p_sign:.3f}")
        J["sign_test"] = {"up": int(up), "down": int(dn), "p": float(p_sign)}
        # ตำแหน่ง gold เปลี่ยน vs ส่วนต่าง
        gp0 = np.array([x["gpos"] for x in I0]); gp1 = np.array([x["gpos"] for x in I1])
        for nm, m in (("gold ขึ้นอันดับ", (gp1 > 0) & ((gp0 == 0) | (gp1 < gp0))), ("gold ลงอันดับ", (gp0 > 0) & ((gp1 == 0) | (gp1 > gp0))),
                      ("gold อันดับเดิม", gp0 == gp1)):
            if m.any():
                print(f"     {nm:16s} n={m.sum():3d}  F1 เฉลี่ย {d[m].mean():+.3f}")
                J.setdefault("by_gold_move", {})[nm] = {"n": int(m.sum()), "f1_mean": float(d[m].mean())}
        print()
    (HERE / "results" / "covid_drop.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")  # เพิ่ม 2026-11-28
    # ตัวอย่างข้อที่แย่ลงมากสุดของแบบหลัก
    cfg = "STD+ours+zR"
    I0 = [info(r, base) for r in rows]; I1 = [info(r, cfg) for r in rows]
    d = np.array([b["f1"] - a["f1"] for a, b in zip(I0, I1)])
    print(f"== ตัวอย่าง 6 ข้อที่ {cfg} แย่ลงมากสุด")
    for i in np.argsort(d)[:6]:
        r = rows[i]
        print(f"  Q: {r['q'][:110]}\n  อ้างอิง: {REF[r['q']][:110]}")
        for nm, x in ((base, I0[i]), (cfg, I1[i])):
            print(f"   {nm:12s} F1 {x['f1']:.2f} gold@{x['gpos']} เอกสาร {x['ndoc']} | {x['ans'][:150]!r}")
        print()


if __name__ == "__main__":
    main()
