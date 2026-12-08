"""ให้คะแนน results/e2e_big_answers.json (งาน 8) — ตัววัดอัตโนมัติ + paired bootstrap เทียบ naive
ใช้: python benchmarks/run_experiments.py script e2e_big_score
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pythainlp.tokenize import word_tokenize

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import DATA_DIR, RESULTS_DIR
REFS = json.loads((DATA_DIR / "e2e_refs.json").read_text(encoding="utf-8"))


def toks(s, th):  # เหมือน e2e_score.py (ไม่ import เพื่อไม่ให้รันโค้ดระดับ module ของไฟล์นั้น)
    s = s.lower()
    if th:
        return [w for w in word_tokenize(s, engine="newmm", keep_whitespace=False) if w.strip() and not re.fullmatch(r"\W+", w)]
    return re.findall(r"[a-z0-9]+", s)


def f1(pred, ref, th):
    p, r = toks(pred, th), toks(ref, th)
    common = sum((Counter(p) & Counter(r)).values())
    if not p or not r or common == 0:
        return 0.0
    P, R = common / len(p), common / len(r)
    return 2 * P * R / (P + R)


def unknown(a):
    return bool(re.search(r"\bunknown\b|ไม่ทราบ", a.lower()))


A = json.loads((RESULTS_DIR / "e2e_big_answers.json").read_text(encoding="utf-8"))
M = ["naive", "N2", "z-max"]
rng = np.random.default_rng(0)


def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(1000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


out = {}
for name, rows in A.items():
    th = name == "niti"
    ref = REFS.get(name, {})
    if ref:
        rows = [r for r in rows if r["q"] in ref]  # covid-qa: 1,100 / 1,111 คำถามมีคำตอบอ้างอิง
    print(f"\n== {name} ({len(rows)} คำถามใหม่)")
    res = {}
    for m in M:
        g = np.array([r[m]["gold_in_top5"] for r in rows], float)
        u = np.array([unknown(r[m]["answer"]) for r in rows], float)
        if ref:
            s = np.array([f1(r[m]["answer"], ref[r["q"]], th) for r in rows])
            lab = "F1 อ้างอิง"
        else:
            s = np.array([0.0 if unknown(r[m]["answer"]) else f1(r[m]["answer"], (r["gold_chunks"] or [""])[0], th) for r in rows])
            lab = "support F1 (กับ chunk เฉลย)"
        res[m] = (g, u, s)
        print(f"  {m:6s} gold ใน top-5 {g.mean():.2f} | ตอบไม่ทราบ {u.mean():.2f} | {lab} {s.mean():.3f}")
    cmp = {}
    for m in ("N2", "z-max"):
        lo, hi = ci(res[m][2] - res["naive"][2])
        d = res[m][2].mean() - res["naive"][2].mean()
        print(f"  {m} − naive ({lab}): {d:+.3f} ({lo:+.3f}, {hi:+.3f})")
        cmp[f"{m} − naive"] = [round(float(d), 4), round(float(lo), 4), round(float(hi), 4)]  # เพิ่ม 2026-11-28 ให้เอกสารดึงได้
    out[name] = {m: {"gold_in_top5": round(float(v[0].mean()), 3), "unknown": round(float(v[1].mean()), 3),
                     "score": round(float(v[2].mean()), 4)} for m, v in res.items()} | cmp | {"n": len(rows), "metric": lab}
(RESULTS_DIR / "e2e_big_scores.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
