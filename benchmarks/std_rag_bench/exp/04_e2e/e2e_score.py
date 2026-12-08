"""ให้คะแนนผล end-to-end (results/e2e_answers.json)

  - gold_in_top5: chunk เฉลยอยู่ใน context ที่ส่งให้ LLM หรือไม่
  - F1 (token) เทียบคำตอบอ้างอิง: covid-qa (อังกฤษ), NitiBench (ไทย ตัดคำด้วย pythainlp newmm)
  - ตอบว่าไม่ทราบ (unknown / ไม่ทราบ)
  - ไฟล์สำหรับตรวจด้วยคน: results/e2e_review.md (เฉพาะคำถามที่คำตอบต่างกันระหว่างวิธี)

ใช้: uv run python exp/04_e2e/e2e_score.py
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/04_e2e/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pythainlp.tokenize import word_tokenize

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
A = json.loads((HERE / "results" / "e2e_answers.json").read_text(encoding="utf-8"))
REFS = json.loads((HERE / "data" / "e2e_refs.json").read_text(encoding="utf-8"))
METHODS = ["naive", "N2", "z-max"]


def toks(s, th):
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


review = ["# คำถามที่คำตอบต่างกันระหว่างวิธี (ใช้ตรวจด้วยคน)\n"]
OUT = {}  # เพิ่ม 2026-11-28: เก็บทุกตัวเลขที่พิมพ์ลง results/e2e_scores.json
for name, rows in A.items():
    th = name == "niti"
    ref = REFS.get(name, {})
    print(f"\n== {name} ({len(rows)} คำถาม)")
    J = OUT[name] = {"n": len(rows)}
    for m in METHODS:
        g = np.mean([r[m]["gold_in_top5"] for r in rows])
        u = np.mean([unknown(r[m]["answer"]) for r in rows])
        line = f"  {m:6s} gold ใน top-5 {g:.2f} | ตอบไม่ทราบ {u:.2f}"
        J[m] = {"gold_in_top5": float(g), "unknown": float(u)}
        if ref:
            J[m]["f1"] = float(np.mean([f1(r[m]['answer'], ref[r['q']], th) for r in rows]))
            line += f" | F1 {J[m]['f1']:.3f}"
        print(line)
    diff = [r for r in rows if len({r[m]["answer"] for m in METHODS}) > 1]
    J["n_answers_differ"] = len(diff)
    print(f"  คำตอบต่างกันระหว่างวิธี: {len(diff)} / {len(rows)} คำถาม")
    review.append(f"\n## {name}: {len(diff)} คำถามที่คำตอบต่างกัน\n")
    for i, r in enumerate(diff, 1):
        review.append(f"\n### {name}-{i}. {r['q']}\n")
        if ref:
            review.append(f"- **คำตอบอ้างอิง:** {ref[r['q']][:400]}\n")
        review.append(f"- **chunk เฉลย:** {(r['gold_chunks'][0] if r['gold_chunks'] else '')[:500]}\n")
        for m in METHODS:
            review.append(f"- **{m}** (gold ใน top-5: {r[m]['gold_in_top5']}): {r[m]['answer'][:400]}\n")
(HERE / "results" / "e2e_review.md").write_text("".join(review), encoding="utf-8")
(HERE / "results" / "e2e_scores.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
print("\nไฟล์ตรวจด้วยคน: results/e2e_review.md")
