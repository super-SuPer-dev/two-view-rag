"""[นอกแผน] O10b: กฎระดับคลังแบบระมัดระวัง — ค่าเริ่มต้น z(naive, N2) เสมอ เปลี่ยนเป็นตัวอื่นเมื่อสถิติเกินเกณฑ์เท่านั้น
(ต่อจาก corpus_select.py: กฎที่ค้นได้อิสระเลือก N2 เป็นค่าเริ่มต้นและพังบน mldr J3) ใช้ results/corpus_select.json; ไม่ใช้ GPU
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import json, sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
R = json.loads((Path(__file__).resolve().parents[2] / "results" / "corpus_select.json").read_text(encoding="utf-8"))
K, rows = list(R), list(R.values())
STATS, ALT = ["first_gap", "overlap", "samedoc", "cos"], ["re-N2", "N2", "re-zsum", "naive"]

def summ(sel):
    sc = np.array([r["score"][sel[k]] for k, r in R.items() if k in sel])
    best = np.array([max(r["score"]["naive"], r["score"]["N2"]) for k, r in R.items() if k in sel])
    nv = np.array([r["score"]["naive"] for k, r in R.items() if k in sel])
    return sc.mean(), (best - sc).mean(), (best - sc).max(), (sc - nv).min()

def pick(rule, r):
    s, sign, tau, y = rule
    return y if s and sign * r["stats"][s] >= sign * tau else "z"

def fit(keys, obj):
    best, bv = (None, 1, 0, "z"), None
    cands = [(None, 1, 0, "z")] + [(s, sg, t, y) for s in STATS for sg in (1, -1) for y in ALT for t in sorted({R[k]["stats"][s] for k in keys})]
    for rule in cands:
        m, rm, rx, vn = summ({k: pick(rule, R[k]) for k in keys})
        v = -rm if obj == "mean" else (-(rm + rx) if obj == "mean+max" else min(vn, 0) * 10 - rm)  # "safe": ลงโทษการแย่กว่า naive หนัก
        if bv is None or v > bv + 1e-9:
            best, bv = rule, v
    return best

fmt = lambda r: "z ตลอด" if r[0] is None else f"z; ถ้า {r[0]} {'≥' if r[1] > 0 else '≤'} {r[2]:.3f} ใช้ {r[3]}"
base_all = summ({k: "z" for k in K}); base_nA = summ({k: "z" for k in K if not k.startswith("A|")})
print(f"z ตลอด: ทั้งหมด {base_all[0]:.1f} | {base_all[1]:.2f} / {base_all[2]:.2f} | {base_all[3]:+.1f}   ไม่ใช่ A {base_nA[0]:.1f} | {base_nA[1]:.2f} / {base_nA[2]:.2f} | {base_nA[3]:+.1f}")
fams = sorted({r["family"] for r in rows})
for obj in ("mean", "mean+max", "safe"):
    rA = fit([k for k in K if k.startswith("A|")], obj)
    s = summ({k: pick(rA, R[k]) for k in K if not k.startswith("A|")})
    print(f"\n[{obj}] P1 เลือกบน A: {fmt(rA)} → ไม่ใช่ A {s[0]:.1f} | {s[1]:.2f} / {s[2]:.2f} | {s[3]:+.1f}")
    sel, ch = {}, {}
    for f in fams:
        rf = fit([k for k in K if R[k]["family"] != f], obj); ch[fmt(rf)] = ch.get(fmt(rf), 0) + 1
        sel |= {k: pick(rf, R[k]) for k in K if R[k]["family"] == f}
    s = summ(sel)
    print(f"  P2 LODO ({len(fams)} ชุด): {s[0]:.1f} | {s[1]:.2f} / {s[2]:.2f} | {s[3]:+.1f}")
    for v, c in sorted(ch.items(), key=lambda x: -x[1])[:3]:
        print(f"     {c}/{len(fams)}: {v}")
    worst = sorted(K, key=lambda k: R[k]["score"][sel[k]] - R[k]["score"]["naive"])[:3]
    print("     แย่กว่า naive มากสุด: " + ", ".join(f"{k} ({sel[k]} {R[k]['score'][sel[k]] - R[k]['score']['naive']:+.1f})" for k in worst))
    sw = [k for k in K if sel[k] != "z"]
    print(f"     เปลี่ยนจาก z {len(sw)} / {len(K)} การทดลอง: ได้เพิ่มรวม {sum(R[k]['score'][sel[k]] - R[k]['score']['z'] for k in sw):+.1f}, เสียมากสุด {min([R[k]['score'][sel[k]] - R[k]['score']['z'] for k in sw] or [0]):+.1f}")
print("\nเส้นโค้ง: z; ถ้า first_gap ≥ τ ใช้ re-N2 (ทุกการทดลอง)")
for t in (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
    s = summ({k: ("re-N2" if R[k]["stats"]["first_gap"] >= t else "z") for k in K})
    n = sum(R[k]["stats"]["first_gap"] >= t for k in K)
    print(f"  τ {t:.2f} (เปลี่ยน {n:2d}): {s[0]:.1f} | {s[1]:.2f} / {s[2]:.2f} | {s[3]:+.1f}")
