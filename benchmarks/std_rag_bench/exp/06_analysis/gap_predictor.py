"""[นอกแผน] TODO #31: ช่องว่าง cosine ของ naive (เอกสารเดียวกัน − ต่างเอกสาร) ทำนายได้ไหมว่าคลังไหนต้องใช้บริบท (ไม่ใช้เฉลย, ไม่ใช้ query)

ทำไม: [R59] football (บริบทช่วย) ช่องว่างแคบ, NitiBench (บริบทไม่ช่วย) กว้างกว่า — สมมติฐาน: chunk ที่ไม่บอกตัวตนของเอกสาร → ช่องว่างแคบ → บริบทช่วย
เปิดเผย: สมมติฐานนี้ตั้งจากการดูสองชุดนั้น (football, NitiBench กับ J3) และ**ยังไม่ได้คำนวณช่องว่างของการทดลองอื่น**
สถิติ 4 ตัวที่ [R44] เคยใช้ (first_gap, overlap, samedoc, cos) ไม่มีตัวนี้

---- ล็อกก่อนรัน (commit ก่อนคำนวณ) ----
gap = ค่าเฉลี่ย cosine ของคู่ chunk ในเอกสารเดียวกัน − ของคู่ต่างเอกสาร (embedding naive ที่เก็บไว้; สุ่มชนิดละ 20,000 คู่, seed 0,
      คู่ในเอกสารถ่วงตามจำนวนคู่ของเอกสาร)  คลังที่มีเอกสารเดียวหรือไม่มีเอกสารใดมี ≥ 2 chunk = "คำนวณไม่ได้"
ข้อมูล: การทดลองของ [R44] (results/corpus_select.json; ใช้เลือกค่า) และของ [R45] (results/validate_rule.json; โมเดลใหม่ ใช้ยืนยัน)
        คะแนน naive / N2 / z ใช้ตามไฟล์เดิม ไม่คำนวณใหม่
H1 (หลัก):  Spearman(gap, N2 − naive) บนการทดลองของ [R44] ที่คำนวณ gap ได้ ≤ −0.5
H2 (กฎ):    "ถ้า gap < τ ใช้ N2 ไม่งั้นใช้ naive" (คลังที่คำนวณไม่ได้ใช้ z)  เลือก τ บน [R44] ให้ค่าเฉลี่ยสูงสุด (เสมอ = τ ต่ำสุด)
            ผ่านบน [R45] เมื่อ ค่าเฉลี่ย ≥ ของ z-max และ แย่กว่า naive สุด ต่ำกว่าของ z-max ไม่เกิน 1.0 จุด
รายงานประกอบ (ไม่ใช้ตัดสิน): Spearman บน [R45]; Spearman ระดับชุดข้อมูล (เฉลี่ยข้ามโมเดล) เพราะการทดลองชุดเดียวกันไม่เป็นอิสระต่อกัน;
  leave-one-dataset-out ของกฎบน [R44]; กฎสำรวจ "gap < τ ใช้ N2 ไม่งั้น z"
-----------------------------------------

ใช้ (จาก std_rag_bench/): ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/gap_predictor.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import corpus_select as cs  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import validate_rule as vr  # noqa: E402

N_PAIR = 20000
CACHE = dq.RES / "emb_cache"


def gap(E, sizes):
    """(gap, same, diff) หรือ None; E = embedding naive เรียงตามเอกสาร, sizes = จำนวน chunk ต่อเอกสาร"""
    sizes = np.array(sizes)
    if (sizes > 0).sum() < 2 or sizes.max() < 2:
        return None
    E = torch.nn.functional.normalize(E.float(), dim=-1).to(dq.DEVICE)
    start = np.concatenate([[0], np.cumsum(sizes)])
    doc = np.repeat(np.arange(len(sizes)), sizes)
    assert len(doc) == len(E)
    rng = np.random.default_rng(0)
    multi = np.where(sizes > 1)[0]
    w = (sizes[multi] * (sizes[multi] - 1)).astype(float)
    d = rng.choice(multi, N_PAIR, p=w / w.sum())
    i = rng.integers(0, sizes[d])
    j = (i + 1 + rng.integers(0, sizes[d] - 1)) % sizes[d]          # อีกตัวในเอกสารเดียวกัน ไม่ซ้ำตัวเอง
    same = np.stack([start[d] + i, start[d] + j], 1)
    diff = rng.integers(0, len(doc), (20 * N_PAIR, 2))
    diff = diff[doc[diff[:, 0]] != doc[diff[:, 1]]][:N_PAIR]

    def mean_cos(p):
        t = torch.from_numpy(p).to(dq.DEVICE)
        return float((E[t[:, 0]] * E[t[:, 1]]).sum(1).mean())
    s, f = mean_cos(same), mean_cos(diff)
    return round(s - f, 5), round(s, 5), round(f, 5)


def rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x)); r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return round(float(np.corrcoef(rank(a), rank(b))[0, 1]), 4)


def pick(row, tau, other="naive"):
    if row["gap"] is None:
        return "z"
    return "N2" if row["gap"] < tau else other


def summ(rows, choose):
    sc = np.array([r["score"][choose(r)] for r in rows])
    best = np.array([max(r["score"]["naive"], r["score"]["N2"]) for r in rows])
    nv = np.array([r["score"]["naive"] for r in rows])
    return {"mean": round(float(sc.mean()), 3), "regret_mean": round(float((best - sc).mean()), 3),
            "regret_max": round(float((best - sc).max()), 2), "worst_vs_naive": round(float((sc - nv).min()), 2), "n": len(rows)}


def fit(rows, other="naive"):
    g = sorted({r["gap"] for r in rows if r["gap"] is not None})
    taus = [g[0] - 1e-6] + [(a + b) / 2 for a, b in zip(g, g[1:])] + [g[-1] + 1e-6]
    return max(taus, key=lambda t: (summ(rows, lambda r: pick(r, t, other))["mean"], -t))


def main():
    T0 = time.time()
    old44 = json.loads((dq.RES / "corpus_select.json").read_text(encoding="utf-8"))
    old45 = json.loads((dq.RES / "validate_rule.json").read_text(encoding="utf-8"))
    rows: dict = {"R44": {}, "R45": {}}
    for grp, name, key, tag, csp, labels, gold, kind in cs.all_tasks():
        k = f"{grp}|{name}|{key}"
        if k not in old44:
            continue
        g = gap(torch.load(CACHE / f"{tag}.pt")["En"], [len(s) for s in csp])
        rows["R44"][k] = {**old44[k], "gap": None if g is None else g[0], "same": None if g is None else g[1], "diff": None if g is None else g[2]}
    keys45 = sorted({k.split("|")[2] for k in old45})
    for model in keys45:
        for grp, name, data in vr.sets():
            k = f"{grp}|{name}|{model}"
            if k not in old45:
                continue
            cs.ce.DATA = data
            docs, _ = cs.ce.build(name)
            g = gap(torch.load(CACHE / f"val_{name.replace(':', '_')}_{model}.pt")["En"], [len(d["spans"]) for d in docs])
            rows["R45"][k] = {**old45[k], "gap": None if g is None else g[0], "same": None if g is None else g[1], "diff": None if g is None else g[2]}
    assert len(rows["R44"]) == len(old44) and len(rows["R45"]) == len(old45), (len(rows["R44"]), len(old44), len(rows["R45"]), len(old45))
    R = {"per_exp": rows, "summary": {}}
    S = R["summary"]
    for split, rs in rows.items():
        ok = [r for r in rs.values() if r["gap"] is not None]
        fam: dict = {}
        for r in ok:
            fam.setdefault(r["family"], []).append((r["gap"], r["score"]["N2"] - r["score"]["naive"]))
        S[split] = {"n": len(rs), "n_defined": len(ok), "n_family": len(fam),
                    "spearman": spearman([r["gap"] for r in ok], [r["score"]["N2"] - r["score"]["naive"] for r in ok]),
                    "spearman_family": spearman([np.mean([a for a, _ in v]) for v in fam.values()], [np.mean([b for _, b in v]) for v in fam.values()])}
    tr, te = list(rows["R44"].values()), list(rows["R45"].values())
    for label, other in (("rule", "naive"), ("rule_explore_z", "z")):
        tau = fit(tr, other)
        fams = sorted({r["family"] for r in tr})
        loo = {}
        for f in fams:
            t = fit([r for r in tr if r["family"] != f], other)
            for r in tr:
                if r["family"] == f:
                    loo[id(r)] = pick(r, t, other)
        S[label] = {"tau": round(float(tau), 4), "train": summ(tr, lambda r: pick(r, tau, other)), "loo": summ(tr, lambda r: loo[id(r)]),
                    "test": summ(te, lambda r: pick(r, tau, other))}
    for split, rs in (("train", tr), ("test", te)):
        S[f"base_{split}"] = {m: summ(rs, lambda r, m=m: m) for m in ("naive", "N2", "z")}
    t, z = S["rule"]["test"], S["base_test"]["z"]
    S["verdict"] = {"H1": {"spearman": S["R44"]["spearman"], "pass": S["R44"]["spearman"] <= -0.5},
                    "H2": {"mean_diff_vs_z": round(t["mean"] - z["mean"], 3), "worst_diff_vs_z": round(t["worst_vs_naive"] - z["worst_vs_naive"], 2),
                           "pass": bool(t["mean"] >= z["mean"] - 1e-9 and t["worst_vs_naive"] >= z["worst_vs_naive"] - 1.0)}}
    (dq.RES / "gap_predictor.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in S.items():
        print(f"  {k}: {json.dumps(v, ensure_ascii=False)}", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
