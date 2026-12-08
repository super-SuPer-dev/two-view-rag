"""ยืนยัน N2 + z-max กับชุดที่ไม่เคยใช้เลือกค่า (held-out) โดยไม่ปรับค่าใดๆ

ค่าที่ล็อกไว้ก่อนรัน: N2 = หัว 64 token (J2s) / 128 token (J3) + ±32;
z-max = z-score ต่อ query จากตัวอย่างสุ่ม 1,000 ตัวของแต่ละ index, ผู้สมัคร = union top-100
ชุด: ConTEB us-presidents, scientists, companies, physicists, authors, dates, tech-qa, maritime-qa (J2s, J3)
     BEIR FiQA fixed 256 (J2s)
เทียบ: naive / late ทั้งเอกสาร / N2 / z-max

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/heldout.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion3 as f3  # noqa: E402
import fusion_topn as ft  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402

ce.DATA = json.loads((dq.DATA / "conteb_heldout.json").read_text(encoding="utf-8"))
SETS = ["us-presidents", "scientists", "companies", "physicists", "authors", "dates", "tech-qa", "maritime-qa"]
T0 = time.time()
R, regrets = {}, []


def row(name, S, cmp_full=True):
    best = max(S["naive"].mean(), S["N2"].mean())
    lo, hi = bl.ci(S["z-max"] - S["naive"])
    line = f"  {name:26s} " + " ".join(f"{k} {100 * v.mean():5.1f}" for k, v in S.items())
    line += f" | z-max − naive {100 * (S['z-max'].mean() - S['naive'].mean()):+5.1f} ({100 * lo:+.1f},{100 * hi:+.1f})"
    line += f" | เสีย {100 * (best - S['z-max'].mean()):.1f}"
    print(line, flush=True)
    regrets.append(100 * (best - S["z-max"].mean()))
    R[name] = {k: round(100 * float(v.mean()), 2) for k, v in S.items()} | {"zmax_vs_naive_CI": [round(100 * lo, 2), round(100 * hi, 2)]}


def conteb(emb, key, name, H):
    docs, qs = ce.build(name)
    texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    cids = np.array([c for d in docs for c in d["cids"]])
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["query"] for q in qs], task="query").to(dq.DEVICE)
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage").to(dq.DEVICE)
    E2 = hl.head_local(emb, ids, tsp, H, 32).to(dq.DEVICE)
    Ef = torch.from_numpy(np.concatenate(dq.late_pool(emb, texts, csp))).to(dq.DEVICE)
    Sn, S2, Sf = Q @ En.T, Q @ E2.T, Q @ Ef.T

    def m(S):
        top = S.topk(min(10, S.shape[1]), dim=1).indices.cpu().numpy()
        return np.array([next((1 / math.log2(i + 2) for i, x in enumerate(cids[r]) if x == q["chunk_id"]), 0.0) for r, q in zip(top, qs)])
    row(f"{name} / {key}", {"naive": m(Sn), "late": m(Sf), "N2": m(S2), "z-max": m(ft.zmax_sampled(Sn, S2, 1000))})


if __name__ == "__main__":
    print("(ConTEB nDCG@10 ×100; เสีย = ตัวที่ดีกว่าระหว่าง naive/N2 − z-max)")
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        print(f"\n== {key}", flush=True)
        for s in SETS:
            conteb(emb, key, s, H); torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()
    print("\n== BEIR FiQA fixed 256 / J2s (late ทั้งเอกสาร = 33.84 จาก paper_repro)", flush=True)
    f3.beir_task("J2s", "FiQA", "fixed", 64)  # สร้าง cache + พิมพ์ผลแบบ z ทั้งคลัง
    Dn, D2, metric = ft.beir_rows("beir_FiQA_J2s_fixed", "FiQA")
    vn, v2, vz = metric(Dn), metric(D2), metric(ft.zmax_sampled(Dn, D2, 1000))
    regrets.append(100 * (max(vn, v2) - vz))
    R["FiQA/J2s"] = {"naive": round(100 * vn, 2), "N2": round(100 * v2, 2), "z-max": round(100 * vz, 2), "late": 33.84}
    print(f"  FiQA / J2s (สุ่ม 1,000)        naive {100 * vn:.1f} N2 {100 * v2:.1f} z-max {100 * vz:.1f} late 33.8 | เสีย {regrets[-1]:.1f}")
    print(f"\nเสียเฉลี่ย {np.mean(regrets):.2f} / เสียมากสุด {np.max(regrets):.2f} จุด ({len(regrets)} การทดลอง)")
    R["summary"] = {"mean_regret": round(float(np.mean(regrets)), 2), "max_regret": round(float(np.max(regrets)), 2), "n": len(regrets)}
    (dq.RES / "heldout.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
