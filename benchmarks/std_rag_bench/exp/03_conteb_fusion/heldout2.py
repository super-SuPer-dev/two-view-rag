"""ยืนยันด้านที่ z-max "ปกป้อง" เมื่อ naive ดีกว่า: ชุดที่ไม่เคยใช้เลือกค่าและคาดว่า chunk ครบในตัว

ค่าล็อกเหมือน heldout.py (N2 = หัว 64 (J2s, mE5) / 128 (J3) + ±32; z-max = ตัวอย่างสุ่ม 1,000 + ผู้สมัคร top-100)
  WangchanX-Legal-ThaiCCL train: สุ่ม 2,000 คำถามที่ไม่ซ้ำ NitiBench test, คลัง 5,127 มาตรา, MRR@10 (mE5, J3)
  Qasper (ภายใน paper): z-score จาก paragraph ของ paper นั้น แล้ว max, EvRecall@300 (J2s, J3)
  ConTEB mldr: nDCG@10 (J2s)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/heldout2.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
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
import fusion_topn as ft  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402  (ME5)
import size_sweep as ss  # noqa: E402

T0 = time.time()
R, regrets = {}, []


def row(name, S):
    best = max(S["naive"].mean(), S["N2"].mean())
    lo, hi = bl.ci(S["z-max"] - S["naive"])
    regrets.append(100 * (best - S["z-max"].mean()))
    print(f"  {name:28s} " + " ".join(f"{k} {100 * v.mean():5.1f}" for k, v in S.items())
          + f" | z-max − naive {100 * (S['z-max'].mean() - S['naive'].mean()):+5.1f} ({100 * lo:+.1f},{100 * hi:+.1f})"
          + f" | เสีย {regrets[-1]:.1f}", flush=True)
    R[name] = {k: round(100 * float(v.mean()), 2) for k, v in S.items()} | {"zmax_vs_naive_CI": [round(100 * lo, 2), round(100 * hi, 2)]}


def wangchanx(key, H, ml):
    emb = lc.Embedder(key) if key == "ME5" else hl.load(key)
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    qs = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    texts, csp = [], []
    for law in N["laws"]:
        t, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                t += "\n\n"
            pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
        texts.append(t); csp.append(pr)
    gids = np.array([s["idx"] for law in N["laws"] for s in law["sections"]])
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["q"] for q in qs], task="query", max_length=ml).to(dq.DEVICE)
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml).to(dq.DEVICE)
    E2 = hl.head_local(emb, ids, tsp, H, 32, ml).to(dq.DEVICE)
    Sn, S2 = Q @ En.T, Q @ E2.T

    def m(S):
        top = S.topk(10, dim=1).indices.cpu().numpy()
        return np.array([next((1 / (i + 1) for i, x in enumerate(gids[r]) if x in set(q["gold"])), 0.0) for r, q in zip(top, qs)])
    row(f"WangchanX (ไทย) / {key}", {"naive": m(Sn), "N2": m(S2), "z-max": m(ft.zmax_sampled(Sn, S2, 1000))})
    del emb; gc.collect(); torch.cuda.empty_cache()


def qasper(key, H):
    emb = hl.load(key)
    dq.fix_nomic_rotary(emb)
    texts, csp = [d["text"] for d in ss.docs], [d["pr"] for d in ss.docs]
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    En = bl.split(emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage").numpy(), csp)
    E2 = bl.split(hl.head_local(emb, ids, tsp, H, 32).numpy(), csp)

    def ev(scorefn):
        out = []
        for qi, q in enumerate(ss.qs):
            d, sp = ss.docs[q["pid"]], csp[q["pid"]]
            order = np.argsort(-scorefn(q["pid"], qi))
            cov = ss.cover(d, [sp[i] for i in order], 300)
            out.append(np.mean([cov[d["pr"][g][0]:d["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
        return np.array(out)
    zs = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # z จาก paragraph ใน paper เดียวกัน
    row(f"Qasper (ภายใน paper) / {key}", {"naive": ev(lambda p, i: En[p] @ Q[i]), "N2": ev(lambda p, i: E2[p] @ Q[i]),
                                         "z-max": ev(lambda p, i: np.maximum(zs(En[p] @ Q[i]), zs(E2[p] @ Q[i])))})
    del emb; gc.collect(); torch.cuda.empty_cache()


def mldr(key, H):
    emb = hl.load(key)
    docs, qs = ce.build("mldr-conteb-eval")
    texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    cids = np.array([c for d in docs for c in d["cids"]])
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["query"] for q in qs], task="query").to(dq.DEVICE)
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage").to(dq.DEVICE)
    E2 = hl.head_local(emb, ids, tsp, H, 32).to(dq.DEVICE)
    Sn, S2 = Q @ En.T, Q @ E2.T

    def m(S):
        top = S.topk(10, dim=1).indices.cpu().numpy()
        return np.array([next((1 / math.log2(i + 2) for i, x in enumerate(cids[r]) if x == q["chunk_id"]), 0.0) for r, q in zip(top, qs)])
    row(f"ConTEB mldr / {key}", {"naive": m(Sn), "N2": m(S2), "z-max": m(ft.zmax_sampled(Sn, S2, 1000))})
    del emb; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    print("(×100; เสีย = ตัวที่ดีกว่าระหว่าง naive/N2 − z-max)")
    wangchanx("ME5", 64, 512); wangchanx("J3", 128, 8192)
    qasper("J2s", 64); qasper("J3", 128)
    mldr("J2s", 64)
    print(f"\nเสียเฉลี่ย {np.mean(regrets):.2f} / เสียมากสุด {np.max(regrets):.2f} จุด ({len(regrets)} การทดลอง)")
    R["summary"] = {"mean_regret": round(float(np.mean(regrets)), 2), "max_regret": round(float(np.max(regrets)), 2)}
    (dq.RES / "heldout2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
