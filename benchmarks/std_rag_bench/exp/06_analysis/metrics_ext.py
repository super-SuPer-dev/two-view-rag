"""[นอกแผน] O13: เพิ่มตัววัดแบบที่งาน chunking อื่นใช้ (SmartChunk: Recall@5, LitSeg: MRR / Hit@k, QESChunker: complete-evidence recall)
ให้ครอบคลุมทุกการทดลองที่มี embedding (69 การทดลองของ [R44] + 63 ของ [R45]) — คำนวณจาก cache ไม่ encode ใหม่

ตัววัดต่อ query (×100):
  nDCG@10 (ตัวหลักเดิม; NitiBench / WangchanX เดิมใช้ MRR@10), MRR@10, Hit@1 / Hit@3 / Hit@5 / Hit@10 (มีเฉลยอย่างน้อย 1 ตัวใน top-k),
  Recall@5 / Recall@10 (สัดส่วนเฉลยที่อยู่ใน top-k), Complete@10 (เฉลย*ทุกตัว*อยู่ใน top-10 — แบบ complete-evidence recall)
  ชุดที่เฉลยมีตัวเดียว Hit@k = Recall@k = Complete@k; ต่างกันเฉพาะชุดที่มีหลายเฉลย (esg-reports, NitiBench / WangchanX)
วิธี: naive, N2, z(naive, N2), re-N2, กฎระดับคลัง (z; first_gap ≥ 0.30 → re-N2) — first_gap อ่านจาก results/corpus_select.json / validate_rule.json

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/metrics_ext.py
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
import fusion_route as fr  # noqa: E402
import threeway as tw  # noqa: E402
import validate_rule as vr  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
TAU = 0.30
MET = ["nDCG@10", "MRR@10", "Hit@1", "Hit@3", "Hit@5", "Hit@10", "Recall@5", "Recall@10", "Complete@10"]
METHODS = ["naive", "N2", "z", "re-N2", "กฎ"]


def metrics(S, labels, gold):
    top = S.topk(min(10, S.shape[1]), dim=1).indices.cpu().numpy()
    out = {m: [] for m in MET}
    for r, g in zip(top, gold):
        g = set(g)
        hit = [x in g for x in labels[r]]
        first = next((i for i, h in enumerate(hit) if h), None)
        dcg = sum(1 / np.log2(i + 2) for i, h in enumerate(hit) if h)
        out["nDCG@10"].append(dcg / sum(1 / np.log2(i + 2) for i in range(min(10, len(g)))))
        out["MRR@10"].append(0.0 if first is None else 1 / (first + 1))
        for k in (1, 3, 5, 10):
            out[f"Hit@{k}"].append(float(any(hit[:k])))
        n5, n10 = len(set(labels[r[:5]]) & g), len(set(labels[r]) & g)
        out["Recall@5"].append(n5 / len(g)); out["Recall@10"].append(n10 / len(g))
        out["Complete@10"].append(float(n10 == len(g)))
    return {m: np.array(v) for m, v in out.items()}


def evaluate(tag, csp, labels, gold, first_gap):
    d = torch.load(CACHE / f"{tag}.pt")
    doc_t = torch.from_numpy(np.concatenate([[i] * len(sp) for i, sp in enumerate(csp)])).to(dq.DEVICE)
    labels_a = np.array(labels)
    En, E2 = d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
    acc: dict = {}
    for b in range(0, d["Q"].shape[0], cs.BS):
        Q = d["Q"][b:b + cs.BS].to(dq.DEVICE)
        Sn, S2 = Q @ En.T, Q @ E2.T
        Sz = tw.zmax_k([Sn, S2])
        S = {"naive": Sn, "N2": S2, "z": Sz, "re-N2": cs.rerank(Sz, S2, doc_t)}
        S["กฎ"] = S["re-N2"] if first_gap >= TAU else S["z"]
        for k, s in S.items():
            for m, v in metrics(s, labels_a, gold[b:b + cs.BS]).items():
                acc.setdefault(k, {}).setdefault(m, []).append(v)
        del S, Sn, S2, Sz; torch.cuda.empty_cache()
    del En, E2; torch.cuda.empty_cache()
    return {k: {m: round(100 * float(np.concatenate(v).mean()), 2) for m, v in mm.items()} for k, mm in acc.items()}


def val_tasks():
    for key, ml in vr.MODELS:
        for grp, name, data in vr.sets():
            ce.DATA = data
            docs, qs = ce.build(name)
            yield (f"{grp}|{name}|{key}", f"val_{name.replace(':', '_')}_{key}", [d["spans"] for d in docs],
                   [c for d in docs for c in d["cids"]], [q.get("gold", [q["chunk_id"]]) for q in qs])
    ce.DATA = fr.nt.DATA


def main():
    out_f = dq.RES / "metrics_ext.json"
    R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    fg = json.loads((dq.RES / "corpus_select.json").read_text(encoding="utf-8"))
    fg_v = json.loads((dq.RES / "validate_rule.json").read_text(encoding="utf-8"))
    jobs = [("R44|" + f"{g}|{n}|{k}", tag, c, l, gd, fg[f"{g}|{n}|{k}"]["stats"]["first_gap"])
            for g, n, k, tag, c, l, gd, _ in cs.all_tasks()]
    jobs += [("R45|" + k, tag, c, l, gd, fg_v[k]["stats"]["first_gap"]) for k, tag, c, l, gd in val_tasks()]
    for k, tag, c, l, gd, f in jobs:
        if k in R:
            continue
        t0 = time.time()
        R[k] = evaluate(tag, c, l, gd, f) | {"multi_gold": float(np.mean([len(x) > 1 for x in gd]))}
        print(f"  {k:46s} " + " ".join(f"{m} {R[k][m]['nDCG@10']:5.1f}" for m in METHODS) + f"  [{time.time() - t0:.0f}s]", flush=True)
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for label, keys in (("R44 (69)", [k for k in R if k.startswith("R44|")]), ("R45 โมเดลใหม่ (63)", [k for k in R if k.startswith("R45|")]),
                        ("ทั้งหมด (132)", list(R)), ("ชุดที่มีหลายเฉลย", [k for k in R if R[k]["multi_gold"] > 0.2])):
        print(f"\n== {label}: ค่าเฉลี่ยของแต่ละตัววัด (×100)")
        print("  " + " " * 7 + " ".join(f"{m:>11s}" for m in MET))
        for meth in METHODS:
            print(f"  {meth:6s} " + " ".join(f"{np.mean([R[k][meth][m] for k in keys]):11.1f}" for m in MET))
        best = {m: [max(R[k]['naive'][m], R[k]['N2'][m]) for k in keys] for m in MET}
        print("  กรณีแย่สุดเทียบ naive (จุด):")
        for meth in ("z", "re-N2", "กฎ"):
            print(f"  {meth:6s} " + " ".join(f"{min(R[k][meth][m] - R[k]['naive'][m] for k in keys):+11.1f}" for m in MET))
        print("  เสียเทียบ max(naive, N2) มากสุด:")
        for meth in ("z", "กฎ"):
            print(f"  {meth:6s} " + " ".join(f"{max(b - R[k][meth][m] for b, k in zip(best[m], keys)):11.1f}" for m in MET))
    print(f"\nรวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
