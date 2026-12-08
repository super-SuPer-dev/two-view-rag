"""[นอกแผน] ปิดข้อจำกัดใน REPORT: jina-v3 บน ConTEB mldr และ squad (เคยหยุดเพราะ late ทั้งเอกสารช้าเกิน)
วิธี (ค่าล็อก): naive, N2 (H = 128, m = 32), z(naive, N2) แบบสุ่ม 1,000 + union top-100; nDCG@10; squad / mldr สุ่ม 3,000 คำถามตามเดิม
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/big_j3.py
"""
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
import bounded_late as bl  # noqa: E402
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import threeway as tw  # noqa: E402

ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
T0 = time.time()
R = {}
emb = hl.load("J3")
for name in ["mldr-conteb-eval", "squad-conteb-eval"]:
    t0 = time.time()
    docs, qs = ce.build(name)
    texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    labels = np.array([c for d in docs for c in d["cids"]])
    gold = [[q["chunk_id"]] for q in qs]

    def make():
        ids, tsp = hl.tok_spans(emb, texts, csp)
        return {"Q": emb.encode([q["query"] for q in qs], task="query"),
                "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage"),
                "E2": hl.head_local(emb, ids, tsp, 128, 32)}
    tag = "heldoutC_mldr_J3" if name.startswith("mldr") else "groupD_squad-conteb-eval_J3_n2only"
    d = tw.cached(tag, make)
    M: dict = {}
    En, E2 = d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
    for b in range(0, len(qs), 500):
        Qb = d["Q"][b:b + 500].to(dq.DEVICE)
        Sn, S2 = Qb @ En.T, Qb @ E2.T
        for k, s in (("naive", Sn), ("N2", S2), ("z(n,N2)", tw.zmax_k([Sn, S2]))):
            M.setdefault(k, []).append(fr.rank_metric(s, labels, gold[b:b + 500], "ndcg"))
        del Sn, S2; torch.cuda.empty_cache()
    M = {k: np.concatenate(v) for k, v in M.items()}
    lo, hi = bl.ci(M["z(n,N2)"] - M["naive"])
    print(f"  {name:18s} J3 ({len(labels)} chunk, {len(qs)} q) " + " ".join(f"{k} {100 * v.mean():5.1f}" for k, v in M.items())
          + f" | z − naive {100 * (M['z(n,N2)'].mean() - M['naive'].mean()):+.1f} ({100 * lo:+.1f},{100 * hi:+.1f}) [{time.time() - t0:.0f}s]", flush=True)
    R[name] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()} | {"zmax_vs_naive_CI": [round(100 * lo, 2), round(100 * hi, 2)]}
    del En, E2; torch.cuda.empty_cache()
    (dq.RES / "big_j3.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(f"รวม {time.time() - T0:.0f}s")
