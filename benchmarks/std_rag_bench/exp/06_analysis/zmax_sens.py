"""[นอกแผน] ความไวของ z-max ต่อจำนวนตัวอย่าง K และขนาดผู้สมัคร (pool) บน held-out + z(naive, ±32) บน CRAwLeR — ใช้ cache

[R23] ตรวจ K บนกลุ่ม A เท่านั้น; ที่นี่ดูบน B (20) + C (WangchanX ×2, mldr) + D (9)
K ∈ {200, 1000, ทั้งคลัง}, pool ∈ {30, 100, 300}; ค่าที่ใช้ในรายงาน = K 1,000, pool 100
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/zmax_sens.py
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import local_ctx as lx  # noqa: E402

CACHE = dq.RES / "emb_cache"


def zmax(Sn, S2, K, pool_n, seed=0):
    if K == "all":
        zf = lambda S: (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)
    else:
        zf = lambda S: fr.zsamp(S, K, seed)
    zn, z2 = zf(Sn), zf(S2)
    n = min(pool_n, Sn.shape[1])
    pool = torch.zeros_like(Sn, dtype=torch.bool)
    pool.scatter_(1, Sn.topk(n, dim=1).indices, True); pool.scatter_(1, S2.topk(n, dim=1).indices, True)
    return torch.where(pool, torch.maximum(zn, z2), torch.full_like(Sn, -1e9))


CFG = [(200, 100), (1000, 30), (1000, 100), (1000, 300), ("all", 100), ("all", 10 ** 9)]
rows = {}
for grp, name, key, tag, texts, csp, labels, gold, kind, ml in lx.task_list():
    if grp == "A":
        continue
    d = torch.load(CACHE / f"{tag}.pt")
    labels = np.array(labels)
    acc = {}
    for b in range(0, d["Q"].shape[0], 1000):
        Qb = d["Q"][b:b + 1000].to(dq.DEVICE)
        Sn, S2 = Qb @ d["En"].to(dq.DEVICE).T, Qb @ d["E2"].to(dq.DEVICE).T
        for K, P in CFG:
            acc.setdefault(f"K{K}/pool{P if P < 10 ** 9 else 'all'}", []).append(fr.rank_metric(zmax(Sn, S2, K, P), labels, gold[b:b + 1000], kind))
        acc.setdefault("naive", []).append(fr.rank_metric(Sn, labels, gold[b:b + 1000], kind))
        acc.setdefault("N2", []).append(fr.rank_metric(S2, labels, gold[b:b + 1000], kind))
    rows[f"{grp}|{name}|{key}"] = {k: 100 * float(np.concatenate(v).mean()) for k, v in acc.items()}
best = {n: max(r["naive"], r["N2"]) for n, r in rows.items()}
print(f"held-out B + C + D ({len(rows)} การทดลอง): ค่าเฉลี่ย | เสียเฉลี่ย / มากสุด | แย่กว่า naive สุด")
out = {}
for k in next(iter(rows.values())):
    reg = [best[n] - r[k] for n, r in rows.items()]
    worst = min(r[k] - r["naive"] for r in rows.values())
    print(f"  {k:16s} {np.mean([r[k] for r in rows.values()]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {worst:+5.1f}")
    out[k] = {"mean": round(float(np.mean([r[k] for r in rows.values()])), 2), "regret": [round(float(np.mean(reg)), 2), round(float(np.max(reg)), 2)],
              "worst_vs_naive": round(float(worst), 2)}

# CRAwLeR: z(naive, ±32) จาก cache
import crawler_eval as cw  # noqa: E402
texts, csp, cids = cw.build()
labels = np.array(cids); gold = [[q["chunk_id"]] for q in cw.C["queries"]]
print("\nCRAwLeR-DK nDCG@10: naive / ±32 / N2 / z(n, N2) / z(n, ±32)")
for key in ("J3", "ME5"):
    d = torch.load(CACHE / f"crawler_DK_{key}.pt")
    Q = d["Q"].to(dq.DEVICE)
    S = {k: Q @ d[v].to(dq.DEVICE).T for k, v in (("naive", "En"), ("±32", "M32"), ("N2", "E2"))}
    vals = [fr.rank_metric(S["naive"], labels, gold, "ndcg"), fr.rank_metric(S["±32"], labels, gold, "ndcg"), fr.rank_metric(S["N2"], labels, gold, "ndcg"),
            fr.rank_metric(zmax(S["naive"], S["N2"], 1000, 100), labels, gold, "ndcg"), fr.rank_metric(zmax(S["naive"], S["±32"], 1000, 100), labels, gold, "ndcg")]
    print(f"  {key}: " + " / ".join(f"{100 * v.mean():.1f}" for v in vals))
    out[f"crawler_{key}"] = [round(100 * float(v.mean()), 2) for v in vals]
json.dump(out, open(dq.RES / "zmax_sens.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
