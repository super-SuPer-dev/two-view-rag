"""งาน 4: ยืนยันกับกลุ่ม D — ชุดที่ไม่เคยดูเลย ค่าทั้งหมดล็อกไว้ก่อนรัน

ชุด: ConTEB us_constitution test_8k / hard_test_8k, narrative_qa_non_0 (สุ่ม 3,000 คำถาม), football-max (hard_queries),
     squad-conteb-eval (152,586 chunk; J2s เท่านั้นเพราะใหญ่; สุ่ม 3,000 คำถาม)
โมเดล: J2s (H = 64), J3 (H = 128); m = 32
วิธี (ล็อก): naive, N2, P-pool, P-text, z(n,N2) [วิธีที่แนะนำ], z(n,Pp,N2), head-min (กฎ chunk แรก [R32]) — z แบบสุ่ม 1,000 + union top-100
รายงานเพิ่ม: แยกคำถามที่เฉลยเป็น chunk แรก

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/groupD.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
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
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import head_rule as hr  # noqa: E402
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
D = json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
D["squad-conteb-eval"] = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))["squad-conteb-eval"]
SETS = [("us_constitution:test_8k", ("J2s", "J3")), ("us_constitution:hard_test_8k", ("J2s", "J3")),
        ("narrative_qa_non_0:train", ("J2s", "J3")), ("football-max:train", ("J2s", "J3")), ("squad-conteb-eval", ("J2s",))]
KEYS = ["naive", "N2", "P-pool", "P-text", "z(n,N2)", "z(n,Pp,N2)", "head-min"]


def methods(S, first):
    out = {k: S[k] for k in ("naive", "N2", "P-pool", "P-text")}
    out["z(n,N2)"] = tw.zmax_k([S["naive"], S["N2"]])
    out["z(n,Pp,N2)"] = tw.zmax_k([S["naive"], S["P-pool"], S["N2"]])
    out["head-min"] = hr.variants(S["naive"], S["N2"], first)["head-min"]
    return out


def main():
    ce.DATA = D
    R, rows, firstacc = {}, [], {}
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        for name, keys in SETS:
            if key not in keys:
                continue
            t0 = time.time()
            docs, qs = ce.build(name)
            texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
            cids = [c for x in docs for c in x["cids"]]

            def make():
                ids, tsp = hl.tok_spans(emb, texts, csp)
                ct = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
                return {"Q": emb.encode([q["query"] for q in qs], task="query"),
                        "En": emb.encode(ct, task="passage"), "E2": hl.head_local(emb, ids, tsp, H, 32),
                        "EP0": hl.head_local(emb, ids, tsp, H, 0),
                        "EP": emb.encode(tw.prefixed_texts(emb.tok, ids, tsp, ct, H), task="passage")}
            d = tw.cached(f"groupD_{name.replace(':', '_')}_{key}", make)
            E = {k: d[v].to(dq.DEVICE) for k, v in (("naive", "En"), ("N2", "E2"), ("P-pool", "EP0"), ("P-text", "EP"))}
            first = hr.first_from_cids(cids)
            gold = [q.get("gold", [q["chunk_id"]]) for q in qs]
            labels = np.array(cids)
            M: dict = {}
            for b in range(0, len(qs), 500):  # ทีละ 500 คำถาม (squad 152k chunk ใส่ GPU ทั้งหมดไม่พอ); z ต่อ query จึงไม่เปลี่ยน
                Qb = d["Q"][b:b + 500].to(dq.DEVICE)
                S = {k: Qb @ e.T for k, e in E.items()}
                for k, v in methods(S, first).items():
                    M.setdefault(k, []).append(fr.rank_metric(v, labels, gold[b:b + 500], "ndcg"))
                del S; torch.cuda.empty_cache()
            M = {k: np.concatenate(v) for k, v in M.items()}
            del E
            first_labels = set(labels[first].tolist())
            gfirst = np.array([any(g in first_labels for g in gs) for gs in gold])
            lo, hi = bl.ci(M["z(n,N2)"] - M["naive"])
            print(f"  {name:30s} {key:3s} ({len(cids)} chunk, {len(qs)} q, เฉลย chunk แรก {gfirst.mean():.0%}) "
                  + " ".join(f"{k} {100 * M[k].mean():5.1f}" for k in KEYS)
                  + f" | z(n,N2)−naive {100 * (M['z(n,N2)'].mean() - M['naive'].mean()):+.1f} ({100 * lo:+.1f},{100 * hi:+.1f}) [{time.time() - t0:.0f}s]", flush=True)
            R[f"{name}/{key}"] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()} | {"first_frac": round(float(gfirst.mean()), 3)}
            rows.append(R[f"{name}/{key}"])
            for part, mask in (("first", gfirst), ("rest", ~gfirst)):
                for k, v in M.items():
                    firstacc.setdefault((part, k), []).extend(v[mask].tolist())
            torch.cuda.empty_cache()
            (dq.RES / "groupD.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        del emb; gc.collect(); torch.cuda.empty_cache()
    best = [max(r["naive"], r["N2"]) for r in rows]
    print(f"\nสรุป {len(rows)} การทดลอง: ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive สุด")
    R["summary"] = {}
    for k in KEYS:
        reg = [b - r[k] for b, r in zip(best, rows)]
        worst = min(r[k] - r["naive"] for r in rows)
        print(f"  {k:11s} {np.mean([r[k] for r in rows]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {worst:+5.1f}")
        R["summary"][k] = {"mean": round(float(np.mean([r[k] for r in rows])), 2), "regret": [round(float(np.mean(reg)), 2), round(float(np.max(reg)), 2)],
                           "worst_vs_naive": round(float(worst), 2)}
    print("\nแยกตามเฉลยเป็น chunk แรก (ค่าเฉลี่ยราย query)")
    for part in ("first", "rest"):
        n = len(firstacc[(part, "naive")])
        print(f"  {part:5s} n={n:5d} " + " ".join(f"{k} {100 * np.mean(firstacc[(part, k)]):5.1f}" for k in KEYS))
        R["summary"][f"split_{part}"] = {"n": n} | {k: round(100 * float(np.mean(firstacc[(part, k)])), 2) for k in KEYS}
    (dq.RES / "groupD.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
