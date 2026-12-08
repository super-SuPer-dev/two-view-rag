"""[นอกแผน] ค่าใช้จ่ายจริง: เวลา encode ของ naive / N2 / late ทั้งเอกสาร และเวลาค้นของ z-max ต่อ query
GPU RTX 5070 Ti 16 GB, fp16, ชุดเดียวกับที่ใช้ทดลอง; จับเวลาแต่ละแบบ 1 รอบหลัง warm-up (ตัวเลขหยาบ)
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/cost_bench.py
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
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_topn as ft  # noqa: E402
import head_local as hl  # noqa: E402


def timed(fn):
    torch.cuda.synchronize(); t = time.time(); out = fn(); torch.cuda.synchronize()
    return out, time.time() - t


R = {}
for key, H, sets in (("J2s", 64, ["covid-qa", "football"]), ("J3", 128, ["covid-qa", "football"])):
    emb = hl.load(key)
    emb.encode(["warm up"] * 8, task="passage")
    for name in sets:
        docs, qs = ce.build(name)
        texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
        ids, tsp = hl.tok_spans(emb, texts, csp)
        n_chunk = sum(len(s) for s in tsp)
        n_tok = sum(e - s for sp in tsp for s, e in sp)
        En, t_n = timed(lambda: emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage"))
        E2, t_2 = timed(lambda: hl.head_local(emb, ids, tsp, H, 32))
        _, t_l = timed(lambda: dq.late_pool(emb, texts, csp))
        Q = emb.encode([q["query"] for q in qs[:1000]], task="query").to(dq.DEVICE)
        Sn, S2 = Q @ En.to(dq.DEVICE).T, Q @ E2.to(dq.DEVICE).T
        _, t_q = timed(lambda: ft.zmax_sampled(Sn, S2, 1000))
        _, t_q0 = timed(lambda: Sn.topk(10, dim=1))
        R[f"{name}/{key}"] = {"chunks": n_chunk, "chunk_tokens": n_tok, "naive_s": round(t_n, 2), "N2_s": round(t_2, 2), "late_s": round(t_l, 2),
                              "zmax_ms_per_q": round(1000 * t_q / len(Q), 3), "naive_topk_ms_per_q": round(1000 * t_q0 / len(Q), 3)}
        print(f"  {name:9s} {key}: {n_chunk} chunk ({n_tok} token) | encode naive {t_n:.1f}s, N2 {t_2:.1f}s (×{t_2 / t_n:.2f}), late ทั้งเอกสาร {t_l:.1f}s (×{t_l / t_n:.2f})"
              f" | z-max {1000 * t_q / len(Q):.3f} ms/query (topk naive {1000 * t_q0 / len(Q):.3f})", flush=True)
        torch.cuda.empty_cache()
    del emb; torch.cuda.empty_cache()
json.dump(R, open(dq.RES / "cost_bench.json", "w", encoding="utf-8"), indent=1)
