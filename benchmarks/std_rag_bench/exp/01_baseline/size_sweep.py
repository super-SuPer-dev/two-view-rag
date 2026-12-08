"""ไล่ขนาด chunk บน Qasper: late ชนะ naive ที่ chunk เล็ก แล้วกลับมาแพ้ตอน chunk ใหญ่หรือไม่

chunk = fixed token (16, 32, 64, 128, 256, 512) ไม่มี overlap, ค้นภายใน paper
เทียบข้ามขนาดได้เพราะวัดแบบงบคำเท่ากัน: เอา chunk ตามอันดับจนได้ B คำ แล้วดู evidence paragraph ที่ถูกครอบคลุม >= 50%
late ของทุกขนาดได้จาก forward ครั้งเดียวต่อ paper (pool ทุกขนาดพร้อมกัน)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/size_sweep.py [J2s Nom]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import diag_late_qasper as dq  # noqa: E402  (late_pool, เพดาน VRAM)
from latechunk import Embedder  # noqa: E402

SIZES = [16, 32, 64, 128, 256, 512]
BUDGETS = [100, 300]
RNG = np.random.default_rng(0)
T0 = time.time()

J = json.loads((dq.DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
docs = []
for p in J["papers"]:
    text, pr = "", []
    for i, para in enumerate(p["paras"]):
        if i:
            text += "\n\n"
        pr.append((len(text), len(text) + len(para["text"]))); text += para["text"]
    import re
    ws = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    docs.append({"text": text, "pr": pr, "words": ws, "wst": [a for a, _ in ws]})
qs = J["questions"]


def cover(d, ranked, B):
    cov = np.zeros(len(d["text"]), bool); used = 0
    for cs, ce in ranked:
        a, b = bisect.bisect_left(d["wst"], cs), bisect.bisect_left(d["wst"], ce)
        if used + (b - a) <= B:
            cov[cs:ce] = True; used += b - a
        else:
            r = B - used
            if r > 0:
                cov[cs:d["words"][a + r - 1][1]] = True
            break
    return cov


def evidence_recall(spans, E, Q, B):
    out = []
    for qi, q in enumerate(qs):
        d, sp = docs[q["pid"]], spans[q["pid"]]
        order = np.argsort(-(E[q["pid"]] @ Q[qi]))
        cov = cover(d, [sp[i] for i in order], B)
        out.append(np.mean([cov[d["pr"][g][0]:d["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
    return np.array(out)


def run(key):
    """key ลงท้าย "-fp32" = ไม่แปลงเป็น fp16 (ใช้ตรวจว่า fp16 ทำให้ผลเพี้ยนไหม)"""
    t0 = time.time()
    fp32 = key.endswith("-fp32")
    emb = Embedder(key.removesuffix("-fp32"))
    if not fp32 and next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)  # กัน bug rotary cache ของ nomic
    # token span -> char span ของทุกขนาด
    spans = {s: [] for s in SIZES}
    for d in docs:
        off = emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        for s in SIZES:
            spans[s].append([(off[i][0], off[min(i + s, len(off)) - 1][1]) for i in range(0, len(off), s)])
    # late: forward ครั้งเดียวต่อ paper, pool ทุกขนาดรวมกัน
    allsp = [[c for s in SIZES for c in spans[s][di]] for di in range(len(docs))]
    pooled = dq.late_pool(emb, [d["text"] for d in docs], allsp)
    late = {s: [] for s in SIZES}
    for di, P in enumerate(pooled):
        k = 0
        for s in SIZES:
            n = len(spans[s][di]); late[s].append(P[k:k + n]); k += n
    torch.cuda.empty_cache()
    Q = emb.encode([q["q"] for q in qs], task="query").numpy()
    print(f"\n== {key} ({emb.name})  late {time.time() - t0:.0f}s", flush=True)
    print(f"  {'size':>5s} {'chunk':>8s}  " + "  ".join(f"naive@{B:<3d} late@{B:<3d}  diff (95% CI)     " for B in BUDGETS))
    res = {}
    for s in SIZES:
        texts = [d["text"][a:b] for d, sp in zip(docs, spans[s]) for a, b in sp]
        flat = emb.encode(texts, task="passage").numpy()
        naive, k = [], 0
        for sp in spans[s]:
            naive.append(flat[k:k + len(sp)]); k += len(sp)
        torch.cuda.empty_cache()
        line, res[s] = f"  {s:5d} {len(texts):8,d}  ", {}
        for B in BUDGETS:
            a, b = evidence_recall(spans[s], naive, Q, B), evidence_recall(spans[s], late[s], Q, B)
            diff = b - a
            v = diff[RNG.integers(0, len(diff), (1000, len(diff)))].mean(1)
            lo, hi = np.percentile(v, [2.5, 97.5])
            res[s][B] = {"naive": round(float(a.mean()), 4), "late": round(float(b.mean()), 4),
                         "diff_CI": [round(float(lo), 4), round(float(hi), 4)]}
            line += f"{a.mean():9.3f} {b.mean():8.3f}  {diff.mean():+.3f} ({lo:+.3f},{hi:+.3f})  "
        print(line, flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    f = dq.RES / "size_sweep.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for k in (sys.argv[1:] or ["J2s", "Nom"]):
        R[k] = run(k)
        f.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
