"""Late chunking แบบจำกัดบริบท (local window) บน Qasper

แทนที่จะ encode ทั้ง paper (~5,000 token) ให้ทุก chunk เห็นบริบทแค่ช่วงรอบตัว:
  ตัดข้อความเป็น window ยาว W token เลื่อนทีละ W/2, แต่ละ window encode แยก ([CLS] + instr + ข้อความ + [SEP])
  chunk แต่ละตัวเลือก window ที่ครอบ chunk ทั้งก้อนและจุดกึ่งกลางใกล้กันที่สุด แล้ว mean-pool token ของ chunk จาก window นั้น
  => chunk เห็นบริบทประมาณ W/4 ถึง W/2 token ต่อข้าง
W = full คือ late chunking ปกติ (ทั้ง paper), naive คือไม่มีบริบทเลย
ไม่ใช้ LLM และไม่ train

วัด EvRecall@300 คำ (งบคำเท่ากัน) ภายใน paper เหมือน size_sweep.py

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/local_window.py [J2s Nom]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import diag_late_qasper as dq  # noqa: E402
import size_sweep as ss  # noqa: E402  (docs, qs, evidence_recall)
from latechunk import Embedder  # noqa: E402

SIZES = [16, 64, 128]
WINDOWS = [64, 128, 256, 512, 1024, "full"]
B = 300
RNG = np.random.default_rng(0)


@torch.no_grad()
def local_late(emb, tok_ids, chunk_tok, W):
    """tok_ids: token id ของข้อความแต่ละ paper (ไม่มี special token)
    chunk_tok: list ของ (s, e) token span ต่อ paper -> list[np.ndarray] embedding ต่อ paper"""
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre = 1 + len(instr)
    S = W // 2
    seqs, meta = [], []  # meta: (paper, window_start)
    for di, ids in enumerate(tok_ids):
        starts = list(range(0, max(1, len(ids) - W + S), S)) or [0]
        if starts[-1] + W < len(ids):
            starts.append(len(ids) - W)
        for a in starts:
            seqs.append([cls] + instr + ids[a:a + W] + [sep]); meta.append((di, a))
    win_of = {}
    for wi, (di, a) in enumerate(meta):
        win_of.setdefault(di, []).append((a, wi))
    # chunk -> window ที่ครอบทั้งก้อน และกึ่งกลางใกล้ที่สุด
    need = {}  # wi -> list of (paper, chunk_index, s_local, e_local)
    for di, spans in enumerate(chunk_tok):
        ws = win_of[di]
        for ci, (s, e) in enumerate(spans):
            mid = (s + e) / 2
            cand = [(abs(a + W / 2 - mid), a, wi) for a, wi in ws if a <= s and e <= a + W] or \
                   [(abs(a + W / 2 - mid), a, wi) for a, wi in ws]
            _, a, wi = min(cand)
            need.setdefault(wi, []).append((di, ci, pre + max(0, s - a), pre + min(W, e - a)))
    out = [np.zeros((len(sp), emb.model.config.hidden_size), np.float32) for sp in chunk_tok]
    for b in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in b])
        h = emb.forward(inp, mask)
        for j, wi in enumerate(b):
            for di, ci, s, e in need.get(wi, []):
                out[di][ci] = F.normalize(h[j, s:max(e, s + 1)].mean(0), dim=-1).cpu().numpy()
    return out


def run(key):
    t0 = time.time()
    emb = Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)  # กัน bug rotary cache ของ nomic
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    tok_ids = [e["input_ids"] for e in enc]
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    print(f"\n== {key} ({emb.name})   EvRecall@{B} คำ, diff = vs naive (95% CI)", flush=True)
    res = {}
    for s in SIZES:
        tspans = [[(i, min(i + s, len(ids))) for i in range(0, len(ids), s)] for ids in tok_ids]
        cspans = [[(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp] for e, sp in zip(enc, tspans)]
        flat = emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, cspans) for a, b in sp], task="passage").numpy()
        naive, k = [], 0
        for sp in cspans:
            naive.append(flat[k:k + len(sp)]); k += len(sp)
        base = ss.evidence_recall(cspans, naive, Q, B)
        res[s] = {"naive": round(float(base.mean()), 4)}
        line = f"  chunk {s:3d} token: naive {base.mean():.3f} |"
        for W in WINDOWS:
            if W != "full" and W < 2 * s:
                continue
            if W == "full":
                E = dq.late_pool(emb, [d["text"] for d in ss.docs], cspans)
            else:
                E = local_late(emb, tok_ids, tspans, W)
            r = ss.evidence_recall(cspans, E, Q, B)
            d = r - base
            v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
            lo, hi = np.percentile(v, [2.5, 97.5])
            res[s][str(W)] = {"late": round(float(r.mean()), 4), "diff_CI": [round(float(lo), 4), round(float(hi), 4)]}
            star = "*" if lo > 0 else ("-" if hi < 0 else " ")
            line += f" W={W}: {r.mean():.3f} ({d.mean():+.3f}{star})"
            torch.cuda.empty_cache()
        print(line, flush=True)
    print(f"  ({time.time() - t0:.0f}s)   * = ดีกว่า naive อย่างมีนัยสำคัญ, - = แย่กว่าอย่างมีนัยสำคัญ", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    f = dq.RES / "local_window.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for k in (sys.argv[1:] or ["J2s", "Nom"]):
        R[k] = run(k)
        f.write_text(json.dumps(R, indent=1), encoding="utf-8")
