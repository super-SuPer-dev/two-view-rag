"""ทดลองเล็ก (< 5 นาที): ปรับ late chunking 3 วิธีที่ไม่ต้อง train

  1. interpolation : e = a * naive + (1 - a) * late                  a in {0, .25, .5, .75}
  2. centering     : e = late - b * mean(late ของทุก chunk ในเอกสาร)  b in {.5, .75, 1}
                     (ลบส่วนที่ทุก chunk มีร่วมกันออก)
  4. layer choice  : pool late จาก hidden state ของชั้นกลาง / ค่าเฉลี่ยทุกชั้น แทนชั้นสุดท้าย

ข้อมูลเล็กเพื่อให้เร็ว
  Qasper     : jina-v2-small, test ทั้ง 416 paper (ค้นภายใน paper), chunk = paragraph
  NitiBench  : jina-v3, เฉพาะกฎหมายสั้น 20 ฉบับ (ทั้งฉบับเข้า window เดียว) 721 มาตรา 322 คำถาม, chunk = มาตรา
ยังไม่ได้ตรวจกับ BEIR ว่าไม่ทำให้การหา "เอกสารไหน" แย่ลง

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/improve_late_quick.py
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
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402  (เพดาน VRAM 85%)
from latechunk import DEVICE, Embedder, extend_special_tokens  # noqa: E402

T0 = time.time()


def layer_modules(model, n_layers):
    """หา ModuleList ของ transformer layer (ชื่อต่างกันในแต่ละ implementation)"""
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n_layers:
            return m
    raise RuntimeError("ไม่เจอ layer list")


def _h(o):
    """output ของ layer -> tensor (L, d): บาง implementation คืน tuple / บางตัวคืน (1, L, d)"""
    t = o[0] if isinstance(o, tuple) else o
    return (t[0] if t.dim() == 3 else t).float()


@torch.no_grad()
def late_layers(emb, texts, char_spans, layers, win=8192, ov=256):
    """forward ครั้งเดียว เก็บ hidden state ของชั้นที่ต้องการด้วย hook แล้ว mean-pool ทุก span
    คืน dict: ชั้น -> list[np.ndarray (n_chunk, dim)] ; ชั้น 'mean' = ค่าเฉลี่ยทุกชั้นที่เลือก"""
    n_layers = emb.model.config.num_hidden_layers
    mods = layer_modules(emb.model, n_layers)
    store = {}
    hooks = [mods[l - 1].register_forward_hook(
        lambda m, i, o, l=l: store.__setitem__(l, _h(o))) for l in layers]
    out = {l: [] for l in layers}; out["mean"] = []

    def pool(h, spans):
        n = h.shape[0]
        spans = [(min(s, n - 1), min(max(e, s + 1), n)) for s, e in spans]
        c = torch.cat([torch.zeros_like(h[:1]), h.cumsum(0)])
        s = torch.tensor([a for a, _ in spans], device=h.device); e = torch.tensor([b for _, b in spans], device=h.device)
        return (c[e] - c[s]) / (e - s).unsqueeze(-1)

    for t, cs in zip(texts, char_spans):
        st = [a for a, _ in emb.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        ts = extend_special_tokens([(bisect.bisect_left(st, a), max(bisect.bisect_left(st, b), bisect.bisect_left(st, a) + 1))
                                    for a, b in cs], emb.n_instr)
        ids = emb.tok(emb.d_instr + t)["input_ids"]
        parts = {l: [] for l in layers}
        for a in range(0, len(ids), win - ov):
            x = torch.tensor([ids[a:a + win]], device=DEVICE)
            emb.forward(x, torch.ones_like(x))
            for l in layers:
                parts[l].append(store[l][ov:] if a > 0 else store[l])
            if a + win >= len(ids):
                break
        pooled = {l: pool(torch.cat(parts[l]), ts) for l in layers}
        for l in layers:
            out[l].append(F.normalize(pooled[l], dim=-1).cpu().numpy())
        out["mean"].append(F.normalize(torch.stack([pooled[l] for l in layers]).mean(0), dim=-1).cpu().numpy())
    for h in hooks:
        h.remove()
    return out


def variants(naive, late):
    """สร้างทุกแบบจาก naive / late (ชั้นสุดท้าย) ต่อเอกสาร"""
    V = {"naive": naive, "late": late}
    for a in (0.25, 0.5, 0.75):
        V[f"interp a={a}"] = [x / np.linalg.norm(x, axis=1, keepdims=True)
                              for x in (a * n + (1 - a) * l for n, l in zip(naive, late))]
    for b in (0.5, 0.75, 1.0):
        V[f"center b={b}"] = [x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
                              for x in (l - b * l.mean(0, keepdims=True) for l in late)]
    return V


def adj_cos(E):
    return float(np.mean([(X[:-1] * X[1:]).sum(1).mean() for X in E if len(X) > 1]))


def report(title, rows):
    print(f"\n{title}")
    print(f"  {'แบบ':22s} {'MRR@10':>8s} {'R@5/HR@1':>9s} {'cos ติดกัน':>10s}")
    for name, (m, r, c) in rows.items():
        print(f"  {name:22s} {m:8.3f} {r:9.3f} {c:10.3f}")


results = {}

# ------------------------------ Qasper (J2s) ------------------------------
J = json.loads((dq.DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
docs = []
for p in J["papers"]:
    text, pr = "", []
    for i, para in enumerate(p["paras"]):
        if i:
            text += "\n\n"
        pr.append((len(text), len(text) + len(para["text"]))); text += para["text"]
    docs.append({"text": text, "pr": pr, "paras": [x["text"] for x in p["paras"]]})
qs = J["questions"]
emb = Embedder("J2s"); emb.model.half()
nl = emb.model.config.num_hidden_layers
flat = emb.encode([p for d in docs for p in d["paras"]], task="passage").numpy()
naive, k = [], 0
for d in docs:
    naive.append(flat[k:k + len(d["paras"])]); k += len(d["paras"])
L = late_layers(emb, [d["text"] for d in docs], [d["pr"] for d in docs], list(range(1, nl + 1)))
Q = emb.encode([q["q"] for q in qs], task="query").numpy()
V = variants(naive, L[nl])
for l in range(1, nl):
    V[f"late layer {l}/{nl}"] = L[l]
V[f"late mean layer 1-{nl}"] = L["mean"]
rows = {}
for name, E in V.items():
    mrr, r5 = [], []
    for qi, q in enumerate(qs):
        o = np.argsort(-(E[q["pid"]] @ Q[qi])); g = set(q["gold"])
        mrr.append(next((1 / (i + 1) for i, x in enumerate(o[:10]) if x in g), 0.0))
        r5.append(len(set(o[:5].tolist()) & g) / len(g))
    rows[name] = (float(np.mean(mrr)), float(np.mean(r5)), adj_cos(E))
report(f"Qasper / jina-v2-small ({len(qs)} คำถาม, ค้นภายใน paper)  [{time.time() - T0:.0f}s]", rows)
results["qasper_J2s"] = rows
del emb; gc.collect(); torch.cuda.empty_cache()

# ------------------------------ NitiBench short laws (J3) ------------------------------
N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
emb = Embedder("J3")
nl = emb.model.config.num_hidden_layers
laws = []
for law in N["laws"]:
    text, pr, gids = "", [], []
    for i, s in enumerate(law["sections"]):
        if i:
            text += "\n\n"
        pr.append((len(text), len(text) + len(s["text"]))); gids.append(s["idx"]); text += s["text"]
    if len(emb.tok(emb.d_instr + text)["input_ids"]) <= 8192:
        laws.append({"text": text, "pr": pr, "gid": gids, "secs": [s["text"] for s in law["sections"]]})
gids = np.array([g for d in laws for g in d["gid"]]); gset = set(gids.tolist())
nq = [q for q in N["questions"] if all(g in gset for g in q["gold"])]
flat = emb.encode([s for d in laws for s in d["secs"]], task="passage").numpy()
naive, k = [], 0
for d in laws:
    naive.append(flat[k:k + len(d["secs"])]); k += len(d["secs"])
layers = sorted({nl // 4, nl // 2, 3 * nl // 4, nl})
L = late_layers(emb, [d["text"] for d in laws], [d["pr"] for d in laws], layers)
Q = torch.from_numpy(emb.encode([q["q"] for q in nq], task="query").numpy()).to(DEVICE)
V = variants(naive, L[nl])
for l in layers[:-1]:
    V[f"late layer {l}/{nl}"] = L[l]
V[f"late mean {layers}"] = L["mean"]
rows = {}
for name, E in V.items():
    M = torch.from_numpy(np.concatenate(E).astype(np.float32)).to(DEVICE)
    top = (Q @ M.T).topk(10, dim=1).indices.cpu().numpy()
    mrr, h1 = [], []
    for row, q in zip(top, nq):
        r = gids[row].tolist(); g = set(q["gold"])
        mrr.append(next((1 / (i + 1) for i, x in enumerate(r) if x in g), 0.0)); h1.append(float(r[0] in g))
    rows[name] = (float(np.mean(mrr)), float(np.mean(h1)), adj_cos(E))
report(f"NitiBench กฎหมายสั้น / jina-v3 ({len(laws)} ฉบับ, {len(gids)} มาตรา, {len(nq)} คำถาม; คอลัมน์ 2 = HR@1)"
       f"  [{time.time() - T0:.0f}s]", rows)
results["niti_short_J3"] = rows
(dq.RES / "improve_late_quick.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"\nรวม {time.time() - T0:.0f}s")
