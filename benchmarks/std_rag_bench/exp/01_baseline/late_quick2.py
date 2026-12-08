"""ทดลองเร็ว (เป้า < 5 นาที) 2 เรื่อง

A. เลือก layer แบบยุติธรรม: query / naive / late ใช้ hidden state ของ layer เดียวกันทั้งหมด (mean pooling)
   (รอบก่อน query ใช้ layer สุดท้ายแต่ chunk ใช้ layer กลาง จึงอยู่คนละ space)
   วัดภายในเอกสาร: Qasper (jina-v2-small, 4 layer) / NitiBench กฎหมายสั้น (jina-v3, 24 layer)

B. Two-stage: late เลือกเอกสาร, naive เลือกตำแหน่ง
     score(chunk c ในเอกสาร d) = max_{c' in d} late(q, c')  +  naive(q, c)
   วัดแบบค้นจากทั้งคลัง (ต้องหาทั้งเอกสารและตำแหน่ง):
     Qasper ทุก paper รวมกัน (19,817 paragraph) -> MRR@10 ของ evidence paragraph, Hit@1 ระดับ paper
     NitiBench กฎหมายสั้น (721 มาตรา จาก 20 ฉบับ) -> MRR@10 ของมาตรา, Hit@1 ระดับฉบับ
     BEIR NFCorpus / SciFact (jina-v2-small, fixed 256) -> nDCG@10 ระดับเอกสาร
       (doc score ของ two-stage = max late + max naive)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/late_quick2.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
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
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE.parent / "paper_repro"))
import latechunk as lc  # noqa: E402
from latechunk import DEVICE, Embedder, extend_special_tokens  # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.85)
DATA, RES = HERE / "data", HERE / "results"
T0 = time.time()


# ---------------------------------------------------------------------------
# hidden state ราย layer (ใช้ hook จึงได้ทุก layer จาก forward ครั้งเดียว)
# ---------------------------------------------------------------------------
def layer_modules(model):
    n = model.config.num_hidden_layers
    for _, m in model.named_modules():
        if isinstance(m, torch.nn.ModuleList) and len(m) == n:
            return m
    raise RuntimeError("ไม่เจอ layer list")


class Hooks:
    def __init__(self, emb, layers):
        mods = layer_modules(emb.model)
        self.store = {}
        self.h = [mods[l - 1].register_forward_hook(
            lambda m, i, o, l=l: self.store.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def encode_layers(emb, texts, task, layers):
    """เหมือน Embedder.encode (instr + mean pooling) แต่คืนทุก layer ที่ขอ"""
    instr = emb.q_instr if task == "query" else emb.d_instr
    ids = []
    for i in range(0, len(texts), 4096):
        ids += emb.tok([instr + t for t in texts[i:i + 4096]], truncation=True, max_length=8192)["input_ids"]
    H = Hooks(emb, layers)
    out = {}
    for b in emb._batches([len(x) for x in ids]):
        inp, mask = emb._pad([ids[i] for i in b])
        emb.forward(inp, mask, task)
        m = mask.unsqueeze(-1).float()
        for l in layers:
            e = F.normalize((H.store[l].float() * m).sum(1) / m.sum(1), dim=-1).cpu()
            if l not in out:
                out[l] = torch.empty((len(texts), e.shape[1]))
            out[l][b] = e
    H.remove()
    return {l: v.numpy() for l, v in out.items()}


@torch.no_grad()
def late_layers(emb, texts, char_spans, layers, win=8192, ov=256):
    H = Hooks(emb, layers)
    out = {l: [] for l in layers}

    def pool(h, spans):
        n = h.shape[0]
        spans = [(min(s, n - 1), min(max(e, s + 1), n)) for s, e in spans]
        c = torch.cat([torch.zeros_like(h[:1]), h.cumsum(0)])
        s = torch.tensor([a for a, _ in spans], device=h.device); e = torch.tensor([b for _, b in spans], device=h.device)
        return F.normalize((c[e] - c[s]) / (e - s).unsqueeze(-1), dim=-1).cpu().numpy()

    for t, cs in zip(texts, char_spans):
        st = [a for a, _ in emb.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        ts = []
        for a, b in cs:
            i = bisect.bisect_left(st, a)
            ts.append((i, max(bisect.bisect_left(st, b), i + 1)))
        ts = extend_special_tokens(ts, emb.n_instr)
        ids = emb.tok(emb.d_instr + t)["input_ids"]
        parts = {l: [] for l in layers}
        for a in range(0, len(ids), win - ov):
            x = torch.tensor([ids[a:a + win]], device=DEVICE)
            emb.forward(x, torch.ones_like(x))
            for l in layers:
                h = H.store[l]; h = (h[0] if h.dim() == 3 else h).float()
                parts[l].append(h[ov:] if a > 0 else h)
            if a + win >= len(ids):
                break
        for l in layers:
            out[l].append(pool(torch.cat(parts[l]), ts))
    H.remove()
    return out


# ---------------------------------------------------------------------------
# ข้อมูล
# ---------------------------------------------------------------------------
def qasper():
    J = json.loads((DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
    docs = []
    for p in J["papers"]:
        text, pr = "", []
        for i, para in enumerate(p["paras"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(para["text"]))); text += para["text"]
        docs.append({"text": text, "pr": pr, "chunks": [x["text"] for x in p["paras"]]})
    qs = [{"q": q["q"], "doc": q["pid"], "gold": q["gold"]} for q in J["questions"]]
    return docs, qs


def niti_short(emb):
    N = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    docs = []
    for law in N["laws"]:
        text, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(s["text"]))); text += s["text"]
        if len(emb.tok(emb.d_instr + text)["input_ids"]) <= 8192:
            docs.append({"text": text, "pr": pr, "chunks": [s["text"] for s in law["sections"]],
                         "gid": [s["idx"] for s in law["sections"]]})
    where = {g: (di, ci) for di, d in enumerate(docs) for ci, g in enumerate(d["gid"])}
    qs = []
    for q in N["questions"]:
        if all(g in where for g in q["gold"]):
            di = where[q["gold"][0]][0]
            qs.append({"q": q["q"], "doc": di, "gold": [where[g][1] for g in q["gold"]]})
    return docs, qs


def split(flat, docs):
    out, k = [], 0
    for d in docs:
        out.append(flat[k:k + len(d["chunks"])]); k += len(d["chunks"])
    return out


# ---------------------------------------------------------------------------
# A: within-doc MRR, B: corpus-wide two-stage
# ---------------------------------------------------------------------------
def within_mrr(E, Q, qs):
    return float(np.mean([next((1 / (i + 1) for i, x in enumerate(np.argsort(-(E[q["doc"]] @ Q[j]))[:10])
                                if x in set(q["gold"])), 0.0) for j, q in enumerate(qs)]))


def corpus_eval(score, cdoc, cidx, qs):
    """score: (nq, nchunk) tensor. คืน MRR@10 ระดับ chunk และ Hit@1 ระดับเอกสาร"""
    top = score.topk(10, dim=1).indices.cpu().numpy()
    mrr, h1 = [], []
    for j, q in enumerate(qs):
        g = {(q["doc"], c) for c in q["gold"]}
        r = [(cdoc[i], cidx[i]) for i in top[j]]
        mrr.append(next((1 / (i + 1) for i, x in enumerate(r) if x in g), 0.0))
        h1.append(float(r[0][0] == q["doc"]))
    return float(np.mean(mrr)), float(np.mean(h1))


def run_task(name, key, loader, layers):
    t0 = time.time()
    emb = Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    docs, qs = loader(emb) if loader is niti_short else loader()
    nl = emb.model.config.num_hidden_layers
    layers = sorted(set(layers) | {nl})
    NV = {l: split(v, docs) for l, v in encode_layers(emb, [c for d in docs for c in d["chunks"]], "passage", layers).items()}
    LT = late_layers(emb, [d["text"] for d in docs], [d["pr"] for d in docs], layers)
    QL = encode_layers(emb, [q["q"] for q in qs], "query", layers)
    print(f"\n== {name} ({key}, {len(docs)} เอกสาร, {sum(len(d['chunks']) for d in docs):,} chunk, {len(qs)} คำถาม)"
          f"  embed {time.time() - t0:.0f}s", flush=True)
    res = {"A_layer": {}, "B_two_stage": {}}
    print("  A. ภายในเอกสาร MRR@10 (query / chunk ใช้ layer เดียวกัน)")
    for l in layers:
        a, b = within_mrr(NV[l], QL[l], qs), within_mrr(LT[l], QL[l], qs)
        res["A_layer"][l] = {"naive": round(a, 4), "late": round(b, 4)}
        print(f"     layer {l:2d}/{nl}: naive {a:.3f}   late {b:.3f}   (late - naive {b - a:+.3f})")
    # B: ใช้ layer สุดท้าย
    cdoc = np.array([di for di, d in enumerate(docs) for _ in d["chunks"]])
    cidx = np.array([ci for d in docs for ci in range(len(d["chunks"]))])
    Q = torch.from_numpy(QL[nl]).to(DEVICE)
    Sn = Q @ torch.from_numpy(np.concatenate(NV[nl])).to(DEVICE).T
    Sl = Q @ torch.from_numpy(np.concatenate(LT[nl])).to(DEVICE).T
    cd = torch.from_numpy(cdoc).to(DEVICE)
    dmax = torch.full((Q.shape[0], len(docs)), -1e9, device=DEVICE).scatter_reduce(1, cd.expand(Q.shape[0], -1), Sl, "amax")
    S2 = dmax[:, cd] + Sn
    print("  B. ค้นจากทั้งคลัง: MRR@10 ระดับ chunk / Hit@1 ระดับเอกสาร")
    for nm, S in (("naive", Sn), ("late", Sl), ("two-stage", S2)):
        m, h = corpus_eval(S, cdoc, cidx, qs)
        res["B_two_stage"][nm] = {"MRR@10": round(m, 4), "docHit@1": round(h, 4)}
        print(f"     {nm:10s} MRR@10 {m:.3f}   doc Hit@1 {h:.3f}")
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


@torch.no_grad()
def beir_two_stage(dsn, key="J2s"):
    t0 = time.time()
    ds, emb = lc.get_dataset(dsn), lc.get_embedder(key)
    texts = lc.doc_texts(ds, emb.tok)
    encs = lc.encode_offsets(emb.tok, texts)
    spans = [[(a, b) for a, b in lc.chunk_fixed(e, 256) if b > a] for e in encs]
    per = emb.late_chunking(texts, spans)
    late = torch.cat([p for p in per if len(p)]).to(DEVICE)
    cdoc = torch.cat([torch.full((len(p),), i, dtype=torch.long) for i, p in enumerate(per)]).to(DEVICE)
    flat = [e.ids[a:b] for e, sp, p in zip(encs, spans, per) for a, b in sp[:len(p)]]
    naive = emb.encode(emb.tok.batch_decode(flat), "passage").to(DEVICE)
    qids = list(ds["queries"]); Q = emb.encode([ds["queries"][q] for q in qids], "query").to(DEVICE)
    nd = len(texts); did = {d: i for i, d in enumerate(ds["doc_ids"])}
    out = {}
    for nm in ("naive", "late", "two-stage"):
        scores = []
        for a in range(0, len(qids), 64):
            q = Q[a:a + 64]
            dn = torch.full((q.shape[0], nd), -1e9, device=DEVICE).scatter_reduce(1, cdoc.expand(q.shape[0], -1), q @ naive.T, "amax")
            dl = torch.full((q.shape[0], nd), -1e9, device=DEVICE).scatter_reduce(1, cdoc.expand(q.shape[0], -1), q @ late.T, "amax")
            s = {"naive": dn, "late": dl, "two-stage": dn + dl}[nm]
            for j, qq in enumerate(qids[a:a + 64]):
                if qq in did:
                    s[j, did[qq]] = -1e18
            top = s.topk(10, dim=1).indices.cpu().tolist()
            for j, qq in enumerate(qids[a:a + 64]):
                rel = ds["qrels"].get(qq, {})
                got = [ds["doc_ids"][i] for i in top[j]]
                dcg = sum(rel.get(d, 0) / math.log2(r + 2) for r, d in enumerate(got))
                ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
                idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
                scores.append(dcg / idcg if idcg > 0 else 0.0)
        out[nm] = round(100 * float(np.mean(scores)), 2)
    print(f"  BEIR {dsn:9s} (J2s, fixed 256) nDCG@10: naive {out['naive']:.2f}  late {out['late']:.2f}  "
          f"two-stage {out['two-stage']:.2f}   ({time.time() - t0:.0f}s)", flush=True)
    return out


if __name__ == "__main__":
    R = {"qasper_J2s": run_task("Qasper", "J2s", qasper, [2, 3]),
         "niti_short_J3": run_task("NitiBench กฎหมายสั้น", "J3", niti_short, [12, 18])}
    print("\n== BEIR: doc score two-stage = max late + max naive")
    R["beir"] = {d: beir_two_stage(d) for d in ("NFCorpus", "SciFact")}
    (RES / "late_quick2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
