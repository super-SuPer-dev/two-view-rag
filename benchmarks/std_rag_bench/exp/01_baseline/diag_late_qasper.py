"""late chunking บน Qasper: แยก paper สั้น/ยาว และลองหลายโมเดล (เวอร์ชันเร็ว)

ทุกแบบใช้ chunk = paragraph เหมือนกัน ต่างกันแค่ "บริบท" ที่ใส่ตอน encode
  naive          : paragraph เดียว (embedding ปกติ)
  late-neighbors : paragraph ก่อน + ตัวเอง + ถัดไป แล้ว pool เฉพาะช่วงของตัวเอง
  late-section   : ทั้ง section (ชื่อ section เต็มรวม subsection) แล้ว pool แต่ละ paragraph
  late-paper     : ทั้ง paper (late chunking ปกติ; เกิน 8,192 token ใช้ long late chunking window 8,192 / overlap 256)

แบ่งกลุ่ม: paper สั้น = ทั้ง paper เข้า window เดียวได้ (นับด้วย tokenizer ของแต่ละโมเดล), ยาว = ไม่ได้
วัดภายใน paper: Hit@1, EvRecall@5 (evidence paragraph ที่อยู่ใน top-5), MRR@10
และ cos เฉลี่ยของ paragraph ที่ติดกัน (ดูว่าบริบททำให้ embedding คล้ายกันแค่ไหน)

ทำให้เร็ว: forward แต่ละเอกสารครั้งเดียวแล้ว pool ทุก span ในทีเดียว (prefix sum บน GPU)
จัด batch ตามความยาว ใช้ fp16/bf16 ตาม config ของโมเดล

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/diag_late_qasper.py [J2s J2b Nom J3]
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
sys.path.insert(0, str(HERE.parent / "paper_repro"))
from latechunk import DEVICE, Embedder, extend_special_tokens  # noqa: E402

DATA, RES = HERE / "data", HERE / "results"
WIN, OV = 8192, 256
# จำกัด VRAM ไว้ 85%: ถ้าไม่จำกัด allocator ของ PyTorch จะเก็บ block ที่คืนแล้วไว้เรื่อยๆ
# พอเกิน 16 GB ไดรเวอร์บน Windows จะล้นไปใช้ shared GPU memory (= RAM) แทนที่จะ error ทำให้ช้ามากและกิน RAM
# เมื่อตั้งเพดานไว้ allocator จะคืน cache แล้วลองใหม่เองก่อนถึงเพดาน
if torch.cuda.is_available():
    torch.cuda.set_per_process_memory_fraction(0.85)


def fix_nomic_rotary(emb):
    """แก้ bug ของ nomic-embed-text-v1 (NomicBertDynamicNTKRotaryEmbedding):
    พอเจอข้อความยาวเกิน 2,048 token มันเขียนทับ inv_freq ด้วยค่าที่ scale แล้วแบบถาวร และเก็บ cos/sin cache ไว้
    ข้อความสั้นที่ encode ทีหลังจึงได้ตำแหน่งผิด (embedding เดิมเปลี่ยนไป cos 0.97-0.985)
    แก้โดย reset inv_freq และ cache ก่อน forward ทุกครั้ง (ภายใน forward ยาวยังใช้ dynamic NTK ตามปกติ)"""
    mods = [m for m in emb.model.modules() if type(m).__name__ == "NomicBertDynamicNTKRotaryEmbedding"]
    if not mods:
        return
    orig = emb.forward

    def forward(*a, **k):
        for m in mods:
            m.inv_freq = m._compute_inv_freq(device=m.inv_freq.device)
            m._seq_len_cached, m._cos_cached, m._sin_cached = 0, None, None
        return orig(*a, **k)
    emb.forward = forward


@torch.no_grad()
def late_pool(emb: Embedder, texts: list[str], char_spans: list[list[tuple[int, int]]],
              win: int = WIN, ov: int = OV) -> list[np.ndarray]:
    """late chunking แบบเร็ว: tokenize (instr + text), forward ครั้งเดียวต่อเอกสาร, mean-pool ตาม span
    span ขยายรวม [CLS]+instruction / [SEP] ตาม _extend_special_tokens ทางการ"""
    ids, tspans = [], []
    for t, cs in zip(texts, char_spans):
        starts = [s for s, _ in emb.tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        ts = []
        for a, b in cs:
            i, j = bisect.bisect_left(starts, a), bisect.bisect_left(starts, b)
            ts.append((i, max(j, i + 1)))
        tspans.append(extend_special_tokens(ts, emb.n_instr))
        ids.append(emb.tok(emb.d_instr + t)["input_ids"])
    out: list = [None] * len(texts)

    def pool(h, spans):
        n = h.shape[0]
        spans = [(min(s, n - 1), min(max(e, s + 1), n)) for s, e in spans]
        cs_ = torch.cat([torch.zeros_like(h[:1]), h.float().cumsum(0)])
        s = torch.tensor([a for a, _ in spans], device=h.device)
        e = torch.tensor([b for _, b in spans], device=h.device)
        return F.normalize((cs_[e] - cs_[s]) / (e - s).unsqueeze(-1), dim=-1).cpu().numpy()

    short = [i for i, x in enumerate(ids) if len(x) <= win]
    long_ = [i for i, x in enumerate(ids) if len(x) > win]
    for b in emb._batches([len(ids[i]) for i in short]):
        docs = [short[j] for j in b]
        inp, mask = emb._pad([ids[d] for d in docs])
        h = emb.forward(inp, mask)
        for j, d in enumerate(docs):
            out[d] = pool(h[j, : len(ids[d])], tspans[d])
    for d in long_:  # long late chunking (_embed_with_overlap ทางการ)
        x, parts = ids[d], []
        for a in range(0, len(x), win - ov):
            inp = torch.tensor([x[a:a + win]], device=DEVICE)
            h = emb.forward(inp, torch.ones_like(inp))[0]
            parts.append(h[ov:] if a > 0 else h)
            if a + win >= len(x):
                break
        out[d] = pool(torch.cat(parts), tspans[d])
    return out


def main(models):
    J = json.loads((DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
    papers, qs = J["papers"], J["questions"]
    # ข้อความ paper + ช่วงตัวอักษรของแต่ละ paragraph
    docs = []
    for p in papers:
        text, pr = "", []
        for i, para in enumerate(p["paras"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(para["text"])))
            text += para["text"]
        docs.append({"text": text, "pr": pr, "paras": [x["text"] for x in p["paras"]],
                     "sec": [x["section"] for x in p["paras"]]})
    results = json.loads((RES / "diag_late_qasper.json").read_text(encoding="utf-8")) \
        if (RES / "diag_late_qasper.json").exists() else {}
    for key in models:
        t_model = time.time()
        emb = Embedder(key)
        if next(emb.model.parameters()).dtype == torch.float32:
            # J2s/J2b/Nom โหลดมาเป็น fp32: attention 8,192 token ของ J2b (12 head) ใช้ ~3 GB ต่อ tensor จน OOM
            # แปลงเป็น fp16 ให้ทุกแบบ (naive และ late) ใช้ความละเอียดเดียวกัน; J3 เป็น bf16 อยู่แล้ว
            emb.model.half()
        ntok = [len(emb.tok(emb.d_instr + d["text"])["input_ids"]) for d in docs]
        is_long = np.array([n > WIN for n in ntok])
        print(f"\n== {key} ({emb.name}) paper ยาวเกิน {WIN} token: {is_long.sum()}/{len(docs)}", flush=True)
        E = {}
        t0 = time.time()
        flat = [p for d in docs for p in d["paras"]]
        Ef = emb.encode(flat, task="passage").numpy()
        E["naive"], k = [], 0
        for d in docs:
            E["naive"].append(Ef[k:k + len(d["paras"])]); k += len(d["paras"])
        torch.cuda.empty_cache()
        print(f"  naive {time.time() - t0:.0f}s", flush=True)

        t0 = time.time()
        E["late-paper"] = late_pool(emb, [d["text"] for d in docs], [d["pr"] for d in docs])
        torch.cuda.empty_cache()
        print(f"  late-paper {time.time() - t0:.0f}s, VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

        t0 = time.time()
        nb_t, nb_s, own = [], [], []
        for di, d in enumerate(docs):
            P = d["paras"]
            for i in range(len(P)):
                pre = P[i - 1] + "\n\n" if i > 0 else ""
                post = "\n\n" + P[i + 1] if i + 1 < len(P) else ""
                nb_t.append(pre + P[i] + post); nb_s.append([(len(pre), len(pre) + len(P[i]))]); own.append(di)
        R = late_pool(emb, nb_t, nb_s)
        E["late-neighbors"] = [[] for _ in docs]
        for di, r in zip(own, R):
            E["late-neighbors"][di].append(r[0])
        E["late-neighbors"] = [np.stack(x) for x in E["late-neighbors"]]
        torch.cuda.empty_cache()
        print(f"  late-neighbors {time.time() - t0:.0f}s, VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

        t0 = time.time()
        sec_t, sec_s, sec_own = [], [], []
        for di, d in enumerate(docs):
            i = 0
            while i < len(d["paras"]):
                j = i
                while j + 1 < len(d["paras"]) and d["sec"][j + 1] == d["sec"][i]:
                    j += 1
                text, spans = "", []
                for p in d["paras"][i:j + 1]:
                    if text:
                        text += "\n\n"
                    spans.append((len(text), len(text) + len(p))); text += p
                sec_t.append(text); sec_s.append(spans); sec_own.append(di)
                i = j + 1
        R = late_pool(emb, sec_t, sec_s)
        E["late-section"] = [[] for _ in docs]
        for di, r in zip(sec_own, R):
            E["late-section"][di].extend(list(r))
        E["late-section"] = [np.stack(x) for x in E["late-section"]]
        torch.cuda.empty_cache()
        print(f"  late-section {time.time() - t0:.0f}s, VRAM peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)

        Q = emb.encode([q["q"] for q in qs], task="query").numpy()
        q_long = np.array([is_long[q["pid"]] for q in qs])
        res = {"n_long_papers": int(is_long.sum()), "n_q_short": int((~q_long).sum()), "n_q_long": int(q_long.sum())}
        for name in ("naive", "late-neighbors", "late-section", "late-paper"):
            h1, r5, mrr = [], [], []
            for qi, q in enumerate(qs):
                order = np.argsort(-(E[name][q["pid"]] @ Q[qi]))
                g = set(q["gold"])
                h1.append(float(order[0] in g))
                r5.append(len(set(order[:5].tolist()) & g) / len(g))
                mrr.append(next((1 / (i + 1) for i, d in enumerate(order[:10]) if d in g), 0.0))
            h1, r5, mrr = map(np.array, (h1, r5, mrr))
            adj = {grp: float(np.mean([(X[:-1] * X[1:]).sum(1).mean() for X, L in zip(E[name], is_long)
                                       if len(X) > 1 and L == (grp == "long")])) for grp in ("short", "long")}
            res[name] = {grp: {"Hit@1": round(float(h1[m].mean()), 4), "EvRecall@5": round(float(r5[m].mean()), 4),
                               "MRR@10": round(float(mrr[m].mean()), 4), "adj_cos": round(adj[grp], 4)}
                         for grp, m in (("short", ~q_long), ("long", q_long))}
            s, l = res[name]["short"], res[name]["long"]
            print(f"  {name:15s} short: MRR={s['MRR@10']:.3f} R@5={s['EvRecall@5']:.3f} cos={s['adj_cos']:.3f} | "
                  f"long: MRR={l['MRR@10']:.3f} R@5={l['EvRecall@5']:.3f} cos={l['adj_cos']:.3f}", flush=True)
        results[key] = {"model": emb.name, **res, "seconds": round(time.time() - t_model)}
        (RES / "diag_late_qasper.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  รวม {time.time() - t_model:.0f}s (คำถาม: สั้น {res['n_q_short']}, ยาว {res['n_q_long']})", flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["J2s", "J2b", "Nom", "J3"])
