"""ทาง A ใน ROADMAP: Structure-bounded late chunking

late chunking ที่ chunk เห็นบริบท "เฉพาะภายในหน่วยโครงสร้างของตัวเอง" (paragraph / section / มาตรา)
  วิธีทำ: หน่วยโครงสร้างแต่ละหน่วย encode ครั้งเดียว ([CLS] + instr + ข้อความของหน่วย + [SEP])
          chunk ที่จุดกึ่งกลางอยู่ในหน่วยนั้น mean-pool จาก token ของตัวเอง
          (ถ้า chunk คร่อมขอบ หน่วยจะถูกขยายให้ครอบ chunk ทั้งก้อน; หน่วยยาวเกินโมเดลใช้ window รอบ chunk ภายในหน่วย)
  ไม่ใช้ LLM ไม่ train

เทียบ: naive (ไม่มีบริบท) / ±64 token / ภายใน paragraph / ภายใน section / ทั้งเอกสาร
เพดานอ้างอิง (F8 ใน ROADMAP): paragraph-naive (Qasper), มาตรา-naive (NitiBench)

Qasper   : jina-v2-small, nomic / chunk = fixed 32, fixed 64 (ตัดทั้งเอกสาร), paragraph แบ่งย่อย ≤ 64 token
           EvRecall@300 และ @100 คำ ภายใน paper
NitiBench: multilingual-e5-base, jina-v3 / chunk = fixed 553 ตัวอักษร (ทั้งฉบับ), มาตราแบ่งย่อย ≤ 128 token
           MRR@10 ระดับมาตรา ค้นทั้ง 5,127 มาตรา

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/02_late_window/bounded_late.py [qasper] [niti]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/02_late_window/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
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
import diag_late_qasper as dq  # noqa: E402  (VRAM cap, fix_nomic_rotary, late_pool)
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402  (margin_late, ME5)
import size_sweep as ss  # noqa: E402  (Qasper docs / qs / evidence_recall)

RNG = np.random.default_rng(0)
T0 = time.time()


# ---------------------------------------------------------------------------
@torch.no_grad()
def unit_late(emb, ids_list, chunks_list, units_list, maxlen=8192):
    """late chunking ที่บริบทจำกัดอยู่ในหน่วยโครงสร้าง
    ids_list: token id ต่อเอกสาร / chunks_list, units_list: (s, e) token span ต่อเอกสาร (units เรียงและไม่ทับกัน)
    คืน tensor (n_chunk รวม, dim) เรียงตามเอกสารแล้วตาม chunk"""
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre, room = 1 + len(instr), maxlen - 2 - len(instr)
    seqs, jobs = [], []  # jobs[i] = list of (global_chunk_index, s_pos, e_pos) ใน seqs[i]
    g = 0
    for ids, chunks, units in zip(ids_list, chunks_list, units_list):
        ustart = [a for a, _ in units]
        groups: dict[int, list] = {}
        for s, e in chunks:
            u = max(0, bisect.bisect_right(ustart, (s + e) // 2) - 1)
            groups.setdefault(u, []).append((g, s, e)); g += 1
        for u, items in groups.items():
            a = min(units[u][0], min(s for _, s, _ in items))
            b = max(units[u][1], max(e for _, _, e in items))
            if b - a <= room:
                seqs.append([cls] + instr + ids[a:b] + [sep])
                jobs.append([(gi, pre + s - a, pre + e - a) for gi, s, e in items])
            else:  # หน่วยยาวเกินโมเดล: window ยาว room รอบ chunk แต่ไม่ออกนอกหน่วย
                for gi, s, e in items:
                    e2 = min(e, s + room)
                    w0 = min(max(a, (s + e2) // 2 - room // 2), max(a, b - room))
                    w0 = min(w0, s); w1 = min(b, w0 + room)
                    seqs.append([cls] + instr + ids[w0:w1] + [sep])
                    jobs.append([(gi, pre + s - w0, pre + e2 - w0)])
    out = None
    for bt in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in bt])
        h = emb.forward(inp, mask)
        for j, si in enumerate(bt):
            cs = torch.cat([torch.zeros_like(h[j, :1]), h[j].cumsum(0)])
            for gi, s, e in jobs[si]:
                e = max(e, s + 1)
                v = F.normalize((cs[e] - cs[s]) / (e - s), dim=-1).cpu()
                if out is None:
                    out = torch.empty((g, v.shape[0]))
                out[gi] = v
    return out


def split(E, spans):
    out, k = [], 0
    for sp in spans:
        out.append(E[k:k + len(sp)]); k += len(sp)
    return out


def ci(d):
    v = d[RNG.integers(0, len(d), (1000, len(d)))].mean(1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def mark(lo, hi):
    return "*" if lo > 0 else ("-" if hi < 0 else "")


def tok_span(starts, a, b):
    i = bisect.bisect_left(starts, a)
    return (i, max(bisect.bisect_left(starts, b), i + 1))


# ---------------------------------------------------------------------------
def run_qasper(key):
    t0 = time.time()
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    dq.fix_nomic_rotary(emb)
    J = json.loads((dq.DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
    enc = [emb.tok(d["text"], add_special_tokens=False, return_offsets_mapping=True) for d in ss.docs]
    ids = [e["input_ids"] for e in enc]
    starts = [[a for a, _ in e["offset_mapping"]] for e in enc]
    para_u = [[tok_span(st, a, b) for a, b in d["pr"]] for st, d in zip(starts, ss.docs)]
    sec_u = []
    for pu, p in zip(para_u, J["papers"]):
        tops, units = [x["top"] for x in p["paras"]], []
        for i, (a, b) in enumerate(pu):
            if i and tops[i] == tops[i - 1]:
                units[-1] = (units[-1][0], b)
            else:
                units.append((a, b))
        sec_u.append(units)
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()

    def to_char(e, sp):
        return [(e["offset_mapping"][a][0], e["offset_mapping"][b - 1][1]) for a, b in sp]

    def score(csp, E):
        return {B: ss.evidence_recall(csp, E, Q, B) for B in (300, 100)}

    # เพดาน: paragraph-naive
    p_csp = [d["pr"] for d in ss.docs]
    ref = score(p_csp, split(emb.encode([p for d in ss.docs for p in [d["text"][a:b] for a, b in d["pr"]]],
                                         task="passage").numpy(), p_csp))
    print(f"\n== Qasper / {key}   เพดาน paragraph-naive: @300 {ref[300].mean():.3f}  @100 {ref[100].mean():.3f}", flush=True)
    res = {"paragraph_naive": {str(B): round(float(v.mean()), 4) for B, v in ref.items()}}
    chunkings = {
        "fixed32": [[(i, min(i + 32, len(x))) for i in range(0, len(x), 32)] for x in ids],
        "fixed64": [[(i, min(i + 64, len(x))) for i in range(0, len(x), 64)] for x in ids],
        "para-split64": [[(i, min(i + 64, b)) for a, b in pu for i in range(a, b, 64)] for pu in para_u],
    }
    for ck, tsp in chunkings.items():
        csp = [to_char(e, sp) for e, sp in zip(enc, tsp)]
        V = {"naive": split(emb.encode([d["text"][a:b] for d, sp in zip(ss.docs, csp) for a, b in sp],
                                       task="passage").numpy(), csp),
             "±64": split(mt.margin_late(emb, ids, tsp, 64).numpy(), csp),
             "ใน paragraph": split(unit_late(emb, ids, tsp, para_u).numpy(), csp),
             "ใน section": split(unit_late(emb, ids, tsp, sec_u).numpy(), csp),
             "ทั้งเอกสาร": dq.late_pool(emb, [d["text"] for d in ss.docs], csp)}
        torch.cuda.empty_cache()
        S = {name: score(csp, E) for name, E in V.items()}
        res[ck] = {}
        for B in (300, 100):
            base, line = S["naive"][B], f"  {ck:12s} @{B}: "
            for name, sc in S.items():
                lo, hi = ci(sc[B] - base)
                rlo, rhi = ci(sc[B] - ref[B])
                res[ck].setdefault(name, {})[str(B)] = {"score": round(float(sc[B].mean()), 4),
                                                         "vs_naive_CI": [round(lo, 4), round(hi, 4)],
                                                         "vs_paragraph_naive_CI": [round(rlo, 4), round(rhi, 4)]}
                line += f"{name} {sc[B].mean():.3f}{mark(lo, hi) if name != 'naive' else ''}{'^' if rlo > 0 else ''}  "
            print(line, flush=True)
    print(f"  ({time.time() - t0:.0f}s)  * ดีกว่า naive ขนาดเดียวกัน, - แย่กว่า, ^ ดีกว่าเพดาน paragraph-naive (นัยสำคัญ)", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------------
def run_niti(key):
    t0 = time.time()
    emb = lc.Embedder(key)
    ml = mt.MAXLEN.get(key, 8192)
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    texts, ids, units, starts, gid_of = [], [], [], [], []
    for law in N["laws"]:
        text, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(s["text"]))); text += s["text"]
        e = emb.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        st = [a for a, _ in e["offset_mapping"]]
        texts.append(text); ids.append(e["input_ids"]); starts.append(st)
        units.append([tok_span(st, a, b) for a, b in pr]); gid_of.append([s["idx"] for s in law["sections"]])
    qs = N["questions"]
    Q = emb.encode([q["q"] for q in qs], task="query", max_length=ml).to(dq.DEVICE)

    def mrr(E, owner):
        top = (Q @ E.to(dq.DEVICE).T).topk(min(300, E.shape[0]), dim=1).indices.cpu().numpy()
        out = []
        for row, q in zip(top, qs):
            secs = list(dict.fromkeys(owner[row].tolist()))[:10]
            out.append(next((1 / (i + 1) for i, x in enumerate(secs) if x in set(q["gold"])), 0.0))
        return np.array(out)

    sec_owner = np.array([g for gl in gid_of for g in gl])
    ref = mrr(emb.encode([s["text"] for law in N["laws"] for s in law["sections"]], task="passage", max_length=ml), sec_owner)
    print(f"\n== NitiBench / {key}   เพดาน มาตรา-naive MRR@10 {ref.mean():.3f}", flush=True)
    res = {"section_naive": round(float(ref.mean()), 4)}
    def fixed553(text, st):
        sp, s = [], 0
        while s < len(text):
            sp.append(tok_span(st, s, min(s + 553, len(text))))
            if s + 553 >= len(text):
                break
            s += 503
        return sp
    chunkings = {"fixed553c": [fixed553(t, st) for t, st in zip(texts, starts)],
                 "section-split128": [[(i, min(i + 128, b)) for a, b in us for i in range(a, b, 128)] for us in units]}
    win = (8192, 256) if ml >= 8192 else (512, 64)
    for ck, tsp in chunkings.items():
        owner = []
        for us, gl, sp in zip(units, gid_of, tsp):
            ust = [a for a, _ in us]
            owner += [gl[max(0, bisect.bisect_right(ust, (s + e) // 2) - 1)] for s, e in sp]
        owner = np.array(owner)
        csp = [[(st[a], st[b] if b < len(st) else len(t)) for a, b in sp] for t, st, sp in zip(texts, starts, tsp)]
        V = {"naive": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml),
             "ในมาตรา": unit_late(emb, ids, tsp, units, ml),
             "ทั้งฉบับ": torch.from_numpy(np.concatenate(dq.late_pool(emb, texts, csp, *win)))}
        torch.cuda.empty_cache()
        line, base, res[ck] = f"  {ck:16s} ({len(owner):,} chunk): ", None, {}
        for name, E in V.items():
            r = mrr(E, owner)
            base = r if base is None else base
            lo, hi = ci(r - base); rlo, rhi = ci(r - ref)
            res[ck][name] = {"MRR@10": round(float(r.mean()), 4), "vs_naive_CI": [round(lo, 4), round(hi, 4)],
                             "vs_section_naive_CI": [round(rlo, 4), round(rhi, 4)]}
            line += f"{name} {r.mean():.3f}{mark(lo, hi) if name != 'naive' else ''}{'^' if rlo > 0 else ''}  "
        print(line, flush=True)
    print(f"  ({time.time() - t0:.0f}s)  * ดีกว่า naive ของ chunk ชุดเดียวกัน, ^ ดีกว่าเพดาน มาตรา-naive", flush=True)
    del emb; gc.collect(); torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    args = sys.argv[1:] or ["qasper", "niti"]
    f = dq.RES / "bounded_late.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if "qasper" in args:
        for k in ("J2s", "Nom"):
            R[f"qasper_{k}"] = run_qasper(k); f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    if "niti" in args:
        for k in ("ME5", "J3"):
            R[f"niti_{k}"] = run_niti(k); f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nรวม {time.time() - T0:.0f}s")
