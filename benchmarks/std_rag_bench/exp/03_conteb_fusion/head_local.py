"""N2 ใน ROADMAP: บริบท = หัวเอกสาร (H token แรก) + ช่วงรอบตัว (±m token)

input ของแต่ละ chunk = [CLS] + instr + token[0:H] + [SEP] + token[s-m : e+m] + [SEP]
(ถ้าช่วงรอบตัวทับหัวเอกสาร ใช้ token[0 : e+m] ต่อเนื่องแทน) แล้ว mean-pool เฉพาะ token ของ chunk
แนวคิด: ConTEB (หัวข้อ 18) แสดงว่าข้อมูลที่ chunk ขาดอยู่ได้ทั้งต้นเอกสาร (football / geography) และข้างๆ (insurance)
บริบทนี้ให้ทั้งสองอย่างโดยไม่ต้องเห็นทั้งเอกสาร (ซึ่งทำให้ embedding กลืนกัน) ไม่ใช้ LLM ไม่ train

ชุดทดสอบ
  ConTEB football / geography / insurance / covid-qa / narrative-qa   nDCG@10           J2s, J3
  Qasper paragraph (ภายใน paper)                                       EvRecall@300       J2s, J3
  NitiBench มาตรา (ค้นทั้งคลัง, หัวเอกสาร = ต้นพระราชบัญญัติ)            MRR@10             J3

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/head_local.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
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
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import conteb_eval as ce  # noqa: E402  (build, ndcg)
import diag_late_qasper as dq  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402
import size_sweep as ss  # noqa: E402

T0 = time.time()
CONFIGS = [(64, 32), (128, 32), (128, 64)]  # (H, m)


@torch.no_grad()
def head_local(emb, ids_list, chunks_list, H, m, maxlen=8192):
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre = 1 + len(instr)
    seqs, pos = [], []
    for ids, chunks in zip(ids_list, chunks_list):
        for s, e in chunks:
            a, b = max(0, s - m), min(len(ids), e + m)
            if a <= H:  # ช่วงรอบตัวทับ/ติดหัวเอกสาร: ใช้ข้อความต่อเนื่องจากต้นเอกสาร
                body, off = ids[0:b], pre
                ps, pe = off + s, off + e
            else:
                body = ids[0:H] + [sep] + ids[a:b]
                ps, pe = pre + H + 1 + (s - a), pre + H + 1 + (e - a)
            seq = [cls] + instr + body + [sep]
            if len(seq) > maxlen:  # ตัดท้ายให้พอดีโมเดล (chunk ยาวมาก)
                seq = seq[:maxlen - 1] + [sep]; pe = min(pe, maxlen - 1)
            seqs.append(seq); pos.append((ps, max(pe, ps + 1)))
    out = None
    for bt in emb._batches([len(x) for x in seqs]):
        inp, mask = emb._pad([seqs[i] for i in bt])
        h = emb.forward(inp, mask)
        cs = torch.cat([torch.zeros_like(h[:, :1]), h.cumsum(1)], 1)
        r = torch.arange(len(bt), device=h.device)
        s = torch.tensor([pos[i][0] for i in bt], device=h.device); e = torch.tensor([pos[i][1] for i in bt], device=h.device)
        v = F.normalize((cs[r, e] - cs[r, s]) / (e - s).unsqueeze(-1), dim=-1).cpu()
        if out is None:
            out = torch.empty((len(seqs), v.shape[1]))
        out[bt] = v
    return out


def variants(emb, docs_text, char_spans, ids, tsp, ml=8192):
    V = {"naive": emb.encode([t[a:b] for t, sp in zip(docs_text, char_spans) for a, b in sp], task="passage", max_length=ml),
         "±32": mt.margin_late(emb, ids, tsp, 32, ml)}
    for H, m in CONFIGS:
        V[f"หัว{H}+±{m}"] = head_local(emb, ids, tsp, H, m, ml)
        torch.cuda.empty_cache()
    V["ทั้งเอกสาร"] = torch.from_numpy(np.concatenate(dq.late_pool(emb, docs_text, char_spans)))
    torch.cuda.empty_cache()
    return V


def show(name, S, scale=1.0):
    line = f"  {name:22s}"
    out = {}
    for k, v in S.items():
        lo, hi = bl.ci(v - S["naive"])
        mk = "" if k == "naive" else ("*" if lo > 0 else ("-" if hi < 0 else ""))
        line += f" | {k} {scale * v.mean():.3f}{mk}"
        out[k] = {"score": round(float(scale * v.mean()), 4), "vs_naive_CI": [round(scale * lo, 4), round(scale * hi, 4)]}
    print(line, flush=True)
    return out


def load(key):
    emb = lc.Embedder(key)
    if next(emb.model.parameters()).dtype == torch.float32:
        emb.model.half()
    return emb


def tok_spans(emb, texts, char_spans):
    enc = [emb.tok(t, add_special_tokens=False, return_offsets_mapping=True) for t in texts]
    ids = [e["input_ids"] for e in enc]
    tsp = [[bl.tok_span([a for a, _ in e["offset_mapping"]], a, b) for a, b in sp] for e, sp in zip(enc, char_spans)]
    return ids, tsp


def run_conteb(emb, R, key):
    for name in ["football", "geography", "insurance", "covid-qa", "narrative-qa"]:
        docs, qs = ce.build(name)
        texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
        cids = [c for d in docs for c in d["cids"]]
        ids, tsp = tok_spans(emb, texts, csp)
        Q = emb.encode([q["query"] for q in qs], task="query")
        V = variants(emb, texts, csp, ids, tsp)
        R[f"conteb_{name}_{key}"] = show(f"ConTEB {name}", {k: ce.ndcg(E, cids, Q, qs) for k, E in V.items()}, 100)


def run_qasper(emb, R, key):
    texts, csp = [d["text"] for d in ss.docs], [d["pr"] for d in ss.docs]
    ids, tsp = tok_spans(emb, texts, csp)
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    V = variants(emb, texts, csp, ids, tsp)
    R[f"qasper_{key}"] = show("Qasper paragraph", {k: ss.evidence_recall(csp, bl.split(E.numpy(), csp), Q, 300) for k, E in V.items()})


def run_niti(emb, R, key):
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    texts, csp = [], []
    for law in N["laws"]:
        t, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                t += "\n\n"
            pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
        texts.append(t); csp.append(pr)
    gids = np.array([s["idx"] for law in N["laws"] for s in law["sections"]])
    ids, tsp = tok_spans(emb, texts, csp)
    qs = N["questions"]
    Q = emb.encode([q["q"] for q in qs], task="query").to(dq.DEVICE)
    V = variants(emb, texts, csp, ids, tsp)

    def mrr(E):
        top = (Q @ E.to(dq.DEVICE).T).topk(10, dim=1).indices.cpu().numpy()
        return np.array([next((1 / (i + 1) for i, x in enumerate(gids[r]) if x in set(q["gold"])), 0.0) for r, q in zip(top, qs)])
    R[f"niti_{key}"] = show("NitiBench มาตรา", {k: mrr(E) for k, E in V.items()})


if __name__ == "__main__":
    f = dq.RES / "head_local.json"
    R = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for key, parts in (("J2s", (run_conteb, run_qasper)), ("J3", (run_conteb, run_qasper, run_niti))):
        t0 = time.time()
        emb = load(key)
        print(f"\n== {key} ({emb.name})  (* / - = ดีกว่า / แย่กว่า naive อย่างมีนัยสำคัญ)", flush=True)
        for p in parts:
            p(emb, R, key)
            f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  [{key}: {time.time() - t0:.0f}s]", flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()
    print(f"\nรวม {time.time() - T0:.0f}s")
