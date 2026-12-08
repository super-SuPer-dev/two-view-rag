"""N6: รวม naive กับ N2 (หัวเอกสาร + ±32) แบบไม่ train ไม่ใช้ LLM

  sum     : คะแนน naive + คะแนน N2            (= concat embedding ทั้งสองแล้วใช้ query ซ้ำสองชุด)
  max     : max(คะแนน naive, คะแนน N2)
  avg-emb : normalize(e_naive + e_N2)

  J2s: ConTEB football / geography / insurance / covid-qa / narrative-qa + Qasper paragraph (sum, avg-emb เท่านั้น)
  J3 : ConTEB football / insurance / covid-qa + NitiBench มาตรา
N2 ใช้ หัว 64 token (J2s) / หัว 128 token (J3) + ±32 ตามค่าที่ดีที่สุดในหัวข้อ 19

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/03_conteb_fusion/fusion.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/03_conteb_fusion/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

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
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import conteb_eval as ce  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import head_local as hl  # noqa: E402
import size_sweep as ss  # noqa: E402

T0 = time.time()


def rank_metric(S, hit):
    """S: (nq, nchunk) คะแนน, hit(qi, chunk_index_list) -> ค่าต่อคำถาม"""
    top = S.topk(10, dim=1).indices.cpu().numpy()
    return np.array([hit(i, r) for i, r in enumerate(top)])


def fuse_scores(Q, En, E2):
    Q, En, E2 = Q.to(dq.DEVICE), En.to(dq.DEVICE), E2.to(dq.DEVICE)
    Sn, S2 = Q @ En.T, Q @ E2.T
    Sa = Q @ F.normalize(En + E2, dim=-1).T
    return {"naive": Sn, "N2": S2, "sum": Sn + S2, "max": torch.maximum(Sn, S2), "avg-emb": Sa}


def show(name, S, scale=1.0):
    line, out = f"  {name:22s}", {}
    best = max(("naive", "N2"), key=lambda k: S[k].mean())
    for k, v in S.items():
        lo, hi = bl.ci(v - S[best])
        mk = "" if k in ("naive", "N2") else ("*" if lo > 0 else ("-" if hi < 0 else "="))
        line += f" | {k} {scale * v.mean():.3f}{mk}"
        out[k] = round(float(scale * v.mean()), 4)
    print(line + f"   (เทียบกับตัวที่ดีกว่าระหว่าง naive/N2 = {best})", flush=True)
    return out


def conteb(emb, name, H, R, key):
    docs, qs = ce.build(name)
    texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
    cids = [c for d in docs for c in d["cids"]]
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["query"] for q in qs], task="query")
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage")
    E2 = hl.head_local(emb, ids, tsp, H, 32)
    hit = lambda i, r: next((1 / math.log2(j + 2) for j, x in enumerate(r) if cids[x] == qs[i]["chunk_id"]), 0.0)
    R[f"{name}_{key}"] = show(f"ConTEB {name}", {k: rank_metric(S, hit) for k, S in fuse_scores(Q, En, E2).items()}, 100)


def qasper(emb, H, R, key):
    texts, csp = [d["text"] for d in ss.docs], [d["pr"] for d in ss.docs]
    ids, tsp = hl.tok_spans(emb, texts, csp)
    Q = emb.encode([q["q"] for q in ss.qs], task="query").numpy()
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage")
    E2 = hl.head_local(emb, ids, tsp, H, 32)
    ev = lambda E, Qm: ss.evidence_recall(csp, bl.split(E.numpy(), csp), Qm, 300)
    S = {"naive": ev(En, Q), "N2": ev(E2, Q),
         "sum": ev(torch.cat([En, E2], 1), np.concatenate([Q, Q], 1)),  # concat = ผลรวมคะแนน
         "avg-emb": ev(F.normalize(En + E2, dim=-1), Q)}
    R[f"qasper_{key}"] = show("Qasper paragraph", S)


def niti(emb, H, R, key):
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
    ids, tsp = hl.tok_spans(emb, texts, csp)
    qs = N["questions"]
    Q = emb.encode([q["q"] for q in qs], task="query")
    En = emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage")
    E2 = hl.head_local(emb, ids, tsp, H, 32)
    hit = lambda i, r: next((1 / (j + 1) for j, x in enumerate(gids[r]) if x in set(qs[i]["gold"])), 0.0)
    R[f"niti_{key}"] = show("NitiBench มาตรา", {k: rank_metric(S, hit) for k, S in fuse_scores(Q, En, E2).items()})


if __name__ == "__main__":
    R = {}
    for key, H, sets, extra in (("J2s", 64, ["football", "geography", "insurance", "covid-qa", "narrative-qa"], qasper),
                                ("J3", 128, ["football", "insurance", "covid-qa"], niti)):
        t0 = time.time()
        emb = hl.load(key)
        print(f"\n== {key}  (* / - / = : ดีกว่า / แย่กว่า / ไม่ต่าง จากตัวที่ดีกว่าระหว่าง naive กับ N2)", flush=True)
        for s in sets:
            conteb(emb, s, H, R, key); torch.cuda.empty_cache()
        extra(emb, H, R, key)
        (dq.RES / "fusion.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  [{key}: {time.time() - t0:.0f}s]", flush=True)
        del emb; gc.collect(); torch.cuda.empty_cache()
    print(f"\nรวม {time.time() - T0:.0f}s")
