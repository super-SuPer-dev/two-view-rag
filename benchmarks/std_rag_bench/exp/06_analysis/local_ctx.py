"""[นอกแผน] O1 + O2: บริบทข้างๆ อย่างเดียว (ไม่มีหัวเอกสาร) เป็นตัวเลือกแทน N2 ใน z-max

ที่มา: CRAwLeR-DK [R35] — หัวเอกสารของกฎหมายยาวไม่ช่วย (mE5 ทำร้าย) แต่ ±32 ช่วยมาก
บริบท (เฉลี่ยเฉพาะ token ของ chunk เสมอ; ไม่ใส่หัวเอกสาร):
  ±32      : token[s−32 : e+32]
  L128R32  : token[s−128 : e+32]  (ซ้ายมากกว่า เพราะหัวข้อของ § / ย่อหน้ามักอยู่ก่อน chunk)
  L64R0    : token[s−64 : e]
เทียบกับ N2 (หัว + ±32); รวมกับ naive ด้วย z-max แบบสุ่ม 1,000 + union top-100
ขั้นตอน: เลือกบริบทจากกลุ่ม A (14 การทดลองระดับ chunk) → ดูกลุ่ม B, C (WangchanX, mldr), D, CRAwLeR ด้วยตัวที่เลือก
(B / C / D / CRAwLeR ถูกดูไปแล้วกับวิธีอื่น จึงเป็นการยืนยันที่อ่อนกว่า held-out แรก — บันทึกไว้)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/local_ctx.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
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
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402,F401
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
CTX = {"±32": (32, 32), "L128R32": (128, 32), "L64R0": (64, 0)}
NITI = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))


@torch.no_grad()
def asym(emb, ids_list, chunks_list, L, Rr, maxlen=8192):
    cls, sep = emb.tok.cls_token_id, emb.tok.sep_token_id
    instr = emb.tok(emb.d_instr, add_special_tokens=False)["input_ids"] if emb.d_instr else []
    pre = 1 + len(instr)
    seqs, pos = [], []
    for ids, chunks in zip(ids_list, chunks_list):
        for s, e in chunks:
            a, b = max(0, s - L), min(len(ids), e + Rr)
            seq = [cls] + instr + ids[a:b] + [sep]
            ps, pe = pre + (s - a), pre + (e - a)
            if len(seq) > maxlen:  # ตัดบริบทซ้ายก่อน แล้วค่อยตัดท้าย
                cut = min(len(seq) - maxlen, s - a)
                seq = [cls] + instr + ids[a + cut:b] + [sep]; ps -= cut; pe -= cut
                if len(seq) > maxlen:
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


def niti_docs():
    texts, csp = [], []
    for law in NITI["laws"]:
        t, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                t += "\n\n"
            pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
        texts.append(t); csp.append(pr)
    return texts, csp


def task_list():
    """(กลุ่ม, ชื่อ, key, cache เดิม (มี Q/En/E2), texts, csp, labels, gold, kind, max_length)"""
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    groupD = json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    nt_, ncsp = niti_docs()
    gids = [s["idx"] for law in NITI["laws"] for s in law["sections"]]

    def from_data(data, name):
        ce.DATA = data
        docs, qs = ce.build(name)
        return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
                [q.get("gold", [q["chunk_id"]]) for q in qs])
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            if name == "niti":
                yield "A", name, key, f"{name}_{key}", nt_, ncsp, gids, [q["gold"] for q in NITI["questions"]], "mrr", 512 if key == "ME5" else 8192
            else:
                t, c, l, g = from_data(conteb, name)
                yield "A", name, key, f"{name}_{key}", t, c, l, g, "ndcg", 512 if key == "ME5" else 8192
    for key in ("J2s", "J3"):
        for name in fr.nt.SETS:
            t, c, l, g = from_data(fr.nt.DATA, name)
            yield "B", name, key, f"heldoutB_{name}_{key}", t, c, l, g, "ndcg", 8192
    for key in ("ME5", "J3"):
        yield "C", "WangchanX", key, f"heldoutC_wangchanx_{key}", nt_, ncsp, gids, [q["gold"] for q in wq], "mrr", 512 if key == "ME5" else 8192
    t, c, l, g = from_data(conteb, "mldr-conteb-eval")
    yield "C", "mldr", "J2s", "heldoutC_mldr_J2s", t, c, l, g, "ndcg", 8192
    for name, keys in (("us_constitution:test_8k", ("J2s", "J3")), ("us_constitution:hard_test_8k", ("J2s", "J3")),
                       ("narrative_qa_non_0:train", ("J2s", "J3")), ("football-max:train", ("J2s", "J3"))):
        t, c, l, g = from_data(groupD, name)
        for key in keys:
            yield "D", name, key, f"groupD_{name.replace(':', '_')}_{key}", t, c, l, g, "ndcg", 8192
    ce.DATA = fr.nt.DATA


def main():
    R, order = {}, ["J2s", "ME5", "J3"]
    tasks = sorted(task_list(), key=lambda x: order.index(x[2]))
    cur, emb = None, None
    for grp, name, key, tag, texts, csp, labels, gold, kind, ml in tasks:
        if key != cur:
            del emb; gc.collect(); torch.cuda.empty_cache()
            emb = lc.Embedder(key) if key == "ME5" else hl.load(key); cur = key
        base = torch.load(CACHE / f"{tag}.pt")

        def make():
            ids, tsp = hl.tok_spans(emb, texts, csp)
            return {k: asym(emb, ids, tsp, L, Rr, ml) for k, (L, Rr) in CTX.items()}
        E = tw.cached(f"{tag}_localctx", make)
        labels_a = np.array(labels)
        M: dict = {}
        for b in range(0, base["Q"].shape[0], 1000):
            Qb = base["Q"][b:b + 1000].to(dq.DEVICE)
            S = {"naive": Qb @ base["En"].to(dq.DEVICE).T, "N2": Qb @ base["E2"].to(dq.DEVICE).T}
            S |= {k: Qb @ v.to(dq.DEVICE).T for k, v in E.items()}
            S |= {f"z(n,{k})": tw.zmax_k([S["naive"], S[k]]) for k in ["N2", *CTX]}
            for k, s in S.items():
                M.setdefault(k, []).append(fr.rank_metric(s, labels_a, gold[b:b + 1000], kind))
            del S; torch.cuda.empty_cache()
        M = {k: np.concatenate(v) for k, v in M.items()}
        R[f"{grp}|{name}|{key}"] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()}
        print(f"  [{grp}] {name:28s} {key:3s} " + " ".join(f"{k} {v:5.1f}" for k, v in R[f'{grp}|{name}|{key}'].items()), flush=True)
        (dq.RES / "local_ctx.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    del emb; gc.collect(); torch.cuda.empty_cache()
    keys = list(next(iter(R.values())))
    for grp in ("A", "B", "C", "D", "B+C+D"):
        rows = [v for k, v in R.items() if k.split("|")[0] in grp.split("+")]
        best = [max(r["naive"], r["N2"]) for r in rows]
        print(f"\n== {grp} ({len(rows)}): ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive สุด")
        for k in keys:
            reg = [b - r[k] for b, r in zip(best, rows)]
            print(f"  {k:12s} {np.mean([r[k] for r in rows]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {min(r[k] - r['naive'] for r in rows):+5.1f}")
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
