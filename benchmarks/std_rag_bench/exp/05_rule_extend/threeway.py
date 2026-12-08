"""งาน 3: z-max สามทาง — naive + P-text + N2 และ naive + P-pool + N2

แนวคิด: P-text เด่นบนชุดที่ข้อมูลอยู่ต้นเอกสาร (token ชื่อ entity ถูกนับใน embedding), N2 เด่นบน insurance (±32), naive เด่นเมื่อ chunk ครบในตัว
z ต่อ query จากตัวอย่างสุ่ม 1,000 ของแต่ละ index, ผู้สมัคร = union top-100 ของทุก index ที่ใช้; เลือกบนกลุ่ม A แล้วดู B + C
A ใช้ cache (EP = P-text, EP0 = P-pool จาก prefix_baseline.py); B / C encode P-text ใหม่ (เก็บ cache *_ptext.pt)

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/threeway.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import bounded_late as bl  # noqa: E402
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import size_sweep as ss  # noqa: E402
from prefix_baseline import prefixed_texts  # noqa: E402

nt, ce = fr.nt, fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
NITI = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))


def zmax_k(Ss, zfn=fr.zsamp, pool_n=100):
    Z = [zfn(S) for S in Ss]
    n = min(pool_n, Ss[0].shape[1])
    pool = torch.zeros_like(Ss[0], dtype=torch.bool)
    for S in Ss:
        pool.scatter_(1, S.topk(n, dim=1).indices, True)
    m = Z[0]
    for z in Z[1:]:
        m = torch.maximum(m, z)
    return torch.where(pool, m, torch.full_like(m, -1e9))


def variants(S, zfn=fr.zsamp):
    return {"naive": S["naive"], "N2": S["N2"], "P-text": S["P-text"], "P-pool": S["P-pool"],
            "z(n,N2)": zmax_k([S["naive"], S["N2"]], zfn), "z(n,Pt)": zmax_k([S["naive"], S["P-text"]], zfn),
            "z(n,Pt,N2)": zmax_k([S["naive"], S["P-text"], S["N2"]], zfn),
            "z(n,Pp,N2)": zmax_k([S["naive"], S["P-pool"], S["N2"]], zfn),
            "z(n,Pt,Pp,N2)": zmax_k([S["naive"], S["P-text"], S["P-pool"], S["N2"]], zfn)}


def cached(tag, fn):
    p = CACHE / f"{tag}.pt"
    if p.exists():
        return torch.load(p)
    obj = fn(); torch.save(obj, p)
    return obj


# ---------------------------------------------------------------- กลุ่ม A (cache ทั้งหมด)
def gen_a():
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"), ("J2s", "SciFact", "fixed"),
                         ("J2s", "SciFact", "sentences"), ("J3", "SciFact", "fixed")):
        base, pre = torch.load(CACHE / f"beir_{dsn}_{key}_{ck}.pt"), torch.load(CACHE / f"beir_{dsn}_{key}_{ck}_prefix.pt")
        Dn, D2, metric = fr.beir_task(key, dsn, ck)
        ds = lc.get_dataset(dsn)
        qids = list(ds["queries"]); did = {x: i for i, x in enumerate(ds["doc_ids"])}
        Q, cdoc = base["Q"].to(dq.DEVICE), base["cdoc"].to(dq.DEVICE)

        def agg(E):
            D = torch.full((Q.shape[0], base["n_docs"]), -1e9, device=dq.DEVICE).scatter_reduce(
                1, cdoc.expand(Q.shape[0], -1), Q @ E.to(dq.DEVICE).T, "amax")
            bad = D < -1e8
            D = torch.where(bad, D.masked_fill(bad, float("inf")).min(1, keepdim=True).values, D)
            for j, q in enumerate(qids):
                if q in did:
                    D[j, did[q]] = D[j].min() - 1
            return D
        yield f"BEIR {dsn} {ck} / {key}", {"naive": Dn, "N2": D2, "P-text": agg(pre["EP"]), "P-pool": agg(pre["EP0"])}, metric
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            base, pre = torch.load(CACHE / f"{name}_{key}.pt"), torch.load(CACHE / f"{name}_{key}_prefix.pt")
            Q = base["Q"].to(dq.DEVICE)
            S = {"naive": Q @ base["En"].to(dq.DEVICE).T, "N2": Q @ base["E2"].to(dq.DEVICE).T,
                 "P-text": Q @ pre["EP"].to(dq.DEVICE).T, "P-pool": Q @ pre["EP0"].to(dq.DEVICE).T}
            labels = np.array(base["labels"])
            kind = "mrr" if name == "niti" else "ndcg"
            yield f"{name} / {key}", S, (lambda labels, gold, kind: (lambda s: fr.rank_metric(s, labels, gold, kind)))(labels, base["gold"], kind)


# ---------------------------------------------------------------- กลุ่ม B / C (encode P-text)
def ptext(emb, texts, csp, H, ml):
    ids, tsp = hl.tok_spans(emb, texts, csp)
    ct = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
    return emb.encode(prefixed_texts(emb.tok, ids, tsp, ct, H), task="passage", max_length=ml)


def load_S(base, Ep):
    Q = base["Q"].to(dq.DEVICE)
    return {"naive": Q @ base["En"].to(dq.DEVICE).T, "N2": Q @ base["E2"].to(dq.DEVICE).T,
            "P-text": Q @ Ep.to(dq.DEVICE).T, "P-pool": Q @ base["EP0"].to(dq.DEVICE).T}


def gen_bc():
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        for name in nt.SETS:
            docs, qs = ce.build(name)
            texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
            Ep = cached(f"heldoutB_{name}_{key}_ptext", lambda: ptext(emb, texts, csp, H, 8192))
            labels = np.array([c for x in docs for c in x["cids"]])
            gold = [q.get("gold", [q["chunk_id"]]) for q in qs]
            yield f"{name} / {key}", load_S(torch.load(CACHE / f"heldoutB_{name}_{key}.pt"), Ep), \
                (lambda s, labels=labels, gold=gold: fr.rank_metric(s, labels, gold, "ndcg"))
            torch.cuda.empty_cache()
        # mldr (C) ใช้ J2s
        if key == "J2s":
            ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
            docs, qs = ce.build("mldr-conteb-eval")
            ce.DATA = nt.DATA
            texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
            Ep = cached("heldoutC_mldr_J2s_ptext", lambda: ptext(emb, texts, csp, 64, 8192))
            labels = np.array([c for x in docs for c in x["cids"]])
            gold = [[q["chunk_id"]] for q in qs]
            yield "mldr / J2s", load_S(torch.load(CACHE / "heldoutC_mldr_J2s.pt"), Ep), \
                (lambda s, labels=labels, gold=gold: fr.rank_metric(s, labels, gold, "ndcg"))
        del emb; gc.collect(); torch.cuda.empty_cache()
    texts, csp = [], []
    for law in NITI["laws"]:
        t, pr = "", []
        for i, s in enumerate(law["sections"]):
            if i:
                t += "\n\n"
            pr.append((len(t), len(t) + len(s["text"]))); t += s["text"]
        texts.append(t); csp.append(pr)
    gids = np.array([s["idx"] for law in NITI["laws"] for s in law["sections"]])
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    for key, H, ml in (("ME5", 64, 512), ("J3", 128, 8192)):
        emb = lc.Embedder(key) if key == "ME5" else hl.load(key)
        Ep = cached(f"heldoutC_wangchanx_{key}_ptext", lambda: ptext(emb, texts, csp, H, ml))
        yield f"WangchanX / {key}", load_S(torch.load(CACHE / f"heldoutC_wangchanx_{key}.pt"), Ep), \
            (lambda s: fr.rank_metric(s, gids, [q["gold"] for q in wq], "mrr"))
        del emb; gc.collect(); torch.cuda.empty_cache()


def qasper_rows():
    qc, qt = [d["pr"] for d in ss.docs], [d["text"] for d in ss.docs]
    zfull = lambda S: (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key); dq.fix_nomic_rotary(emb)
        Ep = cached(f"heldoutC_qasper_{key}_ptext", lambda: ptext(emb, qt, qc, H, 8192))
        del emb; gc.collect(); torch.cuda.empty_cache()
        d = torch.load(CACHE / f"heldoutC_qasper_{key}.pt")
        Q = d["Q"].numpy()
        E = {k: bl.split(v.numpy(), qc) for k, v in (("naive", d["En"]), ("N2", d["E2"]), ("P-text", Ep), ("P-pool", d["EP0"]))}
        acc: dict = {}
        for qi, q in enumerate(ss.qs):
            p = q["pid"]
            S = {k: torch.from_numpy(e[p] @ Q[qi]).unsqueeze(0) for k, e in E.items()}
            doc, sp = ss.docs[p], qc[p]
            for k, s in variants(S, zfn=zfull).items():
                order = np.argsort(-s[0].numpy())
                cov = ss.cover(doc, [sp[i] for i in order], 300)
                acc.setdefault(k, []).append(np.mean([cov[doc["pr"][g][0]:doc["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
        yield f"Qasper / {key}", {k: np.array(v) for k, v in acc.items()}


def run(gen):
    return {name: {k: metric(v) for k, v in variants(S).items()} for name, S, metric in gen}


def show(label, rows):
    keys = list(next(iter(rows.values())))
    print(f"\n== {label}")
    for n, r in rows.items():
        print(f"  {n:28s} " + " ".join(f"{k} {100 * r[k].mean():5.1f}" for k in keys))
    best = {n: max(r["naive"].mean(), r["N2"].mean()) for n, r in rows.items()}
    best3 = {n: max(r["naive"].mean(), r["N2"].mean(), r["P-text"].mean()) for n, r in rows.items()}
    print(f"  สรุป {len(rows)} การทดลอง: ค่าเฉลี่ย | เสียเทียบ max(naive, N2) | เสียเทียบ max(naive, N2, P-text) | แย่กว่า naive สุด")
    out = {}
    for k in keys:
        mean = np.mean([100 * r[k].mean() for r in rows.values()])
        reg = [100 * (best[n] - r[k].mean()) for n, r in rows.items()]
        reg3 = [100 * (best3[n] - r[k].mean()) for n, r in rows.items()]
        worst = min(100 * (r[k].mean() - r["naive"].mean()) for r in rows.values())
        print(f"    {k:14s} {mean:5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {np.mean(reg3):5.2f} / {np.max(reg3):5.2f} | {worst:+5.1f}")
        out[k] = {"mean": round(float(mean), 2), "regret2": [round(float(np.mean(reg)), 2), round(float(np.max(reg)), 2)],
                  "regret3": [round(float(np.mean(reg3)), 2), round(float(np.max(reg3)), 2)], "worst_vs_naive": round(float(worst), 2)}
    return out


if __name__ == "__main__":
    A = run(gen_a())
    RA = show("A (เลือกค่า, 19)", A)
    BC = run(gen_bc()) | dict(qasper_rows())
    RBC = show("B + C (held-out, 25)", BC)
    json.dump({"A": RA, "BC": RBC, "rows": {n: {k: round(100 * float(v.mean()), 2) for k, v in r.items()} for n, r in (A | BC).items()}},
              open(dq.RES / "threeway.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"รวม {time.time() - T0:.0f}s")
