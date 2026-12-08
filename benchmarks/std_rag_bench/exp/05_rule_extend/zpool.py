"""z(naive, P-pool): ตัวเลือกที่หลักฐานรองรับมากที่สุดหลัง [R29] — ทดสอบทุกกลุ่มชุด

P-pool = input "[CLS] instr หัวเอกสาร H token [SEP] chunk [SEP]" เฉลี่ยเฉพาะ token ของ chunk (= N2 ที่ m = 0)
z-max  = z-score ต่อ query จากตัวอย่างสุ่ม 1,000 + ผู้สมัคร union top-100 (เหมือน REPORT 4.3); ค่า H ล็อกเดิม (64 J2s / mE5, 128 J3)
กลุ่ม A: 19 การทดลองที่ใช้เลือกค่า [R22]  — จาก results/emb_cache/ (naive, N2, และ EP0 = P-pool จาก prefix_baseline.py) ไม่ต้อง encode
กลุ่ม B: ConTEB held-out 10 ชุด × J2s / J3 [R29] — encode naive / N2 / P-pool ใหม่ (เก็บ cache)
กลุ่ม C: ด้านที่ naive ดีกว่า [R25] — WangchanX (mE5, J3), Qasper ภายใน paper (J2s, J3), ConTEB mldr (J2s)
รายงาน: ค่าเฉลี่ย และ "เสีย" เทียบตัวที่ดีกว่าระหว่าง naive กับวิธีบริบท (N2 สำหรับ z(n,N2), P-pool สำหรับ z(n,P-pool))

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/zpool.py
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
import fusion_topn as ft  # noqa: E402
import head_local as hl  # noqa: E402
import latechunk as lc  # noqa: E402
import neighbour_test as nt  # noqa: E402  (ตั้ง ce.DATA = held-out + extra)
import size_sweep as ss  # noqa: E402

ce = nt.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
R: dict = {"A": {}, "B": {}, "C": {}}
KEYS = ["naive", "N2", "P-pool", "z(n,N2)", "z(n,P-pool)"]


def fuse(S):
    S["z(n,N2)"] = ft.zmax_sampled(S["naive"], S["N2"], 1000)
    S["z(n,P-pool)"] = ft.zmax_sampled(S["naive"], S["P-pool"], 1000)
    return S


def report(group, name, M):
    lo, hi = bl.ci(M["z(n,P-pool)"] - M["naive"])
    lo2, hi2 = bl.ci(M["z(n,P-pool)"] - M["z(n,N2)"])
    print(f"  {name:30s} " + " ".join(f"{k} {100 * M[k].mean():5.1f}" for k in KEYS)
          + f" | zP−naive {100 * (M['z(n,P-pool)'].mean() - M['naive'].mean()):+5.1f} ({100 * lo:+.1f},{100 * hi:+.1f})"
          + f" | zP−zN2 {100 * (M['z(n,P-pool)'].mean() - M['z(n,N2)'].mean()):+5.1f} ({100 * lo2:+.1f},{100 * hi2:+.1f})", flush=True)
    R[group][name] = {k: round(100 * float(M[k].mean()), 2) for k in KEYS}


def cached(tag, fn):
    p = CACHE / f"{tag}.pt"
    if p.exists():
        return torch.load(p)
    obj = fn(); torch.save(obj, p)
    return obj


def rank_metric(S, labels, gold, kind):
    top = S.topk(min(10, S.shape[1]), dim=1).indices.cpu().numpy()
    out = []
    for r, g in zip(top, gold):
        g = set(g)
        if kind == "mrr":
            out.append(next((1 / (i + 1) for i, x in enumerate(labels[r]) if x in g), 0.0))
        else:
            dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(labels[r]) if x in g)
            out.append(dcg / sum(1 / math.log2(i + 2) for i in range(min(10, len(g)))))
    return np.array(out)


# ---------------------------------------------------------------- กลุ่ม A (cache)
def group_a():
    print("\n== A: 19 การทดลองที่ใช้เลือกค่า (cache)")
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"), ("J2s", "SciFact", "fixed"),
                         ("J2s", "SciFact", "sentences"), ("J3", "SciFact", "fixed")):
        base, pre = torch.load(CACHE / f"beir_{dsn}_{key}_{ck}.pt"), torch.load(CACHE / f"beir_{dsn}_{key}_{ck}_prefix.pt")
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
        S = fuse({"naive": agg(base["En"]), "N2": agg(base["E2"]), "P-pool": agg(pre["EP0"])})
        M = {}
        for k, s in S.items():
            top = s.topk(10, dim=1).indices.cpu().tolist()
            vals = []
            for j, q in enumerate(qids):
                rel = ds["qrels"].get(q, {})
                dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
                ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
                idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
                vals.append(dcg / idcg if idcg > 0 else 0.0)
            M[k] = np.array(vals)
        report("A", f"BEIR {dsn} {ck} / {key}", M)
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            base, pre = torch.load(CACHE / f"{name}_{key}.pt"), torch.load(CACHE / f"{name}_{key}_prefix.pt")
            Q = base["Q"].to(dq.DEVICE)
            S = fuse({"naive": Q @ base["En"].to(dq.DEVICE).T, "N2": Q @ base["E2"].to(dq.DEVICE).T,
                      "P-pool": Q @ pre["EP0"].to(dq.DEVICE).T})
            kind = "mrr" if name == "niti" else "ndcg"
            labels = np.array(base["labels"])
            report("A", f"{'NitiBench' if name == 'niti' else 'ConTEB ' + name} / {key}",
                   {k: rank_metric(s, labels, base["gold"], kind) for k, s in S.items()})


# ---------------------------------------------------------------- กลุ่ม B (ConTEB held-out + extra)
def group_b():
    print("\n== B: ConTEB held-out 10 ชุด")
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        for name in nt.SETS:
            docs, qs = ce.build(name)

            def make():
                texts, csp = [d["text"] for d in docs], [d["spans"] for d in docs]
                ids, tsp = hl.tok_spans(emb, texts, csp)
                return {"Q": emb.encode([q["query"] for q in qs], task="query"),
                        "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage"),
                        "E2": hl.head_local(emb, ids, tsp, H, 32), "EP0": hl.head_local(emb, ids, tsp, H, 0)}
            d = cached(f"heldoutB_{name}_{key}", make)
            labels = np.array([c for x in docs for c in x["cids"]])
            Q = d["Q"].to(dq.DEVICE)
            S = fuse({"naive": Q @ d["En"].to(dq.DEVICE).T, "N2": Q @ d["E2"].to(dq.DEVICE).T, "P-pool": Q @ d["EP0"].to(dq.DEVICE).T})
            report("B", f"{name} / {key}", {k: rank_metric(s, labels, [q.get("gold", [q["chunk_id"]]) for q in qs], "ndcg")
                                            for k, s in S.items()})
            torch.cuda.empty_cache()
        del emb; gc.collect(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- กลุ่ม C (ด้านที่ naive ดีกว่า)
def group_c():
    print("\n== C: ด้านที่ naive ดีกว่า (held-out)")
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
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    for key, H, ml in (("ME5", 64, 512), ("J3", 128, 8192)):
        emb = lc.Embedder(key) if key == "ME5" else hl.load(key)

        def make():
            ids, tsp = hl.tok_spans(emb, texts, csp)
            return {"Q": emb.encode([q["q"] for q in wq], task="query", max_length=ml),
                    "En": emb.encode([t[a:b] for t, sp in zip(texts, csp) for a, b in sp], task="passage", max_length=ml),
                    "E2": hl.head_local(emb, ids, tsp, H, 32, ml), "EP0": hl.head_local(emb, ids, tsp, H, 0, ml)}
        d = cached(f"heldoutC_wangchanx_{key}", make)
        Q = d["Q"].to(dq.DEVICE)
        S = fuse({"naive": Q @ d["En"].to(dq.DEVICE).T, "N2": Q @ d["E2"].to(dq.DEVICE).T, "P-pool": Q @ d["EP0"].to(dq.DEVICE).T})
        report("C", f"WangchanX (ไทย) / {key}", {k: rank_metric(s, gids, [q["gold"] for q in wq], "mrr") for k, s in S.items()})
        del emb; gc.collect(); torch.cuda.empty_cache()
    for key, H in (("J2s", 64), ("J3", 128)):
        emb = hl.load(key)
        dq.fix_nomic_rotary(emb)
        qt, qc = [d["text"] for d in ss.docs], [d["pr"] for d in ss.docs]

        def make():
            ids, tsp = hl.tok_spans(emb, qt, qc)
            return {"Q": emb.encode([q["q"] for q in ss.qs], task="query"),
                    "En": emb.encode([t[a:b] for t, sp in zip(qt, qc) for a, b in sp], task="passage"),
                    "E2": hl.head_local(emb, ids, tsp, H, 32), "EP0": hl.head_local(emb, ids, tsp, H, 0)}
        d = cached(f"heldoutC_qasper_{key}", make)
        Q = d["Q"].numpy()
        E = {k: bl.split(d[v].numpy(), qc) for k, v in (("naive", "En"), ("N2", "E2"), ("P-pool", "EP0"))}
        zs = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # z จาก paragraph ใน paper เดียวกัน (เหมือน heldout2)

        def ev(scorefn):
            out = []
            for qi, q in enumerate(ss.qs):
                doc, sp = ss.docs[q["pid"]], qc[q["pid"]]
                order = np.argsort(-scorefn(q["pid"], qi))
                cov = ss.cover(doc, [sp[i] for i in order], 300)
                out.append(np.mean([cov[doc["pr"][g][0]:doc["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
            return np.array(out)
        sc = {k: (lambda e: (lambda p, i: e[p] @ Q[i]))(e) for k, e in E.items()}
        M = {k: ev(f) for k, f in sc.items()}
        M["z(n,N2)"] = ev(lambda p, i: np.maximum(zs(sc["naive"](p, i)), zs(sc["N2"](p, i))))
        M["z(n,P-pool)"] = ev(lambda p, i: np.maximum(zs(sc["naive"](p, i)), zs(sc["P-pool"](p, i))))
        report("C", f"Qasper (ภายใน paper) / {key}", M)
        del emb; gc.collect(); torch.cuda.empty_cache()
    emb = hl.load("J2s")
    docs, qs = ce.build("mldr-conteb-eval") if "mldr-conteb-eval" in ce.DATA else (None, None)
    if docs is None:  # mldr อยู่ใน conteb.json (ไม่ใช่ held-out json)
        ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
        docs, qs = ce.build("mldr-conteb-eval")

    def make():
        texts2, csp2 = [d["text"] for d in docs], [d["spans"] for d in docs]
        ids, tsp = hl.tok_spans(emb, texts2, csp2)
        return {"Q": emb.encode([q["query"] for q in qs], task="query"),
                "En": emb.encode([t[a:b] for t, sp in zip(texts2, csp2) for a, b in sp], task="passage"),
                "E2": hl.head_local(emb, ids, tsp, 64, 32), "EP0": hl.head_local(emb, ids, tsp, 64, 0)}
    d = cached("heldoutC_mldr_J2s", make)
    labels = np.array([c for x in docs for c in x["cids"]])
    Q = d["Q"].to(dq.DEVICE)
    S = fuse({"naive": Q @ d["En"].to(dq.DEVICE).T, "N2": Q @ d["E2"].to(dq.DEVICE).T, "P-pool": Q @ d["EP0"].to(dq.DEVICE).T})
    report("C", "ConTEB mldr / J2s", {k: rank_metric(s, labels, [[q["chunk_id"]] for q in qs], "ndcg") for k, s in S.items()})


def summary():
    print("\nสรุป (ค่าเฉลี่ย | เสีย z(n,X) เทียบ max(naive, X): เฉลี่ย / มากสุด)")
    R["summary"] = {}
    groups = {"A (เลือกค่า)": ["A"], "B (held-out ConTEB)": ["B"], "C (held-out naive ดีกว่า)": ["C"], "held-out รวม B+C": ["B", "C"]}
    for gname, gs in groups.items():
        rows = [r for g in gs for r in R[g].values()]
        line = f"  {gname:24s} n={len(rows):2d} |"
        out = {"n": len(rows)}
        for k in KEYS:
            line += f" {k} {np.mean([r[k] for r in rows]):5.1f}"
            out[k] = round(float(np.mean([r[k] for r in rows])), 2)
        for z, x in (("z(n,N2)", "N2"), ("z(n,P-pool)", "P-pool")):
            reg = [max(r["naive"], r[x]) - r[z] for r in rows]
            line += f" | เสีย {z} {np.mean(reg):.2f} / {np.max(reg):.2f}"
            out[f"regret_{z}"] = [round(float(np.mean(reg)), 2), round(float(np.max(reg)), 2)]
        worst = min((r["z(n,P-pool)"] - r["naive"]) for r in rows)
        line += f" | z(n,P-pool) − naive แย่สุด {worst:+.1f}"
        out["zP_minus_naive_worst"] = round(float(worst), 2)
        print(line)
        R["summary"][gname] = out


if __name__ == "__main__":
    print("(×100)")
    group_a(); group_b(); group_c()
    summary()
    (dq.RES / "zpool.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"รวม {time.time() - T0:.0f}s")
