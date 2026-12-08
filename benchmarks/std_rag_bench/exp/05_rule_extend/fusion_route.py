"""งาน 1 (OVERNIGHT_PLAN): รวมคะแนน naive + N2 แบบอื่นนอกจาก z-max ราย chunk — ใช้ embedding ที่เก็บไว้ ไม่ encode ใหม่

ปัญหา: บน held-out z-max ห่างจาก N2 ได้ถึง 15 จุด (J3 scientists / physicists) [R30]
สมมติฐาน: chunk ผิดของ naive ที่ z สูง (คะแนน naive โดดเด่นในการกระจายของ naive) แทรกขึ้นมาเหนือ chunk ถูกของ N2
วิธีที่ลอง (ทุกแบบใช้ z ต่อ query จากตัวอย่างสุ่ม 1,000 + ผู้สมัคร union top-100 เหมือน REPORT 4.3):
  z-max          : max(z_n, z_2) ราย chunk (เดิม)
  route-top1     : เลือก "ทั้ง list" ของ index ที่ z ของอันดับ 1 สูงกว่า (ตัดสินระดับ query)
  route-gap      : เลือก index ที่ (z อันดับ 1 − z อันดับ 10) สูงกว่า (ความมั่นใจของ list)
  z-max+δ        : max(z_n, z_2 + δ)  δ ∈ {−0.5, −0.25, +0.25, +0.5, +1.0} (เลือก δ จากกลุ่ม A เท่านั้น)
  z-mean-top     : z_n + z_2 เฉพาะผู้สมัคร (= z-sum เดิมแต่จำกัดผู้สมัคร) — ไว้เทียบ
เลือกวิธี / ค่าจากกลุ่ม A (19 การทดลอง) แล้วดูกลุ่ม B + C (25) ด้วยค่าที่ล็อกไว้

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/fusion_route.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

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
import latechunk as lc  # noqa: E402
import neighbour_test as nt  # noqa: E402
import size_sweep as ss  # noqa: E402

ce = nt.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
DELTAS = [-0.5, -0.25, 0.25, 0.5, 1.0]


# ---------------------------------------------------------------- วิธีรวมคะแนน
def zsamp(S, K=1000, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(S.shape[1], generator=g)[:min(K, S.shape[1])].to(S.device)
    smp = S[:, idx]
    return (S - smp.mean(1, keepdim=True)) / (smp.std(1, keepdim=True) + 1e-9)


def pool_mask(Sn, S2, n=100):
    n = min(n, Sn.shape[1])
    m = torch.zeros_like(Sn, dtype=torch.bool)
    m.scatter_(1, Sn.topk(n, dim=1).indices, True); m.scatter_(1, S2.topk(n, dim=1).indices, True)
    return m


def methods(Sn, S2, zfn=zsamp):
    zn, z2 = zfn(Sn), zfn(S2)
    pool = pool_mask(Sn, S2)
    neg = torch.full_like(Sn, -1e9)
    out = {"naive": Sn, "N2": S2, "z-max": torch.where(pool, torch.maximum(zn, z2), neg),
           "z-mean-top": torch.where(pool, zn + z2, neg)}
    k = min(10, Sn.shape[1])
    t1n, t1_2 = zn.max(1).values, z2.max(1).values
    gn = t1n - zn.topk(k, dim=1).values[:, -1]
    g2 = t1_2 - z2.topk(k, dim=1).values[:, -1]
    pick2 = (t1_2 > t1n).unsqueeze(1)
    out["route-top1"] = torch.where(pick2, z2, zn)
    out["route-gap"] = torch.where((g2 > gn).unsqueeze(1), z2, zn)
    for d in DELTAS:
        out[f"z-max{d:+.2f}"] = torch.where(pool, torch.maximum(zn, z2 + d), neg)
    out["_route_pick_N2"] = pick2.float().mean()  # สัดส่วน query ที่ route-top1 เลือก N2
    return out


# ---------------------------------------------------------------- ตัววัด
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


def beir_task(key, dsn, ck):
    base = torch.load(CACHE / f"beir_{dsn}_{key}_{ck}.pt")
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

    def metric(s):
        top = s.topk(10, dim=1).indices.cpu().tolist()
        vals = []
        for j, q in enumerate(qids):
            rel = ds["qrels"].get(q, {})
            dcg = sum(rel.get(ds["doc_ids"][i], 0) / math.log2(r + 2) for r, i in enumerate(top[j]))
            ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:10]
            idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        return np.array(vals)
    return agg(base["En"]), agg(base["E2"]), metric


def chunk_task(tag, labels, gold, kind):
    d = torch.load(CACHE / f"{tag}.pt")
    Q = d["Q"].to(dq.DEVICE)
    labels = np.array(labels if labels is not None else d["labels"])
    gold = gold if gold is not None else d["gold"]
    return Q @ d["En"].to(dq.DEVICE).T, Q @ d["E2"].to(dq.DEVICE).T, lambda s: rank_metric(s, labels, gold, kind)


def tasks_a():
    for key, dsn, ck in (("J2s", "NFCorpus", "fixed"), ("J2s", "NFCorpus", "sentences"), ("J2s", "SciFact", "fixed"),
                         ("J2s", "SciFact", "sentences"), ("J3", "SciFact", "fixed")):
        yield f"BEIR {dsn} {ck} / {key}", *beir_task(key, dsn, ck)
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            yield f"{name} / {key}", *chunk_task(f"{name}_{key}", None, None, "mrr" if name == "niti" else "ndcg")


def tasks_b():
    for key in ("J2s", "J3"):
        for name in nt.SETS:
            docs, qs = ce.build(name)
            labels = [c for x in docs for c in x["cids"]]
            yield f"{name} / {key}", *chunk_task(f"heldoutB_{name}_{key}", labels,
                                                 [q.get("gold", [q["chunk_id"]]) for q in qs], "ndcg")


def tasks_c():
    N = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    gids = [s["idx"] for law in N["laws"] for s in law["sections"]]
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    for key in ("ME5", "J3"):
        yield f"WangchanX / {key}", *chunk_task(f"heldoutC_wangchanx_{key}", gids, [q["gold"] for q in wq], "mrr")
    ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    docs, qs = ce.build("mldr-conteb-eval")
    yield "mldr / J2s", *chunk_task("heldoutC_mldr_J2s", [c for x in docs for c in x["cids"]],
                                    [[q["chunk_id"]] for q in qs], "ndcg")
    ce.DATA = nt.DATA


def qasper_rows():
    """Qasper ภายใน paper: z จาก paragraph ของ paper เดียวกัน (ไม่สุ่ม) แล้วใช้วิธีเดียวกันทีละ query"""
    qc = [d["pr"] for d in ss.docs]
    for key in ("J2s", "J3"):
        d = torch.load(CACHE / f"heldoutC_qasper_{key}.pt")
        Q = d["Q"]; En, E2 = bl.split(d["En"].numpy(), qc), bl.split(d["E2"].numpy(), qc)
        zfull = lambda S: (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)
        acc: dict = {}
        for qi, q in enumerate(ss.qs):
            p = q["pid"]
            sn = torch.from_numpy(En[p] @ Q[qi].numpy()).unsqueeze(0)
            s2 = torch.from_numpy(E2[p] @ Q[qi].numpy()).unsqueeze(0)
            M = methods(sn, s2, zfn=zfull)
            doc, sp = ss.docs[p], qc[p]
            for k, s in M.items():
                if k.startswith("_"):
                    continue
                order = np.argsort(-s[0].numpy())
                cov = ss.cover(doc, [sp[i] for i in order], 300)
                acc.setdefault(k, []).append(np.mean([cov[doc["pr"][g][0]:doc["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
        yield f"Qasper / {key}", {k: np.array(v) for k, v in acc.items()}


def evaluate(gen):
    rows = {}
    for name, Sn, S2, metric in gen:
        M = methods(Sn, S2)
        rows[name] = {k: metric(v) for k, v in M.items() if not k.startswith("_")}
        rows[name]["_pick"] = float(M["_route_pick_N2"])
    return rows


def summarize(label, rows):
    keys = [k for k in next(iter(rows.values())) if not k.startswith("_")]
    best = {n: max(r["naive"].mean(), r["N2"].mean()) for n, r in rows.items()}
    print(f"\n== {label} ({len(rows)} การทดลอง) — ค่าเฉลี่ย ×100 | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive มากสุด")
    out = {}
    for k in keys:
        mean = np.mean([100 * r[k].mean() for r in rows.values()])
        reg = [100 * (best[n] - r[k].mean()) for n, r in rows.items()]
        worst = min(100 * (r[k].mean() - r["naive"].mean()) for r in rows.values())
        print(f"  {k:12s} {mean:5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {worst:+6.1f}")
        out[k] = {"mean": round(float(mean), 2), "regret_mean": round(float(np.mean(reg)), 2),
                  "regret_max": round(float(np.max(reg)), 2), "worst_vs_naive": round(float(worst), 2)}
    return out


def per_row(rows, keys):
    for n, r in rows.items():
        print(f"  {n:28s} " + " ".join(f"{k} {100 * r[k].mean():5.1f}" for k in keys)
              + (f" | route→N2 {100 * r['_pick']:.0f}%" if "_pick" in r else ""))


if __name__ == "__main__":
    KEYS = ["naive", "N2", "z-max", "route-top1", "route-gap", "z-max+0.25", "z-max+0.50"]
    A = evaluate(tasks_a())
    print("== A รายชุด"); per_row(A, KEYS)
    RA = summarize("A (เลือกค่า)", A)
    BC = evaluate(tasks_b()) | evaluate(tasks_c())
    BC |= {n: m for n, m in qasper_rows()}
    print("\n== B + C รายชุด"); per_row(BC, KEYS)
    RBC = summarize("B + C (held-out, ค่าล็อกจาก A)", BC)
    json.dump({"A": RA, "BC": RBC,
               "rows": {n: {k: round(100 * float(v.mean()), 2) for k, v in r.items() if not k.startswith("_")}
                        for n, r in (A | BC).items()}},
              open(dq.RES / "fusion_route.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"รวม {time.time() - T0:.0f}s")
