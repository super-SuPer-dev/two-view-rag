"""งาน 2b: แก้ "chunk แรกดูดคะแนน" ใน z-max [R31] — ใช้ cache ไม่ encode ใหม่

เหตุผล: chunk แรกของเอกสารอยู่ในช่วงหัวเอกสาร input ของ N2 สำหรับ chunk นี้จึงเกือบเท่ากับ naive (เห็นตัวเอง + ช่วงถัดไป)
naive ไม่ได้ให้ข้อมูลใหม่ แต่ให้คะแนนบนสเกลที่ chunk นี้โดดเด่น (มีชื่อ entity คนเดียวในเอกสาร) → z-max นับหลักฐานเดียวกันซ้ำบนสเกลที่ได้เปรียบ
วิธีที่ลอง (z ต่อ query จากตัวอย่างสุ่ม 1,000 + ผู้สมัคร union top-100 เหมือนเดิม; "chunk แรก" = chunk ลำดับแรกของแต่ละเอกสาร):
  z-max        : max(z_n, z_2) (เดิม)
  head-N2      : chunk แรกใช้ z_2 อย่างเดียว, chunk อื่น max(z_n, z_2)
  head-min     : chunk แรกใช้ min(z_n, z_2)
  head-mean    : chunk แรกใช้ (z_n + z_2) / 2
BEIR ไม่เปลี่ยน (รวมระดับเอกสารก่อน fuse) จึงไม่รวมในการเทียบ; Qasper: chunk แรก = paragraph แรกของ paper
เลือกจากกลุ่ม A (14 การทดลองระดับ chunk) แล้วดู B + C ด้วยวิธีที่ล็อกไว้

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/head_rule.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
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
import size_sweep as ss  # noqa: E402

nt, ce = fr.nt, fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
NITI = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
NITI_FIRST = np.array([i == 0 for law in NITI["laws"] for i, _ in enumerate(law["sections"])])


def first_from_cids(cids):
    out, prev = [], None
    for c in cids:
        d = c.rsplit("_", 1)[0]
        out.append(d != prev); prev = d
    return np.array(out)


def variants(Sn, S2, first, zfn=fr.zsamp):
    zn, z2 = zfn(Sn), zfn(S2)
    pool = fr.pool_mask(Sn, S2)
    neg = torch.full_like(Sn, -1e9)
    f = torch.as_tensor(first, device=Sn.device).unsqueeze(0)
    zm = torch.maximum(zn, z2)
    V = {"naive": Sn, "N2": S2, "z-max": zm,
         "head-N2": torch.where(f, z2, zm), "head-min": torch.where(f, torch.minimum(zn, z2), zm),
         "head-mean": torch.where(f, (zn + z2) / 2, zm)}
    return {k: (v if k in ("naive", "N2") else torch.where(pool, v, neg)) for k, v in V.items()}


def gen_a():
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            d = torch.load(CACHE / f"{name}_{key}.pt")
            first = NITI_FIRST if name == "niti" else first_from_cids(d["labels"])
            Sn, S2, metric = fr.chunk_task(f"{name}_{key}", None, None, "mrr" if name == "niti" else "ndcg")
            yield f"{name} / {key}", Sn, S2, metric, first


def gen_bc():
    for key in ("J2s", "J3"):
        for name in nt.SETS:
            docs, qs = ce.build(name)
            cids = [c for x in docs for c in x["cids"]]
            Sn, S2, metric = fr.chunk_task(f"heldoutB_{name}_{key}", cids, [q.get("gold", [q["chunk_id"]]) for q in qs], "ndcg")
            yield f"{name} / {key}", Sn, S2, metric, first_from_cids(cids)
    gids = [s["idx"] for law in NITI["laws"] for s in law["sections"]]
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    for key in ("ME5", "J3"):
        Sn, S2, metric = fr.chunk_task(f"heldoutC_wangchanx_{key}", gids, [q["gold"] for q in wq], "mrr")
        yield f"WangchanX / {key}", Sn, S2, metric, NITI_FIRST
    ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    docs, qs = ce.build("mldr-conteb-eval")
    cids = [c for x in docs for c in x["cids"]]
    Sn, S2, metric = fr.chunk_task("heldoutC_mldr_J2s", cids, [[q["chunk_id"]] for q in qs], "ndcg")
    ce.DATA = nt.DATA
    yield "mldr / J2s", Sn, S2, metric, first_from_cids(cids)


def qasper_rows():
    qc = [d["pr"] for d in ss.docs]
    zfull = lambda S: (S - S.mean(1, keepdim=True)) / (S.std(1, keepdim=True) + 1e-9)
    for key in ("J2s", "J3"):
        d = torch.load(CACHE / f"heldoutC_qasper_{key}.pt")
        Q = d["Q"]; En, E2 = bl.split(d["En"].numpy(), qc), bl.split(d["E2"].numpy(), qc)
        acc: dict = {}
        for qi, q in enumerate(ss.qs):
            p = q["pid"]
            sn = torch.from_numpy(En[p] @ Q[qi].numpy()).unsqueeze(0); s2 = torch.from_numpy(E2[p] @ Q[qi].numpy()).unsqueeze(0)
            first = np.zeros(sn.shape[1], dtype=bool); first[0] = True
            doc, sp = ss.docs[p], qc[p]
            for k, s in variants(sn, s2, first, zfn=zfull).items():
                order = np.argsort(-s[0].numpy())
                cov = ss.cover(doc, [sp[i] for i in order], 300)
                acc.setdefault(k, []).append(np.mean([cov[doc["pr"][g][0]:doc["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]))
        yield f"Qasper / {key}", {k: np.array(v) for k, v in acc.items()}


def run(gen):
    return {name: {k: metric(v) for k, v in variants(Sn, S2, first).items()} for name, Sn, S2, metric, first in gen}


def show(label, rows):
    keys = list(next(iter(rows.values())))
    print(f"\n== {label}")
    for n, r in rows.items():
        lo, hi = bl.ci(r["head-N2"] - r["z-max"])
        print(f"  {n:24s} " + " ".join(f"{k} {100 * r[k].mean():5.1f}" for k in keys) + f" | head-N2 − z-max ({100 * lo:+.1f},{100 * hi:+.1f})")
    best = {n: max(r["naive"].mean(), r["N2"].mean()) for n, r in rows.items()}
    print(f"  สรุป {len(rows)} การทดลอง: ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive สุด")
    out = {}
    for k in keys:
        mean = np.mean([100 * r[k].mean() for r in rows.values()])
        reg = [100 * (best[n] - r[k].mean()) for n, r in rows.items()]
        worst = min(100 * (r[k].mean() - r["naive"].mean()) for r in rows.values())
        print(f"    {k:10s} {mean:5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {worst:+5.1f}")
        out[k] = {"mean": round(float(mean), 2), "regret_mean": round(float(np.mean(reg)), 2),
                  "regret_max": round(float(np.max(reg)), 2), "worst_vs_naive": round(float(worst), 2)}
    return out


if __name__ == "__main__":
    A = run(gen_a())
    RA = show("A (เลือกค่า, 14 การทดลองระดับ chunk)", A)
    BC = run(gen_bc()) | dict(qasper_rows())
    RBC = show("B + C (held-out)", BC)
    json.dump({"A": RA, "BC": RBC, "rows": {n: {k: round(100 * float(v.mean()), 2) for k, v in r.items()} for n, r in (A | BC).items()}},
              open(dq.RES / "head_rule.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"รวม {time.time() - T0:.0f}s")
