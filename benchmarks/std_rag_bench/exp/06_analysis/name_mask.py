"""[นอกแผน] O8: ตัดชื่อเฉพาะออกจาก query เฉพาะตอนค้น index naive (แนวคิดจาก Manchanda & Shivaswamy, Findings ACL 2025: anonymize ตอน inference)

ปัญหา [R31]: z-max เลือก chunk แรก (มีชื่อ entity) จาก naive แทน chunk ที่ถูกใน N2 เพราะ naive จับคู่ "ชื่อ" ใน query
แนวคิด: N2 ทุก chunk เห็นชื่อ จึงใช้ชื่อหาเอกสารได้; naive ไม่ควรได้คะแนนพิเศษจากชื่อ → ให้ naive เห็น query ที่ตัดชื่อแล้ว
การตัดชื่อแบบไม่ใช้ LLM: ลบคำที่ขึ้นต้นด้วยตัวใหญ่ (Title-case) ที่ไม่ใช่คำแรกของ query; คงคำที่เป็นตัวใหญ่ทั้งคำหรือมีตัวเลข (COVID-19, BERT)
  ภาษาไทยไม่มีตัวใหญ่ → query ไทยแทบไม่เปลี่ยน (ทดสอบด้าน "ไม่ทำร้าย")
วิธี: naive (query เต็ม), naive-mask, N2, z(naive, N2), z(naive-mask, N2), z(naive, naive-mask, N2)
เลือกบนกลุ่ม A (14 ระดับ chunk) แล้วดู B / C (WangchanX, mldr) / D — ใช้ cache ของ chunk; encode เฉพาะ query ใหม่

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/name_mask.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import fusion_route as fr  # noqa: E402
import head_local as hl  # noqa: E402
import head_rule as hr  # noqa: E402
import latechunk as lc  # noqa: E402
import margin_test as mt  # noqa: E402,F401
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
NITI = json.loads((dq.DATA / "niti_chunk.json").read_text(encoding="utf-8"))
WORD = re.compile(r"\S+")


def mask_names(q: str) -> str:
    out = []
    for i, m in enumerate(WORD.finditer(q)):
        w = m.group(0)
        core = w.strip(".,;:!?()\"'’`")
        core = re.sub(r"['’]s$", "", core)
        is_name = (i > 0 and len(core) > 1 and core[0].isupper() and not core.isupper()
                   and not any(ch.isdigit() for ch in core) and core[1:].replace("-", "").isalpha())
        if not is_name:
            out.append(w)
    return " ".join(out) if out else q


def tasks():
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    groupD = json.loads((dq.DATA / "conteb_groupD.json").read_text(encoding="utf-8"))
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    gids = [s["idx"] for law in NITI["laws"] for s in law["sections"]]

    def cb(data, name):
        ce.DATA = data
        docs, qs = ce.build(name)
        return [c for d in docs for c in d["cids"]], [q.get("gold", [q["chunk_id"]]) for q in qs], [q["query"] for q in qs]
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            if name == "niti":
                yield "A", name, key, f"{name}_{key}", gids, [q["gold"] for q in NITI["questions"]], [q["q"] for q in NITI["questions"]], "mrr", hr.NITI_FIRST
            else:
                l, g, qt = cb(conteb, name)
                yield "A", name, key, f"{name}_{key}", l, g, qt, "ndcg", hr.first_from_cids(l)
    for key in ("J2s", "J3"):
        for name in fr.nt.SETS:
            l, g, qt = cb(fr.nt.DATA, name)
            yield "B", name, key, f"heldoutB_{name}_{key}", l, g, qt, "ndcg", hr.first_from_cids(l)
    for key in ("ME5", "J3"):
        yield "C", "WangchanX", key, f"heldoutC_wangchanx_{key}", gids, [q["gold"] for q in wq], [q["q"] for q in wq], "mrr", hr.NITI_FIRST
    l, g, qt = cb(conteb, "mldr-conteb-eval")
    yield "C", "mldr", "J2s", "heldoutC_mldr_J2s", l, g, qt, "ndcg", hr.first_from_cids(l)
    for name in ("us_constitution:test_8k", "us_constitution:hard_test_8k", "narrative_qa_non_0:train", "football-max:train"):
        l, g, qt = cb(groupD, name)
        for key in ("J2s", "J3"):
            yield "D", name, key, f"groupD_{name.replace(':', '_')}_{key}", l, g, qt, "ndcg", hr.first_from_cids(l)
    ce.DATA = fr.nt.DATA


def main():
    order = ["J2s", "ME5", "J3"]
    T = sorted(tasks(), key=lambda x: order.index(x[2]))
    ex = [(q, mask_names(q)) for t in T[:3] for q in t[6][:3]]
    print("ตัวอย่างการตัดชื่อ:"); [print(f"  {a!r}\n   → {b!r}") for a, b in ex]
    R, cur, emb = {}, None, None
    acc: dict = {}
    for grp, name, key, tag, labels, gold, qtext, kind, first in T:
        if key != cur:
            del emb; gc.collect(); torch.cuda.empty_cache()
            emb = lc.Embedder(key) if key == "ME5" else hl.load(key); cur = key
        d = torch.load(CACHE / f"{tag}.pt")
        masked = [mask_names(q) for q in qtext]
        frac = np.mean([a != b for a, b in zip(qtext, masked)])
        Qm = tw.cached(f"{tag}_qmask", lambda: emb.encode(masked, task="query", max_length=512 if key == "ME5" else 8192))
        labels_a = np.array(labels)
        M: dict = {}
        for b in range(0, d["Q"].shape[0], 1000):
            Q, Qmb = d["Q"][b:b + 1000].to(dq.DEVICE), Qm[b:b + 1000].to(dq.DEVICE)
            En, E2 = d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
            S = {"naive": Q @ En.T, "naive-mask": Qmb @ En.T, "N2": Q @ E2.T}
            S["z(n,N2)"] = tw.zmax_k([S["naive"], S["N2"]])
            S["z(nm,N2)"] = tw.zmax_k([S["naive-mask"], S["N2"]])
            S["z(n,nm,N2)"] = tw.zmax_k([S["naive"], S["naive-mask"], S["N2"]])
            for k, s in S.items():
                M.setdefault(k, []).append(fr.rank_metric(s, labels_a, gold[b:b + 1000], kind))
            del S; torch.cuda.empty_cache()
        M = {k: np.concatenate(v) for k, v in M.items()}
        lf = set(labels_a[first].tolist())
        gfirst = np.array([any(g in lf for g in gs) for gs in gold])
        for part, mask in (("first", gfirst), ("rest", ~gfirst)):
            for k, v in M.items():
                acc.setdefault((grp, part, k), []).extend(v[mask].tolist())
        R[f"{grp}|{name}|{key}"] = {k: round(100 * float(v.mean()), 2) for k, v in M.items()} | {"masked_frac": round(float(frac), 3)}
        print(f"  [{grp}] {name:28s} {key:3s} (query ที่ถูกตัด {frac:.0%}) " + " ".join(f"{k} {100 * v.mean():5.1f}" for k, v in M.items()), flush=True)
        (dq.RES / "name_mask.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    del emb; gc.collect(); torch.cuda.empty_cache()
    keys = ["naive", "naive-mask", "N2", "z(n,N2)", "z(nm,N2)", "z(n,nm,N2)"]
    for grp in ("A", "B", "C", "D", "B+C+D"):
        rows = [v for k, v in R.items() if k.split("|")[0] in grp.split("+")]
        best = [max(r["naive"], r["N2"]) for r in rows]
        print(f"\n== {grp} ({len(rows)}): ค่าเฉลี่ย | เสียเทียบ max(naive, N2) เฉลี่ย / มากสุด | แย่กว่า naive สุด")
        for k in keys:
            reg = [b - r[k] for b, r in zip(best, rows)]
            print(f"  {k:11s} {np.mean([r[k] for r in rows]):5.1f} | {np.mean(reg):5.2f} / {np.max(reg):5.2f} | {min(r[k] - r['naive'] for r in rows):+5.1f}")
    print("\nแยกตามเฉลยเป็น chunk แรก (ราย query)")
    for grp in ("A", "B", "C", "D"):
        for part in ("first", "rest"):
            if acc.get((grp, part, "naive")):
                print(f"  {grp} {part:5s} n={len(acc[(grp, part, 'naive')]):5d} " + " ".join(f"{k} {100 * np.mean(acc[(grp, part, k)]):5.1f}" for k in keys))
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
