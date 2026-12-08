"""ตรวจกับดักของ head-min / head-N2 [R32]: ใน ConTEB ชีวประวัติเฉลยไม่เคยเป็น chunk แรก กฎที่กด chunk แรกจึงอาจได้ประโยชน์ฟรี
แยกคำถามตาม "เฉลยเป็น chunk แรกของเอกสารหรือไม่" (ใช้ gold จริง) แล้ววัดแต่ละวิธีในสองกลุ่ม; รวม A + B + C ระดับ chunk
ใช้: ../paper_repro/.venv/Scripts/python.exe exp/05_rule_extend/head_rule_check.py
"""
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/05_rule_extend/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "paper_repro"))
import diag_late_qasper as dq  # noqa: E402
import head_rule as hr  # noqa: E402

fr, nt, ce, CACHE = hr.fr, hr.nt, hr.ce, hr.CACHE


def tasks():
    """(ชื่อ, กลุ่ม, tag cache, labels, gold, kind, first)"""
    for key, sets in (("J2s", ["football", "geography", "insurance", "covid-qa", "narrative-qa"]),
                      ("ME5", ["football", "geography", "insurance", "covid-qa", "niti"]),
                      ("J3", ["football", "insurance", "covid-qa", "niti"])):
        for name in sets:
            d = torch.load(CACHE / f"{name}_{key}.pt")
            first = hr.NITI_FIRST if name == "niti" else hr.first_from_cids(d["labels"])
            yield f"{name} / {key}", "A", f"{name}_{key}", d["labels"], d["gold"], "mrr" if name == "niti" else "ndcg", first
    for key in ("J2s", "J3"):
        for name in nt.SETS:
            docs, qs = ce.build(name)
            cids = [c for x in docs for c in x["cids"]]
            yield f"{name} / {key}", "B", f"heldoutB_{name}_{key}", cids, [q.get("gold", [q["chunk_id"]]) for q in qs], "ndcg", hr.first_from_cids(cids)
    gids = [s["idx"] for law in hr.NITI["laws"] for s in law["sections"]]
    wq = json.loads((dq.DATA / "wangchanx_heldout.json").read_text(encoding="utf-8"))
    for key in ("ME5", "J3"):
        yield f"WangchanX / {key}", "C", f"heldoutC_wangchanx_{key}", gids, [q["gold"] for q in wq], "mrr", hr.NITI_FIRST
    ce.DATA = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    docs, qs = ce.build("mldr-conteb-eval")
    cids = [c for x in docs for c in x["cids"]]
    ce.DATA = nt.DATA
    yield "mldr / J2s", "C", "heldoutC_mldr_J2s", cids, [[q["chunk_id"]] for q in qs], "ndcg", hr.first_from_cids(cids)


acc = {}
print("(×100) เฉพาะคำถามที่เฉลยเป็น chunk แรก | คำถามที่เหลือ")
for name, grp, tag, labels, gold, kind, first in tasks():
    labels = np.array(labels)
    first_labels = set(labels[first].tolist())
    gfirst = np.array([any(g in first_labels for g in gs) for gs in gold])
    Sn, S2, metric = fr.chunk_task(tag, labels, gold, kind)
    M = {k: metric(v) for k, v in hr.variants(Sn, S2, first).items()}
    for part, mask in (("first", gfirst), ("rest", ~gfirst)):
        for k, v in M.items():
            acc.setdefault((grp, part, k), []).extend(v[mask].tolist())
    if gfirst.any():
        print(f"  {name:24s} [{grp}] เฉลย chunk แรก {gfirst.sum():4d}/{len(gold):4d}: "
              + " ".join(f"{k} {100 * M[k][gfirst].mean():5.1f}" for k in M))

keys = ["naive", "N2", "z-max", "head-N2", "head-min", "head-mean"]
print("\nรวม (ค่าเฉลี่ยราย query, ×100)")
out = {}
for grp in ("A", "B", "C"):
    for part in ("first", "rest"):
        n = len(acc[(grp, part, "naive")])
        if n:
            vals = {k: 100 * np.mean(acc[(grp, part, k)]) for k in keys}
            out[f"{grp}/{part}"] = {"n": n} | {k: round(v, 2) for k, v in vals.items()}
            print(f"  {grp} {part:5s} n={n:5d} " + " ".join(f"{k} {v:5.1f}" for k, v in vals.items()))
json.dump(out, open(dq.RES / "head_rule_check.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
