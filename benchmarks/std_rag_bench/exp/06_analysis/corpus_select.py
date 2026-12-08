"""[นอกแผน] O10 + O11: ทำให้วิธีใช้ได้กับชุดที่หลากหลาย — (1) เลือกวิธีระดับคลังด้วยสถิติที่ไม่ใช้เฉลย, (2) แยกการเลือกเอกสารออกจากการเลือก chunk

ใช้ embedding ที่ cache ไว้ทั้งหมด (ไม่ encode ใหม่): กลุ่ม A / B / C / D + mldr J3 + squad J2s / J3 + CRAwLeR-DK (J3, mE5)
+ โมเดลที่แรงกว่า (nomic v1.5, mE5-large) = 5 โมเดล, ~70 การทดลอง; ทุกวิธีใช้ naive (En) กับ N2 (E2) ที่มีอยู่แล้ว

ตัวเลือกต่อคลัง:
  naive, N2, z = z(naive, N2) แบบเดิม (สุ่ม 1,000 + union top-100)
  re-N2   (O11): ใช้ลำดับ top-100 ของ z-max เพื่อกำหนดว่าตำแหน่งไหนเป็นของเอกสารไหน แต่จัดลำดับ chunk *ภายในเอกสารเดียวกัน* ใหม่ด้วยคะแนน N2
                 เหตุผล [R31]: z-max ผิดบนชุดชีวประวัติเพราะเลือก chunk แรก (มีชื่อ entity) ของเอกสารที่ถูก — ชื่อควรช่วยหาเอกสาร ไม่ควรตัดสิน chunk
  re-zsum (O11): เหมือน re-N2 แต่จัดลำดับภายในเอกสารด้วย z_naive + z_N2 (ลดน้ำหนักชื่อลงครึ่งหนึ่งแทนตัดทิ้ง)
สถิติระดับคลัง (ไม่ใช้เฉลย คำนวณจาก query + คลัง):
  first_gap : สัดส่วน query ที่ naive จัด chunk แรกของเอกสารเป็นอันดับ 1 ลบด้วยของ N2 (ตัวบอก "chunk แรกดูดคะแนน")
  overlap   : ค่าเฉลี่ยของ |top-10 naive ∩ top-10 N2| / 10 (บริบทเปลี่ยนผลมากแค่ไหน)
  samedoc   : สัดส่วน query ที่อันดับ 1 ของ naive กับ N2 อยู่เอกสารเดียวกันแต่คนละ chunk
  cos       : cos เฉลี่ยระหว่าง embedding naive กับ N2 ของ chunk เดียวกัน
กฎ (O10): "ค่าเริ่มต้น X; ถ้าสถิติ s ≥ / ≤ τ ใช้ Y" (หรือใช้ X ตลอด) — ค้นทุกแบบ
การประเมิน: (P1) เลือกกฎบนกลุ่ม A แล้วดูที่เหลือ; (P2) leave-one-dataset-out (กันชุดเดียวกันทุกโมเดลออกพร้อมกัน) บนทุกการทดลอง
เกณฑ์: ค่าเฉลี่ย และ "เสียเทียบ max(naive, N2)" เฉลี่ย / มากสุด และแย่กว่า naive สุด — ผู้ใช้เน้นใช้ได้กับชุดหลากหลาย จึงรายงานกรณีแย่สุดคู่กันเสมอ

ใช้: ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/corpus_select.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/06_analysis/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import itertools
import json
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
import local_ctx as lx  # noqa: E402
import strong_models as sm  # noqa: E402
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
T0 = time.time()
OPTS = ["naive", "N2", "z", "re-N2", "re-zsum"]
STATS = ["first_gap", "overlap", "samedoc", "cos"]
BS = 500


def from_data(data, name):
    ce.DATA = data
    docs, qs = ce.build(name)
    return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
            [q.get("gold", [q["chunk_id"]]) for q in qs])


def all_tasks():
    """(กลุ่ม, ชุด, โมเดล, tag, csp, labels, gold, kind)"""
    for t in lx.task_list():
        grp, name, key, tag, texts, csp, labels, gold, kind, ml = t
        yield grp, name, key, tag, csp, labels, gold, kind
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    t, c, l, g = from_data(conteb, "mldr-conteb-eval")
    yield "C", "mldr", "J3", "heldoutC_mldr_J3", c, l, g, "ndcg"
    t, c, l, g = from_data(conteb, "squad-conteb-eval")
    yield "D", "squad", "J2s", "groupD_squad-conteb-eval_J2s", c, l, g, "ndcg"
    yield "D", "squad", "J3", "groupD_squad-conteb-eval_J3_n2only", c, l, g, "ndcg"
    import crawler_eval as cw
    t, c, l = cw.build()
    g = [[q["chunk_id"]] for q in cw.C["queries"]]
    for key in ("J3", "ME5"):
        yield "X", "CRAwLeR-DK", key, f"crawler_DK_{key}", c, l, g, "ndcg"
    for key in ("Nom15", "ME5L"):
        for name in sm.SETS + (["niti"] if key == "ME5L" else []):
            if name == "niti":
                _, c = lx.niti_docs()
                l = [s["idx"] for law in lx.NITI["laws"] for s in law["sections"]]
                g, kind = [q["gold"] for q in lx.NITI["questions"]], "mrr"
            else:
                _, c, l, g = from_data(sm.ALL, name); kind = "ndcg"
            yield "S", name, key, f"strong_{name.replace(':', '_')}_{key}", c, l, g, kind
    ce.DATA = fr.nt.DATA


def family(name):
    n = name.split(":")[0].lower().replace("_", "-")
    return {"niti": "thai-law", "wangchanx": "thai-law"}.get(n, n)


def rerank(Sz, W, doc_t, n=100):
    """ลำดับ top-n ของ Sz คงไว้ว่าตำแหน่งไหนเป็นของเอกสารไหน แต่ภายในเอกสารเดียวกันเรียง chunk ใหม่ตาม W (มาก → น้อย)"""
    n = min(n, Sz.shape[1])
    idx = Sz.topk(n, dim=1).indices
    d = doc_t[idx].double()
    w = W.gather(1, idx).double()
    w = (w - w.amin(1, keepdim=True)) / (w.amax(1, keepdim=True) - w.amin(1, keepdim=True) + 1e-12)  # [0, 1]
    pos = torch.arange(n, device=idx.device).double().expand_as(d)
    items = torch.argsort(d * 4 - w, dim=1, stable=True)          # จัดกลุ่มตามเอกสาร, ภายในกลุ่มเรียง W มากไปน้อย
    slots = torch.argsort(d * 4 * n + pos, dim=1, stable=True)     # จัดกลุ่มตามเอกสาร, ภายในกลุ่มเรียงตำแหน่งเดิม
    new = torch.empty_like(idx)
    new.scatter_(1, slots, idx.gather(1, items))
    out = torch.full_like(Sz, -1e9)
    out.scatter_(1, new, (n - torch.arange(n, device=idx.device, dtype=Sz.dtype)).expand(idx.shape[0], n).contiguous())
    return out


def evaluate(tag, csp, labels, gold, kind):
    d = torch.load(CACHE / f"{tag}.pt")
    doc = np.concatenate([[i] * len(sp) for i, sp in enumerate(csp)])
    first = np.concatenate([[True] + [False] * (len(sp) - 1) for sp in csp if len(sp)])
    assert len(doc) == len(labels) == d["En"].shape[0], (tag, len(doc), len(labels), d["En"].shape)
    doc_t = torch.from_numpy(doc).to(dq.DEVICE)
    labels_a = np.array(labels)
    En, E2 = d["En"].to(dq.DEVICE), d["E2"].to(dq.DEVICE)
    M: dict = {}
    st = {"first_n": [], "first_2": [], "overlap": [], "samedoc": []}
    for b in range(0, d["Q"].shape[0], BS):
        Q = d["Q"][b:b + BS].to(dq.DEVICE)
        Sn, S2 = Q @ En.T, Q @ E2.T
        Sz = tw.zmax_k([Sn, S2])
        S = {"naive": Sn, "N2": S2, "z": Sz, "re-N2": rerank(Sz, S2, doc_t),
             "re-zsum": rerank(Sz, fr.zsamp(Sn) + fr.zsamp(S2), doc_t)}
        for k, s in S.items():
            M.setdefault(k, []).append(fr.rank_metric(s, labels_a, gold[b:b + BS], kind))
        tn, t2 = Sn.topk(10, dim=1).indices, S2.topk(10, dim=1).indices
        a1, b1 = tn[:, 0].cpu().numpy(), t2[:, 0].cpu().numpy()
        st["first_n"] += first[a1].tolist(); st["first_2"] += first[b1].tolist()
        st["overlap"] += ((tn.unsqueeze(2) == t2.unsqueeze(1)).any(2).float().mean(1)).cpu().tolist()
        st["samedoc"] += ((doc[a1] == doc[b1]) & (a1 != b1)).tolist()
        del S, Sn, S2, Sz; torch.cuda.empty_cache()
    stats = {"first_gap": float(np.mean(st["first_n"]) - np.mean(st["first_2"])), "overlap": float(np.mean(st["overlap"])),
             "samedoc": float(np.mean(st["samedoc"])), "cos": float((En * E2).sum(1).mean())}
    del En, E2; torch.cuda.empty_cache()
    return {k: round(100 * float(np.concatenate(v).mean()), 2) for k, v in M.items()}, {k: round(v, 4) for k, v in stats.items()}


# ------------------------------------------------------------------ กฎระดับคลัง
def rules():
    for x in OPTS:
        yield (x, None, None, None, None)
    for x, y in itertools.permutations(OPTS, 2):
        for s in STATS:
            for sign in (1, -1):
                yield (x, s, sign, None, y)  # τ เติมทีหลังจากข้อมูล


def apply(rule, row):
    x, s, sign, tau, y = rule
    if s is None:
        return row["score"][x]
    return row["score"][y] if sign * row["stats"][s] >= sign * tau else row["score"][x]


def summary(rows, pick):
    sc = np.array([pick(r) for r in rows])
    best = np.array([max(r["score"]["naive"], r["score"]["N2"]) for r in rows])
    nv = np.array([r["score"]["naive"] for r in rows])
    return {"mean": sc.mean(), "reg_mean": (best - sc).mean(), "reg_max": (best - sc).max(), "vs_naive_min": (sc - nv).min()}


def fit(rows, objective):
    best, best_v = None, None
    for x, s, sign, _, y in rules():
        taus = [None] if s is None else sorted({r["stats"][s] for r in rows})
        for tau in taus:
            r_ = (x, s, sign, tau, y)
            sm_ = summary(rows, lambda r: apply(r_, r))
            v = -sm_["reg_mean"] if objective == "mean" else -(sm_["reg_mean"] + sm_["reg_max"])  # minimax-ish: เฉลี่ย + มากสุด
            if best_v is None or v > best_v + 1e-9:
                best, best_v = r_, v
    return best


def fmt_rule(r):
    x, s, sign, tau, y = r
    return x if s is None else f"{x}; ถ้า {s} {'≥' if sign > 0 else '≤'} {tau:.3f} ใช้ {y}"


def main():
    out_f = dq.RES / "corpus_select.json"
    R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {}
    for grp, name, key, tag, csp, labels, gold, kind in all_tasks():
        k = f"{grp}|{name}|{key}"
        if k in R:
            continue
        t0 = time.time()
        score, stats = evaluate(tag, csp, labels, gold, kind)
        R[k] = {"score": score, "stats": stats, "family": family(name)}
        print(f"  [{grp}] {name:28s} {key:5s} " + " ".join(f"{o} {v:5.1f}" for o, v in score.items())
              + " | " + " ".join(f"{s} {v:.3f}" for s, v in stats.items()) + f"  [{time.time() - t0:.0f}s]", flush=True)
        out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    rows = list(R.values())
    keys = list(R)
    groups = {"A": [r for k, r in R.items() if k.startswith("A|")], "ไม่ใช่ A": [r for k, r in R.items() if not k.startswith("A|")], "ทั้งหมด": rows}
    print(f"\n== ตัวเลือกเดี่ยว ({len(rows)} การทดลอง, {len({r['family'] for r in rows})} ชุดข้อมูล): ค่าเฉลี่ย | เสียเฉลี่ย / มากสุด | แย่กว่า naive สุด")
    for g, rs in groups.items():
        print(f"  -- {g} ({len(rs)})")
        for o in OPTS:
            s = summary(rs, lambda r: r["score"][o])
            print(f"     {o:8s} {s['mean']:5.1f} | {s['reg_mean']:5.2f} / {s['reg_max']:5.2f} | {s['vs_naive_min']:+5.1f}")
    for objective in ("mean", "mean+max"):
        print(f"\n== กฎระดับคลัง (objective = {objective})")
        r1 = fit(groups["A"], objective)
        s = summary(groups["ไม่ใช่ A"], lambda r: apply(r1, r))
        print(f"  P1 เลือกบน A: {fmt_rule(r1)}\n     → ไม่ใช่ A: {s['mean']:5.1f} | {s['reg_mean']:5.2f} / {s['reg_max']:5.2f} | {s['vs_naive_min']:+5.1f}")
        fams = sorted({r["family"] for r in rows})
        picks, chosen = {}, {}
        for f in fams:
            tr = [r for r in rows if r["family"] != f]
            rf = fit(tr, objective); chosen[f] = fmt_rule(rf)
            for k, r in R.items():
                if r["family"] == f:
                    picks[k] = apply(rf, r)
        s = summary(rows, lambda r: picks[keys[rows.index(r)]])
        print(f"  P2 leave-one-dataset-out ({len(fams)} ชุด): {s['mean']:5.1f} | {s['reg_mean']:5.2f} / {s['reg_max']:5.2f} | {s['vs_naive_min']:+5.1f}")
        cnt: dict = {}
        for v in chosen.values():
            cnt[v] = cnt.get(v, 0) + 1
        for v, c in sorted(cnt.items(), key=lambda x: -x[1])[:4]:
            print(f"     กฎที่ถูกเลือก {c} / {len(fams)} ครั้ง: {v}")
        rall = fit(rows, objective)
        print(f"  กฎที่ดีที่สุดเมื่อใช้ทุกชุด (มองโลกในแง่ดี): {fmt_rule(rall)}")
    worst = sorted(R.items(), key=lambda kv: max(kv[1]["score"]["naive"], kv[1]["score"]["N2"]) - kv[1]["score"]["z"])[-8:]
    print("\n== ชุดที่ z เสียมากสุด: naive / N2 / z / re-N2 / re-zsum | สถิติ")
    for k, r in worst:
        sc = r["score"]
        print(f"  {k:40s} {sc['naive']:5.1f} / {sc['N2']:5.1f} / {sc['z']:5.1f} / {sc['re-N2']:5.1f} / {sc['re-zsum']:5.1f} | "
              + " ".join(f"{s} {v:.3f}" for s, v in r["stats"].items()))
    print(f"รวม {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
