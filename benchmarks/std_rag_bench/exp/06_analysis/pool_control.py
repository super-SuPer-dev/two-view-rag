"""[นอกแผน] TODO #20: คุม pooling — ผลที่ N2 ดีกว่า naive มาจากบริบท หรือจากการเฉลี่ย token คนละชุด [R57]

ปัญหา: naive เฉลี่ยทุก token (รวม [CLS] + instruction + [SEP]) แต่ N2 เฉลี่ยเฉพาะ token ของ chunk
  การเทียบสองแบบจึงเปลี่ยนสองอย่างพร้อมกัน; [R15] วัดผลของ pooling บน BEIR / Qasper / NitiBench เท่านั้น
ตัวคุม: naive-c = input เดียวกับ naive แต่เฉลี่ยเฉพาะ token ของข้อความ (ตัด [CLS] + instruction และ [SEP] ท้าย; แบบ content ของ content_pool.py)
  เปลี่ยนเฉพาะฝั่งเอกสาร (query เหมือนเดิมทุกแบบ); naive-all กับ naive-c คำนวณจาก forward รอบเดียวกัน
การทดลอง: ทุกการทดลองระดับ chunk ที่มี cache (ชุดเดียวกับ [R44]: กลุ่ม A / B / C / D / X / โมเดลแรง; J2s, mE5, J3, mE5-large, nomic v1.5)
  N2, query ใช้ embedding ที่ cache ไว้; z = z-max แบบเดิม (สุ่ม 1,000 + union top-100); ตัววัดเดิมของชุด (nDCG@10 / MRR@10, ×100)
ผลต่างต่อการทดลอง (paired bootstrap 95% CI):
  orig  = N2 − naive-all          (การเทียบเดิม)
  pool  = naive-c − naive-all     (ผลของ pooling ล้วน)
  ctx   = N2 − naive-c            (ผลของบริบทเมื่อ pooling เหมือนกัน)
  zpool = z(naive-c, N2) − z(naive-all, N2)

---- ล็อกก่อนรัน (commit ก่อน encode) ----
ชุดหลัก = การทดลองบน ConTEB (ไม่รวม NitiBench, WangchanX, CRAwLeR-DK)
E = การทดลองในชุดหลักที่ orig > +5 จุด (กรณีที่งานอ้างว่าบริบทช่วย)
  H1 (บริบทเป็นสาเหตุหลัก): ค่าเฉลี่ยของ ctx บน E ≥ 90% ของค่าเฉลี่ยของ orig บน E
  H2 (ข้อสรุป z-max ไม่เปลี่ยน): |ค่าเฉลี่ยของ zpool บนชุดหลัก| ≤ 0.5 จุด
รองลงมา (รายงาน ไม่ใช้ตัดสิน): การทดลองที่ |pool| > 1 จุดและ CI ไม่คร่อมศูนย์, แยกตามโมเดล, ชุดไทย / เดนมาร์ก,
  จำนวนการทดลองที่ z แย่กว่า naive ของตัวเองเกิน 1.5 จุด (ทั้งสองแบบ)
ตรวจความถูกต้อง: naive-all ที่คำนวณใหม่ต้องตรงกับ En ที่ cache (รายงาน cosine ต่ำสุดและผลต่างตัวชี้วัด)
ที่เห็นมาแล้วก่อนล็อก: ผลของ [R15] และตัวเลข orig จากรายงานเดิม (ใช้เลือก E)
-------------------------------------------------

ใช้ (venv ของ paper_repro):  ../paper_repro/.venv/Scripts/python.exe exp/06_analysis/pool_control.py
  ทำต่อจากที่ค้างได้ (ข้ามการทดลองที่อยู่ใน results/pool_control.json แล้ว) แล้วสรุปท้ายรัน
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
import local_ctx as lx  # noqa: E402
import margin_test  # noqa: E402,F401  (ลงทะเบียน ME5)
import strong_models as sm  # noqa: E402  (ลงทะเบียน ME5L, Nom15)
import threeway as tw  # noqa: E402

ce = fr.ce
CACHE = dq.RES / "emb_cache"
OUT = dq.RES / "pool_control.json"
BS, E_MIN, H1_SHARE, H2_MAX, PRACTICAL, Z_WORSE = 500, 5.0, 0.9, 0.5, 1.0, 1.5
NOT_CONTEB = {"niti", "NitiBench", "WangchanX", "CRAwLeR-DK"}
RNG = np.random.default_rng(0)
T0 = time.time()


def from_data(data, name):
    ce.DATA = data
    docs, qs = ce.build(name)
    return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
            [q.get("gold", [q["chunk_id"]]) for q in qs])


def all_tasks():
    """(กลุ่ม, ชุด, โมเดล, tag, texts, csp, labels, gold, kind, max_length) — ลำดับ chunk เหมือน corpus_select.all_tasks"""
    yield from lx.task_list()
    conteb = json.loads((dq.DATA / "conteb.json").read_text(encoding="utf-8"))
    t, c, l, g = from_data(conteb, "mldr-conteb-eval")
    yield "C", "mldr", "J3", "heldoutC_mldr_J3", t, c, l, g, "ndcg", 8192
    t, c, l, g = from_data(conteb, "squad-conteb-eval")
    yield "D", "squad", "J2s", "groupD_squad-conteb-eval_J2s", t, c, l, g, "ndcg", 8192
    yield "D", "squad", "J3", "groupD_squad-conteb-eval_J3_n2only", t, c, l, g, "ndcg", 8192
    import crawler_eval as cw
    t, c, l = cw.build()
    g = [[q["chunk_id"]] for q in cw.C["queries"]]
    for key in ("J3", "ME5"):
        yield "X", "CRAwLeR-DK", key, f"crawler_DK_{key}", t, c, l, g, "ndcg", 512 if key == "ME5" else 8192
    for key in ("Nom15", "ME5L"):
        for name in sm.SETS + (["niti"] if key == "ME5L" else []):
            if name == "niti":
                t, c = lx.niti_docs()
                l = [s["idx"] for law in lx.NITI["laws"] for s in law["sections"]]
                g, kind = [q["gold"] for q in lx.NITI["questions"]], "mrr"
            else:
                t, c, l, g = from_data(sm.ALL, name); kind = "ndcg"
            yield "S", name, key, f"strong_{name.replace(':', '_')}_{key}", t, c, l, g, kind, 512 if key == "ME5L" else 8192
    ce.DATA = fr.nt.DATA


@torch.no_grad()
def encode_both(emb, texts, max_length):
    """forward รอบเดียว คืน (เฉลี่ยทุก token = เหมือน Embedder.encode, เฉลี่ยเฉพาะ token ของข้อความ)"""
    instr = emb.d_instr
    n_i = len(emb.tok(instr, add_special_tokens=False)["input_ids"]) if instr else 0
    ids = []
    for i in range(0, len(texts), 4096):
        ids += emb.tok([instr + t for t in texts[i:i + 4096]], truncation=True, max_length=max_length)["input_ids"]
    out_a = out_c = None
    for b in emb._batches([len(x) for x in ids]):
        inp, mask = emb._pad([ids[i] for i in b])
        h = emb.forward(inp, mask, "passage")
        ma = mask.float()
        mc = mask.clone().float()
        mc[:, : 1 + n_i] = 0
        mc[torch.arange(len(b), device=mc.device), mask.sum(1) - 1] = 0  # [SEP] ตัวสุดท้าย
        mc = torch.where(mc.sum(1, keepdim=True) > 0, mc, ma)  # ข้อความว่าง: ใช้แบบปกติ
        ea, ec = (F.normalize((h * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True), dim=-1).cpu() for m in (ma, mc))
        if out_a is None:
            out_a, out_c = torch.empty((len(texts), ea.shape[1])), torch.empty((len(texts), ec.shape[1]))
        out_a[b], out_c[b] = ea, ec
    return out_a, out_c


def ci(d):
    boot = np.concatenate([d[RNG.integers(0, len(d), (100, len(d)))].mean(1) for _ in range(10)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(100 * float(d.mean()), 4), round(100 * float(lo), 4), round(100 * float(hi), 4)]


def evaluate(emb, tag, texts, csp, labels, gold, kind, ml):
    d = torch.load(CACHE / f"{tag}.pt")
    chunks = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
    assert len(chunks) == len(labels) == d["En"].shape[0], (tag, len(chunks), len(labels), d["En"].shape)
    Ea, Ec = encode_both(emb, chunks, ml)
    cos = (Ea * F.normalize(d["En"].float(), dim=-1)).sum(1)
    labels = np.array(labels)
    E = {"naive-cache": d["En"].float(), "naive-all": Ea, "naive-c": Ec, "N2": d["E2"].float()}
    E = {k: v.to(dq.DEVICE) for k, v in E.items()}
    acc: dict = {}
    for b in range(0, d["Q"].shape[0], BS):
        Q = d["Q"][b:b + BS].float().to(dq.DEVICE)
        S = {k: Q @ v.T for k, v in E.items()}
        S["z-all"] = tw.zmax_k([S["naive-all"], S["N2"]])
        S["z-c"] = tw.zmax_k([S["naive-c"], S["N2"]])
        for k, s in S.items():
            acc.setdefault(k, []).append(fr.rank_metric(s, labels, gold[b:b + BS], kind))
        del S; torch.cuda.empty_cache()
    M = {k: np.concatenate(v) for k, v in acc.items()}
    del E; torch.cuda.empty_cache()
    diffs = {"orig": M["N2"] - M["naive-all"], "pool": M["naive-c"] - M["naive-all"], "ctx": M["N2"] - M["naive-c"],
             "zpool": M["z-c"] - M["z-all"], "z-all − naive-all": M["z-all"] - M["naive-all"], "z-c − naive-c": M["z-c"] - M["naive-c"]}
    return {"n_chunks": len(chunks), "n_q": int(d["Q"].shape[0]), "metric": kind,
            "score": {k: round(100 * float(v.mean()), 4) for k, v in M.items()},
            "diff": {k: ci(v) for k, v in diffs.items()},
            "check": {"cos_min": round(float(cos.min()), 6), "cos_mean": round(float(cos.mean()), 6),
                      "score_abs": round(100 * float(abs(M["naive-all"].mean() - M["naive-cache"].mean())), 4)}}


def summarize(R):
    mean = lambda x: round(float(np.mean(x)), 4) if len(x) else None  # noqa: E731

    def block(keys):
        out = {"n": len(keys)}
        for name in ("orig", "pool", "ctx", "zpool", "z-all − naive-all", "z-c − naive-c"):
            v = [R[k]["diff"][name] for k in keys]
            out[name] = {"mean": mean([x[0] for x in v]), "min": min(x[0] for x in v), "max": max(x[0] for x in v),
                         "sig_up": int(sum(x[1] > 0 for x in v)), "sig_down": int(sum(x[2] < 0 for x in v))}
        for s in ("naive-all", "naive-c", "N2", "z-all", "z-c"):
            out.setdefault("score", {})[s] = mean([R[k]["score"][s] for k in keys])
        for z, nv in (("z-all", "naive-all"), ("z-c", "naive-c")):
            out.setdefault("z_worse", {})[z] = int(sum(R[k]["score"][z] - R[k]["score"][nv] < -Z_WORSE for k in keys))
        return out

    keys = list(R)
    main = [k for k in keys if R[k]["set"] not in NOT_CONTEB]
    E = [k for k in main if R[k]["diff"]["orig"][0] > E_MIN]
    S = {"main": block(main), "E": block(E), "other": block([k for k in keys if k not in main]), "all": block(keys),
         "by_model": {m: block([k for k in main if R[k]["model"] == m]) for m in sorted({R[k]["model"] for k in main})}}
    share = round(100 * S["E"]["ctx"]["mean"] / S["E"]["orig"]["mean"], 4)
    S["H1"] = {"share_pct": share, "threshold_pct": 100 * H1_SHARE, "pass": bool(share >= 100 * H1_SHARE)}
    S["H2"] = {"abs_mean_zpool": abs(S["main"]["zpool"]["mean"]), "threshold": H2_MAX, "pass": bool(abs(S["main"]["zpool"]["mean"]) <= H2_MAX)}
    S["practical_pool"] = {k: R[k]["diff"]["pool"] for k in keys
                           if abs(R[k]["diff"]["pool"][0]) > PRACTICAL and (R[k]["diff"]["pool"][1] > 0 or R[k]["diff"]["pool"][2] < 0)}
    S["check"] = {"cos_min": min(R[k]["check"]["cos_min"] for k in keys), "cos_mean_min": min(R[k]["check"]["cos_mean"] for k in keys),
                  "score_abs_max": max(R[k]["check"]["score_abs"] for k in keys)}
    S["E_keys"] = E
    return S


def main():
    D = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"per_exp": {}}
    R = D["per_exp"]
    tasks = list(all_tasks())
    emb, cur = None, None
    for model in ("J2s", "ME5", "Nom15", "ME5L", "J3"):
        for grp, name, key, tag, texts, csp, labels, gold, kind, ml in tasks:
            k = f"{grp}|{name}|{key}"
            if key != model or k in R:
                continue
            if cur != key:
                del emb; gc.collect(); torch.cuda.empty_cache()
                emb, cur = hl.load(key), key
            t0 = time.time()
            row = {"group": grp, "set": name, "model": key} | evaluate(emb, tag, texts, csp, labels, gold, kind, ml)
            R[k] = row
            OUT.write_text(json.dumps(D, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  [{len(R):2d}/{len(tasks)}] {k:44s} " + " ".join(f"{n} {row['score'][n]:5.1f}" for n in ("naive-all", "naive-c", "N2", "z-all", "z-c"))
                  + f" | cos_min {row['check']['cos_min']:.4f} Δcache {row['check']['score_abs']:.2f} [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)
    assert len(R) == len(tasks), (len(R), len(tasks))
    D["summary"] = S = summarize(R)
    OUT.write_text(json.dumps(D, indent=1, ensure_ascii=False), encoding="utf-8")
    for g in ("main", "E", "other", "all"):
        b = S[g]
        print(f"\n== {g}: {b['n']} การทดลอง | คะแนนเฉลี่ย {b['score']} | z แย่กว่า naive เกิน {Z_WORSE}: {b['z_worse']}")
        for n in ("orig", "pool", "ctx", "zpool"):
            print(f"  {n:6s} {b[n]}")
    for m, b in S["by_model"].items():
        print(f"  โมเดล {m:6s} ({b['n']}): orig {b['orig']['mean']:+.2f} pool {b['pool']['mean']:+.2f} ctx {b['ctx']['mean']:+.2f} zpool {b['zpool']['mean']:+.2f}")
    print(f"\n  H1 {S['H1']}\n  H2 {S['H2']}\n  |pool| > {PRACTICAL} อย่างมีนัยสำคัญ: {len(S['practical_pool'])}")
    for k, v in S["practical_pool"].items():
        print(f"    {k:44s} {v}")
    print(f"  ตรวจกับ cache: {S['check']}\nเสร็จ รวม {time.time() - T0:.0f}s → {OUT.name}")


if __name__ == "__main__":
    main()
