"""[นอกแผน] TODO #8 + #16: คำตอบ LLM บนชุดที่ข้อมูลอยู่ chunk ข้างๆ (squad, insurance) และ covid-qa ทุกคำถามที่เตรียมไว้ (572 ข้อ) [R52]

ทำไม: ±32 / zsum ที่ reranker ช่วย retrieval บน insurance / squad / CRAwLeR [R49, R51] แต่ชุดครบวงจรเดิม (football / covid-qa / NitiBench) ไม่มีกรณีนี้;
และผลลบบน covid-qa มาจาก ~5 ข้อใน 120 [R50] — ต้องใช้คำถามมากกว่านี้
ชุด: squad (สุ่ม 120 จาก 500 ที่เตรียมไว้ seed 1; มีคำตอบอ้างอิงใน ConTEB), insurance (ทั้ง 120; ไม่มีคำตอบอ้างอิง → support F1 กับ chunk เฉลย แบบ football),
     covid-qa (ทั้ง 572 ที่เตรียมไว้ใน stdpipe; คำตอบอ้างอิงจาก data/e2e_refs.json); CRAwLeR-DK ไม่ทำ (ภาษาเดนมาร์ก ไม่มีคำตอบอ้างอิง)
แบบ (ผู้สมัคร / คะแนน reranker max_length 512 เดียวกับ [R49, R51]):
  D-z, STD, STD+ours, STD+ours+zR = zmax(c,h), STD+ours+zN2R = zmax(c,n2), STD+ours+zsumN2 = zsum(c,n2)  ← แบบหลักที่ล็อกจาก [R51]
ผู้ตอบ / prompt เหมือน [R26, R37, R48] (e2e_rag.ask); context ที่ส่งให้ LLM = ข้อความ chunk อย่างเดียว

ขั้นตอน:
  .venv/Scripts/python.exe exp/04_e2e/e2e_more.py top5                  (std venv: BM25 + คะแนน reranker ที่เก็บไว้ → results/e2e_more_top5.json)
  ../paper_repro/.venv/Scripts/python.exe exp/04_e2e/e2e_more.py ask    (LM Studio → results/e2e_more_answers.json; ทำต่อจากที่ค้างได้)
  .venv/Scripts/python.exe exp/04_e2e/e2e_more.py score                 (→ results/e2e_more_scores.json)
  รอบ 2 (context ที่ส่งให้ LLM = n2): ask n2 / score n2       (→ results/e2e_more_answers_n2.json, e2e_more_scores_n2.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/04_e2e/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
CACHE, RES = HERE / "results" / "emb_cache", HERE / "results"
SETS = {"squad": "groupD_squad-conteb-eval_J3_n2only", "insurance": "insurance_J3", "covid-qa": "covid-qa_J3"}
CFGS = ["D-z", "STD", "STD+ours", "STD+ours+zR", "STD+ours+zN2R", "STD+ours+zsumN2"]
# covid-qa 572 ข้อ: ส่งแค่ 4 แบบที่ตอบคำถามของ [R50] (เวลา LLM ~2.8 → ~1.7 ชั่วโมง)
CFG_SET = {"covid-qa": ["STD", "STD+ours", "STD+ours+zR", "STD+ours+zsumN2"]}


def cfgs(name):
    return CFG_SET.get(name, CFGS)


TOP_F, ANS_F, SC_F = RES / "e2e_more_top5.json", RES / "e2e_more_answers.json", RES / "e2e_more_scores.json"
# รอบ 2 (ctx = n2): context ที่ส่งให้ LLM = หัวเอกสาร + "…" + ±32 token + chunk (ข้อความเดียวกับที่ reranker เห็นในแบบ n2)
# ทำไม: insurance ทั้งชุดเป็นเอกสารเดียว ชื่อประเทศอยู่ก่อนตาราง → ส่ง chunk อย่างเดียว LLM ตอบ "unknown" แม้ได้ chunk เฉลย
N2_CFG = {"insurance": ["D-z", "STD", "STD+ours+zR", "STD+ours+zsumN2"], "squad": ["STD", "STD+ours+zsumN2"]}
ANS2_F, SC2_F = RES / "e2e_more_answers_n2.json", RES / "e2e_more_scores_n2.json"


def pick(name, obj):
    if name == "squad":
        rng = np.random.default_rng(1)
        return sorted(rng.choice(len(obj["qids"]), 120, replace=False).tolist())
    return list(range(len(obj["qids"])))


# ---------- 1. top-5 (std venv) ----------
def top5():
    import run_bench as rb
    from stage_diag import KINDS, kind, lg, z
    from std_pipeline import POOL, RERANK_N, TOK, rrf
    out = {}
    for name, tag in SETS.items():
        obj = pickle.loads((CACHE / f"stdpipe_{tag}.pkl").read_bytes())
        rr = pickle.loads((CACHE / f"stdpipe_rr_{tag}.pkl").read_bytes())
        tok = TOK[obj["lang"]]
        bidx, _ = rb.bm25_scores([tok(c) or ["∅"] for c in obj["chunks"]], [tok(q) or ["∅"] for q in obj["qtexts"]], POOL)
        dn, dz = obj["dense"]["naive"][0], obj["dense"]["z"][0]
        H = {"H-naive": [rrf([list(b), list(d)]) for b, d in zip(bidx, dn)], "H-z": [rrf([list(b), list(d)]) for b, d in zip(bidx, dz)]}
        res = {c: {} for c in CFGS}
        for qi in pick(name, obj):
            res["D-z"][qi] = [int(x) for x in dz[qi][:5]]
            for cfg, base, how in (("STD", "H-naive", ("one", "c")), ("STD+ours", "H-z", ("one", "c")),
                                   ("STD+ours+zR", "H-z", ("max", "c", "h")), ("STD+ours+zN2R", "H-z", ("max", "c", "n2")),
                                   ("STD+ours+zsumN2", "H-z", ("sum", "c", "n2"))):
                cand = H[base][qi][:RERANK_N]
                S = {k: lg([rr[(qi, c, kind(obj, k, c))] for c in cand]) for k in KINDS}
                sc = S[how[1]] if how[0] == "one" else (np.max if how[0] == "max" else np.sum)([z(S[k]) for k in how[1:]], axis=0)
                res[cfg][qi] = [int(cand[j]) for j in np.argsort(-sc, kind="stable")[:5]]
        out[name] = res
        print(f"  {name}: {len(res['STD'])} คำถาม", flush=True)
    TOP_F.write_text(json.dumps(out), encoding="utf-8")


# ---------- 2. ask (paper_repro venv) ----------
def ask(ctx="chunk"):
    sys.path.insert(0, str(HERE.parent / "paper_repro"))
    import e2e_big  # noqa: F401  (ttl ให้ LM Studio ปล่อย GPU)
    import e2e_rag as er
    TOP = json.loads(TOP_F.read_text(encoding="utf-8"))
    af = ANS_F if ctx == "chunk" else ANS2_F
    out = json.loads(af.read_text(encoding="utf-8")) if af.exists() else {}
    # cache จากคำตอบเดิม: covid-qa 120 ข้อของ [R48 / R49] (context เดียวกัน = คำตอบเดียวกัน)
    prev = json.loads((RES / "std_pipeline2_answers.json").read_text(encoding="utf-8"))["covid-qa"]
    P1 = json.loads((RES / "std_pipeline_top5.json").read_text(encoding="utf-8"))["covid-qa"]
    P2 = json.loads((RES / "std_pipeline2_top5.json").read_text(encoding="utf-8"))["covid-qa"]
    objc = pickle.loads((CACHE / f"stdpipe_{SETS['covid-qa']}.pkl").read_bytes())
    for k, r in zip(sorted(P2["STD"], key=int), prev):
        for cfg in r:
            if cfg in ("q", "gold_chunks"):
                continue
            tops = (P1 if cfg in P1 else P2)[cfg][k]
            er._cache[("en", r["q"], tuple(objc["chunks"][i] for i in tops))] = r[cfg]["answer"]
    n_pre = len(er._cache)
    T0 = time.time()
    for name, tag in SETS.items():
        if ctx != "chunk" and name not in N2_CFG:
            continue
        obj = pickle.loads((CACHE / f"stdpipe_{tag}.pkl").read_bytes())
        texts = obj["chunks"] if ctx == "chunk" else obj["n2"]
        done = out.setdefault(name, {})
        todo = [q for q in TOP[name]["STD"] if q not in done]
        t0, calls = time.time(), 0
        for n, qi in enumerate(todo, 1):
            q = obj["qtexts"][int(qi)]
            row = {}
            for cfg in (cfgs(name) if ctx == "chunk" else N2_CFG[name]):
                n0 = len(er._cache)
                row[cfg] = er.ask("en", q, [texts[i] for i in TOP[name][cfg][qi]])
                calls += len(er._cache) > n0
            done[qi] = row
            if n % 20 == 0 or n == len(todo):
                af.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                print(f"  {name}: {n}/{len(todo)} (เรียก LLM ใหม่ {calls}) [{time.time() - t0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s (cache เริ่มต้น {n_pre})")


# ---------- 3. score (std venv) ----------
def toks(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def f1(p, r):
    p, r = toks(p), toks(r)
    c = sum((Counter(p) & Counter(r)).values())
    if not p or not r or c == 0:
        return 0.0
    P, R = c / len(p), c / len(r)
    return 2 * P * R / (P + R)


def unknown(a):
    return bool(re.search(r"\bunknown\b", a.lower()))


def nums(s):
    out = set()
    for x in re.findall(r"\d[\d,]*\.?\d*", s):
        try:
            out.add(float(x.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def num_ok(a, gold_chunk):
    """insurance: ไม่ตอบ unknown และมีตัวเลขในคำตอบอย่างน้อยหนึ่งตัวตรงกับตัวเลขใน chunk เฉลย
    (ยอม ×/÷ 1,000 เพราะตารางเป็นหน่วยพัน; ตารางของประเทศอื่นมีตัวเลขต่างกัน)"""
    if unknown(a):
        return 0.0
    g = nums(gold_chunk)
    ok = lambda v: any(abs(v * f - x) <= 1e-6 * max(1, abs(x)) for x in g for f in (1, 1e-3, 1e3))  # noqa: E731
    return float(any(ok(v) for v in nums(a) if v >= 10 or "." in str(v)))


def score(ctx="chunk"):
    import pandas as pd
    TOP = json.loads(TOP_F.read_text(encoding="utf-8"))
    A = json.loads((ANS_F if ctx == "chunk" else ANS2_F).read_text(encoding="utf-8"))
    CF = cfgs if ctx == "chunk" else N2_CFG.get
    REFS = json.loads((HERE / "data" / "e2e_refs.json").read_text(encoding="utf-8"))
    sq = pd.read_parquet(HERE / "data" / "conteb" / "squad-conteb-eval_queries.parquet")
    sq_ans = dict(zip(sq["query"], sq["answer"]))
    rng = np.random.default_rng(0)
    ci = lambda x: np.percentile([rng.choice(x, len(x)).mean() for _ in range(2000)], [2.5, 97.5])  # noqa: E731
    out = {}
    for name, tag in SETS.items():
        if name not in A:
            continue
        obj = pickle.loads((CACHE / f"stdpipe_{tag}.pkl").read_bytes())
        labels, gold = obj["labels"], obj["gold"]
        rows = []
        for qi, ans in A.get(name, {}).items():
            q = obj["qtexts"][int(qi)]
            g = set(gold[int(qi)])
            if name == "squad":
                ref, lab = sq_ans.get(q), "F1 อ้างอิง"
            elif name == "covid-qa":
                ref, lab = REFS["covid-qa"].get(q), "F1 อ้างอิง"
            else:
                ref, lab = next((obj["chunks"][i] for i in range(len(labels)) if labels[i] in g), ""), "support F1 (กับ chunk เฉลย)"
            if not ref:
                continue
            if name == "insurance":  # ตัวชี้วัดหลัก = ตัวเลขในคำตอบตรงกับ chunk เฉลย; support F1 เก็บไว้ประกอบ
                lab = "ตัวเลขตรงกับ chunk เฉลย"
                rows.append({c: (num_ok(ans[c], ref), unknown(ans[c]), any(labels[i] in g for i in TOP[name][c][qi]),
                                 0.0 if unknown(ans[c]) else f1(ans[c], ref)) for c in CF(name)})
            else:
                rows.append({c: (f1(ans[c], ref), unknown(ans[c]), any(labels[i] in g for i in TOP[name][c][qi]), 0.0)
                             for c in CF(name)})
        res = {c: {"score": float(np.mean([r[c][0] for r in rows])), "unknown": float(np.mean([r[c][1] for r in rows])),
                   "gold_in_top5": float(np.mean([r[c][2] for r in rows])),
                   **({"support_f1": float(np.mean([r[c][3] for r in rows]))} if name == "insurance" else {})}
               for c in CF(name)}
        print(f"\n== {name} ({len(rows)} คำถาม, {lab})")
        for c in CF(name):
            print(f"  {c:16s} gold ใน top-5 {res[c]['gold_in_top5']:.2f} | ไม่ทราบ {res[c]['unknown']:.2f} | {res[c]['score']:.3f}")
        pairs = [(c, "STD") for c in CF(name) if c != "STD"] + [("STD+ours+zsumN2", "STD+ours+zR"), ("STD+ours+zN2R", "STD+ours+zR")]
        for a, b in [(a, b) for a, b in pairs if a in CF(name) and b in CF(name)]:
            d = np.array([r[a][0] - r[b][0] for r in rows]); lo, hi = ci(d)
            up, dn = int((d > 0.05).sum()), int((d < -0.05).sum())
            res[f"{a} − {b}"] = [round(float(d.mean()), 4), round(float(lo), 4), round(float(hi), 4), up, dn]
            print(f"  {a} − {b}: {d.mean():+.3f} ({lo:+.3f}, {hi:+.3f}) | ดีขึ้น {up} / แย่ลง {dn}")
        out[name] = res | {"n": len(rows), "metric": lab}
    (SC_F if ctx == "chunk" else SC2_F).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"top5": top5, "ask": ask, "score": score}[sys.argv[1]](*sys.argv[2:])
