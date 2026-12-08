"""[นอกแผน] TODO #21 (ขั้น 3): ใน pipeline มาตรฐาน (BM25 + dense → RRF → reranker) วิธีของเรายังช่วยไหมเมื่อเปลี่ยนวิธีตัด chunk

ทำไม: [G4 chunk_robust] วัดเฉพาะการค้นด้วย embedding; pipeline จริงมี BM25 และ reranker ซึ่งอาจปิดช่องว่างที่วิธีของเราช่วย หรือทำให้มันทำร้าย

---- ล็อกก่อนรัน (commit ก่อน encode / ให้คะแนน) ----
ชุด 6 ชุด และการตัด 17 แบบ = ของ [G4 chunk_robust] ทุกอย่าง (chunk_methods.py, chunk_robust.py)
คำถาม: ชุดที่มีใน pipeline เดิม (insurance, football, covid-qa, NitiBench) ใช้คำถามชุดเดียวกับ [G3 std_pipeline รอบ 1]; geography, narrative-qa สุ่ม 500 ข้อ seed 0
pipeline (ค่าเดิมจาก [G3 std_pipeline รอบ 1, rerank_fusion]): BM25 top-100 + dense (jina-v3) top-100 → RRF k = 60 → bge-reranker-v2-m3 (fp16, 512 token) บน top-50
  STD               = dense naive → rerank chunk                                  ← ตัวเทียบ
  STD+ours          = dense z(naive, N2) → rerank chunk                           ← สลับเฉพาะ dense
  STD+ours+zsumN2   = dense z(naive, N2) → zsum(คะแนน chunk, คะแนน หัว128+±32)      ← **แบบหลัก**
  multi = RRF ของอันดับสุดท้ายจาก fix128 และ fix512; parent = อันดับสุดท้ายของ fix128 แล้วคืน chunk fix512 ที่ครอบ
ตัววัดหลัก: เหมือน [G4 chunk_robust] (สัดส่วนตัวอักษรของ evidence ภายใต้งบ B = 5 × ความยาวเฉลี่ยของ chunk orig)
เกณฑ์ (ส่วนต่าง = STD+ours+zsumN2 − STD บนการตัดเดียวกัน):
  Q1 ต่อการตัด: ค่าเฉลี่ยชุดขาดบริบท > 0 และทุกชุด ≥ −2.0
     ผ่านทุกแบบ = "ทนทุกการตัด"; ≥ 80% = "ทนเป็นส่วนใหญ่"; ต่ำกว่านั้น = "ไม่ทน"
  Q2 "แค่ตัดให้ดี + pipeline มาตรฐานพอไหม" — เทียบเฉพาะการตัดที่ขอบไม่ตรงเฉลย (ตัด orig, struct ออก; เปลี่ยนจาก [G4 chunk_robust]
     เพราะพบว่าตัววัดเอนเข้าหาขอบเดิม): พอ เมื่อมีการตัด c ที่ STD(c) ค่าเฉลี่ย 6 ชุด ≥ ค่าเฉลี่ยสูงสุดของ STD+ours+zsumN2
     และค่าเฉลี่ยชุดขาดบริบทของ STD(c) ≥ ของแบบนั้น − 2.0
  คาดไว้ก่อนรัน: Q1 "ทนเป็นส่วนใหญ่" ขึ้นไป; Q2 ไม่พอ
รายงานประกอบ (ไม่ใช้ตัดสิน): Q2 แบบเดียวกับ [G4 chunk_robust], STD+ours − STD, งบ 0.4B / 2B / hit50, 95% CI ต่อ (การตัด × ชุด),
  ต่ำสุด / สูงสุดต่อชุด, สัดส่วนคู่ที่ reranker ตัดท้าย, ช่องว่างเทียบกับ [G4 chunk_robust]
ตรวจ: chunk และข้อความ n2 ของ orig ต้องตรงกับของ [G3 std_pipeline รอบ 2] ทุกตัวอักษร; nDCG@10 ของ orig ทั้งสาม pipeline (4 ชุดที่มีผลเดิม)
  ต่างจาก rerank_confirm.json (bge) ไม่เกิน 1.0 จุด
ข้อจำกัดที่รู้ก่อนรัน: โมเดลค้นเดียว reranker เดียว; ยังไม่วัดคำตอบ LLM; chunk ใหญ่ถูกตัดท้ายที่ 512 token ของ reranker;
  6 ชุดมาจากกลุ่มเลือกค่า; ตัววัดผูกกับขอบ chunk เฉลยเดิม; การตัดหลายแบบ = เปรียบเทียบหลายครั้ง
-----------------------------------------

ใช้:
  python benchmarks/run_experiments.py script chunk_rerank dense [ชุด ...]   (GPU: encode + dense top-100; ทำต่อได้)
  python benchmarks/run_experiments.py script chunk_rerank score [ชุด ...]                  (GPU: BM25 + reranker; ทำต่อได้)
  python benchmarks/run_experiments.py script chunk_rerank eval                             (CPU → results/chunk_rerank.json)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import RESULTS_DIR
from benchmarks.g4_chunking import chunk_methods as cm  # noqa: E402
from benchmarks.g4_chunking import chunk_robust as cr  # noqa: E402

RES, CACHE = RESULTS_DIR, RESULTS_DIR / "emb_cache"
SETS, MISSING, ENCODED, CONFIGS = cr.SETS, cr.MISSING, cr.ENCODED, cr.CONFIGS
BASE, DENSE_ONLY, OURS = "STD", "STD+ours", "STD+ours+zsumN2"
PIPES = (BASE, DENSE_ONLY, OURS)
OLD = {"insurance": ("insurance_J3", "A|insurance"), "football": ("football_J3", "A|football"),
       "covid-qa": ("covid-qa_J3", "A|covid-qa"), "niti": ("niti_J3", "A|NitiBench")}
RERANK_N, MAXQ = 50, 500


def f_dense(name):
    return CACHE / f"chunkrr_{name}.pkl"


def f_rr(name, c):
    return CACHE / f"chunkrr_rr_{name}_{c}.pkl"


def old_obj(name):
    return pickle.loads((CACHE / f"stdpipe_{OLD[name][0]}.pkl").read_bytes()) if name in OLD else None


def dense(names):
    from benchmarks.g1_late_chunking import diag_late_qasper as dq
    from benchmarks.g2_hl_pool_tvr import head_local as hl
    from benchmarks.g2_hl_pool_tvr import threeway as tw
    from benchmarks.g3_std_pipeline.std_pipeline_prep import HEAD, MARGIN, nb_texts
    emb = hl.load("J3")
    T0 = time.time()
    for name in names or SETS:
        out_f = f_dense(name)
        P = pickle.loads(out_f.read_bytes()) if out_f.exists() else None
        if P and all(c in P["configs"] for c in ENCODED):
            continue
        texts, orig, ids, qtexts, gold, thai, _ = cr.load_set(name)
        D = cr.docs_of(texts, emb.tok, thai)
        old = old_obj(name)
        if P is None:
            if old:
                qids = list(old["qids"])
                assert old["qtexts"] == [qtexts[i] for i in qids], name
            else:
                qids = sorted(np.random.default_rng(0).choice(len(qtexts), min(MAXQ, len(qtexts)), replace=False).tolist())
            ev = cr.evidence(orig, ids, gold)
            P = {"lang": "th" if thai else "en", "qids": qids, "qtexts": [qtexts[i] for i in qids], "gold": [list(gold[i]) for i in qids],
                 "labels": list(ids), "ev": [ev[i] for i in qids], "B": 5 * float(np.mean([b - a for s in orig for a, b in s])), "configs": {}}
        Q = emb.encode(P["qtexts"], task="query").to(dq.DEVICE).float()
        sent_cache = None
        for c in ENCODED:
            if c in P["configs"]:
                continue
            t0 = time.time()
            if c in cm.SEM_CONFIGS and sent_cache is None:
                units = [cm.sentences(d) for d in D]
                E = emb.encode([d.text[a:b] for d, u in zip(D, units) for a, b in u], task="passage").numpy()
                sent_cache, k = [], 0
                for u in units:
                    sent_cache.append(E[k:k + len(u)]); k += len(u)
            sp = [cm.make(d, c, o, None if sent_cache is None else sent_cache[i]) for i, (d, o) in enumerate(zip(D, orig))]
            flat = [(i, a, b) for i, s in enumerate(sp) for a, b in s]
            chunks = [D[i].text[a:b] for i, a, b in flat]
            _, n2 = nb_texts(texts, sp)
            assert len(n2) == len(chunks), (name, c)
            En = emb.encode(chunks, task="passage").to(dq.DEVICE).float()
            tok_ids, tsp = hl.tok_spans(emb, texts, sp)
            E2 = hl.head_local(emb, tok_ids, tsp, HEAD, MARGIN).to(dq.DEVICE).float()
            top: dict = {"naive": [], "z": []}
            for b in range(0, len(P["qids"]), 250):
                Sn, S2 = Q[b:b + 250] @ En.T, Q[b:b + 250] @ E2.T
                for k, S in (("naive", Sn), ("z", tw.zmax_k([Sn, S2]))):
                    top[k].append(S.topk(min(100, S.shape[1]), dim=1).indices.cpu().numpy())
            conf = {"flat": flat, "chunks": chunks, "n2": n2, "dense": {k: np.concatenate(v) for k, v in top.items()}}
            msg = ""
            if c == "orig" and old:
                assert chunks == old["chunks"], (name, "chunks")
                assert n2 == old["n2"], (name, "n2", sum(a != b for a, b in zip(n2, old["n2"])))
                conf["overlap_old"] = {k: round(float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(conf["dense"][k], old["dense"][k][0])])), 4)
                                       for k in ("naive", "z")}
                msg = f" | chunk / n2 ตรงกับเดิม, top-100 ซ้อนกับเดิม {conf['overlap_old']}"
            P["configs"][c] = conf
            out_f.write_bytes(pickle.dumps(P))
            del En, E2; torch_empty()
            print(f"  dense {name:12s} {c:9s} chunk {len(flat):6d} คำถาม {len(P['qids'])} [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]{msg}", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


def torch_empty():
    import torch
    torch.cuda.empty_cache()


def n2_kind(conf, c):
    return "c" if conf["n2"][c] == conf["chunks"][c] else "n2"


def ranked(conf, S, pipe):
    """อันดับสุดท้ายต่อคำถาม: top-50 เรียงใหม่ด้วย reranker แล้วต่อด้วยส่วนที่เหลือของ RRF"""
    from benchmarks.g3_std_pipeline.stage_diag import lg, z
    base = "H-naive" if pipe == BASE else "H-z"
    out = []
    for qi, lst in enumerate(S["lists"][base]):
        cand = lst[:RERANK_N]
        sc = lg([S["scores"][(qi, c, "c")] for c in cand])
        if pipe == OURS:
            sc = z(sc) + z(lg([S["scores"][(qi, c, n2_kind(conf, c))] for c in cand]))
        out.append([cand[j] for j in np.argsort(-sc, kind="stable")] + lst[RERANK_N:])
    return out


def ndcg_orig(P, conf, S):
    from benchmarks.g3_std_pipeline.std_pipeline import metrics
    return {p: round(100 * float(np.mean([metrics(r, P["labels"], g)["nDCG@10"] for r, g in zip(ranked(conf, S, p), P["gold"])])), 2) for p in PIPES}


def score(names):
    from benchmarks.g0_data import run_bench as rb
    from benchmarks.g3_std_pipeline.std_pipeline import POOL, TOK, Reranker, rrf
    old_res = json.loads((RES / "rerank_confirm.json").read_text(encoding="utf-8"))["per_set"]
    rr = None
    T0 = time.time()
    for name in names or SETS:
        P = pickle.loads(f_dense(name).read_bytes())
        tok = TOK[P["lang"]]
        qtok = [tok(q) or ["∅"] for q in P["qtexts"]]
        for c in ENCODED:
            out_f = f_rr(name, c)
            if out_f.exists():
                continue
            t0 = time.time()
            conf = P["configs"][c]
            bidx, _ = rb.bm25_scores([tok(x) or ["∅"] for x in conf["chunks"]], qtok, POOL)
            lists = {base: [rrf([[int(i) for i in b], [int(i) for i in d]]) for b, d in zip(bidx, conf["dense"][k])]
                     for base, k in (("H-naive", "naive"), ("H-z", "z"))}
            reqs = []
            for qi, q in enumerate(P["qtexts"]):
                for x in set(lists["H-naive"][qi][:RERANK_N]) | set(lists["H-z"][qi][:RERANK_N]):
                    reqs.append(((qi, x, "c"), q, conf["chunks"][x]))
                for x in lists["H-z"][qi][:RERANK_N]:
                    if n2_kind(conf, x) == "n2":
                        reqs.append(((qi, x, "n2"), q, conf["n2"][x]))
            rr = rr or Reranker()
            rr.cache, rr.n_long, rr.n_all = {}, 0, 0
            rr.count_long(reqs)
            rr.score(reqs)
            S = {"lists": lists, "scores": rr.cache, "frac_trunc": rr.n_long / max(1, rr.n_all)}
            msg = ""
            if c == "orig" and name in OLD:
                new = ndcg_orig(P, conf, S)
                S["check_vs_old"] = {p: round(new[p] - old_res[OLD[name][1]]["bge"][p]["nDCG@10"], 2) for p in PIPES}
                msg = f" | nDCG@10 ต่างจากเดิม {S['check_vs_old']}"
                assert max(abs(v) for v in S["check_vs_old"].values()) <= 1.0, (name, new, S["check_vs_old"])
            out_f.write_bytes(pickle.dumps(S))
            print(f"  score {name:12s} {c:9s} คู่ {len(reqs):7d} ตัดท้าย {100 * S['frac_trunc']:5.1f}% [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]{msg}", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


def parent_map(fine, coarse):
    """chunk ย่อย → chunk ใหญ่ที่ครอบจุดกลาง (หรือใกล้ที่สุดในเอกสารเดียวกัน) แบบเดียวกับ [G4 chunk_robust]"""
    by_doc: dict = {}
    for j, (d, a, b) in enumerate(coarse):
        by_doc.setdefault(d, []).append((a, b, j))
    out = []
    for d, a, b in fine:
        mid = (a + b) // 2
        out.append(min(by_doc[d], key=lambda x: 0 if x[0] <= mid < x[1] else min(abs(mid - x[0]), abs(mid - x[1])) + 1)[2])
    return out


def boot(d):
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (1000, len(d)))].mean(1)
    return [round(100 * float(d.mean()), 3), round(100 * float(np.percentile(m, 2.5)), 3), round(100 * float(np.percentile(m, 97.5)), 3)]


def eval_set(name):
    P = pickle.loads(f_dense(name).read_bytes())
    rows: dict = {}
    finals: dict = {}  # (การตัด, pipeline) → อันดับสุดท้าย (เฉพาะ fix128 / fix512)

    def add(c, lists_by_pipe, extra):
        cov = {p: cr.score_lists(lists_by_pipe[p], P["ev"], P["B"]) for p in PIPES}
        rows[c] = extra | {"methods": {p: cr.summarise(cov[p]) for p in PIPES},
                           "diff": {p: boot(cov[p]["B"] - cov[BASE]["B"]) for p in (DENSE_ONLY, OURS)}}

    for c in ENCODED:
        conf = P["configs"][c]
        S = pickle.loads(f_rr(name, c).read_bytes())
        final = {p: ranked(conf, S, p) for p in PIPES}
        if c in ("fix128", "fix512"):
            finals |= {(c, p): final[p] for p in PIPES}
        extra = {"n_chunks": len(conf["flat"]), "frac_trunc": round(S["frac_trunc"], 4)}
        if "check_vs_old" in S:
            extra["check_vs_old"] = S["check_vs_old"]
            extra["overlap_old"] = conf["overlap_old"]
        add(c, {p: [[conf["flat"][j] for j in r] for r in final[p]] for p in PIPES}, extra)
        # [เพิ่มหลังเห็นผล] dense อย่างเดียว (ไม่มี BM25 / reranker) บนคำถามชุดเดียวกัน ไว้เทียบว่า pipeline เปลี่ยนช่องว่างแค่ไหน
        rows[c]["dense_cov"] = {m: cr.summarise(cr.score_lists([[conf["flat"][int(j)] for j in r] for r in conf["dense"][k]], P["ev"], P["B"]))["B"]
                                for m, k in (("naive", "naive"), ("z-max", "z"))}
    fine, coarse = P["configs"]["fix128"]["flat"], P["configs"]["fix512"]["flat"]
    spans = {"fix128": fine, "fix512": coarse}
    par = parent_map(fine, coarse)
    multi, parent = {}, {}
    for p in PIPES:
        multi[p], parent[p] = [], []
        for qi in range(len(P["qids"])):
            sc: dict = {}
            for tag in ("fix128", "fix512"):
                for r, j in enumerate(finals[(tag, p)][qi]):
                    sc[(tag, j)] = 1.0 / (60 + r + 1)
            multi[p].append([spans[tag][j] for tag, j in sorted(sc, key=lambda k: -sc[k])])
            parent[p].append([coarse[j] for j in dict.fromkeys(par[x] for x in finals[("fix128", p)][qi])])
    add("multi", multi, {"n_chunks": len(fine) + len(coarse)})
    add("parent", parent, {"n_chunks": len(fine)})
    return {"n_q": len(P["qids"]), "n_q_scored": sum(bool(e) for e in P["ev"]), "B_chars": round(P["B"], 1), "configs": rows}


def evaluate():
    P = {}
    for s in SETS:
        P[s] = eval_set(s)
        print(f"  ประเมิน {s} เสร็จ", flush=True)
    mean = lambda xs: float(np.mean(list(xs)))  # noqa: E731
    val = lambda s, c, p, k="B": P[s]["configs"][c]["methods"][p][k]  # noqa: E731

    def rule(c, p, k="B"):
        d = {s: val(s, c, p, k) - val(s, c, BASE, k) for s in SETS}
        miss, worst = mean(d[s] for s in MISSING), min(d.values())
        return {"mean": round(mean(d.values()), 3), "mean_missing": round(miss, 3), "worst": round(worst, 3),
                "worst_set": min(d, key=d.get), "pass": bool(miss > 0 and worst >= -2.0)}

    def counted(p, k):
        r = {c: rule(c, p, k) for c in CONFIGS}
        return {"n_pass": sum(x["pass"] for x in r.values()), "worst": min(x["worst"] for x in r.values()),
                "mean_missing_min": min(x["mean_missing"] for x in r.values()), "failed": [c for c in CONFIGS if not r[c]["pass"]],
                "failed_text": ", ".join(f"{c} ({r[c]['worst_set']} {r[c]['worst']:+.1f})" for c in CONFIGS if not r[c]["pass"]) or "ไม่มี"}

    per = {c: {"mean": {p: round(mean(val(s, c, p) for s in SETS), 3) for p in PIPES},
               "mean_missing": {p: round(mean(val(s, c, p) for s in MISSING), 3) for p in PIPES},
               "ours − STD": rule(c, OURS), "dense − STD": rule(c, DENSE_ONLY),
               "frac_trunc_mean": None if c in ("multi", "parent") else round(mean(P[s]["configs"][c]["frac_trunc"] for s in SETS), 4)}
           for c in CONFIGS}
    for c in CONFIGS:
        per[c]["Q1_pass"] = per[c]["ours − STD"]["pass"]
    n_ok = sum(per[c]["Q1_pass"] for c in CONFIGS)
    frac = n_ok / len(CONFIGS)

    def enough(cands, target_c):
        return [c for c in cands if per[c]["mean"][BASE] >= per[target_c]["mean"][OURS]
                and per[c]["mean_missing"][BASE] >= per[target_c]["mean_missing"][OURS] - 2.0]

    other = [c for c in CONFIGS if c not in ("orig", "struct")]
    bs = max(other, key=lambda c: per[c]["mean"][BASE])
    bo = max(other, key=lambda c: per[c]["mean"][OURS])
    q2 = enough(other, bo)
    q2old = enough([c for c in CONFIGS if c != "orig"], "orig")
    verdict = {
        "Q1": {"n_pass": n_ok, "n": len(CONFIGS), "label": "ทนทุกการตัด" if n_ok == len(CONFIGS) else ("ทนเป็นส่วนใหญ่" if frac >= 0.8 else "ไม่ทน"),
               "failed": [c for c in CONFIGS if not per[c]["Q1_pass"]]},
        "Q2": {"configs_enough": q2, "label": "แค่ตัดให้ดีก็พอ" if q2 else "ตัดอย่างเดียวไม่พอ", "best_STD_config": bs,
               "best_STD_mean": per[bs]["mean"][BASE], "best_ours_config": bo, "best_ours_mean": per[bo]["mean"][OURS]},
        "Q2_R63_style": {"configs_enough": q2old, "ours_orig_mean": per["orig"]["mean"][OURS]},
        "repro_max_abs": max(abs(v) for s in SETS for v in P[s]["configs"]["orig"].get("check_vs_old", {}).values()),
    }
    verdict["prediction_pass"] = {"Q1": frac >= 0.8, "Q2": not q2}
    obs: dict = {"rule_by_budget": {k: counted(OURS, k) for k in ("B0.4", "B", "B2", "hit50")},
                 "dense_only": counted(DENSE_ONLY, "B")}
    ci = {(c, s): P[s]["configs"][c]["diff"][OURS] for c in CONFIGS for s in SETS}
    obs["ci"] = {"n": len(ci), "better": sum(v[1] > 0 for v in ci.values()), "worse": sum(v[2] < 0 for v in ci.values()),
                 "unclear": sum(v[1] <= 0 <= v[2] for v in ci.values()),
                 "worse_text": ", ".join(f"{c} / {s} ({v[0]:+.1f})" for (c, s), v in ci.items() if v[2] < 0) or "ไม่มี"}
    obs["per_set"] = {}
    for s in SETS:
        row = {}
        for p in (BASE, OURS):
            v = {c: val(s, c, p) for c in CONFIGS}
            hi, lo = max(v, key=v.get), min(v, key=v.get)
            row[p] = {"orig": v["orig"], "min": v[lo], "min_config": lo, "max": v[hi], "max_config": hi}
        obs["per_set"][s] = row
    r63 = json.loads((RES / "chunk_robust.json").read_text(encoding="utf-8"))["per_config"]
    obs["gap_vs_R63"] = {c: {"dense_missing": r63[c]["z-max − naive"]["mean_missing"], "pipeline_missing": per[c]["ours − STD"]["mean_missing"],
                             "dense_worst": r63[c]["z-max − naive"]["worst"], "pipeline_worst": per[c]["ours − STD"]["worst"]} for c in CONFIGS}
    # [เพิ่มหลังเห็นผล] ช่องว่างบนคำถามชุดเดียวกัน (gap_vs_R63 ข้างบนใช้คำถามคนละชุด) และความสัมพันธ์กับการตัดท้ายของ reranker
    same: dict = {}
    for c in ENCODED:
        d = {s: P[s]["configs"][c]["dense_cov"]["z-max"] - P[s]["configs"][c]["dense_cov"]["naive"] for s in SETS}
        same[c] = {"dense_missing": round(mean(d[s] for s in MISSING), 3), "dense_worst": round(min(d.values()), 3),
                   "pipeline_missing": per[c]["ours − STD"]["mean_missing"], "pipeline_worst": per[c]["ours − STD"]["worst"],
                   "dense_naive_mean": round(mean(P[s]["configs"][c]["dense_cov"]["naive"] for s in SETS), 3),
                   "dense_zmax_mean": round(mean(P[s]["configs"][c]["dense_cov"]["z-max"] for s in SETS), 3),
                   "STD_mean": per[c]["mean"][BASE], "ours_mean": per[c]["mean"][OURS]}
    obs["same_questions"] = same
    obs["same_questions_summary"] = {"n": len(ENCODED), "n_gap_smaller_in_pipeline": sum(v["pipeline_missing"] < v["dense_missing"] for v in same.values())}
    tr = [(P[s]["configs"][c]["frac_trunc"], ci[(c, s)]) for c in ENCODED for s in SETS]
    obs["truncation"] = {}
    for key, sel in (("high", [v for f, v in tr if f >= 0.4]), ("low", [v for f, v in tr if f < 0.4])):
        obs["truncation"][key] = {"n": len(sel), "worse": sum(v[2] < 0 for v in sel), "better": sum(v[1] > 0 for v in sel)}
    obs["truncation"]["threshold"] = 0.4
    R = {"per_set": P, "per_config": per, "verdict": verdict, "observations": obs}
    (RES / "chunk_rerank.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{'การตัด':10s} {'STD':>7s} {'+dense':>7s} {'+ours':>7s} | ours−STD: ขาดบริบท / แย่สุด (ชุด) | Q1")
    for c in CONFIGS:
        r = per[c]["ours − STD"]
        print(f"{c:10s} " + " ".join(f"{per[c]['mean'][p]:7.1f}" for p in PIPES)
              + f" | {r['mean_missing']:+6.1f} / {r['worst']:+6.1f} ({r['worst_set']}) | {'ผ่าน' if per[c]['Q1_pass'] else 'ไม่ผ่าน'}")
    print("ผลตัดสิน:", json.dumps(verdict, ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "dense":
        dense(sys.argv[2:])
    elif cmd == "score":
        score(sys.argv[2:])
    else:
        evaluate()
