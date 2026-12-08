"""[นอกแผน] TODO #21 (ขั้น 1): ข้อสรุปของเรายังจริงไหมเมื่อเปลี่ยนวิธีตัด chunk — ค้นด้วย embedding อย่างเดียว, jina-v3

ทำไม: [R60] แค่รวมหัวข้อกับเนื้อหา N2 บน football เปลี่ยนจาก 65.1 เป็น 74.5 จึงต้องรู้ว่าผลไวต่อการตัดแค่ไหน
และ "แค่ตัดให้ดี" หรือ "เก็บสองขนาด" แทนวิธีของเราได้ไหม

---- ล็อกก่อนรัน (commit ก่อน encode) ----
ชุด 6 ชุด: ขาดบริบท = ConTEB football / geography / insurance;  อื่น = ConTEB covid-qa / narrative-qa, NitiBench
การตัด 17 แบบ (ไม่ใช้ LLM; รายละเอียดใน chunk_methods.py):
  orig, fix64 / 128 / 256 / 512, over128 / 256 (ซ้อน 25%), sent3 / sent5, para, rec256, struct, tiling,
  sem-fixed (cos ประโยคติดกัน < 0.5), sem-adapt (ระยะ > percentile 75 ของเอกสาร),
  multi (รวมอันดับ fix128 + fix512 ด้วย RRF k = 60), parent (ค้น fix128 คืน fix512 ที่ครอบจุดกลาง)
  เกินกว่าขอบเขตขั้นนี้: ดู entropy, ดู attention, โมเดลหาจุดตัดที่ train มา (ต้องหาโค้ด / ขออนุญาตดาวน์โหลด)
วิธีที่เทียบต่อการตัด: naive, P-text (หัว 128 token + chunk), late (ทั้งเอกสาร), N2 (หัว 128 + ±32), z-max(naive, N2)
  ค่าของวิธีล็อกเดิมทั้งหมด (ไม่ปรับตามขนาด chunk)
ตัววัดหลัก: **สัดส่วนตัวอักษรของ evidence ที่ถูกดึงมา ภายใต้งบข้อความเท่ากัน** B = 5 × ความยาวเฉลี่ยของ chunk orig ของชุดนั้น
  (เรียง chunk ตามคะแนน เก็บจนครบ B ตัวอักษร**ไม่ซ้ำ**; ท่อนสุดท้ายตัดที่งบ) evidence = ช่วงของ chunk เฉลยเดิม; คำถามที่ evidence ว่างตัดออก
  รายงานประกอบ: B × 0.4 และ × 2, อัตราที่ครอบคลุม ≥ 50%, จำนวน / ความยาว chunk
เกณฑ์:
  Q1 ต่อการตัด c: (a) ค่าเฉลี่ยชุดขาดบริบทของ z-max − naive > 0  และ (b) ทุกชุด z-max − naive ≥ −2.0
     ผ่านทุกแบบ = "ทนทุกการตัด"; ผ่าน ≥ 80% = "ทนเป็นส่วนใหญ่"; ต่ำกว่านั้น = "ไม่ทน"
  Q2 "แค่ตัดให้ดีพอไหม": พอ เมื่อมีการตัด c ≠ orig ที่ naive(c) ค่าเฉลี่ย 6 ชุด ≥ z-max(orig)  และ ค่าเฉลี่ยชุดขาดบริบท ≥ z-max(orig) − 2.0
  Q3 "z-max ดีกว่าเก็บสองขนาดไหม": ดีกว่า เมื่อ z-max(orig) ค่าเฉลี่ย > naive(multi) และ กรณีแย่สุดเทียบ naive(orig) ของ z-max(orig) ≥ ของ naive(multi)
คาดไว้ก่อนรัน: Q1 "ทนเป็นส่วนใหญ่" ขึ้นไป; Q2 ไม่พอ; Q3 z-max ดีกว่า
ตรวจ: การตัดที่สร้างใหม่ต้องครอบคลุมตัวอักษรที่ไม่ใช่ช่องว่างทุกตัว; orig ของ naive / N2 ต้องได้ nDCG@10 ต่างจากผลเดิมไม่เกิน 0.5 จุด
ข้อจำกัดที่รู้ก่อนรัน: โมเดลเดียว; การตัดหลายแบบ = เปรียบเทียบหลายครั้ง; ConTEB ต่อเอกสารกลับจาก chunk จึงเสียโครงสร้างเดิม
  (para / struct มีความหมายจำกัด); ตัดประโยคภาษาไทยด้วยกฎ; ตัววัดผูกกับขอบของ chunk เฉลยเดิม
-----------------------------------------

ใช้ (จาก std_rag_bench/, venv paper_repro):
  ../paper_repro/.venv/Scripts/python.exe exp/08_chunking/chunk_robust.py spans              (CPU: ตรวจการตัด ไม่ encode)
  ../paper_repro/.venv/Scripts/python.exe exp/08_chunking/chunk_robust.py run [ชุด ...]      (GPU: ทำต่อจากที่ค้างได้)
  ../paper_repro/.venv/Scripts/python.exe exp/08_chunking/chunk_robust.py eval               (CPU → results/chunk_robust.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/08_chunking/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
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
import chunk_methods as cm  # noqa: E402

RES = HERE / "results"
SETS = ("insurance", "football", "geography", "covid-qa", "narrative-qa", "niti")
MISSING = ("football", "geography", "insurance")
ENCODED = ("orig", "fix128", "fix512") + tuple(c for c in cm.RULE_CONFIGS if c not in ("fix128", "fix512")) + cm.SEM_CONFIGS
CONFIGS = ENCODED + ("multi", "parent")
METHODS = ("naive", "P-text", "late", "N2", "z-max")
HEAD, MARGIN, TOPK = 128, 32, 400
BUDGETS = {"B": 1.0, "B0.4": 0.4, "B2": 2.0}


def load_set(name):
    """(ข้อความเอกสาร, ช่วง orig ต่อเอกสาร, id ต่อ chunk orig, คำถาม, เฉลยเป็น id, ภาษาไทยไหม, ชนิดตัววัดเดิม)"""
    data = HERE / "data"
    if name == "niti":
        N = json.loads((data / "niti_chunk.json").read_text(encoding="utf-8"))
        texts, csp = [], []
        for law in N["laws"]:
            t, sp = "", []
            for i, s in enumerate(law["sections"]):
                t += "\n\n" if i else ""
                sp.append((len(t), len(t) + len(s["text"]))); t += s["text"]
            texts.append(t); csp.append(sp)
        ids = [s["idx"] for law in N["laws"] for s in law["sections"]]
        return texts, csp, ids, [q["q"] for q in N["questions"]], [q["gold"] for q in N["questions"]], True, "mrr"
    import conteb_eval as ce
    ce.DATA = json.loads((data / "conteb.json").read_text(encoding="utf-8"))
    docs, qs = ce.build(name)
    return ([d["text"] for d in docs], [d["spans"] for d in docs], [c for d in docs for c in d["cids"]],
            [q["query"] for q in qs], [q.get("gold", [q["chunk_id"]]) for q in qs], False, "ndcg")


def evidence(csp, ids, gold):
    """ต่อคำถาม: {เอกสาร: [ช่วง evidence]}"""
    where: dict = {}
    k = 0
    for d, sp in enumerate(csp):
        for a, b in sp:
            where.setdefault(ids[k], []).append((d, a, b)); k += 1
    out = []
    for g in gold:
        ev: dict = {}
        for x in set(g):
            for d, a, b in where.get(x, []):
                if b > a:
                    ev.setdefault(d, []).append((a, b))
        out.append(ev)
    return out


def subtract(a, b, taken):
    """ส่วนของ [a, b) ที่ยังไม่อยู่ใน taken (รายการช่วงไม่ซ้อนกัน เรียงแล้ว)"""
    out, s = [], a
    for x, y in taken:
        if y <= s:
            continue
        if x >= b:
            break
        if x > s:
            out.append((s, x))
        s = max(s, y)
    if s < b:
        out.append((s, b))
    return out


def coverage(ranked, ev, budget):
    """ranked = [(เอกสาร, a, b)] เรียงตามคะแนน → สัดส่วน evidence ที่ครอบคลุมเมื่อเก็บตัวอักษรไม่ซ้ำจนครบ budget"""
    total = sum(b - a for sp in ev.values() for a, b in sp)
    used, hit, taken = 0, 0, {}
    for d, a, b in ranked:
        if used >= budget:
            break
        t = taken.setdefault(d, [])
        for x, y in subtract(a, b, t):
            y = min(y, x + (budget - used))
            if y <= x:
                break
            used += y - x
            for p, q in ev.get(d, []):
                hit += max(0, min(y, q) - max(x, p))
            bisect.insort(t, (x, y))
    return min(1.0, hit / total)


def score_lists(ranked_lists, ev, B):
    keep = [i for i, e in enumerate(ev) if e]
    return {k: np.array([coverage(ranked_lists[i], ev[i], max(1, int(round(f * B)))) for i in keep]) for k, f in BUDGETS.items()}


def summarise(cov):
    return {k: round(100 * float(v.mean()), 3) for k, v in cov.items()} | {"hit50": round(100 * float((cov["B"] >= 0.5).mean()), 3)}


def ndcg10(top, ids, gold, kind):
    out = []
    for r, g in zip(top, gold):
        g = set(g)
        if kind == "mrr":
            out.append(next((1 / (i + 1) for i, x in enumerate(r) if ids[x] in g), 0.0))
        else:
            out.append(sum(1 / math.log2(i + 2) for i, x in enumerate(r) if ids[x] in g) / sum(1 / math.log2(i + 2) for i in range(min(10, len(g)))))
    return round(100 * float(np.mean(out)), 3)


def docs_of(texts, tok, thai):
    return [cm.Doc(t, tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"], thai) for t in texts]


def spans_check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("jinaai/jina-embeddings-v3", trust_remote_code=True)
    for name in SETS:
        texts, orig, ids, q, gold, thai, _ = load_set(name)
        D = docs_of(texts, tok, thai)
        ev = evidence(orig, ids, gold)
        print(f"{name}: เอกสาร {len(D)} คำถาม {len(q)} (evidence ว่าง {sum(not e for e in ev)}) B = {5 * np.mean([b - a for s in orig for a, b in s]):.0f}", flush=True)
        for c in ("orig",) + cm.RULE_CONFIGS:
            sp = [cm.make(d, c, o) for d, o in zip(D, orig)]
            miss = 0 if c in ("orig", "struct") else sum(cm.covered_all(d, s) for d, s in zip(D, sp))
            n = [d.ntok(a, b) for d, s in zip(D, sp) for a, b in s]
            print(f"   {c:8s} chunk {len(n):6d}  token เฉลี่ย {np.mean(n):6.1f} สูงสุด {max(n):5d}  ตกหล่น {miss}", flush=True)
            assert miss == 0, (name, c, miss)


def run(names):
    import diag_late_qasper as dq
    import head_local as hl
    import threeway as tw
    emb = hl.load("J3")
    T0 = time.time()
    old = {}
    for f in ("fusion.json", "fusion2.json"):
        old.update(json.loads((RES / f).read_text(encoding="utf-8")))
    for name in names or SETS:
        out_f = RES / f"chunk_robust_{name}.json"
        R = json.loads(out_f.read_text(encoding="utf-8")) if out_f.exists() else {"configs": {}}
        if all(c in R["configs"] for c in CONFIGS):
            continue
        texts, orig, ids, qtexts, gold, thai, kind = load_set(name)
        D = docs_of(texts, emb.tok, thai)
        ev = evidence(orig, ids, gold)
        B = 5 * float(np.mean([b - a for s in orig for a, b in s]))
        R.update(B_chars=round(B, 1), n_q=len(qtexts), n_q_scored=sum(bool(e) for e in ev), n_docs=len(D))
        Q = emb.encode(qtexts, task="query").to(dq.DEVICE)
        sent_cache = None
        ranks: dict = {}  # (config, method) → อันดับต่อคำถาม (เก็บเฉพาะ fix128 / fix512 ไว้ทำ multi / parent)
        spans_of: dict = {}
        need_two = any(c not in R["configs"] for c in ("multi", "parent"))
        for c in ENCODED:
            if c in R["configs"] and not (need_two and c in ("fix128", "fix512")):
                continue
            t0 = time.time()
            if c in cm.SEM_CONFIGS and sent_cache is None:
                sent_cache = []
                units = [cm.sentences(d) for d in D]
                E = emb.encode([d.text[a:b] for d, u in zip(D, units) for a, b in u], task="passage").numpy()
                k = 0
                for u in units:
                    sent_cache.append(E[k:k + len(u)]); k += len(u)
            sp = [cm.make(d, c, o, None if sent_cache is None else sent_cache[i]) for i, (d, o) in enumerate(zip(D, orig))]
            if c not in ("orig", "struct"):
                miss = sum(cm.covered_all(d, s) for d, s in zip(D, sp))
                assert miss == 0, (name, c, miss)
            flat = [(i, a, b) for i, s in enumerate(sp) for a, b in s]
            chunk = [D[i].text[a:b] for i, a, b in flat]
            head = []
            for d in D:
                head.append(d.off[min(HEAD, len(d.off)) - 1][1] if d.off else 0)
            ptext = [((D[i].text[:min(head[i], a)].strip() + "\n") if D[i].text[:min(head[i], a)].strip() else "") + D[i].text[a:b] for i, a, b in flat]
            En = emb.encode(chunk, task="passage")
            tok_ids, tsp = hl.tok_spans(emb, texts, sp)
            V = {"naive": En, "P-text": emb.encode(ptext, task="passage"),
                 "late": torch.from_numpy(np.concatenate(dq.late_pool(emb, texts, sp))).float(),
                 "N2": hl.head_local(emb, tok_ids, tsp, HEAD, MARGIN)}
            S = {m: Q @ v.to(dq.DEVICE).float().T for m, v in V.items()}
            S["z-max"] = tw.zmax_k([S["naive"], S["N2"]])
            lens = [D[i].ntok(a, b) for i, a, b in flat]
            row = {"n_chunks": len(flat), "tok_mean": round(float(np.mean(lens)), 1), "methods": {}}
            for m in METHODS:
                top = S[m].topk(min(TOPK, len(flat)), dim=1).indices.cpu().numpy()
                cov = score_lists([[flat[j] for j in r] for r in top], ev, B)
                row["methods"][m] = summarise(cov)
                if m == "z-max":
                    d_ = cov["B"] - base_cov
                    rng = np.random.default_rng(0)
                    boot = d_[rng.integers(0, len(d_), (1000, len(d_)))].mean(1)
                    row["zmax_minus_naive"] = [round(100 * float(d_.mean()), 3), round(100 * float(np.percentile(boot, 2.5)), 3),
                                               round(100 * float(np.percentile(boot, 97.5)), 3)]
                if m == "naive":
                    base_cov = cov["B"]
                if c == "orig" and m in ("naive", "N2"):
                    row.setdefault("ndcg_orig", {})[m] = ndcg10(top[:, :10], ids, gold, kind)
                if c in ("fix128", "fix512"):
                    ranks[(c, m)] = top[:, :300]
            if c == "orig":
                ref = old.get(f"{name}_J3")
                if ref:
                    row["check_vs_old"] = {m: round(row["ndcg_orig"][m] - (100 * ref[m] if ref[m] <= 1 else ref[m]), 3) for m in ("naive", "N2")}
                    assert max(abs(v) for v in row["check_vs_old"].values()) <= 0.5, (name, row["check_vs_old"])
            spans_of[c] = flat
            R["configs"][c] = row
            out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  {name:12s} {c:9s} chunk {len(flat):6d} | " + " ".join(f"{m} {row['methods'][m]['B']:5.1f}" for m in METHODS)
                  + (f" | เทียบผลเดิม {row['check_vs_old']}" if "check_vs_old" in row else "") + f" [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)
            del V, S; torch.cuda.empty_cache()
        if need_two:
            fine, coarse = spans_of["fix128"], spans_of["fix512"]
            by_doc: dict = {}
            for j, (d, a, b) in enumerate(coarse):
                by_doc.setdefault(d, []).append((a, b, j))
            parent = []
            for d, a, b in fine:
                mid = (a + b) // 2
                cands = by_doc[d]
                parent.append(min(cands, key=lambda x: 0 if x[0] <= mid < x[1] else min(abs(mid - x[0]), abs(mid - x[1])) + 1)[2])
            for c in ("multi", "parent"):
                row = {"n_chunks": len(fine) + (len(coarse) if c == "multi" else 0), "methods": {}}
                base_cov = None
                for m in METHODS:
                    lists = []
                    for qi in range(len(qtexts)):
                        if c == "multi":
                            sc: dict = {}
                            for tag in ("fix128", "fix512"):
                                for r, j in enumerate(ranks[(tag, m)][qi]):
                                    sc[(tag, int(j))] = 1.0 / (60 + r + 1)
                            order = sorted(sc, key=lambda k: -sc[k])
                            lists.append([spans_of[tag][j] for tag, j in order])
                        else:
                            lists.append([coarse[j] for j in dict.fromkeys(parent[int(x)] for x in ranks[("fix128", m)][qi])])
                    cov = score_lists(lists, ev, B)
                    row["methods"][m] = summarise(cov)
                    if m == "naive":
                        base_cov = cov["B"]
                    if m == "z-max":
                        d_ = cov["B"] - base_cov
                        rng = np.random.default_rng(0)
                        boot = d_[rng.integers(0, len(d_), (1000, len(d_)))].mean(1)
                        row["zmax_minus_naive"] = [round(100 * float(d_.mean()), 3), round(100 * float(np.percentile(boot, 2.5)), 3),
                                                   round(100 * float(np.percentile(boot, 97.5)), 3)]
                R["configs"][c] = row
                out_f.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"  {name:12s} {c:9s} | " + " ".join(f"{m} {row['methods'][m]['B']:5.1f}" for m in METHODS), flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


def observations(P, per_config):
    """[เพิ่มหลังเห็นผล] ตัวเลขประกอบการตีความ — ไม่ใช่เกณฑ์ที่ล็อก และไม่เปลี่ยนผลตัดสิน"""
    mean = lambda xs: float(np.mean(list(xs)))  # noqa: E731

    def rule(c, m, k):
        d = {s: P[s]["configs"][c]["methods"][m][k] - P[s]["configs"][c]["methods"]["naive"][k] for s in SETS}
        miss, worst = mean(d[s] for s in MISSING), min(d.values())
        return {"mean_missing": round(miss, 3), "worst": round(worst, 3), "worst_set": min(d, key=d.get), "pass": bool(miss > 0 and worst >= -2.0)}

    out = {"rule_by_method": {}, "rule_by_budget": {}}
    for m in METHODS[1:]:  # ใช้กติกา Q1 เดียวกันกับทุกวิธี
        r = {c: rule(c, m, "B") for c in CONFIGS}
        out["rule_by_method"][m] = {"n_pass": sum(x["pass"] for x in r.values()), "worst": min(x["worst"] for x in r.values()),
                                    "failed": [c for c in CONFIGS if not r[c]["pass"]]}
    for k in ("B0.4", "B", "B2", "hit50"):
        r = {c: rule(c, "z-max", k) for c in CONFIGS}
        out["rule_by_budget"][k] = {"n_pass": sum(x["pass"] for x in r.values()), "worst": min(x["worst"] for x in r.values()),
                                    "mean_missing_min": min(x["mean_missing"] for x in r.values()),
                                    "failed": [c for c in CONFIGS if not r[c]["pass"]],
                                    "failed_text": ", ".join(f"{c} ({r[c]['worst_set']} {r[c]['worst']:+.1f})" for c in CONFIGS if not r[c]["pass"]) or "ไม่มี"}
    ci ={(c, s): P[s]["configs"][c]["zmax_minus_naive"] for c in CONFIGS for s in SETS}
    out["ci"] = {"n": len(ci), "better": sum(v[1] > 0 for v in ci.values()), "worse": sum(v[2] < 0 for v in ci.values()),
                 "unclear": sum(v[1] <= 0 <= v[2] for v in ci.values()),
                 "worse_list": [f"{c} / {s}" for (c, s), v in ci.items() if v[2] < 0]}
    zn = {c: per_config[c]["mean"]["z-max"] - per_config[c]["mean"]["N2"] for c in CONFIGS}
    out["zmax_vs_N2"] = {"n_zmax_mean_higher": sum(v > 0 for v in zn.values()), "min_mean_diff": round(min(zn.values()), 3),
                         "max_mean_diff": round(max(zn.values()), 3)}
    other = [c for c in CONFIGS if c not in ("orig", "struct")]  # ขอบ chunk ไม่ตรงกับเฉลย
    bn = max(other, key=lambda c: per_config[c]["mean"]["naive"])
    bz = max(other, key=lambda c: per_config[c]["mean"]["z-max"])
    out["without_orig_boundaries"] = {"best_naive_config": bn, "best_naive_mean": per_config[bn]["mean"]["naive"],
                                      "best_zmax_config": bz, "best_zmax_mean": per_config[bz]["mean"]["z-max"],
                                      "diff": round(per_config[bz]["mean"]["z-max"] - per_config[bn]["mean"]["naive"], 3)}
    out["per_set"] = {}
    for s in SETS:
        row = {}
        for m in ("naive", "z-max"):
            v = {c: P[s]["configs"][c]["methods"][m]["B"] for c in CONFIGS}
            hi, lo = max(v, key=v.get), min(v, key=v.get)
            row[m] = {"orig": v["orig"], "min": v[lo], "min_config": lo, "max": v[hi], "max_config": hi}
        row["struct_changes_chunks"] = P[s]["configs"]["struct"]["n_chunks"] != P[s]["configs"]["orig"]["n_chunks"]
        row["struct_minus_orig"] = {m: round(P[s]["configs"]["struct"]["methods"][m]["B"] - P[s]["configs"]["orig"]["methods"][m]["B"], 3)
                                    for m in METHODS}
        out["per_set"][s] = row
    return out


def evaluate():
    P = {s: json.loads((RES / f"chunk_robust_{s}.json").read_text(encoding="utf-8")) for s in SETS}
    val = lambda s, c, m: P[s]["configs"][c]["methods"][m]["B"]  # noqa: E731
    mean = lambda xs: float(np.mean(list(xs)))  # noqa: E731
    R = {"per_config": {}}
    for c in CONFIGS:
        row = {"mean": {m: round(mean(val(s, c, m) for s in SETS), 3) for m in METHODS},
               "mean_missing": {m: round(mean(val(s, c, m) for s in MISSING), 3) for m in METHODS}}
        for m in ("z-max", "N2", "late", "P-text"):
            d = {s: val(s, c, m) - val(s, c, "naive") for s in SETS}
            row[f"{m} − naive"] = {"mean": round(mean(d.values()), 3), "mean_missing": round(mean(d[s] for s in MISSING), 3),
                                   "worst": round(min(d.values()), 3), "worst_set": min(d, key=d.get)}
        z = row["z-max − naive"]
        row["Q1_pass"] = bool(z["mean_missing"] > 0 and z["worst"] >= -2.0)
        R["per_config"][c] = row
    n_ok = sum(r["Q1_pass"] for r in R["per_config"].values())
    frac = n_ok / len(CONFIGS)
    zo = R["per_config"]["orig"]
    enough = [c for c in CONFIGS if c != "orig" and R["per_config"][c]["mean"]["naive"] >= zo["mean"]["z-max"]
              and R["per_config"][c]["mean_missing"]["naive"] >= zo["mean_missing"]["z-max"] - 2.0]
    worst_z = min(val(s, "orig", "z-max") - val(s, "orig", "naive") for s in SETS)
    worst_m = min(val(s, "multi", "naive") - val(s, "orig", "naive") for s in SETS)
    best_naive = max((c for c in CONFIGS if c != "orig"), key=lambda c: R["per_config"][c]["mean"]["naive"])
    R["verdict"] = {
        "Q1": {"n_pass": n_ok, "n": len(CONFIGS), "label": "ทนทุกการตัด" if n_ok == len(CONFIGS) else ("ทนเป็นส่วนใหญ่" if frac >= 0.8 else "ไม่ทน"),
               "failed": [c for c in CONFIGS if not R["per_config"][c]["Q1_pass"]]},
        "Q2": {"configs_enough": enough, "label": "แค่ตัดให้ดีก็พอ" if enough else "ตัดอย่างเดียวไม่พอ", "best_naive_config": best_naive,
               "best_naive_mean": R["per_config"][best_naive]["mean"]["naive"], "zmax_orig_mean": zo["mean"]["z-max"]},
        "Q3": {"zmax_orig_mean": zo["mean"]["z-max"], "multi_naive_mean": R["per_config"]["multi"]["mean"]["naive"],
               "zmax_worst": round(worst_z, 3), "multi_worst": round(worst_m, 3),
               "zmax_better": bool(zo["mean"]["z-max"] > R["per_config"]["multi"]["mean"]["naive"] and worst_z >= worst_m)},
        "repro_max_abs": max(abs(v) for s in SETS for v in P[s]["configs"]["orig"].get("check_vs_old", {}).values())}
    R["verdict"]["prediction_pass"] = {"Q1": frac >= 0.8, "Q2": not enough, "Q3": R["verdict"]["Q3"]["zmax_better"]}
    R["observations"] = observations(P, R["per_config"])
    (RES / "chunk_robust.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{'การตัด':10s} " + " ".join(f"{m:>8s}" for m in METHODS) + " | z−naive: ขาดบริบท / แย่สุด (ชุด) | Q1")
    for c, r in R["per_config"].items():
        z = r["z-max − naive"]
        print(f"{c:10s} " + " ".join(f"{r['mean'][m]:8.1f}" for m in METHODS)
              + f" | {z['mean_missing']:+6.1f} / {z['worst']:+6.1f} ({z['worst_set']}) | {'ผ่าน' if r['Q1_pass'] else 'ไม่ผ่าน'}")
    print("ผลตัดสิน:", json.dumps(R["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "spans":
        spans_check()
    elif cmd == "run":
        run(sys.argv[2:])
    else:
        evaluate()
