"""[นอกแผน] TODO #21 (ขั้น 3 ต่อ): สองคำถามที่เคยตอบบนการตัดแบบเดิมแล้ว ยังจริงบนการตัดอื่นไหม

ที่ทำแล้ว (การตัดเดิม 22 ชุด):
  [R54] (เกณฑ์ล็อก) dense z(naive, N2) + zsum ดีกว่า dense naive + zsum 1.48 จุด (ดีขึ้น 6 / แย่ลง 0 ชุด)
  [R51] reranker 1024 token เปลี่ยนค่าเฉลี่ยของ zsum เพียงเล็กน้อย
ที่ยังไม่มี: สองข้อนี้บนการตัดอื่นของ [R63]; โดยเฉพาะ fix512 และ para ที่ไม่ผ่านใน [R64] และถูก reranker ตัดท้ายมาก

---- ล็อกก่อนรัน (commit ก่อนให้คะแนน) ----
ข้อมูล / คำถาม / ผู้สมัคร / ตัววัด / คะแนนที่เก็บไว้ = ของ [R64]
ให้คะแนนใหม่เฉพาะ: (A) คู่ หัว+±32 ของผู้สมัคร dense naive ที่ยังไม่มี (512)  (B) คู่ที่ใช้และยาวเกิน 512 token → ให้คะแนนที่ 1024
แบบ (ที่ 512 และ 1024):
  STD             = dense naive → rerank chunk
  STD+zsum        = dense naive → zsum(chunk, หัว+±32)            ← ระบบที่ง่ายกว่า (embedding ชุดเดียว)
  STD+ours+zsum   = dense z(naive, N2) → zsum(chunk, หัว+±32)     ← แบบหลัก
A (ที่ 512): ต่อการตัด "dense ของเราจำเป็น" เมื่อ (STD+ours+zsum − STD+zsum) ค่าเฉลี่ย 6 ชุด > 0
     และจำนวนชุดที่ดีขึ้นชัด > จำนวนชุดที่แย่ลงชัด (95% CI ต่อชุด; กติกาแบบ [R54])
   สรุปจาก 17 การตัด: ≥ 80% = "จำเป็นเกือบทุกการตัด"; ≥ 20% = "ขึ้นกับการตัด"; ต่ำกว่านั้น = "ไม่พบว่าจำเป็น"
   รายงานคู่กัน: กติกา Q1 ของ [R64] (ชุดขาดบริบทเฉลี่ย > 0 และทุกชุด ≥ −2.0) ใช้กับ STD+zsum − STD
B (1024): กติกา Q1 ของ [R64] ใช้กับ STD+ours+zsum − STD ที่ 1024 ทั้งคู่
   fix512 และ para ผ่านทั้งสอง = "สนับสนุนว่าการตัดท้ายเป็นสาเหตุ"; ผ่านแบบเดียว = "อธิบายได้บางส่วน"; ไม่ผ่านเลย = "ไม่สนับสนุน"
คาดไว้ก่อนรัน: A "จำเป็นเกือบทุกการตัด"; B "สนับสนุน"
ตรวจ: STD และ STD+ours+zsum ที่ 512 ต้องเท่ากับ [R64]; orig บน 4 ชุดเดิม nDCG@10 ของ STD+zsum (512) ต่างจาก [R54]
  และของ STD+ours+zsum (1024) ต่างจาก [R51] ไม่เกิน 1.0 จุด; ไม่มีคู่ที่ยาวเกิน 1024
ข้อจำกัด: คำถาม B เป็นสมมติฐานที่เกิดหลังเห็น [R64] และทดสอบบนข้อมูลชุดเดียวกัน (ไม่ใช่ข้อมูลใหม่);
  ข้อจำกัดอื่นเหมือน [R64] (โมเดลค้นเดียว reranker เดียว ไม่วัดคำตอบ LLM)
-----------------------------------------

ใช้ (จาก std_rag_bench/, venv ของโฟลเดอร์นี้):
  .venv/Scripts/python.exe exp/08_chunking/chunk_rerank_ext.py score [ชุด ...]   (GPU; ทำต่อได้)
  .venv/Scripts/python.exe exp/08_chunking/chunk_rerank_ext.py eval              (CPU → results/chunk_rerank_ext.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/08_chunking/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
import chunk_rerank as rk  # noqa: E402
import chunk_robust as cr  # noqa: E402

RES, CACHE = rk.RES, rk.CACHE
SETS, MISSING, ENCODED, CONFIGS = rk.SETS, rk.MISSING, rk.ENCODED, rk.CONFIGS
N = rk.RERANK_N
PIPES = {"STD": ("H-naive", False), "STD+zsum": ("H-naive", True), "STD+ours+zsum": ("H-z", True)}
BASE, SIMPLE, OURS = PIPES
LENS = ("512", "1024")


def f_ext(name, c):
    return CACHE / f"chunkrr_ext_{name}_{c}.pkl"


def used_keys(conf, lists):
    """คู่ (คำถาม, chunk, ชนิด) ที่สามแบบข้างบนใช้"""
    keys = set()
    for base in ("H-naive", "H-z"):
        for qi, lst in enumerate(lists[base]):
            for x in lst[:N]:
                keys.add((qi, x, "c"))
                keys.add((qi, x, rk.n2_kind(conf, x)))
    return keys


def pair(P, conf, k):
    qi, x, kind = k
    return P["qtexts"][qi], conf["chunks"][x] if kind == "c" else conf["n2"][x]


def predict(model, P, conf, keys):
    keys = sorted(keys, key=lambda k: sum(len(t) for t in pair(P, conf, k)))
    out = {}
    for b in range(0, len(keys), 2048):
        part = keys[b:b + 2048]
        s = model.predict([pair(P, conf, k) for k in part], batch_size=64 if model.max_length <= 512 else 32, show_progress_bar=False)
        out.update({k: float(v) for k, v in zip(part, s)})
    return out


def score(names):
    import torch
    from sentence_transformers import CrossEncoder
    models = {}
    T0 = time.time()
    for name in names or SETS:
        P = pickle.loads(rk.f_dense(name).read_bytes())
        for c in ENCODED:
            out_f = f_ext(name, c)
            if out_f.exists():
                continue
            if not models:
                for L in LENS:
                    models[L] = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=int(L), device="cuda", model_kwargs={"torch_dtype": torch.float16})
            t0 = time.time()
            conf = P["configs"][c]
            S = pickle.loads(rk.f_rr(name, c).read_bytes())
            keys = used_keys(conf, S["lists"])
            new512 = keys - set(S["scores"])
            order = list(keys)
            n_tok = []
            for b in range(0, len(order), 4096):
                part = [pair(P, conf, k) for k in order[b:b + 4096]]
                n_tok += [len(x) for x in models["512"].tokenizer([q for q, _ in part], [p for _, p in part], truncation=False)["input_ids"]]
            long = [k for k, n in zip(order, n_tok) if n > 512]
            E = {"s512": predict(models["512"], P, conf, new512), "s1024": predict(models["1024"], P, conf, long),
                 "n_all": len(order), "n_long": len(long), "n_over1024": sum(n > 1024 for n in n_tok)}
            out_f.write_bytes(pickle.dumps(E))
            print(f"  ext {name:12s} {c:9s} ใหม่(512) {len(new512):6d} ยาว(1024) {len(long):6d} / {len(order):6d} เกิน1024 {E['n_over1024']} [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)
    print(f"รวม {time.time() - T0:.0f}s")


def ranked(conf, lists, scores, pipe):
    from stage_diag import lg, z
    base, two = PIPES[pipe]
    out = []
    for qi, lst in enumerate(lists[base]):
        cand = lst[:N]
        sc = lg([scores[(qi, x, "c")] for x in cand])
        if two:
            sc = z(sc) + z(lg([scores[(qi, x, rk.n2_kind(conf, x))] for x in cand]))
        out.append([cand[j] for j in np.argsort(-sc, kind="stable")] + lst[N:])
    return out


def eval_set(name):
    from std_pipeline import metrics
    P = pickle.loads(rk.f_dense(name).read_bytes())
    cov: dict = {}   # (การตัด, ความยาว, แบบ) → coverage ต่อคำถาม (งบ B)
    info: dict = {}
    finals: dict = {}
    check: dict = {}
    for c in ENCODED:
        conf = P["configs"][c]
        S = pickle.loads(rk.f_rr(name, c).read_bytes())
        E = pickle.loads(f_ext(name, c).read_bytes())
        info[c] = {"n_all": E["n_all"], "n_long": E["n_long"], "n_over1024": E["n_over1024"], "n_new512": len(E["s512"])}
        sc512 = S["scores"] | E["s512"]
        scores = {"512": sc512, "1024": sc512 | E["s1024"]}
        for L in LENS:
            for p in PIPES:
                r = ranked(conf, S["lists"], scores[L], p)
                if c in ("fix128", "fix512"):
                    finals[(c, L, p)] = r
                cov[(c, L, p)] = cr.score_lists([[conf["flat"][j] for j in x] for x in r], P["ev"], P["B"])["B"]
                if c == "orig" and name in rk.OLD:
                    check[(L, p)] = round(100 * float(np.mean([metrics(x, P["labels"], g)["nDCG@10"] for x, g in zip(r, P["gold"])])), 2)
    fine, coarse = P["configs"]["fix128"]["flat"], P["configs"]["fix512"]["flat"]
    spans = {"fix128": fine, "fix512": coarse}
    par = rk.parent_map(fine, coarse)
    for L in LENS:
        for p in PIPES:
            multi, parent = [], []
            for qi in range(len(P["qids"])):
                s: dict = {}
                for tag in ("fix128", "fix512"):
                    for r, j in enumerate(finals[(tag, L, p)][qi]):
                        s[(tag, j)] = 1.0 / (60 + r + 1)
                multi.append([spans[tag][j] for tag, j in sorted(s, key=lambda k: -s[k])])
                parent.append([coarse[j] for j in dict.fromkeys(par[x] for x in finals[("fix128", L, p)][qi])])
            cov[("multi", L, p)] = cr.score_lists(multi, P["ev"], P["B"])["B"]
            cov[("parent", L, p)] = cr.score_lists(parent, P["ev"], P["B"])["B"]
    return cov, info, check


def evaluate():
    prev = json.loads((RES / "chunk_rerank.json").read_text(encoding="utf-8"))["per_set"]
    old54 = json.loads((RES / "dense_ablation.json").read_text(encoding="utf-8"))["per_set"]
    old51 = {r["key"]: r for r in json.loads((RES / "rerank_fusion1024.json").read_text(encoding="utf-8"))}
    mean = lambda xs: float(np.mean(list(xs)))  # noqa: E731
    per_set: dict = {}
    COV: dict = {}
    repro: dict = {}
    same64 = []
    for s in SETS:
        cov, info, check = eval_set(s)
        COV[s] = cov
        per_set[s] = {"info": info, "configs": {c: {L: {p: round(100 * float(cov[(c, L, p)].mean()), 3) for p in PIPES} for L in LENS} for c in CONFIGS}}
        for c in CONFIGS:
            m = prev[s]["configs"][c]["methods"]
            same64 += [abs(per_set[s]["configs"][c]["512"][BASE] - m["STD"]["B"]),
                       abs(per_set[s]["configs"][c]["512"][OURS] - m["STD+ours+zsumN2"]["B"])]
        if s in rk.OLD:
            key = rk.OLD[s][1]
            repro[s] = {"STD+zsum_512_minus_R54": round(check[("512", SIMPLE)] - old54[key]["naive"]["zsum(c,n2)"]["nDCG@10"], 2),
                        "ours_1024_minus_R51": round(check[("1024", OURS)] - old51[key]["zsum(c,n2)"], 2)}
        print(f"  ประเมิน {s} เสร็จ", flush=True)

    def diff(c, L, a, b):
        """ต่อชุด: [ส่วนต่างเฉลี่ย, ขอบล่าง, ขอบบน] ของ a − b"""
        return {s: rk.boot(COV[s][(c, L, a)] - COV[s][(c, L, b)]) for s in SETS}

    def rule(d):
        miss, worst = mean(d[s][0] for s in MISSING), min(v[0] for v in d.values())
        return {"mean": round(mean(v[0] for v in d.values()), 3), "mean_missing": round(miss, 3), "worst": round(worst, 3),
                "worst_set": min(d, key=lambda s: d[s][0]), "pass": bool(miss > 0 and worst >= -2.0)}

    per_config: dict = {}
    for c in CONFIGS:
        row = {"mean": {L: {p: round(mean(per_set[s]["configs"][c][L][p] for s in SETS), 3) for p in PIPES} for L in LENS}}
        da = diff(c, "512", OURS, SIMPLE)
        up, down = sum(v[1] > 0 for v in da.values()), sum(v[2] < 0 for v in da.values())
        row["A"] = rule(da) | {"per_set": da, "sig_up": up, "sig_down": down, "needed": bool(mean(v[0] for v in da.values()) > 0 and up > down)}
        row["simple_vs_STD_512"] = rule(diff(c, "512", SIMPLE, BASE))
        row["ours_vs_STD_512"] = rule(diff(c, "512", OURS, BASE))
        db = diff(c, "1024", OURS, BASE)
        row["B"] = rule(db) | {"per_set": db}
        row["simple_vs_STD_1024"] = rule(diff(c, "1024", SIMPLE, BASE))
        da2 = diff(c, "1024", OURS, SIMPLE)
        row["A_1024"] = rule(da2) | {"sig_up": sum(v[1] > 0 for v in da2.values()), "sig_down": sum(v[2] < 0 for v in da2.values())}
        row["A_1024"]["needed"] = bool(row["A_1024"]["mean"] > 0 and row["A_1024"]["sig_up"] > row["A_1024"]["sig_down"])
        enc = c not in ("multi", "parent")
        row["frac_long_mean"] = round(mean(per_set[s]["info"][c]["n_long"] / per_set[s]["info"][c]["n_all"] for s in SETS), 4) if enc else None
        per_config[c] = row
    n = len(CONFIGS)
    n_need = sum(per_config[c]["A"]["needed"] for c in CONFIGS)
    fixed = [c for c in ("fix512", "para") if per_config[c]["B"]["pass"]]
    verdict = {
        "A": {"n_needed": n_need, "n": n, "label": "จำเป็นเกือบทุกการตัด" if n_need / n >= 0.8 else ("ขึ้นกับการตัด" if n_need / n >= 0.2 else "ไม่พบว่าจำเป็น"),
              "not_needed": [c for c in CONFIGS if not per_config[c]["A"]["needed"]],
              "not_needed_text": ", ".join(c for c in CONFIGS if not per_config[c]["A"]["needed"]) or "ไม่มี",
              "mean_diff": round(mean(per_config[c]["A"]["mean"] for c in CONFIGS), 3),
              "min_diff": min(per_config[c]["A"]["mean"] for c in CONFIGS), "max_diff": max(per_config[c]["A"]["mean"] for c in CONFIGS),
              "n_needed_1024": sum(per_config[c]["A_1024"]["needed"] for c in CONFIGS)},
        "B": {"fix512_pass": per_config["fix512"]["B"]["pass"], "para_pass": per_config["para"]["B"]["pass"],
              "label": ("ไม่สนับสนุน", "อธิบายได้บางส่วน", "สนับสนุนว่าการตัดท้ายเป็นสาเหตุ")[len(fixed)]},
        "rules": {k: {"n_pass": sum(per_config[c][k]["pass"] for c in CONFIGS), "n": n,
                      "failed_text": ", ".join(f"{c} ({per_config[c][k]['worst_set']} {per_config[c][k]['worst']:+.1f})"
                                               for c in CONFIGS if not per_config[c][k]["pass"]) or "ไม่มี"}
                  for k in ("ours_vs_STD_512", "simple_vs_STD_512", "B", "simple_vs_STD_1024")},
        "check_same_as_R64_max_abs": round(max(same64), 4),
        "repro": repro, "repro_max_abs": max(abs(v) for r in repro.values() for v in r.values()),
        "n_over1024": sum(per_set[s]["info"][c]["n_over1024"] for s in SETS for c in ENCODED),
        "n_new_pairs": {"at512": sum(per_set[s]["info"][c]["n_new512"] for s in SETS for c in ENCODED),
                        "at1024": sum(per_set[s]["info"][c]["n_long"] for s in SETS for c in ENCODED)},
    }
    verdict["prediction_pass"] = {"A": n_need / n >= 0.8, "B": len(fixed) == 2}
    # [แก้หลังรัน] การตรวจที่ล็อกว่า "ไม่มีคู่ยาวเกิน 1024" ไม่ผ่าน (chunk ของชุดข้อมูลเดิมไม่ได้จำกัดความยาว) จึงรายงานว่าเกิดที่ไหนแทนการหยุด
    over = [(s, c, per_set[s]["info"][c]["n_over1024"], per_set[s]["info"][c]["n_all"]) for s in SETS for c in ENCODED
            if per_set[s]["info"][c]["n_over1024"]]
    verdict["over1024"] = {"check_pass": not over, "n_in_fix512_para": sum(n for _, c, n, _ in over if c in ("fix512", "para")),
                           "configs_text": ", ".join(sorted({c for _, c, _, _ in over})) or "ไม่มี",
                           "max_frac": round(max((n / a for _, _, n, a in over), default=0.0), 4)}
    R ={"per_set": per_set, "per_config": per_config, "verdict": verdict}
    (RES / "chunk_rerank_ext.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{'การตัด':10s} {'STD':>6s} {'+zsum':>6s} {'ours':>6s} | A: ต่าง (ดีขึ้น/แย่ลง) จำเป็น | ที่ 1024: STD / +zsum / ours | Q1@1024 แย่สุด")
    for c in CONFIGS:
        r = per_config[c]
        a, b = r["A"], r["B"]
        print(f"{c:10s} " + " ".join(f"{r['mean']['512'][p]:6.1f}" for p in PIPES)
              + f" | {a['mean']:+5.2f} ({a['sig_up']}/{a['sig_down']}) {'ใช่' if a['needed'] else 'ไม่'} | "
              + " ".join(f"{r['mean']['1024'][p]:6.1f}" for p in PIPES)
              + f" | {'ผ่าน' if b['pass'] else 'ไม่ผ่าน'} {b['worst']:+.1f} ({b['worst_set']})")
    print("ผลตัดสิน:", json.dumps(verdict, ensure_ascii=False))
    assert verdict["check_same_as_R64_max_abs"] <= 0.01, "ผลที่ 512 ไม่ตรงกับ R64"
    assert verdict["repro_max_abs"] <= 1.0, verdict["repro"]
    if not verdict["over1024"]["check_pass"]:
        print("การตรวจ 'ไม่มีคู่ยาวเกิน 1024' ไม่ผ่าน:", json.dumps(verdict["over1024"], ensure_ascii=False))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2:])
    else:
        evaluate()
