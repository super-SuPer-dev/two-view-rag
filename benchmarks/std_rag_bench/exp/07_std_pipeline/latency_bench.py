"""[นอกแผน] TODO #28: เวลาตอบต่อคำถามจริง — pipeline มาตรฐาน เทียบวิธีของเรา ครบทุกขั้น (encode คำถาม → BM25 → dense → RRF → reranker → LLM)

ทำไม: R40 วัดแค่เวลา encode ตอนสร้าง index; เวลาของ reranker มีแค่ throughput แบบ batch ใหญ่ ซึ่งไม่ใช่เวลารอของคำถามเดียว
       ผู้ใช้จะนำงานไปจัดแสดง ต้องตอบได้ว่า "ช้าขึ้นเท่าไร"

---- ล็อกก่อนรัน (commit ก่อนจับเวลา) ----
แบบที่วัด (ผู้สมัคร / ข้อความ / reranker = ของ [R48, R49, R51, R53, R54] ทุกอย่าง):
  STD       = BM25 + dense naive → RRF → rerank chunk (50 คู่)                       ← pipeline มาตรฐาน
  N2-1view  = BM25 + dense N2    → RRF → rerank chunk
  z-2view   = BM25 + dense z(naive, N2) → RRF → rerank zsum(chunk, หัว + ±32 + chunk) ← STD+ours+zsumN2
  N2-2view  = BM25 + dense N2    → RRF → rerank zsum(chunk, หัว + ±32 + chunk)
  reranker 2 ตัว: bge-reranker-v2-m3, gte-multilingual-reranker-base (fp16, max 512, batch 64, เรียงคู่ตามความยาว;
  คู่ที่ข้อความซ้ำกับ chunk เปล่าให้คะแนนครั้งเดียวเหมือน pipeline เดิม)
คำถาม: ทั้ง 22 ชุด ชุดละ min(40, n) ข้อ (permutation seed 0) ส่ง **ทีละ 1 คำถาม** (ไม่ batch ข้ามคำถาม, ไม่มีผู้ใช้พร้อมกัน)
  warm-up 3 ข้อต่อชุดทิ้ง; ลำดับ (reranker, แบบ) สุ่มใหม่ทุกคำถาม; รัน 2 รอบ (pass 1, 2)
  แต่ละ (reranker, แบบ) จับเวลาเส้นทางเต็มของตัวเอง (BM25 → dense → RRF → rerank) ไม่ใช้ผลร่วมกัน
  index (BM25, embedding บน GPU, ตัวอย่าง 1,000 ตัวของ z-score) เตรียมล่วงหน้า ไม่นับเวลา; dense = ค้นแบบ exact บน GPU
encode คำถาม: jina-v3 batch 1 (venv paper_repro) — เหมือนกันทุกแบบ บวกเข้าเวลารวมของทุกแบบ
LLM: qwen3.8-27b ผ่าน LM Studio, temperature 0, ปิด reasoning, max 160 token, streaming (เวลาถึง token แรก และเวลาจบ)
  ชุด football / covid-qa / NitiBench / insurance ชุดละ 30 ข้อแรกของ permutation; top-5 จาก reranker bge pass 1
  4 แบบ: STD และ z-2view อย่างละสอง context (chunk เปล่า, หัว + ±32 + chunk); ลำดับการเรียกสุ่มรวมทั้งหมด
  ใส่เลขคำขอไว้ต้น system prompt กัน prompt cache ทำให้การเรียกที่ context ซ้ำเร็วผิดปกติ
ตัวเลขที่รายงาน: มัธยฐาน (p50), p95, ค่าเฉลี่ย (ms) ต่อขั้นและรวม; ส่วนต่างรายคำถามเทียบ STD (เฉลี่ยสองรอบก่อน) พร้อม bootstrap 95% CI
คาดไว้ก่อนวัด:
  P1  เวลาขั้น rerank ของ z-2view / STD (อัตราส่วนของ p50) อยู่ระหว่าง 1.5 ถึง 3.0 ทั้งสอง reranker
  P2  N2-1view ต่างจาก STD ก่อนถึง LLM: |มัธยฐานส่วนต่างรายคำถาม| < 5 ms
  P3  N2-2view ต่างจาก z-2view ก่อนถึง LLM: |มัธยฐานส่วนต่างรายคำถาม| < 10 ms
เกณฑ์ตัดสิน (ตั้งโดยผู้ทำ ไม่ใช่มาตรฐานสากล):
  C   ครบวงจร (bge, ส่ง chunk เปล่าให้ LLM): มัธยฐานของ (z-2view − STD รายคำถาม) / มัธยฐานเวลา STD < 10% = "ผู้ใช้รอเพิ่มไม่มาก"
-----------------------------------------

ใช้ (จาก std_rag_bench/):
  ../paper_repro/.venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py encode     (GPU)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py retrieve                  (GPU)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py llm                       (LM Studio server เปิดอยู่)
  .venv/Scripts/python.exe exp/07_std_pipeline/latency_bench.py eval                      (CPU → results/latency_bench.json)
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/07_std_pipeline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
RES, CACHE = HERE / "results", HERE / "results" / "emb_cache"

NQ, WARM, PASSES = 40, 3, (1, 2)
CFG = {"STD": ("naive", ("c",)), "N2-1view": ("n2", ("c",)), "z-2view": ("z", ("c", "n2")), "N2-2view": ("n2", ("c", "n2"))}
RERANKERS = {"bge": "BAAI/bge-reranker-v2-m3", "gte": "Alibaba-NLP/gte-multilingual-reranker-base"}
CACHE_PRE = {"bge": "stdpipe_rr_", "gte": "stdpipe_rrgte_"}
STAGES = ("bm25", "dense", "rrf", "rerank")
LLM_SETS, LLM_NQ = ("A|football", "A|covid-qa", "A|NitiBench", "A|insurance"), 30
LLM_VARIANTS = (("STD", "chunk"), ("z-2view", "chunk"), ("STD", "n2"), ("z-2view", "n2"))
URL, MODEL = "http://127.0.0.1:1234/v1/chat/completions", "qwen3.8-27b"
# แก้หลังเห็นผลรอบแรก: เดิมใช้ localhost ซึ่งบนเครื่องนี้ลอง ::1 ก่อนและเสียราว 2 s ต่อการเชื่อมต่อ (ดูคำสั่ง conn)
# ผลรอบแรกเก็บไว้ที่ results/latency_bench_v1_localhost.json และ latency_bench_llm_v1_localhost.json
# ข้อความเดียวกับ SYS ใน exp/04_e2e/e2e_rag.py
SYS = {"en": "Answer the question using only the provided context. Answer in one or two short sentences. "
             "If the context does not contain the answer, reply exactly: unknown",
       "th": "ตอบคำถามโดยใช้เฉพาะข้อมูลใน context ที่ให้มาเท่านั้น ตอบเป็นภาษาไทยสั้นๆ 1-2 ประโยค "
             "ถ้า context ไม่มีคำตอบ ให้ตอบว่า ไม่ทราบ"}


def files():
    fs = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    return [f for f in fs if not f.stem.startswith("stdpipe_rr")]


def sample(n):
    """(คำถามที่วัด, คำถาม warm-up) เป็นตำแหน่งใน obj['qtexts'] — ใช้ร่วมกันทุกขั้น"""
    perm = np.random.default_rng(0).permutation(n).tolist()
    return perm[:NQ], perm[-WARM:]


def dump(name, obj):
    (RES / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1. encode คำถาม (venv paper_repro)
def encode():
    sys.path.insert(0, str(HERE.parent / "paper_repro"))
    import torch
    import head_local as hl
    emb = hl.load("J3")
    emb.encode(["warm up"] * 4, task="query")
    for p in PASSES:
        out, cos_min = {}, 1.0
        for f in files():
            obj = pickle.loads(f.read_bytes())
            tag, key = f.stem[len("stdpipe_"):], f"{obj['grp']}|{obj['name']}"
            Q = torch.load(CACHE / f"{tag}.pt")["Q"].float()
            meas, warm = sample(len(obj["qtexts"]))
            for qi in warm:
                emb.encode([obj["qtexts"][qi]], task="query")
            out[key] = {}
            for qi in meas:
                torch.cuda.synchronize(); t = time.perf_counter()
                v = emb.encode([obj["qtexts"][qi]], task="query")
                torch.cuda.synchronize(); out[key][qi] = round(1000 * (time.perf_counter() - t), 3)
                ref = Q[obj["qids"][qi]]
                cos_min = min(cos_min, float(torch.nn.functional.cosine_similarity(v[0].float(), ref, dim=0)))
            print(f"  pass {p} {key:34s} encode p50 {np.median(list(out[key].values())):6.1f} ms", flush=True)
        dump(f"latency_bench_encode_p{p}.json", {"ms": out, "cos_min_vs_cache": round(cos_min, 5)})
        print(f"pass {p}: cosine ต่ำสุดเทียบ embedding ที่เก็บไว้ = {cos_min:.5f}", flush=True)


# ---------------------------------------------------------------- 2. retrieval + rerank (std venv)
def retrieve():
    import bm25s
    import torch
    from sentence_transformers import CrossEncoder
    from stage_diag import kind, lg, z
    from std_pipeline import POOL, RERANK_N, TOK, rrf
    from rerank_confirm import text

    models = {r: CrossEncoder(n, max_length=512, device="cuda", model_kwargs={"torch_dtype": torch.float16}) for r, n in RERANKERS.items()}

    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()

    for p in PASSES:
        recs, top5, check = [], {}, {r: [] for r in RERANKERS} | {"overlap_naive": [], "overlap_z": []}
        order_rng = np.random.default_rng(p)
        T0 = time.time()
        for f in files():
            obj = pickle.loads(f.read_bytes())
            tag, key = f.stem[len("stdpipe_"):], f"{obj['grp']}|{obj['name']}"
            d = torch.load(CACHE / f"{tag}.pt")
            Q, En, E2 = d["Q"].cuda(), d["En"].cuda(), d["E2"].cuda()
            tok = TOK[obj["lang"]]
            bm = bm25s.BM25()
            bm.index([tok(c) or ["∅"] for c in obj["chunks"]], show_progress=False)
            n_pool = min(POOL, len(obj["chunks"]))
            idx = torch.randperm(En.shape[0], generator=torch.Generator(device="cpu").manual_seed(0))[:min(1000, En.shape[0])].cuda()
            cache = {r: pickle.loads((CACHE / f"{pre}{tag}.pkl").read_bytes()) for r, pre in CACHE_PRE.items()} if p == 1 else None

            def zs(S):  # = fusion_route.zsamp แต่เตรียม idx ไว้ล่วงหน้า
                smp = S[:, idx]
                return (S - smp.mean(1, keepdim=True)) / (smp.std(1, keepdim=True) + 1e-9)

            def dense(kind_, q):
                if kind_ == "z":
                    Sn, S2 = q @ En.T, q @ E2.T
                    pool = torch.zeros_like(Sn, dtype=torch.bool)
                    pool.scatter_(1, Sn.topk(n_pool, dim=1).indices, True)
                    pool.scatter_(1, S2.topk(n_pool, dim=1).indices, True)
                    S = torch.maximum(zs(Sn), zs(S2))
                    S = torch.where(pool, S, torch.full_like(S, -1e9))
                else:
                    S = q @ (En if kind_ == "naive" else E2).T
                return S.topk(n_pool, dim=1).indices[0].cpu().tolist()

            def run(rname, cfg, qi, record=True):
                dk, kinds = CFG[cfg]
                query = obj["qtexts"][qi]
                t0 = tick()
                bidx = bm.retrieve([tok(query) or ["∅"]], k=n_pool, show_progress=False, n_threads=0)[0][0].tolist()
                t1 = tick()
                didx = dense(dk, Q[obj["qids"][qi]:obj["qids"][qi] + 1])
                t2 = tick()
                cand = rrf([bidx, didx])[:RERANK_N]
                t3 = tick()
                keys = list(dict.fromkeys((c, kind(obj, k, c)) for c in cand for k in kinds))
                keys.sort(key=lambda x: len(query) + len(text(obj, x[1], x[0])))
                s = models[rname].predict([(query, text(obj, k, c)) for c, k in keys], batch_size=64, show_progress_bar=False)
                sc = {k: float(v) for k, v in zip(keys, s)}
                S = [lg([sc[(c, kind(obj, k, c))] for c in cand]) for k in kinds]
                final = S[0] if len(kinds) == 1 else np.sum([z(x) for x in S], axis=0)
                top = [int(cand[j]) for j in np.argsort(-final, kind="stable")[:5]]
                t4 = tick()
                if not record:
                    return
                recs.append({"set": key, "qi": qi, "rr": rname, "cfg": cfg, "pairs": len(keys),
                             **{n: round(1000 * (b - a), 3) for n, a, b in zip(STAGES, (t0, t1, t2, t3), (t1, t2, t3, t4))}})
                if rname == "bge":
                    top5.setdefault(key, {}).setdefault(str(qi), {})[cfg] = top
                if cache is not None:  # ตรวจว่าสิ่งที่จับเวลาคือ pipeline เดิมจริง (ทำนอกช่วงจับเวลา)
                    check[rname] += [abs(sc[(c, k)] - cache[rname][(qi, c, k)]) for c, k in keys if (qi, c, k) in cache[rname]]
                    if dk in ("naive", "z"):
                        old = [int(i) for i in obj["dense"][dk][0][qi]]
                        check[f"overlap_{dk}"].append(len(set(old) & set(didx)) / len(old))

            meas, warm = sample(len(obj["qtexts"]))
            combos = [(r, c) for r in RERANKERS for c in CFG]
            for qi in warm:
                for r, c in combos:
                    run(r, c, qi, record=False)
            for qi in meas:
                for j in order_rng.permutation(len(combos)):
                    run(*combos[j], qi)
            now = [x for x in recs if x["set"] == key]
            print(f"  pass {p} {key:34s} " + " ".join(
                f"{r}:{c} {np.median([sum(x[s] for s in STAGES) for x in now if x['rr'] == r and x['cfg'] == c]):.0f}" for r, c in combos)
                + f" ms [{time.time() - T0:.0f}s]", flush=True)
            del Q, En, E2; torch.cuda.empty_cache()
        out = {"records": recs}
        if p == 1:
            out["check"] = {r: {"n": len(check[r]), "mean_abs": float(np.mean(check[r])), "p99_abs": float(np.percentile(check[r], 99)),
                                "max_abs": float(np.max(check[r]))} for r in RERANKERS} | {
                k: {"n": len(check[k]), "mean": float(np.mean(check[k])), "min": float(np.min(check[k]))} for k in ("overlap_naive", "overlap_z")}
            dump("latency_bench_top5.json", top5)
            print("ตรวจเทียบของเดิม:", json.dumps(out["check"]), flush=True)
        dump(f"latency_bench_raw_p{p}.json", out)
        print(f"pass {p} จบ [{time.time() - T0:.0f}s]", flush=True)


# ---------------------------------------------------------------- 3. LLM
def llm():
    import requests
    top5 = load("latency_bench_top5.json")
    objs = {}
    for f in files():
        obj = pickle.loads(f.read_bytes())
        objs[f"{obj['grp']}|{obj['name']}"] = obj
    calls = [(s, qi, cfg, ctx) for s in LLM_SETS for qi in sample(len(objs[s]["qtexts"]))[0][:LLM_NQ] for cfg, ctx in LLM_VARIANTS]
    calls = [calls[i] for i in np.random.default_rng(0).permutation(len(calls))]

    def ask(n, s, qi, cfg, ctx):
        obj = objs[s]
        texts = obj["chunks"] if ctx == "chunk" else obj["n2"]
        context = "\n\n".join(f"[{i + 1}] {texts[c]}" for i, c in enumerate(top5[s][str(qi)][cfg]))
        body = {"model": MODEL, "temperature": 0, "max_tokens": 160, "reasoning_effort": "none", "stream": True,
                "stream_options": {"include_usage": True}, "ttl": 600,
                "messages": [{"role": "system", "content": f"[request {n}]\n" + SYS[obj["lang"]]},
                             {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {obj['qtexts'][qi]}"}]}
        t = time.perf_counter()
        first, ans, think, usage = None, "", 0, {}
        with requests.post(URL, json=body, stream=True, timeout=600) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data: ") or line[6:] == b"[DONE]":
                    continue
                j = json.loads(line[6:].decode("utf-8"))
                if "error" in j:
                    raise RuntimeError(j["error"])
                usage = j.get("usage") or usage
                for ch in j.get("choices", []):
                    dl = ch.get("delta", {})
                    think += len(dl.get("reasoning_content") or dl.get("reasoning") or "")
                    if dl.get("content"):
                        first = first or time.perf_counter()
                        ans += dl["content"]
        end = time.perf_counter()
        return {"set": s, "qi": qi, "cfg": cfg, "ctx": ctx, "ttft": None if first is None else round(1000 * (first - t), 2),
                "total": round(1000 * (end - t), 2), "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"), "reasoning_chars": think, "answer": ans.strip()}

    for i in range(3):
        ask(-1 - i, *calls[i])
    out, T0 = [], time.time()
    for n, c in enumerate(calls, 1):
        out.append(ask(n, *c))
        if n % 40 == 0 or n == len(calls):
            dump("latency_bench_llm.json", out)
            print(f"  LLM {n}/{len(calls)} p50 รวม {np.median([x['total'] for x in out]):.0f} ms [{time.time() - T0:.0f}s]", flush=True)


def conn():
    """เวลาเปิดการเชื่อมต่อเปล่าๆ (GET /v1/models) แยกตามชื่อที่อยู่ — หลักฐานของบั๊กการวัดรอบแรก"""
    import requests
    out = {}
    for key, host in (("localhost", "localhost"), ("ipv4", "127.0.0.1")):
        ms = []
        for _ in range(10):
            t = time.perf_counter()
            requests.get(f"http://{host}:1234/v1/models", timeout=30).raise_for_status()
            ms.append(1000 * (time.perf_counter() - t))
        out[key] = {"p50": round(float(np.median(ms)), 2), "min": round(min(ms), 2), "max": round(max(ms), 2), "n": len(ms)}
        print(f"  {host}: p50 {out[key]['p50']} ms (min {out[key]['min']}, max {out[key]['max']})", flush=True)
    dump("latency_bench_conn.json", out)


# ---------------------------------------------------------------- 4. สรุป
def stats(x):
    x = np.asarray(x, float)
    return {"p50": round(float(np.median(x)), 2), "p95": round(float(np.percentile(x, 95)), 2), "mean": round(float(x.mean()), 2), "n": len(x)}


def paired(a, b):
    """a − b รายคำถาม (dict key เดียวกัน)"""
    d = np.array([a[k] - b[k] for k in a])
    boot = d[np.random.default_rng(0).integers(0, len(d), (2000, len(d)))].mean(1)
    return {"median": round(float(np.median(d)), 2), "mean": round(float(d.mean()), 2),
            "ci_lo": round(float(np.percentile(boot, 2.5)), 2), "ci_hi": round(float(np.percentile(boot, 97.5)), 2),
            "ratio_p50": round(float(np.median(list(a.values())) / np.median(list(b.values()))), 3), "n": len(d)}


def check_top5():
    """[เพิ่มหลังเห็นผล] top-5 ที่ได้ตอนจับเวลา (bge, รอบ 1) ตรงกับที่คำนวณจากผู้สมัครและคะแนนที่เก็บไว้ของ [R49, R53] ไหม
    (ครอบคลุม BM25 ด้วย ซึ่งการตรวจรายชื่อ dense อย่างเดียวไม่เห็น)"""
    from rerank_confirm import candidates
    from stage_diag import kind, lg, z
    from std_pipeline import RERANK_N
    top5 = load("latency_bench_top5.json")
    hit = {"STD": [], "z-2view": []}
    for f in files():
        obj = pickle.loads(f.read_bytes())
        key, tag = f"{obj['grp']}|{obj['name']}", f.stem[len("stdpipe_"):]
        H = candidates(obj)
        rr = pickle.loads((CACHE / f"{CACHE_PRE['bge']}{tag}.pkl").read_bytes())
        for cfg, base in (("STD", "H-naive"), ("z-2view", "H-z")):
            for qi, row in top5[key].items():
                q = int(qi)
                cand = H[base][q][:RERANK_N]
                S = [lg([rr[(q, c, kind(obj, k, c))] for c in cand]) for k in CFG[cfg][1]]
                final = S[0] if len(S) == 1 else np.sum([z(x) for x in S], axis=0)
                old = [int(cand[j]) for j in np.argsort(-final, kind="stable")[:5]]
                hit[cfg].append((old == row[cfg], len(set(old) & set(row[cfg])) / len(old)))
    return {c: {"n": len(v), "exact_pct": round(100 * float(np.mean([a for a, _ in v])), 2),
                "overlap_pct": round(100 * float(np.mean([b for _, b in v])), 2)} for c, v in hit.items()}


def evaluate():
    enc = {p: load(f"latency_bench_encode_p{p}.json") for p in PASSES}
    raw = {p: load(f"latency_bench_raw_p{p}.json") for p in PASSES}
    recs = []
    for p in PASSES:
        for x in raw[p]["records"]:
            e = enc[p]["ms"][x["set"]][str(x["qi"])]
            recs.append(x | {"pass": p, "encode": e, "total": e + sum(x[s] for s in STAGES)})
    sets = list(dict.fromkeys(x["set"] for x in recs))
    R = {"n_sets": len(sets), "n_queries": len({(x["set"], x["qi"]) for x in recs}), "check": raw[1]["check"],
         "encode_cos_min": min(enc[p]["cos_min_vs_cache"] for p in PASSES), "retrieval": {}, "per_set": {}, "llm": {}, "e2e": {}}
    perq = {}  # (rr, cfg, stage) → {(set, qi): ms เฉลี่ยสองรอบ}
    for rr in RERANKERS:
        R["retrieval"][rr] = {}
        for cfg in CFG:
            sub = [x for x in recs if x["rr"] == rr and x["cfg"] == cfg]
            row = {s: stats([x[s] for x in sub]) for s in ("encode", *STAGES, "total")}
            row["pairs_mean"] = round(float(np.mean([x["pairs"] for x in sub])), 1)
            row["p50_by_pass"] = {str(p): round(float(np.median([x["total"] for x in sub if x["pass"] == p])), 2) for p in PASSES}
            for s in ("rerank", "total"):
                acc: dict = {}
                for x in sub:
                    acc.setdefault((x["set"], x["qi"]), []).append(x[s])
                perq[(rr, cfg, s)] = {k: float(np.mean(v)) for k, v in acc.items()}
            R["retrieval"][rr][cfg] = row
        for cfg in CFG:
            if cfg != "STD":
                R["retrieval"][rr][f"{cfg} − STD"] = {s: paired(perq[(rr, cfg, s)], perq[(rr, "STD", s)]) for s in ("rerank", "total")}
        R["retrieval"][rr]["N2-2view − z-2view"] = {"total": paired(perq[(rr, "N2-2view", "total")], perq[(rr, "z-2view", "total")])}
    for s in sets:
        R["per_set"][s] = {rr: {cfg: round(float(np.median([x["total"] for x in recs if x["set"] == s and x["rr"] == rr and x["cfg"] == cfg])), 2)
                                for cfg in CFG} for rr in RERANKERS}
    L = load("latency_bench_llm.json")
    e2e = {}
    for cfg, ctx in LLM_VARIANTS:
        sub = [x for x in L if x["cfg"] == cfg and x["ctx"] == ctx]
        name = f"{cfg}/{ctx}"
        R["llm"][name] = {"total": stats([x["total"] for x in sub]), "ttft": stats([x["ttft"] for x in sub if x["ttft"] is not None]),
                          "prompt_tokens_p50": float(np.median([x["prompt_tokens"] for x in sub])),
                          "completion_tokens_p50": float(np.median([x["completion_tokens"] for x in sub])),
                          "empty": sum(not x["answer"] for x in sub), "reasoning_chars": sum(x["reasoning_chars"] for x in sub)}
        e2e[name] = {(x["set"], x["qi"]): perq[("bge", cfg, "total")][(x["set"], x["qi"])] + x["total"] for x in sub}
        first = {(x["set"], x["qi"]): perq[("bge", cfg, "total")][(x["set"], x["qi"])] + x["ttft"] for x in sub if x["ttft"] is not None}
        R["e2e"][name] = {"total": stats(list(e2e[name].values())), "first_token": stats(list(first.values())),
                          "retrieval_share_pct": round(100 * float(np.median([perq[("bge", cfg, "total")][k] / v for k, v in e2e[name].items()])), 2)}
    for a, b in (("z-2view/chunk", "STD/chunk"), ("z-2view/n2", "STD/n2"), ("z-2view/n2", "STD/chunk")):
        d = paired(e2e[a], e2e[b])
        d["pct_of_std"] = round(100 * d["median"] / float(np.median(list(e2e[b].values()))), 2)
        R["e2e"][f"{a} − {b}"] = d
    ratios = {rr: R["retrieval"][rr]["z-2view − STD"]["rerank"]["ratio_p50"] for rr in RERANKERS}
    R["verdict"] = {
        "P1": {"ratio": ratios, "pass": all(1.5 <= v <= 3.0 for v in ratios.values())},
        "P2": {"pass": all(abs(R["retrieval"][rr]["N2-1view − STD"]["total"]["median"]) < 5 for rr in RERANKERS)},
        "P3": {"pass": all(abs(R["retrieval"][rr]["N2-2view − z-2view"]["total"]["median"]) < 10 for rr in RERANKERS)},
        "C": {"pct": R["e2e"]["z-2view/chunk − STD/chunk"]["pct_of_std"], "pass": R["e2e"]["z-2view/chunk − STD/chunk"]["pct_of_std"] < 10}}
    R["check_top5"] = check_top5()
    R["conn"] = load("latency_bench_conn.json")
    (RES / "latency_bench.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    print("== top-5 เทียบ pipeline เดิม", json.dumps(R["check_top5"]))
    for rr in RERANKERS:
        print(f"== {rr} (ms, p50 / p95)")
        for cfg in CFG:
            r = R["retrieval"][rr][cfg]
            print(f"  {cfg:9s} " + " ".join(f"{s} {r[s]['p50']:.1f}" for s in ("encode", *STAGES)) + f" | รวม {r['total']['p50']:.1f} / {r['total']['p95']:.1f}"
                  f" | คู่เฉลี่ย {r['pairs_mean']} | รอบ {r['p50_by_pass']}")
        for k, v in R["retrieval"][rr].items():
            if "−" in k:
                print(f"  {k}: " + json.dumps(v, ensure_ascii=False))
    print("== LLM"); [print(f"  {k}: {json.dumps(v, ensure_ascii=False)}") for k, v in R["llm"].items()]
    print("== ครบวงจร"); [print(f"  {k}: {json.dumps(v, ensure_ascii=False)}") for k, v in R["e2e"].items()]
    print("== ตรวจ", json.dumps(R["check"]), "encode cos min", R["encode_cos_min"])
    print("== ผลตัดสิน", json.dumps(R["verdict"], ensure_ascii=False))


if __name__ == "__main__":
    {"encode": encode, "retrieve": retrieve, "llm": llm, "conn": conn, "eval": evaluate}[sys.argv[1]]()
