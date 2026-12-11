"""[ปิดช่องโหว่ 2026-12] TVR-Gate แทน TVR-Rerank ได้ไหม: เทียบตัวต่อตัวบน 22 ชุดของ Group 3 — ล็อกก่อนรัน

ทำไม: นำร่อง [G7 autogate_fast] ได้ผลดีบน 6 ชุดโดยไม่ใช้ Cross-Encoder แต่ใช้คำถามคนละชุดกับ Group 3 จึงยังบอกไม่ได้ว่าแทน
  TVR-Rerank ได้หรือไม่ (ตัวเลขข้ามการทดลอง: football / insurance พอกันหรือดีกว่า แต่ covid-qa ต่ำกว่าราว 21 จุด)
ข้อมูล / คำถาม / chunk / BM25 / RRF / TVR ด่านแรก = ของ [G3 std_pipeline_prep] ทุกอย่าง (stdpipe_<tag>.pkl และ <tag>.pt, 22 ชุด, ≤ ~600 คำถาม/ชุด)
TVR-Gate รอบสอง = สูตรของ [G7 autogate_fast] ไม่เปลี่ยนและไม่ปรับค่าใหม่:
  margin(q) = ค่าเฉลี่ยของ z_HL − z_naive ใน top-10 ของ TVR; margin > 0 → ใช้ token ของ N2 (หัว 128 + chunk ± 32) ไม่งั้น token ของ chunk เปล่า
  คะแนน token: ทุก token ของคำถามเก็บ 64 คู่ที่คล้ายสุดในผู้สมัคร, หักพื้น, เอาค่าสูงสุดต่อ chunk แล้วเฉลี่ย (n2_beyondfinal)
  รวมกับคะแนนด่านแรก: เส้นทาง N2 = 0.5·z(ด่านแรก) + 0.5·z(token N2), เส้นทาง naive = max(z(ด่านแรก), z(token naive))
  K = 50 ผู้สมัคร, jina-embeddings-v3, token แบบ FP16 (นำร่องวัด SQ4 − FP16 ต่างไม่เกิน 0.05 จุดทุกชุด)

---- ล็อกก่อนรัน (commit ก่อนรัน run) ----
แบบที่วัด (nDCG@10 ×100, ทุกแบบใช้คำถามชุดเดียวกัน):
  STD            = BM25 + dense เปล่า → RRF → top-50 → Cross-Encoder อ่าน chunk            (ค่าเดิมของ rerank_confirm, bge และ gte)
  TVR-Rerank     = BM25 + TVR → RRF → top-50 → zsum(chunk, N2) ของ Cross-Encoder           (ค่าเดิมของ rerank_confirm, bge และ gte)
  TVR            = TVR dense อย่างเดียว (อ้างอิง)
  TVR-Gate       = TVR top-50 → รอบสองแบบ gate                         ← ไม่มี BM25 ไม่มี Cross-Encoder (embedding model ตัวเดียว)
  TVR-Gate+BM25  = BM25 + TVR → RRF → top-50 (ผู้สมัครชุดเดียวกับ TVR-Rerank) → รอบสองแบบ gate   ← ไม่มี Cross-Encoder
สมมติฐาน (เทียบกับ reranker bge ซึ่งเป็น TVR-Rerank ที่ดีที่สุดใน Group 3; δ = 1.0 จุด nDCG@10):
  H1 (หลัก)  TVR-Gate+BM25 ไม่ด้อยกว่า TVR-Rerank: ขอบล่าง 95% CI ของส่วนต่างเฉลี่ย 22 ชุด > −δ
  H2         TVR-Gate+BM25 ดีกว่า STD: ส่วนต่างเฉลี่ย > 0 และชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ
  H3         TVR-Gate (ไม่มี BM25) ไม่ด้อยกว่า TVR-Rerank: ขอบล่าง 95% CI > −δ
  CI ของค่าเฉลี่ย 22 ชุด: bootstrap 1,000 รอบ (seed 0) สุ่มคำถามใหม่ภายในทุกชุดแล้วเฉลี่ยค่าเฉลี่ยรายชุด;
  CI รายชุด: paired bootstrap 1,000 รอบ; "ดีขึ้น / แย่ลงมีนัยสำคัญ" = ขอบล่าง > 0 / ขอบบน < 0
ผลตัดสิน (เรียงตามลำดับ):
  H3 ผ่าน           → "แทน TVR-Rerank ได้ด้วย embedding model ตัวเดียว"
  H1 ผ่าน           → "แทน TVR-Rerank ได้เมื่อมี BM25 (ตัด Cross-Encoder ออกได้)"
  H2 ผ่าน           → "ไม่ใช้ Cross-Encoder ก็ดีกว่า pipeline มาตรฐาน แต่ยังไม่เท่า TVR-Rerank"
  ไม่ผ่านเลย        → "ยังแทน TVR-Rerank ไม่ได้"
รองลงมา (รายงาน ไม่ใช้ตัดสิน): เทียบกับ reranker gte, TVR-Gate − TVR (รอบสองช่วยไหม), TVR-Gate+BM25 − TVR-Gate (BM25 ช่วยไหม),
  แยกตามกลุ่ม A / B / C / D / X, ชุดที่แย่ที่สุด, สัดส่วนคำถามที่ gate ส่งไป N2, เวลารอบสองต่อคำถาม (token อยู่บน GPU แล้ว ไม่ใช่ latency จริง)
ข้อจำกัดที่รู้ก่อนรัน: 22 ชุดเป็นชุดที่ใช้พัฒนา TVR-Rerank; กฎ gate พัฒนาบน 6 ชุดที่ซ้ำกับ 22 ชุดนี้ 4 ชุด (football, insurance,
  covid-qa, NitiBench); ใช้ FP16 ไม่ใช่ SQ4 (ประหยัดหน่วยความจำไม่ได้ทดสอบที่นี่); jina-v3 เป็น CC BY-NC; ไม่ได้วัด latency จริง
ตรวจความถูกต้อง: STD และ TVR-Rerank ที่คำนวณด้วยโค้ดนี้ต้องตรงกับ rerank_confirm.json; TVR ด่านแรกที่คำนวณใหม่ต้องได้รายการ
  top-100 เดียวกับ stdpipe_<tag>.pkl
-------------------------------------------------

ใช้:
  python benchmarks/run_experiments.py script gate_vs_rerank cands   (env hf, CPU: รายการ RRF(BM25, TVR) → emb_cache/gate22_cand_<tag>.pkl)
  python benchmarks/run_experiments.py script gate_vs_rerank run     (env jina, GPU: token + gate → emb_cache/gate22_<tag>.pkl)
  python benchmarks/run_experiments.py script gate_vs_rerank eval    (env hf, CPU: → results/gate_vs_rerank.json)
"""
from __future__ import annotations

import json
import pickle
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import RESULTS_DIR  # noqa: E402
from benchmarks.g3_std_pipeline import confirm_lib as cl  # noqa: E402

RES, CACHE = RESULTS_DIR, RESULTS_DIR / "emb_cache"
K = cl.RERANK_N          # ผู้สมัครรอบสอง (50)
TOPK_TOK = 64            # = n2_beyondfinal.TOPK
DELTA = 1.0              # ขอบไม่ด้อยกว่า (จุด nDCG@10)
BLOCK_Q, TOK_BUDGET = 32, 2_000_000   # คำถามต่อรอบ encode / token สูงสุดที่เก็บไว้ต่อชุด (ต่อมุมมอง)
OLD_RR = {"bge": ["stdpipe_rr_", "dabl_rr_"], "gte": ["stdpipe_rrgte_", "dcgte_rr_"]}
BASE = {"STD": ("j_naive", "one", ("c",)), "TVR-Rerank": ("j_z", "sum", ("c", "n2")), "TVR": ("j_z_dense", "none", ())}
GATE = {"TVR-Gate": "dense", "TVR-Gate+BM25": "bm25"}
H_PAIRS = {"H1": ("TVR-Gate+BM25", "TVR-Rerank|bge"), "H2": ("TVR-Gate+BM25", "STD|bge"), "H3": ("TVR-Gate", "TVR-Rerank|bge")}
SECONDARY = [("TVR-Gate+BM25", "TVR-Rerank|gte"), ("TVR-Gate", "TVR-Rerank|gte"), ("TVR-Gate+BM25", "STD|gte"),
             ("TVR-Gate", "TVR"), ("TVR-Gate+BM25", "TVR-Gate"), ("TVR-Rerank|bge", "STD|bge")]


def tasks():
    fs = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    for f in fs:
        if not f.stem.startswith("stdpipe_rr"):
            yield f.stem[len("stdpipe_"):], pickle.loads(f.read_bytes())


def cands():
    from benchmarks.g3_std_pipeline.dense_ablation import candidates
    for tag, obj in tasks():
        f = CACHE / f"gate22_cand_{tag}.pkl"
        if not f.exists():
            H = candidates(obj, {"j_z": obj["dense"]["z"][0]})["j_z"]
            f.write_bytes(pickle.dumps([[int(c) for c in lst[:100]] for lst in H]))
            print(f"  {obj['grp']}|{obj['name']:30s} {len(H)} คำถาม", flush=True)


# ---------------------------------------------------------------- run (env jina, GPU)
def encode_n2_subset(torch, F, tok, mod, seqs, spans, ids, dev):
    """token ของ chunk ในลำดับ N2 เฉพาะ chunk ที่ขอ — คำนวณแบบเดียวกับ n2_beyondfinal.encode_jina3_n2_with_tokens"""
    tid, pad, out = mod._adaptation_map["retrieval.passage"], tok.pad_token_id, {}

    def run_batch(b):
        L = max(len(seqs[i]) for i in b)
        inp = torch.full((len(b), L), pad, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, i in enumerate(b):
            inp[r, :len(seqs[i])] = torch.tensor(seqs[i], dtype=torch.long)
            mask[r, :len(seqs[i])] = 1
        inp, mask = inp.to(dev), mask.to(dev)
        am = torch.full((len(b),), tid, dtype=torch.int32, device=dev)
        with torch.no_grad():
            h = mod(input_ids=inp, attention_mask=mask, adapter_mask=am)[0].float()
        for r, i in enumerate(b):
            ps, pe = spans[i]
            seg = h[r, :mask[r].sum()].mean(0, keepdim=True) if pe <= ps else h[r, ps:pe]
            out[i] = F.normalize(seg, dim=-1).half().cpu()

    batch, mx = [], 0
    for i in sorted(ids, key=lambda i: -len(seqs[i])):
        m = max(mx, len(seqs[i]))
        if batch and (m * (len(batch) + 1) > 16384 or m * m * (len(batch) + 1) > 8192 * 8192):
            run_batch(batch)
            batch, mx = [i], len(seqs[i])
        else:
            batch.append(i)
            mx = m
    if batch:
        run_batch(batch)
    return out


def tok_scores(torch, hq, Hs, dev):
    """คะแนน token ของผู้สมัครแต่ละตัว (สูตรเดียวกับ autogate_fast.rerank_sparse_scores)"""
    cand = torch.cat(Hs).to(dev, dtype=torch.float16)
    l_map = torch.repeat_interleave(torch.arange(len(Hs), device=dev), torch.tensor([h.shape[0] for h in Hs], device=dev))
    bv, bi = (hq @ cand.T).topk(min(TOPK_TOK, cand.shape[0]), dim=1)
    floors = bv.min(dim=1).values.float().clamp(min=0.0)
    excess = (bv.float() - floors.unsqueeze(1)).clamp(min=0.0)
    buf = torch.zeros((hq.shape[0], len(Hs)), device=dev, dtype=torch.float32)
    buf.scatter_reduce_(1, l_map[bi], excess, reduce="amax", include_self=True)
    return (float(floors.mean().item()) + buf.sum(dim=0) / float(hq.shape[0])).cpu().numpy()


def zs(x):
    return (x - x.mean()) / max(float(x.std()), 1e-6)


def run():
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    from benchmarks.g2_hl_pool_tvr import fusion_route as fr
    from benchmarks.g2_hl_pool_tvr import threeway as tw
    from benchmarks.g3_std_pipeline import std_pipeline_prep as spp
    from benchmarks.g7_sota_gate import n2_beyondfinal as n2bf
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True)
    mod = AutoModel.from_pretrained(n2bf.JINA3_ID, trust_remote_code=True, local_files_only=True).to(dev).eval()
    T0 = time.time()
    for grp, name, tag, lang, texts, csp, labels, gold, qtexts in spp.tasks():
        out_f = CACHE / f"gate22_{tag}.pkl"
        if out_f.exists():
            continue
        t0 = time.time()
        obj = pickle.loads((CACHE / f"stdpipe_{tag}.pkl").read_bytes())
        docs = [[t[a:b] for a, b in sp] for t, sp in zip(texts, csp)]
        chunks = [c for d in docs for c in d]
        assert chunks == obj["chunks"] and [qtexts[i] for i in obj["qids"]] == obj["qtexts"], tag
        bm = pickle.loads((CACHE / f"gate22_cand_{tag}.pkl").read_bytes())
        dense = obj["dense"]["z"][0]
        nq, M = len(obj["qtexts"]), len(chunks)
        kk = min(K, M)

        # ด่านแรก: TVR แบบเดียวกับ std_pipeline_prep (บล็อกละ 250 คำถาม) + z ของแต่ละมุมมองสำหรับ gate และคะแนนผู้สมัคร
        d = torch.load(CACHE / f"{tag}.pt")
        Q, En, E2 = d["Q"][obj["qids"]].to(dev), d["En"].to(dev), d["E2"].to(dev)
        same, route, s1 = 0, np.zeros(nq, bool), {g: [] for g in GATE}
        for b in range(0, nq, 250):
            Sn, S2 = Q[b:b + 250] @ En.T, Q[b:b + 250] @ E2.T
            Sz, zn, z2 = tw.zmax_k([Sn, S2]), fr.zsamp(Sn), fr.zsamp(S2)
            top = Sz.topk(min(cl.TOPN, M), dim=1).indices.cpu().numpy()
            zmx = torch.maximum(zn, z2).float().cpu().numpy()
            dz = (z2 - zn).float().cpu().numpy()
            for r in range(top.shape[0]):
                qi = b + r
                same += int(list(top[r]) == [int(c) for c in dense[qi]])
                route[qi] = dz[r, [int(c) for c in dense[qi][:10]]].mean() > 0
                s1["TVR-Gate"].append(zmx[r, [int(c) for c in dense[qi][:kk]]])
                s1["TVR-Gate+BM25"].append(zmx[r, bm[qi][:kk]])
            del Sn, S2, Sz, zn, z2
        del Q, En, E2, d
        torch.cuda.empty_cache()
        lists = {"TVR-Gate": [[int(c) for c in x] for x in dense], "TVR-Gate+BM25": bm}

        # รอบสอง: token ของคำถาม, ของ chunk เปล่า และของ chunk ในลำดับ N2 (encode เฉพาะผู้สมัคร ทีละ BLOCK_Q คำถาม)
        Hq = n2bf.encode_jina3_with_tokens(tok, mod, obj["qtexts"], task="query", max_length=512)[1]
        seqs, spans = n2bf.build_n2_sequences(tok, docs)
        cache_n, cache_2, ntok = {}, {}, 0
        rank = {g: [None] * nq for g in GATE}
        t_s2 = []
        for b in range(0, nq, BLOCK_Q):
            qs = range(b, min(nq, b + BLOCK_Q))
            need = sorted({c for qi in qs for g in GATE for c in lists[g][qi][:kk]} - set(cache_n))
            if ntok > TOK_BUDGET:
                cache_n, cache_2, ntok = {}, {}, 0
                need = sorted({c for qi in qs for g in GATE for c in lists[g][qi][:kk]})
            if need:
                Hn = n2bf.encode_jina3_with_tokens(tok, mod, [chunks[c] for c in need], task="passage", max_length=1024)[1]
                cache_n.update(zip(need, Hn))
                cache_2.update(encode_n2_subset(torch, F, tok, mod, seqs, spans, need, dev))
                ntok += sum(h.shape[0] for h in Hn)
            for qi in qs:
                hq = Hq[qi].to(dev, dtype=torch.float16)
                for gi, g in enumerate(GATE):
                    cand = lists[g][qi][:kk]
                    if gi == 0:
                        torch.cuda.synchronize(); ts = time.perf_counter()
                    a = zs(np.asarray(s1[g][qi], np.float64))
                    if route[qi]:
                        sc = 0.5 * a + 0.5 * zs(tok_scores(torch, hq, [cache_2[c] for c in cand], dev).astype(np.float64))
                    else:
                        sc = np.maximum(a, zs(tok_scores(torch, hq, [cache_n[c] for c in cand], dev).astype(np.float64)))
                    if gi == 0:
                        torch.cuda.synchronize(); t_s2.append(1000 * (time.perf_counter() - ts))
                    rank[g][qi] = [cand[j] for j in np.argsort(-sc, kind="stable")] + lists[g][qi][kk:kk + 10]
        out_f.write_bytes(pickle.dumps({"rank": rank, "route_n2": route.tolist(), "dense_match": same / nq,
                                        "stage2_ms_median": float(np.median(t_s2))}))
        del cache_n, cache_2, Hq, seqs, spans
        torch.cuda.empty_cache()
        print(f"  [{grp}] {name:30s} {M:7d} chunk {nq:4d} คำถาม | N2 {100 * route.mean():5.1f}% | ด่านแรกตรง {100 * same / nq:5.1f}%"
              f" | รอบสอง {np.median(t_s2):.1f} ms [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)


# ---------------------------------------------------------------- eval (env hf, CPU)
def macro_ci(ds, rng, n=1000):
    """CI ของค่าเฉลี่ยรายชุด: สุ่มคำถามใหม่ภายในทุกชุด n รอบ แล้วเฉลี่ยข้ามชุด"""
    return np.mean([cl.boot(d, rng, n) for d in ds], axis=0)


def evaluate():
    from benchmarks.g3_std_pipeline.dense_ablation import candidates
    from benchmarks.g3_std_pipeline.std_pipeline import MET, metrics
    rng = np.random.default_rng(0)
    R, per = {"per_set": {}, "summary": {}}, {}
    for tag, obj in tasks():
        key = f"{obj['grp']}|{obj['name']}"
        G = pickle.loads((CACHE / f"gate22_{tag}.pkl").read_bytes())
        H = candidates(obj, {"j_naive": obj["dense"]["naive"][0], "j_z": obj["dense"]["z"][0]})
        H["j_z_dense"] = [[int(c) for c in x] for x in obj["dense"]["z"][0]]
        assert [[int(c) for c in h[:K]] for h in H["j_z"]] == [x[:K] for x in pickle.loads((CACHE / f"gate22_cand_{tag}.pkl").read_bytes())], tag
        P = per[key] = {}
        for rname in ("bge", "gte"):
            rr = {}
            for pre in OLD_RR[rname]:
                rr |= cl.load(CACHE / f"{pre}{tag}.pkl", {})
            for c in ("STD", "TVR-Rerank"):
                P[f"{c}|{rname}"] = cl.run_config(obj, H, rr, *BASE[c])
        P["TVR"] = cl.run_config(obj, H, {}, *BASE["TVR"])
        for g in GATE:
            rows = [metrics(r, obj["labels"], obj["gold"][qi]) for qi, r in enumerate(G["rank"][g])]
            P[g] = {m: np.array([x[m] for x in rows]) for m in MET}
        row = R["per_set"][key] = {"n_q": len(obj["qtexts"]), "n_chunks": len(obj["chunks"]),
                                   "route_n2_pct": round(100 * float(np.mean(G["route_n2"])), 1),
                                   "dense_match_pct": round(100 * G["dense_match"], 1), "stage2_ms_median": round(G["stage2_ms_median"], 2),
                                   "nDCG@10": {c: round(100 * float(v["nDCG@10"].mean()), 2) for c, v in P.items()},
                                   "MRR@10": {c: round(100 * float(v["MRR@10"].mean()), 2) for c, v in P.items()}}
        for a, b in list(H_PAIRS.values()) + SECONDARY:
            dd = P[a]["nDCG@10"] - P[b]["nDCG@10"]
            lo, hi = np.percentile(cl.boot(dd, rng), [2.5, 97.5])
            row[f"{a} − {b}"] = [round(100 * float(dd.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]
        print(f"  {key:34s} STD {row['nDCG@10']['STD|bge']:5.1f} | TVR-Rerank {row['nDCG@10']['TVR-Rerank|bge']:5.1f}"
              f" | Gate {row['nDCG@10']['TVR-Gate']:5.1f} | Gate+BM25 {row['nDCG@10']['TVR-Gate+BM25']:5.1f} | N2 {row['route_n2_pct']:5.1f}%", flush=True)

    keys = list(R["per_set"])
    S = R["summary"]
    S["level"] = {c: round(float(np.mean([R["per_set"][k]["nDCG@10"][c] for k in keys])), 2) for c in per[keys[0]]}
    S["by_group"] = {g: {c: round(float(np.mean([R["per_set"][k]["nDCG@10"][c] for k in keys if k.startswith(g + "|")])), 2)
                         for c in per[keys[0]]} for g in sorted({k.split("|")[0] for k in keys})}
    for a, b in list(H_PAIRS.values()) + SECONDARY:
        d = [R["per_set"][k][f"{a} − {b}"] for k in keys]
        lo, hi = np.percentile(macro_ci([per[k][a]["nDCG@10"] - per[k][b]["nDCG@10"] for k in keys], rng), [2.5, 97.5])
        worst = int(np.argmin([x[0] for x in d]))
        S[f"{a} − {b}"] = {"mean": round(float(np.mean([x[0] for x in d])), 2), "ci": [round(100 * float(lo), 2), round(100 * float(hi), 2)],
                           "sig_up": int(sum(x[1] > 0 for x in d)), "sig_down": int(sum(x[2] < 0 for x in d)),
                           "worst": d[worst][0], "worst_set": keys[worst]}
    h = {n: S[f"{a} − {b}"] for n, (a, b) in H_PAIRS.items()}
    S["H1"] = bool(h["H1"]["ci"][0] > -DELTA)
    S["H2"] = bool(h["H2"]["mean"] > 0 and h["H2"]["sig_up"] > h["H2"]["sig_down"])
    S["H3"] = bool(h["H3"]["ci"][0] > -DELTA)
    R["verdict"] = ("แทน TVR-Rerank ได้ด้วย embedding model ตัวเดียว" if S["H3"] else
                    "แทน TVR-Rerank ได้เมื่อมี BM25 (ตัด Cross-Encoder ออกได้)" if S["H1"] else
                    "ไม่ใช้ Cross-Encoder ก็ดีกว่า pipeline มาตรฐาน แต่ยังไม่เท่า TVR-Rerank" if S["H2"] else
                    "ยังแทน TVR-Rerank ไม่ได้")
    R["delta"] = DELTA

    old = json.loads((RES / "rerank_confirm.json").read_text(encoding="utf-8"))["per_set"]
    known = {"STD": "STD", "TVR-Rerank": "STD+ours+zsumN2"}
    diffs = [abs(R["per_set"][k]["nDCG@10"][f"{c}|{r}"] - old[k][r][o]["nDCG@10"]) for k in keys for r in ("bge", "gte") for c, o in known.items()]
    R["check"] = {"rerank_confirm": {"n": len(diffs), "max_abs": round(max(diffs), 4)},
                  "dense_match_min_pct": min(R["per_set"][k]["dense_match_pct"] for k in keys)}
    (RES / "gate_vs_rerank.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\n== ค่าเฉลี่ย {len(keys)} ชุด (nDCG@10)")
    for c, v in S["level"].items():
        print(f"  {c:16s} {v:6.2f}")
    for a, b in list(H_PAIRS.values()) + SECONDARY:
        x = S[f"{a} − {b}"]
        print(f"  {a} − {b}: เฉลี่ย {x['mean']:+.2f} (95% CI {x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}) | ดีขึ้น {x['sig_up']} / แย่ลง {x['sig_down']}"
              f" | แย่สุด {x['worst']:+.1f} ({x['worst_set']})")
    print(f"  H1 {'ผ่าน' if S['H1'] else 'ไม่ผ่าน'}, H2 {'ผ่าน' if S['H2'] else 'ไม่ผ่าน'}, H3 {'ผ่าน' if S['H3'] else 'ไม่ผ่าน'} (δ = {DELTA})")
    print(f"\nผลตัดสิน: {R['verdict']} | ตรวจ: {R['check']}")


if __name__ == "__main__":
    {"cands": cands, "run": run, "eval": evaluate}[sys.argv[1]]()
