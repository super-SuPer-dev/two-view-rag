"""[ปิดช่องโหว่ 2026-12] pipeline ที่ใช้เชิงพาณิชย์ได้ทั้งหมด: เปลี่ยน dense จาก jina-v3 (CC BY-NC 4.0) เป็น bge-m3 (MIT) — ล็อกก่อนรัน

ทำไม: ผลหลักของ Group 3 ใช้ dense jina-v3 ซึ่งห้ามใช้เชิงพาณิชย์ ส่วน reranker ทั้งสองตัว (bge-reranker-v2-m3, gte-multilingual-reranker-base)
  เป็น Apache-2.0 อยู่แล้ว ถ้าวิธีของเรายังได้ผลเมื่อ dense เป็น bge-m3 แปลว่าใช้ทั้ง pipeline ในงานเชิงพาณิชย์ได้
ข้อมูล / คำถาม / ข้อความ c, n2 / BM25 / RRF / reranker = ของ [G3 std_pipeline รอบ 1–2] ทุกอย่าง (stdpipe_<tag>.pkl, 22 ชุด); เปลี่ยนแค่ dense
  (ข้อความ n2 ของ reranker ยังตัดด้วย tokenizer ของ jina-v3 เหมือนเดิม เพื่อให้เทียบกับผลเดิมได้ตรงตัว — เป็นแค่การนับ token ไม่ใช้โมเดล jina)

bge-m3 pool ด้วย [CLS] ไม่ใช่ค่าเฉลี่ย (ดู [G1 chunking_bench]) จึงกำหนดมุมมองก่อนรันดังนี้:
  m3_naive  = [CLS] ของ chunk เดี่ยว (วิธีใช้ bge-m3 ตามปกติ = dense ของ STD)
  m3_hlcls  = [CLS] ของลำดับ HL-Pool (หัวเอกสาร 128 token + chunk ± 32 token, ลำดับเดียวกับไลบรารี)   ← มุมมองที่สองแบบหลัก
  m3_hlmean = ค่าเฉลี่ยของ token ของ chunk ในลำดับเดียวกัน (แบบที่ไลบรารีทำกับโมเดล mean-pooling)     ← สำรวจ
  query     = [CLS] (bge-m3 ไม่ใช้ instruction)
  รายการ dense: m3_naive, m3_z = z(m3_naive, m3_hlcls), m3_zmean = z(m3_naive, m3_hlmean)

---- ล็อกก่อนรัน (commit ก่อนรัน encode) ----
แบบที่วัด (ทำครบกับ reranker ทั้งสองตัว):
  STD            = BM25 + m3_naive → RRF → top-50 → rerank c             ← pipeline มาตรฐานที่ใช้เชิงพาณิชย์ได้
  STD+zsumN2     = BM25 + m3_naive → RRF → top-50 → zsum(c, n2)          ← เปลี่ยนแค่ reranker
  TVR-Rerank     = BM25 + m3_z     → RRF → top-50 → zsum(c, n2)          ← แบบหลักของงาน
  รอง: TVR-Rerank(HL-mean) = m3_zmean แทน m3_z; STD+ours = m3_z → rerank c; jina:STD / jina:TVR-Rerank = ค่าเดิม (วางคู่)
ตัวชี้วัด nDCG@10 (×100), 22 ชุด, paired bootstrap 95% CI ต่อชุด (1,000 รอบ seed 0), ส่วนต่างเฉลี่ย = เฉลี่ยของค่าเฉลี่ยต่อชุด
  "ดีขึ้นมีนัยสำคัญ" = ขอบล่าง CI > 0, "แย่ลงมีนัยสำคัญ" = ขอบบน CI < 0
สมมติฐาน (ตัดสินแยกต่อ reranker):
  H1 (หลัก)  TVR-Rerank − STD > 0 โดยเฉลี่ย และชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ
  H2         STD+zsumN2 − STD > 0 โดยเฉลี่ย และชุดที่ดีขึ้นมีนัยสำคัญ > ชุดที่แย่ลงมีนัยสำคัญ
ผลตัดสิน: H1 ผ่านทั้ง bge และ gte = "ยืนยัน: ทั้ง pipeline ใช้เชิงพาณิชย์ได้"; ผ่านตัวเดียว = "ยืนยันบางส่วน"; ไม่ผ่านเลย = "ไม่ยืนยัน"
รองลงมา (รายงาน ไม่ใช้ตัดสิน): TVR-Rerank − STD+zsumN2 (dense มุมมองที่สองยังช่วยไหมเมื่อเป็น [CLS]), HL-mean − HL-CLS,
  ระดับ STD ของ bge-m3 เทียบ jina-v3, ตัววัดอื่น (MRR@10, Hit@1, Recall@5), ผู้สมัครครบ (gold ใน top-50)
ข้อจำกัดที่รู้ก่อนรัน: 22 ชุดเดิม (zsum(c, n2) เลือกมาบนชุดเหล่านี้ด้วย jina-v3) — ยืนยันข้าม dense model ไม่ใช่ข้ามข้อมูล
  (ข้อมูลใหม่อยู่ใน [G3 fresh_data]); HL-CLS เป็นการดัดแปลงสำหรับโมเดล [CLS] ซึ่งไม่เคยทดสอบมาก่อน
ตรวจความถูกต้อง: ค่า jina:STD / jina:TVR-Rerank ที่คำนวณด้วยโค้ดนี้ต้องตรงกับ rerank_confirm.json
-------------------------------------------------

ใช้:
  python benchmarks/run_experiments.py script dense_bgem3 encode   (env jina, GPU: → emb_cache/bgem3_<tag>.pkl)
  python benchmarks/run_experiments.py script dense_bgem3 score    (env hf, GPU: คู่ที่ขาด → emb_cache/bgem3_rr_<tag>.pkl, bgem3_rrgte_<tag>.pkl)
  python benchmarks/run_experiments.py script dense_bgem3 eval     (env hf, CPU: → results/dense_bgem3.json)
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
OLD_RR = {"bge": ["stdpipe_rr_", "dabl_rr_"], "gte": ["stdpipe_rrgte_", "dcgte_rr_"]}  # คะแนนเดิมที่ใช้ซ้ำได้ (key เดียวกัน)
NEW_RR = {"bge": "bgem3_rr_", "gte": "bgem3_rrgte_"}
CFG = {"STD": ("m3_naive", "one", ("c",)), "STD+zsumN2": ("m3_naive", "sum", ("c", "n2")),
       "TVR-Rerank": ("m3_z", "sum", ("c", "n2")), "TVR-Rerank(HL-mean)": ("m3_zmean", "sum", ("c", "n2")),
       "STD+ours": ("m3_z", "one", ("c",)),
       "jina:STD": ("j_naive", "one", ("c",)), "jina:TVR-Rerank": ("j_z", "sum", ("c", "n2"))}
PAIRS = [("TVR-Rerank", "STD"), ("STD+zsumN2", "STD"),                                   # H1, H2
         ("TVR-Rerank", "STD+zsumN2"), ("TVR-Rerank(HL-mean)", "TVR-Rerank"), ("STD+ours", "STD"),
         ("STD", "jina:STD"), ("TVR-Rerank", "jina:TVR-Rerank"), ("jina:TVR-Rerank", "jina:STD")]
PLAN = [("m3_naive", ("c", "n2")), ("m3_z", ("c", "n2")), ("m3_zmean", ("c", "n2"))]


def tasks():
    fs = sorted(CACHE.glob("stdpipe_*.pkl"), key=lambda p: p.stat().st_size)
    for f in fs:
        if not f.stem.startswith("stdpipe_rr"):
            yield f.stem[len("stdpipe_"):], pickle.loads(f.read_bytes())


def encode():
    from benchmarks.g3_std_pipeline import std_pipeline_prep as spp
    enc = cl.M3Encoder()
    print(f"bge-m3 revision {enc.revision}", flush=True)
    T0 = time.time()
    for grp, name, tag, lang, texts, csp, labels, gold, qtexts in spp.tasks():
        out_f = CACHE / f"bgem3_{tag}.pkl"
        if out_f.exists():
            continue
        t0 = time.time()
        obj = pickle.loads((CACHE / f"stdpipe_{tag}.pkl").read_bytes())
        chunks = [t[a:b] for t, sp in zip(texts, csp) for a, b in sp]
        assert chunks == obj["chunks"] and [qtexts[i] for i in obj["qids"]] == obj["qtexts"], tag
        Q = enc.encode_texts(obj["qtexts"], max_length=512)
        En = enc.encode_texts(chunks)
        Ehc, Ehm = enc.encode_hl(texts, csp)
        lists = cl.dense_lists(Q, {"n": En, "hc": Ehc, "hm": Ehm}, {"m3_naive": ["n"], "m3_z": ["n", "hc"], "m3_zmean": ["n", "hm"]})
        out_f.write_bytes(pickle.dumps({"revision": enc.revision, "dense": lists}))
        print(f"  [{grp}] {name:30s} {len(chunks):7d} chunk {len(Q):4d} คำถาม [{time.time() - t0:.0f}s, รวม {time.time() - T0:.0f}s]", flush=True)


def lists_of(tag, obj):
    d = pickle.loads((CACHE / f"bgem3_{tag}.pkl").read_bytes())["dense"]
    from benchmarks.g3_std_pipeline.dense_ablation import candidates
    return candidates(obj, {"j_naive": obj["dense"]["naive"][0], "j_z": obj["dense"]["z"][0]} | {k: v[0] for k, v in d.items()})


def rr_cache(rname, tag):
    out = {}
    for pre in OLD_RR[rname] + [NEW_RR[rname]]:
        out |= cl.load(CACHE / f"{pre}{tag}.pkl", {})
    return out


def score():
    for rname in ("bge", "gte"):
        m = cl.load_reranker(rname)
        T0 = time.time()
        for tag, obj in tasks():
            H = lists_of(tag, obj)
            have = {}
            for pre in OLD_RR[rname]:
                have |= cl.load(CACHE / f"{pre}{tag}.pkl", {})
            cl.score_missing(m, obj, cl.needed(obj, H, PLAN), have, CACHE / f"{NEW_RR[rname]}{tag}.pkl", f"{rname} {obj['grp']}|{obj['name']}")
        print(f"{rname} เสร็จ [{time.time() - T0:.0f}s]", flush=True)
        del m


def evaluate():
    rng = np.random.default_rng(0)
    R = {"per_set": {}, "summary": {}}
    per = {}  # per[rr][ชุด][config] = {ตัววัด: array}
    for tag, obj in tasks():
        key = f"{obj['grp']}|{obj['name']}"
        H = lists_of(tag, obj)
        row = R["per_set"][key] = {"n_q": len(obj["qtexts"]), "n_chunks": len(obj["chunks"]),
                                   "cand@50": {b: round(100 * cl.cand_recall(obj, H, b), 2) for b in ("j_naive", "j_z", "m3_naive", "m3_z", "m3_zmean")}}
        for rname in ("bge", "gte"):
            rr = rr_cache(rname, tag)
            P = per.setdefault(rname, {})[key] = {c: cl.run_config(obj, H, rr, *spec) for c, spec in CFG.items()}
            r = row[rname] = {c: {m: round(100 * float(v.mean()), 2) for m, v in P[c].items()} for c in CFG}
            for a, b in PAIRS:
                d = P[a]["nDCG@10"] - P[b]["nDCG@10"]
                lo, hi = np.percentile(cl.boot(d, rng), [2.5, 97.5])
                r[f"{a} − {b}"] = [round(100 * float(d.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]
        print(f"  {key:34s} " + " | ".join(f"{rn} STD {row[rn]['STD']['nDCG@10']:5.1f} TVR {row[rn]['TVR-Rerank']['nDCG@10']:5.1f}"
                                           f" jina {row[rn]['jina:TVR-Rerank']['nDCG@10']:5.1f}" for rn in ("bge", "gte")), flush=True)
    keys = list(R["per_set"])
    for rname in ("bge", "gte"):
        s = R["summary"][rname] = {"level": {c: round(float(np.mean([R["per_set"][k][rname][c]["nDCG@10"] for k in keys])), 2) for c in CFG}}
        for a, b in PAIRS:
            d = [R["per_set"][k][rname][f"{a} − {b}"] for k in keys]
            worst = int(np.argmin([x[0] for x in d]))
            s[f"{a} − {b}"] = {"mean": round(float(np.mean([x[0] for x in d])), 2), "sig_up": int(sum(x[1] > 0 for x in d)),
                               "sig_down": int(sum(x[2] < 0 for x in d)), "worst": d[worst][0], "worst_set": keys[worst]}
        ok = [s[f"{a} − {b}"]["mean"] > 0 and s[f"{a} − {b}"]["sig_up"] > s[f"{a} − {b}"]["sig_down"] for a, b in PAIRS[:2]]
        s["H1"], s["H2"] = bool(ok[0]), bool(ok[1])
    n_ok = sum(R["summary"][r]["H1"] for r in ("bge", "gte"))
    R["verdict"] = {2: "ยืนยัน: ทั้ง pipeline ใช้เชิงพาณิชย์ได้", 1: "ยืนยันบางส่วน", 0: "ไม่ยืนยัน"}[n_ok]

    old = json.loads((RES / "rerank_confirm.json").read_text(encoding="utf-8"))["per_set"]
    known = {"jina:STD": "STD", "jina:TVR-Rerank": "STD+ours+zsumN2"}
    diffs = [abs(R["per_set"][k][r][c]["nDCG@10"] - old[k][r][o]["nDCG@10"]) for k in keys for r in ("bge", "gte") for c, o in known.items()]
    R["check"] = {"rerank_confirm": {"n": len(diffs), "max_abs": round(max(diffs), 4)}}
    R["bge_m3_revision"] = cl.load(CACHE / f"bgem3_{next(tasks())[0]}.pkl", {}).get("revision")

    (RES / "dense_bgem3.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
    for rname in ("bge", "gte"):
        s = R["summary"][rname]
        print(f"\n== reranker {rname}: ค่าเฉลี่ย {len(keys)} ชุด (nDCG@10)")
        for c in CFG:
            print(f"  {c:22s} {s['level'][c]:6.2f}")
        for a, b in PAIRS:
            x = s[f"{a} − {b}"]
            print(f"  {a} − {b}: เฉลี่ย {x['mean']:+.2f} | ดีขึ้นมีนัยสำคัญ {x['sig_up']} / แย่ลง {x['sig_down']} | แย่สุด {x['worst']:+.1f} ({x['worst_set']})")
        print(f"  H1 {'ผ่าน' if s['H1'] else 'ไม่ผ่าน'}, H2 {'ผ่าน' if s['H2'] else 'ไม่ผ่าน'}")
    print(f"\nผลตัดสิน: {R['verdict']} | ตรวจกับ rerank_confirm.json: {R['check']}")


if __name__ == "__main__":
    {"encode": encode, "score": score, "eval": evaluate}[sys.argv[1]]()
