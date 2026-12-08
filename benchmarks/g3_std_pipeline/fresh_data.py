"""[ปิดช่องโหว่ 2026-12] ทดสอบบนข้อมูลใหม่ที่ไม่เคยใช้เลือกค่าใดๆ — ล็อกก่อนรัน (ไม่ปรับอะไรหลังเห็นผล)

ทำไม: ทุกค่าของวิธี (หัว 128, ±32, z-max, zsum(c, n2)) เลือก / ยืนยันบน 22 ชุดเดิม จึงยังไม่รู้ว่าได้ผลกับข้อมูลที่ไม่เคยเห็นไหม
ชุดข้อมูล (ทั้งสองไม่เคยใช้ในงานนี้; ตรึง revision):
  thai-gazette  VISAI-AI/thai-gazette-evidence-retrieval @87e695ee (CC-BY-4.0, ไทย): ราชกิจจานุเบกษา 25,000 เอกสาร (ใช้ทั้งคลัง),
                คำถาม 2,000 ข้อ (single_source 1,500 / multi_source 500) พร้อมช่วงตัวอักษรของหลักฐาน
  CRaQAn        Edge-Pyxos/CRaQAn_v1 @416f594a (CC-BY-4.0, อังกฤษ): บทความ Wikipedia 70 เรื่อง, คำถาม 263 ข้อ
                ที่ต้องใช้ 2–3 ประโยคในหัวข้อเดียวกัน (sentences_required)
การสร้างชุด (ตั้งก่อนรัน):
  chunk  = rec256 ของ [G4 chunk_methods] (recursive: ย่อหน้า → บรรทัด → ประโยค → เว้นวรรค, ≤ 256 token ของ jina-v3) ทุกเอกสาร
  gazette: เอกสาร = text ของคลัง; เฉลย = ทุก chunk ที่ทับช่วงหลักฐานของคำถาม (evidence_start_char, evidence_end_char) อย่างน้อย 1 ตัวอักษร
  CRaQAn:  บทความหนึ่งเรื่องมีหลายฉบับ (ดาวน์โหลดต่างเวลา) → ใช้ฉบับที่มีคำถามมากที่สุด (เสมอ = time_downloaded ล่าสุด)
           เอกสาร = "หัวข้อ\\nเนื้อหา" ของทุกหัวข้อ ต่อด้วย "\\n\\n"; ประโยคที่ต้องใช้หาแบบตรงตัวในหัวข้อชื่อเดียวกันก่อน แล้วทั้งเอกสาร
           แล้วแบบไม่สนช่องว่าง; คำถามที่หาประโยคไม่เจอแม้ประโยคเดียวถูกตัดออก (รายงานจำนวน)
           เฉลย = ทุก chunk ที่ทับประโยคที่ต้องใช้
  คำถาม: สุ่ม ≤ 500 ข้อ seed 0 แบบเดียวกับ [G3 std_pipeline_prep] (gazette 500 จาก 2,000; CRaQAn ใช้ทั้งหมด)
  หัวเอกสาร / ข้อความ nb, n2 ของ reranker = ฟังก์ชันเดียวกับ [G3 std_pipeline_prep] (หัว 128, ±32 token ของ jina-v3)
dense: jina-v3 ผ่านไลบรารี (TwoViewEncoder: naive + HL-Pool หัว 128 / ±32) และ bge-m3 แบบ [G3 dense_bgem3] (m3_naive, m3_z = z(naive, HL-CLS))
BM25 / RRF (k = 60) / top-50 / reranker (bge-reranker-v2-m3 และ gte-multilingual-reranker-base, fp16, max 512) = ของ Group 3 ทุกอย่าง

---- ล็อกก่อนรัน (commit ก่อนรัน build) ----
แบบที่วัด:  STD = H-naive → rerank c;  TVR-Rerank = H-z → zsum(c, n2)   (dense jina-v3 = ตั้งค่าเดียวกับผลหลัก)
            รอง: STD+ours (H-z → c), STD+zsumN2 (H-naive → zsum(c, n2)), m3:STD / m3:TVR-Rerank, D-* / H-* (ก่อน rerank)
ตัวชี้วัด nDCG@10 (×100); ต่อชุดใช้ paired bootstrap 95% CI (10,000 รอบ seed 0) ของ d = TVR-Rerank − STD ต่อคำถาม
  ต่อชุด: "ดีขึ้น" = ขอบล่าง CI > 0, "แย่ลง" = ขอบบน CI < 0, นอกนั้น "ไม่ต่างชัดเจน"
  H1 (หลัก, reranker bge):  ไม่มีชุดที่ "แย่ลง" และมีอย่างน้อยหนึ่งชุด "ดีขึ้น" → "ยืนยันบนข้อมูลใหม่"
                            มีชุดที่ "แย่ลง" → "ไม่ยืนยัน";  ทั้งสองชุด "ไม่ต่างชัดเจน" → "ไม่สรุป"
  H1b  กติกาเดียวกันกับ reranker gte      H2  กติกาเดียวกันกับ bge-m3 (m3:TVR-Rerank − m3:STD, reranker bge)
รองลงมา (รายงาน ไม่ใช้ตัดสิน): ตัววัดอื่น, gazette แยก single / multi_source, ผู้สมัครครบ (gold ใน top-50), ส่วนต่างระดับ dense
รายงานผลทุกแบบตามจริงไม่ว่าออกมาทางไหน และไม่เพิ่ม / เปลี่ยนแบบที่วัดหลังเห็นผล
-------------------------------------------------

ใช้:
  python benchmarks/run_experiments.py script fresh_data fetch    (env hf, CPU: ดาวน์โหลด revision ที่ตรึงไว้ → data/fresh_<ชุด>.json)
  python benchmarks/run_experiments.py script fresh_data build    (env jina, CPU: → emb_cache/fresh_<ชุด>.pkl, results/fresh_data_build.json)
  python benchmarks/run_experiments.py script fresh_data encode   (env jina, GPU: dense ทั้งสองโมเดล)
  python benchmarks/run_experiments.py script fresh_data score    (env hf, GPU: → emb_cache/fresh_rr_<ชุด>.pkl, fresh_rrgte_<ชุด>.pkl)
  python benchmarks/run_experiments.py script fresh_data eval     (env hf, CPU: → results/fresh_data.json)
"""
from __future__ import annotations

import json
import pickle
import re
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
from benchmarks.common.paths import DATA_DIR, RESULTS_DIR  # noqa: E402
from benchmarks.g3_std_pipeline import confirm_lib as cl  # noqa: E402

RES, CACHE = RESULTS_DIR, RESULTS_DIR / "emb_cache"
GAZ = ("VISAI-AI/thai-gazette-evidence-retrieval", "87e695ee4951ff34932804431433ac55991ec374")
CRQ = ("Edge-Pyxos/CRaQAn_v1", "416f594a253e2f9616c6550673a13f278e4e6e67")
SETS = {"thai-gazette": "th", "CRaQAn": "en"}
MAXQ, CHUNK_TOK, BOOT = 500, 256, 10000
CFG = {"D-naive": ("D:j_naive", "none", ()), "D-z": ("D:j_z", "none", ()), "H-naive": ("j_naive", "none", ()), "H-z": ("j_z", "none", ()),
       "STD": ("j_naive", "one", ("c",)), "STD+ours": ("j_z", "one", ("c",)), "STD+zsumN2": ("j_naive", "sum", ("c", "n2")),
       "TVR-Rerank": ("j_z", "sum", ("c", "n2")),
       "m3:STD": ("m3_naive", "one", ("c",)), "m3:TVR-Rerank": ("m3_z", "sum", ("c", "n2"))}
PAIRS = [("TVR-Rerank", "STD"), ("m3:TVR-Rerank", "m3:STD"),                          # H1 / H1b, H2
         ("STD+ours", "STD"), ("STD+zsumN2", "STD"), ("TVR-Rerank", "STD+zsumN2"), ("D-z", "D-naive"), ("H-z", "H-naive")]
PLAN = [("j_naive", ("c", "n2")), ("j_z", ("c", "n2")), ("m3_naive", ("c", "n2")), ("m3_z", ("c", "n2"))]


def hub(repo_rev, path):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    return pd.read_parquet(hf_hub_download(repo_rev[0], path, repo_type="dataset", revision=repo_rev[1]))


def overlap(spans, a, b):
    return [i for i, (x, y) in enumerate(spans) if x < b and a < y]


def gazette():
    """→ (เอกสาร, ช่วงหลักฐานต่อคำถาม [(ลำดับเอกสาร, a, b)], คำถาม, ชนิดคำถาม, สถิติ)"""
    c = hub(GAZ, "corpus/corpus-00000-of-00001.parquet")
    q = hub(GAZ, "queries/queries-00000-of-00001.parquet")
    t = hub(GAZ, "default/test-00000-of-00001.parquet")
    pos = {d: i for i, d in enumerate(c["_id"])}
    ev = {}
    for _, r in t.iterrows():
        assert c.text.iloc[pos[r["corpus-id"]]][r.evidence_start_char:r.evidence_end_char] == r.evidence_text
        ev.setdefault(r["query-id"], []).append((pos[r["corpus-id"]], int(r.evidence_start_char), int(r.evidence_end_char)))
    q = q[q["_id"].isin(ev)].reset_index(drop=True)
    return list(c.text), [ev[i] for i in q["_id"]], list(q.text), list(q.question_type), {"n_docs": len(c), "n_q_all": len(q)}


def craqan():
    r = hub(CRQ, "data/train-00000-of-00001-1edd268a74f180d0.parquet")
    r["ver"] = r.article_sections.map(lambda a: "\x1f".join(a))
    docs, ev, qs, kinds, dropped = [], [], [], [], 0
    for title, g in r.groupby("title", sort=True):
        cnt = g.groupby("ver").agg(n=("question", "size"), t=("time_downloaded", "max"))
        ver = cnt.sort_values(["n", "t"], ascending=False).index[0]
        row0 = g[g.ver == ver].iloc[0]
        parts, sec_span, off = [], {}, 0
        for head, body in zip(row0.article_titles, row0.article_sections):
            s = f"{head}\n{body}"
            sec_span.setdefault(head, (off, off + len(s)))
            parts.append(s); off += len(s) + 2
        doc = "\n\n".join(parts)
        di = len(docs); docs.append(doc)
        for _, x in g.iterrows():
            sents = json.loads(x.section_sentences)
            a0, b0 = sec_span.get(x.article_titles[x.section_index], (0, len(doc)))
            spans = []
            for i in x.sentences_required:
                s = sents[int(i)]["sentence"]
                k = doc.find(s, a0, b0)
                k = doc.find(s) if k < 0 else k
                if k >= 0:
                    spans.append((di, k, k + len(s))); continue
                m = re.search(r"\s+".join(map(re.escape, s.split())), doc)
                if m:
                    spans.append((di, m.start(), m.end()))
                else:
                    spans = None; break
            if spans is None:
                dropped += 1; continue
            ev.append(spans); qs.append(x.question); kinds.append("craqan")
    return docs, ev, qs, kinds, {"n_docs": len(docs), "n_q_all": len(r), "dropped_q": dropped}


def fetch():
    """env hf (env jina อ่าน parquet ไม่ได้): แปลงเป็น JSON ใน data/"""
    for name in SETS:
        docs, ev, qs, kinds, st = (gazette if name == "thai-gazette" else craqan)()
        out = {"docs": docs, "ev": ev, "qs": qs, "kinds": kinds, "stats": st}
        (DATA_DIR / f"fresh_{name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"  {name:14s} {len(docs)} เอกสาร, {len(qs)} คำถาม {st}", flush=True)


def build():
    from benchmarks.g3_std_pipeline import std_pipeline_prep as spp
    from benchmarks.g4_chunking import chunk_methods as cm
    stats = {}
    for name, lang in SETS.items():
        t0 = time.time()
        x = json.loads((DATA_DIR / f"fresh_{name}.json").read_text(encoding="utf-8"))
        docs, ev, qs, kinds, st = x["docs"], x["ev"], x["qs"], x["kinds"], x["stats"]
        csp = []
        for t in docs:
            off = spp.TOK(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            d = cm.Doc(t, off, lang == "th")
            sp = cm.recursive(d, CHUNK_TOK)
            assert cm.covered_all(d, sp) == 0, name
            csp.append(sp)
        base = np.cumsum([0] + [len(s) for s in csp])
        gold = [sorted({int(base[di]) + j for di, a, b in e for j in overlap(csp[di], a, b)}) for e in ev]
        sel = sorted(np.random.default_rng(0).choice(len(qs), min(MAXQ, len(qs)), replace=False).tolist())
        chunks, prefix, doc_of = [], [], []
        for di, (t, sp) in enumerate(zip(docs, csp)):
            off = spp.TOK(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            hend = off[min(spp.HEAD, len(off)) - 1][1] if off else 0
            for a, b in sp:
                chunks.append(t[a:b]); prefix.append(t[:min(hend, a)].strip()); doc_of.append(di)
        nb, n2 = spp.nb_texts(docs, csp)
        obj = {"grp": "F", "name": name, "lang": lang, "docs": docs, "csp": csp, "chunks": chunks, "prefix": prefix,
               "doc_of": np.array(doc_of), "nb": nb, "n2": n2, "labels": list(range(len(chunks))), "qids": sel,
               "qtexts": [qs[i] for i in sel], "gold": [gold[i] for i in sel], "qtype": [kinds[i] for i in sel]}
        assert all(obj["gold"]), name
        (CACHE / f"fresh_{name}.pkl").write_bytes(pickle.dumps(obj))
        g = [len(x) for x in obj["gold"]]
        stats[name] = st | {"n_chunks": len(chunks), "n_q": len(sel), "gold_per_q": dict(zip(*map(list, np.unique(g, return_counts=True)))),
                            "chunk_tokens_mean": round(float(np.mean([len(spp.TOK(c, add_special_tokens=False)["input_ids"]) for c in chunks[:5000]])), 1),
                            "qtype": {k: obj["qtype"].count(k) for k in set(obj["qtype"])}}
        stats[name]["gold_per_q"] = {int(k): int(v) for k, v in stats[name]["gold_per_q"].items()}
        print(f"  {name:14s} {stats[name]} [{time.time() - t0:.0f}s]", flush=True)
    (RES / "fresh_data_build.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")


def encode():
    from two_view_rag.encoder import TwoViewEncoder
    for name in SETS:
        f = CACHE / f"fresh_{name}.pkl"
        obj = pickle.loads(f.read_bytes())
        if "dense" in obj:
            continue
        t0 = time.time()
        enc = TwoViewEncoder()  # jina-v3
        Q = enc.encode_queries(obj["qtexts"])
        V = enc.encode_corpus_two_views(obj["docs"], obj["csp"], head_tokens=cl.HEAD, margin_tokens=cl.MARGIN)
        dense = cl.dense_lists(Q, {"n": V["naive_embs"], "h": V["hl_pool_embs"]}, {"j_naive": ["n"], "j_z": ["n", "h"]})
        del enc, V
        m3 = cl.M3Encoder()
        Q = m3.encode_texts(obj["qtexts"], max_length=512)
        En = m3.encode_texts(obj["chunks"])
        Ehc, _ = m3.encode_hl(obj["docs"], obj["csp"])
        dense |= cl.dense_lists(Q, {"n": En, "hc": Ehc}, {"m3_naive": ["n"], "m3_z": ["n", "hc"]})
        obj["dense"], obj["bge_m3_revision"] = dense, m3.revision
        del m3
        f.write_bytes(pickle.dumps(obj))
        print(f"  {name:14s} {len(obj['chunks'])} chunk, {len(Q)} คำถาม [{time.time() - t0:.0f}s]", flush=True)


def lists_of(obj):
    from benchmarks.g3_std_pipeline.dense_ablation import candidates
    D = {k: [[int(c) for c in row] for row in v[0]] for k, v in obj["dense"].items()}
    return candidates(obj, {k: v[0] for k, v in obj["dense"].items()}) | {f"D:{k}": v for k, v in D.items()}


def score():
    for rname, pre in (("bge", "fresh_rr_"), ("gte", "fresh_rrgte_")):
        m = cl.load_reranker(rname)
        for name in SETS:
            obj = pickle.loads((CACHE / f"fresh_{name}.pkl").read_bytes())
            cl.score_missing(m, obj, cl.needed(obj, lists_of(obj), PLAN), {}, CACHE / f"{pre}{name}.pkl", f"{rname} {name}")
        del m


def ci(d, rng):
    b = np.concatenate([cl.boot(d, rng) for _ in range(BOOT // 1000)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return [round(100 * float(d.mean()), 2), round(100 * float(lo), 2), round(100 * float(hi), 2)]


def call(x):
    return "ดีขึ้น" if x[1] > 0 else ("แย่ลง" if x[2] < 0 else "ไม่ต่างชัดเจน")


def evaluate():
    rng = np.random.default_rng(0)
    R = {"per_set": {}, "verdict": {}}
    for name in SETS:
        obj = pickle.loads((CACHE / f"fresh_{name}.pkl").read_bytes())
        H = lists_of(obj)
        row = R["per_set"][name] = {"n_q": len(obj["qtexts"]), "n_chunks": len(obj["chunks"]),
                                    "cand@50": {b: round(100 * cl.cand_recall(obj, H, b), 2) for b in ("j_naive", "j_z", "m3_naive", "m3_z")}}
        for rname, pre in (("bge", "fresh_rr_"), ("gte", "fresh_rrgte_")):
            rr = cl.load(CACHE / f"{pre}{name}.pkl", {})
            P = {c: cl.run_config(obj, H, rr, *spec) for c, spec in CFG.items()}
            r = row[rname] = {c: {m: round(100 * float(v.mean()), 2) for m, v in P[c].items()} for c in CFG}
            for a, b in PAIRS:
                r[f"{a} − {b}"] = ci(P[a]["nDCG@10"] - P[b]["nDCG@10"], rng)
            types = sorted(set(obj["qtype"]))
            if len(types) > 1:
                for t in types:
                    m = np.array([x == t for x in obj["qtype"]])
                    r[f"TVR-Rerank − STD | {t}"] = ci(P["TVR-Rerank"]["nDCG@10"][m] - P["STD"]["nDCG@10"][m], rng)
            print(f"  {name:14s} {rname}: " + " ".join(f"{c} {r[c]['nDCG@10']:5.1f}" for c in CFG), flush=True)
            print(f"  {'':14s} {rname}: TVR-Rerank − STD {r['TVR-Rerank − STD']} → {call(r['TVR-Rerank − STD'])}", flush=True)

    def rule(rname, pair):
        calls = [call(R["per_set"][n][rname][pair]) for n in SETS]
        if "แย่ลง" in calls:
            return calls, "ไม่ยืนยัน"
        return calls, ("ยืนยันบนข้อมูลใหม่" if "ดีขึ้น" in calls else "ไม่สรุป")
    for label, rname, pair in (("H1", "bge", "TVR-Rerank − STD"), ("H1b", "gte", "TVR-Rerank − STD"), ("H2", "bge", "m3:TVR-Rerank − m3:STD")):
        calls, v = rule(rname, pair)
        R["verdict"][label] = {"reranker": rname, "pair": pair, "per_set": dict(zip(SETS, calls)), "result": v}
        print(f"{label} ({rname}, {pair}): {dict(zip(SETS, calls))} → {v}")
    (RES / "fresh_data.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    {"fetch": fetch, "build": build, "encode": encode, "score": score, "eval": evaluate}[sys.argv[1]]()
