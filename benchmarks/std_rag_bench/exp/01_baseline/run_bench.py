"""Retrieval baseline มาตรฐานของวงการ: BM25 / dense / hybrid (RRF) บน 2 dataset

1) Qasper (test, 416 papers) — หา evidence paragraph ภายใน paper ของคำถามนั้น
   chunk = 1 paragraph (หน่วยเดียวกับ evidence ที่ annotator เลือก)
   วัด Hit@k, Recall@k, All@k (ได้ evidence ครบทุกชิ้น), MRR@10
   และแยกผลเฉพาะคำถามที่ evidence อยู่ >= 2 section (cross-section จริง ไม่ใช่ template)

2) NitiBench-CCL (3,729 คำถามกฎหมายไทย, คลัง 5,127 มาตรา) — หามาตราที่ถูกจากทั้งคลัง
   chunk = 1 มาตรา (hierarchy-aware chunking แบบเดียวกับ Table 9 ของ NitiBench)
   วัด HR@1/5/10, MRR@10

ใช้: uv run python exp/01_baseline/run_bench.py [qasper|niti|all]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import json
import re
import sys
import time
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
DATA, RES = HERE / "data", HERE / "results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RNG = np.random.default_rng(0)

# ---------------------------------------------------------------------------
# Tokenizers สำหรับ BM25
# ---------------------------------------------------------------------------
EN_STOP = set("""a an the and or of to in on for with by from at as is are was were be been being this that these those
it its we our they their he she you your i not no do does did can could will would should may might what which who whom
how why when where than then there here also such into about over under between""".split())


def tok_en(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in EN_STOP]


_TH = {}


def tok_th(text: str) -> list[str]:
    """ภาษาไทยไม่มีช่องว่างระหว่างคำ ต้องตัดคำก่อน (pythainlp newmm)"""
    if "f" not in _TH:
        from pythainlp.corpus import thai_stopwords
        from pythainlp.tokenize import word_tokenize
        _TH["f"], _TH["stop"] = word_tokenize, set(thai_stopwords())
    return [w for w in _TH["f"](text, engine="newmm", keep_whitespace=False)
            if w.strip() and w not in _TH["stop"] and not re.fullmatch(r"\W+", w)]


def bm25_scores(corpus_tok: list[list[str]], queries_tok: list[list[str]], k: int) -> tuple[np.ndarray, np.ndarray]:
    r = bm25s.BM25()  # k1=1.5, b=0.75 (ค่า default มาตรฐาน)
    r.index(corpus_tok, show_progress=False)
    k = min(k, len(corpus_tok))
    idx, sc = r.retrieve(queries_tok, k=k, show_progress=False, n_threads=0)
    return idx, sc


# ---------------------------------------------------------------------------
# Dense
# ---------------------------------------------------------------------------
DENSE = {
    # name: (hf id, query prefix, passage prefix, max_seq_len)
    "MiniLM-L6": ("sentence-transformers/all-MiniLM-L6-v2", "", "", 256),
    "mE5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: ", 512),
    "BGE-M3": ("BAAI/bge-m3", "", "", 2048),
}


def embed(name: str, texts: list[str], is_query: bool) -> np.ndarray:
    hf, qp, pp, msl = DENSE[name]
    if _M.get("name") != name:
        _M.clear()
        _M["name"], _M["m"] = name, SentenceTransformer(hf, device=DEV,
                                                       model_kwargs={"torch_dtype": torch.float16})
        _M["m"].max_seq_length = msl
    pre = qp if is_query else pp
    # เรียงตามความยาวเพื่อ batch ให้เร็ว (sentence-transformers ทำให้อยู่แล้ว)
    return _M["m"].encode([pre + t for t in texts], batch_size=32, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


_M: dict = {}


def rrf(rank_lists: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum 1/(k + rank)"""
    s: dict[int, float] = {}
    for rl in rank_lists:
        for r, d in enumerate(rl):
            s[d] = s.get(d, 0.0) + 1.0 / (k + r + 1)
    return sorted(s, key=lambda d: -s[d])


def boot_ci(x: np.ndarray, n: int = 1000) -> tuple[float, float]:
    m = RNG.integers(0, len(x), (n, len(x)))
    v = x[m].mean(1)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ---------------------------------------------------------------------------
# Qasper
# ---------------------------------------------------------------------------
def load_qasper():
    df = pd.read_parquet(DATA / "qasper_test.parquet")
    papers, questions = [], []
    n_q_all = n_unans = n_nomatch = 0
    for _, r in df.iterrows():
        paras, secs = [], []
        for sname, plist in zip(r["full_text"]["section_name"], r["full_text"]["paragraphs"]):
            top = (sname or "").split(":::")[0].strip()
            for p in plist:
                p = (p or "").strip()
                if p:
                    paras.append(p); secs.append(top)
        pid = len(papers)
        papers.append({"id": r["id"], "paras": paras, "secs": secs})
        index = {}
        for i, p in enumerate(paras):
            index.setdefault(p, i)
        qas = r["qas"]
        for qi, q in enumerate(qas["question"]):
            n_q_all += 1
            gold = None
            ans = qas["answers"][qi]["answer"]
            if all(a["unanswerable"] for a in ans):
                n_unans += 1
                continue
            for a in ans:  # annotator คนแรกที่ตอบได้และ evidence จับคู่กับ paragraph ได้
                if a["unanswerable"]:
                    continue
                ev = [index[e.strip()] for e in a["evidence"] if e.strip() in index]
                if ev:
                    gold = sorted(set(ev)); break
            if gold is None:
                n_nomatch += 1  # evidence เป็นตาราง/รูป (FLOAT SELECTED) หรือ text ไม่ตรง
                continue
            questions.append({"q": q.strip(), "pid": pid, "gold": gold,
                              "n_sec": len({secs[g] for g in gold})})
    print(f"Qasper test: {len(papers)} papers, {n_q_all} questions -> ใช้ {len(questions)} "
          f"(ตัด unanswerable {n_unans}, evidence ไม่ใช่ paragraph {n_nomatch}); "
          f"cross-section (evidence >= 2 section): {sum(q['n_sec'] >= 2 for q in questions)}")
    return papers, questions


def eval_rankings(rankings: list[list[int]], golds: list[list[int]]) -> dict[str, np.ndarray]:
    out = {f"{m}@{k}": [] for m in ("Hit", "Recall", "All") for k in (1, 3, 5)}
    out["MRR@10"] = []
    for rk, g in zip(rankings, golds):
        g = set(g)
        for k in (1, 3, 5):
            top = set(rk[:k])
            out[f"Hit@{k}"].append(float(bool(top & g)))
            out[f"Recall@{k}"].append(len(top & g) / len(g))
            out[f"All@{k}"].append(float(g <= top))
        rr = next((1 / (i + 1) for i, d in enumerate(rk[:10]) if d in g), 0.0)
        out["MRR@10"].append(rr)
    return {k: np.array(v) for k, v in out.items()}


def run_qasper():
    papers, qs = load_qasper()
    golds = [q["gold"] for q in qs]
    runs: dict[str, list[list[int]]] = {}

    # BM25: index ต่อ paper (IDF ภายใน paper) เพราะเป็นการค้นภายในเอกสาร
    t0 = time.time()
    by_paper: dict[int, list[int]] = {}
    for i, q in enumerate(qs):
        by_paper.setdefault(q["pid"], []).append(i)
    rk = [None] * len(qs)
    for pid, qids in by_paper.items():
        P = papers[pid]
        idx, _ = bm25_scores([tok_en(p) for p in P["paras"]], [tok_en(qs[i]["q"]) or ["the"] for i in qids], k=100)
        for j, i in enumerate(qids):
            rk[i] = [int(x) for x in idx[j]]
    runs["BM25"] = rk
    print(f"  BM25 {time.time() - t0:.0f}s")

    # Dense: embed ทุก paragraph ครั้งเดียว แล้วจัดอันดับเฉพาะใน paper ของคำถาม
    for name in ("MiniLM-L6", "BGE-M3"):
        t0 = time.time()
        flat, off = [], []
        for P in papers:
            off.append(len(flat)); flat.extend(P["paras"])
        E = embed(name, flat, False)
        Q = embed(name, [q["q"] for q in qs], True)
        rk = []
        for i, q in enumerate(qs):
            s, n = off[q["pid"]], len(papers[q["pid"]]["paras"])
            rk.append([int(x) for x in np.argsort(-(E[s:s + n] @ Q[i]))[:100]])
        runs[name] = rk
        print(f"  {name} {time.time() - t0:.0f}s")

    runs["Hybrid (BM25+BGE-M3, RRF)"] = [rrf([a, b]) for a, b in zip(runs["BM25"], runs["BGE-M3"])]
    # baseline สุ่ม เพื่อให้รู้ว่าตัวเลขต่ำสุดอยู่ตรงไหน (paper ยาวไม่เท่ากัน)
    runs["Random"] = [list(RNG.permutation(len(papers[q["pid"]]["paras"]))) for q in qs]

    cross = np.array([q["n_sec"] >= 2 for q in qs])
    n_par = np.mean([len(P["paras"]) for P in papers])
    rows = []
    for name, rk in runs.items():
        m = eval_rankings(rk, golds)
        row = {"method": name, **{k: round(float(v.mean()), 4) for k, v in m.items()}}
        row["Recall@5_CI"] = [round(x, 4) for x in boot_ci(m["Recall@5"])]
        row["cross_Recall@5"] = round(float(m["Recall@5"][cross].mean()), 4)
        row["cross_All@5"] = round(float(m["All@5"][cross].mean()), 4)
        row["single_Recall@5"] = round(float(m["Recall@5"][~cross].mean()), 4)
        rows.append(row)
    out = {"dataset": "qasper-test", "n_questions": len(qs), "n_cross_section": int(cross.sum()),
           "avg_paragraphs_per_paper": round(float(n_par), 1),
           "avg_evidence_per_question": round(float(np.mean([len(g) for g in golds])), 2), "rows": rows}
    (RES / "qasper.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print_table("Qasper (within-paper paragraph retrieval)", rows,
                ["Hit@1", "Hit@5", "Recall@5", "All@5", "MRR@10", "cross_Recall@5", "cross_All@5"])
    print(f"  CI 95% ของ Recall@5: " + ", ".join(f"{r['method']} {r['Recall@5_CI']}" for r in rows))


# ---------------------------------------------------------------------------
# NitiBench-CCL
# ---------------------------------------------------------------------------
def run_niti():
    st = pd.read_parquet(DATA / "nitibench_statute.parquet")
    qs = pd.read_parquet(DATA / "nitibench_ccl.parquet")
    key = {(r.law_name.strip(), str(r.section_num).strip()): i for i, r in enumerate(st.itertuples())}
    docs = st.section_content.tolist()
    golds, questions, miss = [], [], 0
    for r in qs.itertuples():
        g = [key.get((l["law_name"].strip(), str(l["section_num"]).strip())) for l in r.relevant_laws]
        g = [x for x in g if x is not None]
        if not g:
            miss += 1; continue
        golds.append(g); questions.append(r.question)
    print(f"NitiBench-CCL: {len(qs)} questions, จับคู่มาตราเฉลยกับคลังได้ {len(questions)} (ไม่เจอ {miss}); "
          f"คลัง {len(docs)} มาตรา, เฉลยต่อข้อเฉลี่ย {np.mean([len(g) for g in golds]):.2f}")

    runs = {}
    t0 = time.time()
    ctok = [tok_th(d) for d in docs]
    qtok = [tok_th(q) or ["มาตรา"] for q in questions]
    idx, _ = bm25_scores(ctok, qtok, k=100)
    runs["BM25 (newmm)"] = [[int(x) for x in row] for row in idx]
    print(f"  BM25 {time.time() - t0:.0f}s")
    for name in ("mE5-base", "BGE-M3"):
        t0 = time.time()
        E = embed(name, docs, False)
        Q = embed(name, questions, True)
        S = torch.from_numpy(Q).to(DEV) @ torch.from_numpy(E).to(DEV).T
        runs[name] = S.topk(100, dim=1).indices.cpu().tolist()
        print(f"  {name} {time.time() - t0:.0f}s")
    runs["Hybrid (BM25+BGE-M3, RRF)"] = [rrf([a, b]) for a, b in zip(runs["BM25 (newmm)"], runs["BGE-M3"])]

    rows = []
    for name, rk in runs.items():
        hr = {k: np.array([float(bool(set(r[:k]) & set(g))) for r, g in zip(rk, golds)]) for k in (1, 5, 10)}
        mrr = np.array([next((1 / (i + 1) for i, d in enumerate(r[:10]) if d in set(g)), 0.0)
                        for r, g in zip(rk, golds)])
        rows.append({"method": name, **{f"HR@{k}": round(float(v.mean()), 4) for k, v in hr.items()},
                     "MRR@10": round(float(mrr.mean()), 4), "MRR@10_CI": [round(x, 4) for x in boot_ci(mrr)]})
    out = {"dataset": "nitibench-ccl", "n_questions": len(questions), "corpus": len(docs), "rows": rows}
    (RES / "nitibench.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print_table("NitiBench-CCL (ค้นจากคลัง 5,127 มาตรา)", rows, ["HR@1", "HR@5", "HR@10", "MRR@10"])
    print(f"  CI 95% ของ MRR@10: " + ", ".join(f"{r['method']} {r['MRR@10_CI']}" for r in rows))


def print_table(title, rows, cols):
    print(f"\n{title}")
    print(f"{'method':28s}" + "".join(f"{c:>16s}" for c in cols))
    for r in rows:
        print(f"{r['method']:28s}" + "".join(f"{r[c]:16.3f}" for c in cols))
    print()


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("qasper", "all"):
        run_qasper()
    if which in ("niti", "all"):
        run_niti()
