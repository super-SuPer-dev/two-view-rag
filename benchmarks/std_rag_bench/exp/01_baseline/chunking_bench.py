"""เทียบวิธี chunking แบบต่างๆ กับแบบมาตรฐาน บน Qasper และ NitiBench-CCL

Embedder: jinaai/jina-embeddings-v3 (multilingual รวมภาษาไทย, context 8,192, mean pooling)
  เลือกตัวนี้เพราะ late chunking ต้องใช้โมเดลที่ pool ด้วย mean ส่วน BGE-M3 ใช้ [CLS] จึงทำ late chunking ไม่ได้ตรงตามแนวคิด
  ใช้ Embedder จาก ../paper_repro/latechunk.py (โค้ด late chunking ที่ reproduce ไว้แล้ว)
ทุก chunker ทำงาน 2 โหมด
  naive : embed แต่ละ chunk แยกกัน
  late  : encode ทั้งเอกสารก่อนแล้ว mean-pool ตามช่วงของ chunk (เอกสารยาวเกิน 8,192 token ใช้ long late chunking
          window 8,192 / overlap 256)

Qasper: chunk ใหญ่ได้เปรียบถ้านับ "top-k chunk" (chunk ใหญ่ครอบคลุมข้อความมากกว่า) จึงวัดแบบ **งบคำเท่ากัน**
  เอา chunk ตามอันดับจนได้ B คำ (B = 200, 500) แล้วดูว่า evidence paragraph ถูกครอบคลุม >= 50% กี่ชิ้น
NitiBench: chunk -> มาตราที่จุดกึ่งกลาง chunk ตกอยู่ แล้วตัดมาตราซ้ำ วัด HR@1/5/10, MRR@10 ระดับมาตรา

ใช้ (venv ของ paper_repro เพราะต้องใช้ transformers 4.43 สำหรับ jina-v3):
  ../paper_repro/.venv/Scripts/python.exe exp/01_baseline/chunking_bench.py [qasper|niti|all]
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]  # std_rag_bench/ (exp/01_baseline/); import ข้ามโฟลเดอร์ใน exp/ และ tools/ ได้
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import bisect
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE.parent / "paper_repro"))
from latechunk import DEVICE, Embedder  # noqa: E402

DATA, RES = HERE / "data", HERE / "results"
RNG = np.random.default_rng(0)
EMB = Embedder("J3")
TOK = EMB.tok
MAXTOK = 8192 - EMB.n_instr - 2

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def word_spans(text: str, cs: int = 0, ce: int | None = None):
    ce = len(text) if ce is None else ce
    return [(m.start() + cs, m.end() + cs) for m in re.finditer(r"\S+", text[cs:ce])]


def sentence_spans(text: str, para_ranges):
    """ประโยคภายในแต่ละ paragraph (ไม่ข้าม paragraph) คืน (cs, ce, para_index)"""
    out = []
    for pi, (ps, pe) in enumerate(para_ranges):
        cur = ps
        for piece in SENT.split(text[ps:pe]):
            i = text.find(piece, cur, pe)
            i = cur if i < 0 else i
            if piece.strip():
                out.append((i, i + len(piece), pi))
            cur = i + len(piece)
    return out


def n_words(text: str, cs: int, ce: int) -> int:
    return len(text[cs:ce].split())


# ---------------------------------------------------------------------------
# chunkers: คืน list ของ (char_start, char_end)
# ---------------------------------------------------------------------------
def ck_paragraph(doc):
    return list(doc["pr"])


def ck_fixed_words(doc, size, overlap):
    ws = doc["words"]
    out, s = [], 0
    while s < len(ws):
        e = min(s + size, len(ws))
        out.append((ws[s][0], ws[e - 1][1]))
        if e >= len(ws):
            break
        s += size - overlap
    return out


def ck_sentences(doc, n=3):
    ss = doc["sents"]
    return [(ss[i][0], ss[min(i + n, len(ss)) - 1][1]) for i in range(0, len(ss), n)]


def ck_semantic(doc, pct=80, max_words=256):
    """ตัดเมื่อระยะ (1 - cos) ระหว่างประโยคติดกันสูงกว่า percentile ที่ 80 ของเอกสาร (แบบ LangChain SemanticChunker)"""
    ss, E = doc["sents"], doc["sent_emb"]
    if len(ss) <= 1:
        return [(ss[0][0], ss[0][1])] if ss else []
    d = 1 - (E[:-1] * E[1:]).sum(1)
    thr = np.percentile(d, pct)
    out, start, wc = [], 0, 0
    for i in range(len(ss)):
        w = n_words(doc["text"], ss[i][0], ss[i][1])
        if i > start and (wc + w > max_words or d[i - 1] > thr):
            out.append((ss[start][0], ss[i - 1][1])); start, wc = i, 0
        wc += w
    out.append((ss[start][0], ss[-1][1]))
    return out


def ck_section(doc, max_words=400):
    """paragraph ที่อยู่ section (รวม subsection) เดียวกันรวมเป็น chunk เดียว ถ้าเกิน 400 คำตัดที่ขอบ paragraph"""
    out, cur, wc, cur_sec = [], [], 0, None
    for (ps, pe), sec in zip(doc["pr"], doc["psec"]):
        w = n_words(doc["text"], ps, pe)
        if cur and (sec != cur_sec or wc + w > max_words):
            out.append((cur[0][0], cur[-1][1])); cur, wc = [], 0
        cur.append((ps, pe)); wc += w; cur_sec = sec
    if cur:
        out.append((cur[0][0], cur[-1][1]))
    return out


def ck_structure(doc, min_words=64, max_words=256, tau=0.3):
    """structure-aware แบบ GraLC (Eq. 5-8 ไม่มี entity term) โดยพิจารณาจุดตัดที่ขอบประโยค
    b = 0.5 * struct + 0.3 * sem
      struct = 1.0 ขึ้น section ใหม่, 0.7 ขึ้น subsection ใหม่, 0.4 ขึ้น paragraph ใหม่, 0 กลาง paragraph
      sem    = 1 - cos(ค่าเฉลี่ย 2 ประโยคก่อน, ค่าเฉลี่ย 2 ประโยคหลัง)
    ตัดเมื่อ b > tau และ chunk ยาว >= 64 คำ, บังคับตัดถ้าจะเกิน 256 คำ"""
    ss, E = doc["sents"], doc["sent_emb"]
    if not ss:
        return []
    out, start, wc = [], 0, 0
    for i in range(len(ss)):
        w = n_words(doc["text"], ss[i][0], ss[i][1])
        if i > start:
            pa, pb = ss[i - 1][2], ss[i][2]
            if pa == pb:
                st = 0.0
            elif doc["ptop"][pa] != doc["ptop"][pb]:
                st = 1.0
            elif doc["psec"][pa] != doc["psec"][pb]:
                st = 0.7
            else:
                st = 0.4
            L = E[max(0, i - 2):i].mean(0); R = E[i:i + 2].mean(0)
            sem = 1 - float(L @ R / (np.linalg.norm(L) * np.linalg.norm(R) + 1e-9))
            b = 0.5 * st + 0.3 * sem
            if (b > tau and wc >= min_words) or wc + w > max_words:
                out.append((ss[start][0], ss[i - 1][1])); start, wc = i, 0
        wc += w
    out.append((ss[start][0], ss[-1][1]))
    return out


def ck_fixed_chars(doc, size=553, overlap=50):
    """ตัดตามจำนวนตัวอักษร (ภาษาไทยไม่มีช่องว่างระหว่างคำ) แบบ naive chunking ของ NitiBench"""
    t, out, s = doc["text"], [], 0
    while s < len(t):
        e = min(s + size, len(t))
        out.append((s, e))
        if e >= len(t):
            break
        s += size - overlap
    return out


# ---------------------------------------------------------------------------
# embedding: naive / late
# ---------------------------------------------------------------------------
def embed_naive(docs, spans, text_fn=None):
    texts, owner = [], []
    for d, (doc, sp) in enumerate(zip(docs, spans)):
        for cs, ce in sp:
            texts.append(text_fn(doc, cs, ce) if text_fn else doc["text"][cs:ce])
            owner.append(d)
    E = EMB.encode(texts, task="passage").numpy()
    out, k = [], 0
    for sp in spans:
        out.append(E[k:k + len(sp)]); k += len(sp)
    return out


def tok_offsets(doc):
    if "tstarts" not in doc:
        enc = TOK(doc["text"], add_special_tokens=False, return_offsets_mapping=True)
        doc["tstarts"] = [s for s, _ in enc["offset_mapping"]]
    return doc["tstarts"]


def embed_late(docs, spans):
    tok_spans = []
    for doc, sp in zip(docs, spans):
        st = tok_offsets(doc)
        ts = []
        for cs, ce in sp:
            a, b = bisect.bisect_left(st, cs), bisect.bisect_left(st, ce)
            ts.append((a, max(b, a + 1)))
        tok_spans.append(ts)
    short = [i for i, d in enumerate(docs) if len(d["tstarts"]) <= MAXTOK]
    long_ = [i for i in range(len(docs)) if i not in set(short)]
    out = [None] * len(docs)
    if short:
        for i, e in zip(short, EMB.late_chunking([docs[i]["text"] for i in short], [tok_spans[i] for i in short])):
            out[i] = e.numpy()
    if long_:
        res = EMB.late_chunking([docs[i]["text"] for i in long_], [tok_spans[i] for i in long_],
                                llc_embed_size=8192, llc_overlap=256)
        for i, e in zip(long_, res):
            out[i] = e.numpy()
    # pool() ของ latechunk อาจตัด span ที่ว่างทิ้ง: ต้องเหลือเท่าเดิม
    for i, (e, sp) in enumerate(zip(out, spans)):
        assert e.shape[0] == len(sp), (i, e.shape, len(sp))
    return out


# ---------------------------------------------------------------------------
# Qasper
# ---------------------------------------------------------------------------
def build_qasper_docs():
    J = json.loads((DATA / "qasper_chunk.json").read_text(encoding="utf-8"))
    docs = []
    for p in J["papers"]:
        text, pr, cur = "", [], 0
        for i, para in enumerate(p["paras"]):
            if i:
                text += "\n\n"
            pr.append((len(text), len(text) + len(para["text"])))
            text += para["text"]
        docs.append({"title": p["title"], "text": text, "pr": pr,
                     "psec": [x["section"] for x in p["paras"]], "ptop": [x["top"] for x in p["paras"]]})
    for d in docs:
        d["words"] = word_spans(d["text"])
        d["wstarts"] = [s for s, _ in d["words"]]
        d["sents"] = sentence_spans(d["text"], d["pr"])
    # sentence embeddings สำหรับ semantic / structure chunker
    allsent = [d["text"][s:e] for d in docs for s, e, _ in d["sents"]]
    t0 = time.time()
    SE = EMB.encode(allsent, task="passage").numpy()
    k = 0
    for d in docs:
        d["sent_emb"] = SE[k:k + len(d["sents"])]; k += len(d["sents"])
    print(f"  sentence embeddings: {len(allsent):,} ประโยค {time.time() - t0:.0f}s", flush=True)
    return docs, J["questions"]


def budget_cover(doc, ranked_spans, B):
    """เอา chunk ตามอันดับจนครบ B คำ (chunk สุดท้ายตัดให้พอดี) คืน mask ตัวอักษรที่ถูกดึงมา"""
    cov = np.zeros(len(doc["text"]), dtype=bool)
    used, ws = 0, doc["wstarts"]
    for cs, ce in ranked_spans:
        a, b = bisect.bisect_left(ws, cs), bisect.bisect_left(ws, ce)
        n = b - a
        if used + n <= B:
            cov[cs:ce] = True; used += n
        else:
            r = B - used
            if r > 0:
                cov[cs:doc["words"][a + r - 1][1]] = True
            break
        if used >= B:
            break
    return cov


def run_qasper():
    docs, qs = build_qasper_docs()
    Q = EMB.encode([q["q"] for q in qs], task="query").numpy()
    title_hdr = lambda d, cs, ce: f"{d['title']} › {d['psec'][bisect.bisect_right([a for a, _ in d['pr']], cs) - 1]}: {d['text'][cs:ce]}"
    configs = [
        ("paragraph (มาตรฐาน)", ck_paragraph, ["naive", "late"]),
        ("paragraph + หัวข้อ", ck_paragraph, ["header"]),
        ("fixed 128 คำ / overlap 16", lambda d: ck_fixed_words(d, 128, 16), ["naive", "late"]),
        ("fixed 256 คำ / overlap 32", lambda d: ck_fixed_words(d, 256, 32), ["naive", "late"]),
        ("sentence x3", ck_sentences, ["naive", "late"]),
        ("semantic (p80)", ck_semantic, ["naive", "late"]),
        ("section (<=400 คำ)", ck_section, ["naive", "late"]),
        ("structure-aware (GraLC)", ck_structure, ["naive", "late"]),
    ]
    cross = np.array([q["n_sec"] >= 2 for q in qs])
    rows = []
    for name, fn, modes in configs:
        spans = [fn(d) for d in docs]
        nchunks = sum(len(s) for s in spans)
        avgw = np.mean([n_words(d["text"], cs, ce) for d, sp in zip(docs, spans) for cs, ce in sp])
        for mode in modes:
            t0 = time.time()
            if mode == "late":
                E = embed_late(docs, spans)
            else:
                E = embed_naive(docs, spans, title_hdr if mode == "header" else None)
            res = {f"{m}@{B}": [] for m in ("EvRecall", "All", "Hit") for B in (200, 500)}
            for qi, q in enumerate(qs):
                d, sp, e = docs[q["pid"]], spans[q["pid"]], E[q["pid"]]
                order = np.argsort(-(e @ Q[qi]))
                ranked = [sp[i] for i in order]
                for B in (200, 500):
                    cov = budget_cover(d, ranked, B)
                    hit = [cov[d["pr"][g][0]:d["pr"][g][1]].mean() >= 0.5 for g in q["gold"]]
                    res[f"EvRecall@{B}"].append(np.mean(hit))
                    res[f"All@{B}"].append(float(all(hit)))
                    res[f"Hit@{B}"].append(float(any(hit)))
            res = {k: np.array(v) for k, v in res.items()}
            row = {"chunker": name, "mode": mode, "chunks": nchunks, "avg_words": round(float(avgw), 1),
                   **{k: round(float(v.mean()), 4) for k, v in res.items()},
                   "cross_All@500": round(float(res["All@500"][cross].mean()), 4),
                   "cross_EvRecall@500": round(float(res["EvRecall@500"][cross].mean()), 4),
                   "_EvRecall@500": res["EvRecall@500"]}
            rows.append(row)
            print(f"  {name:28s} {mode:6s} chunks={nchunks:6d} avg={avgw:5.0f}w  EvR@200={row['EvRecall@200']:.3f} "
                  f"EvR@500={row['EvRecall@500']:.3f} All@500={row['All@500']:.3f} "
                  f"crossAll@500={row['cross_All@500']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    # paired bootstrap เทียบกับ paragraph naive (มาตรฐาน)
    base = rows[0]["_EvRecall@500"]
    for r in rows:
        diff = r.pop("_EvRecall@500") - base
        m = RNG.integers(0, len(diff), (1000, len(diff)))
        v = diff[m].mean(1)
        r["dEvRecall@500_vs_para_CI"] = [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    out = {"dataset": "qasper-test", "embedder": "jina-embeddings-v3", "n_questions": len(qs),
           "n_cross": int(cross.sum()), "rows": rows}
    (RES / "chunking_qasper.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# NitiBench
# ---------------------------------------------------------------------------
def run_niti():
    J = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
    docs = []
    for law in J["laws"]:
        text, ranges, gids = "", [], []
        for i, s in enumerate(law["sections"]):
            if i:
                text += "\n\n"
            ranges.append((len(text), len(text) + len(s["text"]))); gids.append(s["idx"])
            text += s["text"]
        docs.append({"text": text, "pr": ranges, "gid": gids})
    qs = J["questions"]
    Q = torch.from_numpy(EMB.encode([q["q"] for q in qs], task="query").numpy()).to(DEVICE)
    configs = [("section (มาตรฐาน)", ck_paragraph, ["naive", "late"]),
               ("fixed 553 ตัวอักษร / overlap 50", ck_fixed_chars, ["naive", "late"])]
    rows = []
    for name, fn, modes in configs:
        spans = [fn(d) for d in docs]
        # chunk -> มาตราที่จุดกึ่งกลางตกอยู่
        owner = []
        for d, sp in zip(docs, spans):
            starts = [a for a, _ in d["pr"]]
            for cs, ce in sp:
                owner.append(d["gid"][max(0, bisect.bisect_right(starts, (cs + ce) // 2) - 1)])
        owner = np.array(owner)
        for mode in modes:
            t0 = time.time()
            E = embed_late(docs, spans) if mode == "late" else embed_naive(docs, spans)
            M = torch.from_numpy(np.concatenate(E)).to(DEVICE)
            top = (Q @ M.T).topk(min(300, M.shape[0]), dim=1).indices.cpu().numpy()
            hr = {1: [], 5: [], 10: []}; mrr = []
            for qi, q in enumerate(qs):
                secs = list(dict.fromkeys(owner[top[qi]].tolist()))[:10]  # ตัดมาตราซ้ำ เรียงตามอันดับ chunk
                g = set(q["gold"])
                for k in hr:
                    hr[k].append(float(bool(set(secs[:k]) & g)))
                mrr.append(next((1 / (i + 1) for i, s in enumerate(secs) if s in g), 0.0))
            row = {"chunker": name, "mode": mode, "chunks": int(len(owner)),
                   **{f"HR@{k}": round(float(np.mean(v)), 4) for k, v in hr.items()},
                   "MRR@10": round(float(np.mean(mrr)), 4)}
            rows.append(row)
            print(f"  {name:32s} {mode:6s} chunks={len(owner):6d} HR@1={row['HR@1']:.3f} HR@5={row['HR@5']:.3f} "
                  f"HR@10={row['HR@10']:.3f} MRR@10={row['MRR@10']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out = {"dataset": "nitibench-ccl", "embedder": "jina-embeddings-v3", "n_questions": len(qs), "rows": rows}
    (RES / "chunking_niti.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("qasper", "all"):
        print("== Qasper", flush=True); run_qasper()
    if which in ("niti", "all"):
        print("== NitiBench-CCL", flush=True); run_niti()
