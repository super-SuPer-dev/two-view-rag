"""Clean implementation & reproduction of Evidence Fragmentation (Aloteibi, Information 2026, doi:10.3390/info17111129).

ส่วน A — ทำซ้ำผลบน QASPER (validation 281 + test 416 บทความ; คำถามที่มี >=2 gold paragraphs):
  1) Stage 2 (Controlled consolidated vs scattered): ทดสอบ BM25 (k1=1.5, b=0.75) บน val+test และ
     all-MiniLM-L6-v2 (Encoder #1 ของ paper) บน val — ตรวจ placebo floor (c=P), dose-response ตาม c,
     peak penalty (Complete@B vs Recall@B), และ 95% paired bootstrap CI
  2) Stage 4 (Mitigation บน QASPER test ดั้งเดิมที่ c=P, B in {1024, 2048, 4096}):
     Flat top-k vs Span Selection (จูน alpha, w บน val) vs Neighbor Placebo vs Multi-Rep Matching vs Oracle
     ด้วยทั้ง all-MiniLM-L6-v2 และ jina-embeddings-v3

ส่วน B — เทียบกับงานของเราบน 6 ชุด (ConTEB 5 ชุด + NitiBench, MAXQ=3000) ด้วย jina-embeddings-v3:
  - Naive (baseline)
  - Frag-SpanScore (นำสูตร neighbor score smoothing r_i = z_i + alpha*(z_{i-1}+z_{i+1}) มาช่วยอันดับ)
  - Frag-MultiRep (รวมคะแนน chunk เปล่า + chunk ที่มีบริบท ±1 ข้างเคียงตอน match แต่ส่งเฉพาะ chunk เดี่ยว)

รัน (จาก std_rag_bench/):
  .venv/Scripts/python.exe -u exp/06_analysis/frag_repro.py
"""
from __future__ import annotations
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_ROOT = _Path(__file__).resolve().parents[2]
_sys.path[:0] = [str(_d) for _d in sorted((_ROOT / "exp").iterdir()) if _d.is_dir()] + [str(_ROOT / "tools")]

import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parents[2]
DATA, RES = HERE / "data", HERE / "results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG_FILE = RES / "frag_repro_log.txt"
OUT_FILE = RES / "fragmentation_repro.json"
Q_CACHE = RES / "qasper_frag_cache.json"

ARGS = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
PART = ARGS.get("part", "all")  # prep_minilm | jina3 | all

MINILM_ID = "sentence-transformers/all-MiniLM-L6-v2"
JINA3_ID = "jinaai/jina-embeddings-v3"
J3_Q_INSTR = "Represent the query for retrieving evidence documents: "
J3_D_INSTR = "Represent the document for retrieval: "

CONTEB5 = ["football", "geography", "insurance", "covid-qa", "narrative-qa"]
ALL6 = CONTEB5 + ["niti"]
MAXQ = 3000

T0 = time.time()
_log_lines = []


def log(msg: str):
    s = f"[{time.time() - T0:6.1f}s] {msg}"
    print(s, flush=True)
    _log_lines.append(s)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0}
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": round(float(diff.mean()), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


# ---------------------------------------------------------------------------
# Encoders (offline, cached in HuggingFace hub)
# ---------------------------------------------------------------------------
class LocalMiniLM:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MINILM_ID, local_files_only=True)
        self.model = AutoModel.from_pretrained(MINILM_ID, local_files_only=True).to(DEV).eval()

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 256, max_length: int = 256) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 384), dtype=torch.float32)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(DEV)
            h = self.model(**enc)[0]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = F.normalize((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9), dim=-1)
            out.append(emb.cpu())
        return torch.cat(out, dim=0)


class LocalJina3:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True)
        self.model = AutoModel.from_pretrained(JINA3_ID, trust_remote_code=True, local_files_only=True).to(DEV).eval()

    @torch.no_grad()
    def encode(self, texts: list[str], task: str = "passage", max_length: int = 1024) -> torch.Tensor:
        if not texts:
            return torch.empty((0, 1024), dtype=torch.float32)
        instr = J3_Q_INSTR if task == "query" else J3_D_INSTR
        adap_key = "retrieval.query" if task == "query" else "retrieval.passage"
        tid = self.model._adaptation_map[adap_key]

        ids_all = []
        for i in range(0, len(texts), 2048):
            chunk = [instr + t for t in texts[i : i + 2048]]
            ids_all.extend(self.tok(chunk, truncation=True, max_length=max_length)["input_ids"])

        order = sorted(range(len(ids_all)), key=lambda idx: -len(ids_all[idx]))
        budget = 16384
        pad_id = self.tok.pad_token_id
        out = None
        batch, mx = [], 0

        def run_batch(b):
            nonlocal out
            L = max(len(ids_all[idx]) for idx in b)
            inp = torch.full((len(b), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for r, idx in enumerate(b):
                seq = ids_all[idx]
                inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask[r, : len(seq)] = 1
            inp, mask = inp.to(DEV), mask.to(DEV)
            am = torch.full((len(b),), tid, dtype=torch.int32, device=DEV)
            h = self.model(input_ids=inp, attention_mask=mask, adapter_mask=am)[0].float()
            m = mask.unsqueeze(-1).float()
            emb = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1).cpu()
            if out is None:
                out = torch.empty((len(texts), emb.shape[1]), dtype=torch.float32)
            out[b] = emb

        for idx in order:
            l = len(ids_all[idx])
            m = max(mx, l)
            if batch and (m * (len(batch) + 1) > budget or m * m * (len(batch) + 1) > 8192 * 8192):
                run_batch(batch)
                batch, mx = [idx], l
            else:
                batch.append(idx)
                mx = m
        if batch:
            run_batch(batch)
        return out


# ---------------------------------------------------------------------------
# BM25 pure-numpy in-document scorer
# ---------------------------------------------------------------------------
_TOK_RE = re.compile(r"[a-z0-9]+")


def bm25_tokens(text: str) -> list[str]:
    return _TOK_RE.findall(text.lower())


def bm25_scores(query: str, chunks: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    q_toks = bm25_tokens(query)
    d_toks = [bm25_tokens(c) for c in chunks]
    N = len(d_toks)
    if N == 0 or not q_toks:
        return np.zeros(N, dtype=np.float64)
    lens = np.array([len(t) for t in d_toks], dtype=np.float64)
    avgdl = max(float(lens.mean()), 1.0)
    df = Counter()
    tfs = []
    for toks in d_toks:
        c = Counter(toks)
        tfs.append(c)
        for t in c:
            df[t] += 1
    scores = np.zeros(N, dtype=np.float64)
    for t in set(q_toks):
        n_t = df.get(t, 0)
        if n_t == 0:
            continue
        idf = math.log((N - n_t + 0.5) / (n_t + 0.5) + 1.0)
        for i in range(N):
            tf = tfs[i].get(t, 0)
            if tf:
                denom = tf + k1 * (1.0 - b + b * lens[i] / avgdl)
                scores[i] += idf * (tf * (k1 + 1.0)) / denom
    return scores


# ---------------------------------------------------------------------------
# QASPER loader (Stage 2 & Stage 4 faithful to Fragmentation paper)
# ---------------------------------------------------------------------------
def load_qasper_split(fn: str, tok) -> tuple[list[dict], list[dict]]:
    import pandas as pd
    df = pd.read_parquet(DATA / fn)
    papers, items = [], []
    for _, row in df.iterrows():
        ft = row["full_text"]
        paras = [p.strip() for sec in ft["paragraphs"] for p in sec if p.strip()]
        if not paras:
            continue
        tok_lens = [len(tok.encode(p, add_special_tokens=False)) for p in paras]
        p_norm = [re.sub(r"\s+", " ", p.lower()) for p in paras]
        pid = len(papers)
        papers.append({"id": row["id"], "paras": paras, "tok_lens": tok_lens})

        qas = row["qas"]
        for qi in range(len(qas["question"])):
            q_text = qas["question"][qi].strip()
            ans_list = qas["answers"][qi]["answer"]
            gold_set = None
            for a in ans_list:
                if a["unanswerable"]:
                    continue
                evs = [e.strip() for e in a["evidence"] if e.strip() and not e.strip().startswith("FLOAT SELECTED:")]
                matched = set()
                for ev in evs:
                    ev_n = re.sub(r"\s+", " ", ev.lower())
                    if len(ev_n) < 5:
                        continue
                    for pi, pn in enumerate(p_norm):
                        if ev_n in pn or pn in ev_n:
                            matched.add(pi)
                if len(matched) >= 2:
                    gold_set = sorted(matched)
                    break
            if gold_set is not None:
                items.append({"pid": pid, "qid": qas["question_id"][qi], "q": q_text, "gold": gold_set})
    return papers, items


# ---------------------------------------------------------------------------
# Stage 2: Controlled Manipulation (Consolidated vs Scattered)
# ---------------------------------------------------------------------------
def build_arms(n_paras: int, gold: list[int], rng: np.random.Generator) -> tuple[list[int], list[int]]:
    gset = set(gold)
    non_gold = [i for i in range(n_paras) if i not in gset]
    gold_perm = list(gold)
    rng.shuffle(gold_perm)

    # Consolidated: place gold block together at random spot among non-gold
    ins = int(rng.integers(0, len(non_gold) + 1))
    consolidated = non_gold[:ins] + gold_perm + non_gold[ins:]

    # Scattered: spread gold passages across [0..n_paras-1] with small jitter
    anchors = np.linspace(0, n_paras - 1, len(gold_perm) + 2)[1:-1]
    chosen = []
    used = set()
    for a in anchors:
        cand = int(np.clip(round(a + rng.integers(-2, 3)), 0, n_paras - 1))
        while cand in used:
            cand = (cand + 1) % n_paras
        used.add(cand)
        chosen.append(cand)
    chosen.sort()
    scattered = [None] * n_paras
    for pos, gp in zip(chosen, gold_perm):
        scattered[pos] = gp
    it = iter(non_gold)
    for k in range(n_paras):
        if scattered[k] is None:
            scattered[k] = next(it)
    return consolidated, scattered


def pack_chunks(order: list[int], paras: list[str], tok_lens: list[int], c) -> list[dict]:
    """Greedy paragraph packing into chunks <= c tokens (or 1 passage/chunk if c == 'P')."""
    if c == "P":
        return [{"text": paras[p], "tok": tok_lens[p], "p_ids": {p}} for p in order]
    chunks = []
    cur_p, cur_tok = [], 0
    for p in order:
        tl = tok_lens[p]
        if cur_p and cur_tok + tl > c:
            chunks.append({"text": "\n".join(paras[x] for x in cur_p), "tok": cur_tok, "p_ids": set(cur_p)})
            cur_p, cur_tok = [p], tl
        else:
            cur_p.append(p)
            cur_tok += tl
    if cur_p:
        chunks.append({"text": "\n".join(paras[x] for x in cur_p), "tok": cur_tok, "p_ids": set(cur_p)})
    return chunks


def eval_budget_chunks(scores: np.ndarray, chunks: list[dict], gold_set: set[int], budgets: list[int]) -> dict[int, tuple[float, float]]:
    order = np.argsort(-scores)
    res = {}
    for B in budgets:
        used = 0
        cov = set()
        for ci in order:
            ct = chunks[ci]["tok"]
            if ct > B:
                continue
            if used + ct <= B:
                used += ct
                cov |= (chunks[ci]["p_ids"] & gold_set)
        comp = 1.0 if len(cov) == len(gold_set) else 0.0
        rec = len(cov) / len(gold_set)
        res[B] = (comp, rec)
    return res


def run_stage2_bm25(papers: list[dict], items: list[dict]) -> dict:
    log("Stage 2 (BM25) on QASPER val+test...")
    C_LIST = ["P", 128, 256, 512, 1024]
    BUDGETS = [512, 1024, 2048, 4096]
    # Store per-(c, B) arrays of consolidated & scattered Complete/Recall
    comp_con = {(c, B): [] for c in C_LIST for B in BUDGETS}
    comp_sca = {(c, B): [] for c in C_LIST for B in BUDGETS}
    rec_con = {(c, B): [] for c in C_LIST for B in BUDGETS}
    rec_sca = {(c, B): [] for c in C_LIST for B in BUDGETS}

    for qi, it in enumerate(items):
        pp = papers[it["pid"]]
        paras, tok_lens = pp["paras"], pp["tok_lens"]
        gset = set(it["gold"])
        rng = np.random.default_rng(42 + qi)
        con_ord, sca_ord = build_arms(len(paras), it["gold"], rng)

        for c in C_LIST:
            con_ck = pack_chunks(con_ord, paras, tok_lens, c)
            sca_ck = pack_chunks(sca_ord, paras, tok_lens, c)
            sc_con = bm25_scores(it["q"], [x["text"] for x in con_ck])
            sc_sca = bm25_scores(it["q"], [x["text"] for x in sca_ck])
            r_con = eval_budget_chunks(sc_con, con_ck, gset, BUDGETS)
            r_sca = eval_budget_chunks(sc_sca, sca_ck, gset, BUDGETS)
            for B in BUDGETS:
                comp_con[(c, B)].append(r_con[B][0])
                rec_con[(c, B)].append(r_con[B][1])
                comp_sca[(c, B)].append(r_sca[B][0])
                rec_sca[(c, B)].append(r_sca[B][1])

    grid = {}
    for c in C_LIST:
        for B in BUDGETS:
            cc = np.array(comp_con[(c, B)])
            cs = np.array(comp_sca[(c, B)])
            rc = np.array(rec_con[(c, B)])
            rs = np.array(rec_sca[(c, B)])
            grid[f"c{c}_B{B}"] = {
                "con_complete": round(float(cc.mean()), 4),
                "sca_complete": round(float(cs.mean()), 4),
                "penalty_complete": bootstrap_ci(cc - cs),
                "con_recall": round(float(rc.mean()), 4),
                "sca_recall": round(float(rs.mean()), 4),
                "penalty_recall": round(float((rc - rs).mean()), 4),
            }
    placebo_max = max(abs(grid[f"cP_B{B}"]["penalty_complete"]["diff"]) for B in BUDGETS)
    dose_cs = [128, 256, 512, 1024]
    dose_vals = [grid[f"c{c}_B2048"]["penalty_complete"]["diff"] for c in dose_cs]
    dose_r = float(np.corrcoef(dose_cs, dose_vals)[0, 1])
    pk = grid["c1024_B2048"]
    ratio_b2048 = pk["penalty_complete"]["diff"] / max(pk["penalty_recall"], 1e-6)
    log(
        f"  BM25 (n={len(items)}): placebo_max={placebo_max:.4f} | B=2048 dose [128..1024]={[round(x,3) for x in dose_vals]} (r={dose_r:+.3f}) | c=1024,B=2048 Con={pk['con_complete']:.3f} Sca={pk['sca_complete']:.3f} drop=-{pk['penalty_complete']['diff']:.3f} (Comp/Rec={ratio_b2048:.1f}x)"
    )
    return {
        "n_items": len(items),
        "placebo_max": round(float(placebo_max), 4),
        "dose_r_B2048": round(dose_r, 3),
        "complete_to_recall_ratio_c1024_B2048": round(float(ratio_b2048), 2),
        "grid": grid,
    }


def run_stage2_minilm(papers: list[dict], items: list[dict], minilm: LocalMiniLM) -> dict:
    """Controlled Stage 2 on validation split (~344 items) matching Table 8 subset size."""
    log(f"Stage 2 (all-MiniLM-L6-v2) on QASPER val (n={len(items)})...")
    C_LIST = ["P", 128, 256, 512, 1024]
    BUDGETS = [512, 1024, 2048, 4096]

    # Collect unique texts to encode once
    q_embs = minilm.encode([it["q"] for it in items], batch_size=256, max_length=256)
    unique_texts = {}
    built_arms = []
    for qi, it in enumerate(items):
        pp = papers[it["pid"]]
        paras, tok_lens = pp["paras"], pp["tok_lens"]
        rng = np.random.default_rng(42 + qi)
        con_ord, sca_ord = build_arms(len(paras), it["gold"], rng)
        per_c = {}
        for c in C_LIST:
            con_ck = pack_chunks(con_ord, paras, tok_lens, c)
            sca_ck = pack_chunks(sca_ord, paras, tok_lens, c)
            for ck in con_ck + sca_ck:
                if ck["text"] not in unique_texts:
                    unique_texts[ck["text"]] = len(unique_texts)
                ck["tid"] = unique_texts[ck["text"]]
            per_c[c] = (con_ck, sca_ck)
        built_arms.append(per_c)

    all_txt = [None] * len(unique_texts)
    for t, idx in unique_texts.items():
        all_txt[idx] = t
    log(f"  Encoding {len(all_txt)} unique chunks with MiniLM...")
    chunk_embs = minilm.encode(all_txt, batch_size=256, max_length=256)

    comp_con = {(c, B): [] for c in C_LIST for B in BUDGETS}
    comp_sca = {(c, B): [] for c in C_LIST for B in BUDGETS}
    rec_con = {(c, B): [] for c in C_LIST for B in BUDGETS}
    rec_sca = {(c, B): [] for c in C_LIST for B in BUDGETS}

    for qi, it in enumerate(items):
        qv = q_embs[qi]
        gset = set(it["gold"])
        for c in C_LIST:
            con_ck, sca_ck = built_arms[qi][c]
            sc_con = (chunk_embs[[x["tid"] for x in con_ck]] @ qv).numpy()
            sc_sca = (chunk_embs[[x["tid"] for x in sca_ck]] @ qv).numpy()
            r_con = eval_budget_chunks(sc_con, con_ck, gset, BUDGETS)
            r_sca = eval_budget_chunks(sc_sca, sca_ck, gset, BUDGETS)
            for B in BUDGETS:
                comp_con[(c, B)].append(r_con[B][0])
                rec_con[(c, B)].append(r_con[B][1])
                comp_sca[(c, B)].append(r_sca[B][0])
                rec_sca[(c, B)].append(r_sca[B][1])

    grid = {}
    for c in C_LIST:
        for B in BUDGETS:
            cc = np.array(comp_con[(c, B)])
            cs = np.array(comp_sca[(c, B)])
            rc = np.array(rec_con[(c, B)])
            rs = np.array(rec_sca[(c, B)])
            grid[f"c{c}_B{B}"] = {
                "con_complete": round(float(cc.mean()), 4),
                "sca_complete": round(float(cs.mean()), 4),
                "penalty_complete": bootstrap_ci(cc - cs),
                "con_recall": round(float(rc.mean()), 4),
                "sca_recall": round(float(rs.mean()), 4),
                "penalty_recall": round(float((rc - rs).mean()), 4),
            }
    placebo_max = max(abs(grid[f"cP_B{B}"]["penalty_complete"]["diff"]) for B in BUDGETS)
    dose_cs = [128, 256, 512, 1024]
    dose_vals = [grid[f"c{c}_B2048"]["penalty_complete"]["diff"] for c in dose_cs]
    dose_r = float(np.corrcoef(dose_cs, dose_vals)[0, 1])
    pk = grid["c1024_B2048"]
    log(
        f"  MiniLM (n={len(items)}): placebo_max={placebo_max:.4f} | B=2048 dose [128..1024]={[round(x,3) for x in dose_vals]} (r={dose_r:+.3f}) | c=1024,B=2048 drop=-{pk['penalty_complete']['diff']:.3f}"
    )
    return {"n_items": len(items), "placebo_max": round(float(placebo_max), 4), "dose_r_B2048": round(dose_r, 3), "grid": grid}


# ---------------------------------------------------------------------------
# Stage 4: Mitigation on Unmodified QASPER Documents
# ---------------------------------------------------------------------------
def span_select_doc(scores: np.ndarray, tok_lens: list[int], gold: set[int], alpha: float, w: int, budgets: list[int], random_nbr_seed: int | None = None) -> dict[int, float]:
    """Span selection from Fragmentation Sec 3.5: in-doc z-score -> neighbor sum r_i -> contiguous spans [1..w] by pos-evidence/tok."""
    n = len(scores)
    mu = float(scores.mean())
    sd = max(float(scores.std()), 1e-6)
    z = (scores - mu) / sd

    r = np.empty(n, dtype=np.float64)
    if random_nbr_seed is None:
        for i in range(n):
            nbr = (z[i - 1] if i > 0 else 0.0) + (z[i + 1] if i + 1 < n else 0.0)
            r[i] = z[i] + alpha * nbr
    else:
        rng = np.random.default_rng(random_nbr_seed)
        for i in range(n):
            cands = [j for j in range(n) if abs(j - i) > 1]
            if len(cands) >= 2:
                picks = rng.choice(cands, size=2, replace=False)
                nbr = z[picks[0]] + z[picks[1]]
            elif len(cands) == 1:
                nbr = z[cands[0]]
            else:
                nbr = 0.0
            r[i] = z[i] + alpha * nbr

    # Build contiguous candidate spans S_{a:b} of length 1..w
    pos_r = np.maximum(r, 0.0)
    prefix_r = np.r_[0.0, np.cumsum(pos_r)]
    prefix_t = np.r_[0, np.cumsum(tok_lens)]
    cands = []
    for a in range(n):
        for span_len in range(1, w + 1):
            b = a + span_len
            if b > n:
                break
            tok_s = int(prefix_t[b] - prefix_t[a])
            if tok_s <= 0:
                continue
            gain = float(prefix_r[b] - prefix_r[a])
            density = gain / tok_s if gain > 0 else float(r[a:b].max()) / max(tok_s, 1) - 1e3
            cands.append((density, a, b, tok_s))
    cands.sort(key=lambda x: -x[0])

    out = {}
    for B in budgets:
        used_tok = 0
        taken = np.zeros(n, dtype=bool)
        cov = set()
        for _, a, b, tok_s in cands:
            if tok_s > B or used_tok + tok_s > B:
                continue
            if taken[a:b].any():
                continue
            taken[a:b] = True
            used_tok += tok_s
            cov |= (set(range(a, b)) & gold)
        out[B] = 1.0 if len(cov) == len(gold) else 0.0
    return out


def flat_select_doc(scores: np.ndarray, tok_lens: list[int], gold: set[int], budgets: list[int]) -> dict[int, float]:
    order = np.argsort(-scores)
    out = {}
    for B in budgets:
        used = 0
        cov = set()
        for i in order:
            tl = tok_lens[i]
            if tl > B:
                continue
            if used + tl <= B:
                used += tl
                if i in gold:
                    cov.add(int(i))
        out[B] = 1.0 if len(cov) == len(gold) else 0.0
    return out


def oracle_select_doc(tok_lens: list[int], gold: set[int], budgets: list[int]) -> dict[int, float]:
    # Minimum tokens needed to include all gold passages
    min_req = sum(tok_lens[i] for i in gold)
    return {B: (1.0 if min_req <= B and all(tok_lens[i] <= B for i in gold) else 0.0) for B in budgets}


def run_stage4_qasper(val_papers, val_items, test_papers, test_items, encoder, model_name: str, is_jina: bool) -> dict:
    log(f"Stage 4 Mitigation on QASPER ({model_name}): val={len(val_items)} test={len(test_items)}...")
    BUDGETS = [1024, 2048, 4096]

    def encode_papers_and_items(papers, items):
        # Collect passage texts and ±1 neighbor-concat texts per paper
        p_texts, n_texts, offsets = [], [], []
        off = 0
        for pp in papers:
            paras = pp["paras"]
            offsets.append((off, off + len(paras)))
            for i, p in enumerate(paras):
                p_texts.append(p)
                lo, hi = max(0, i - 1), min(len(paras), i + 2)
                n_texts.append("\n".join(paras[lo:hi]))
            off += len(paras)
        kw = {"task": "passage", "max_length": 1024} if is_jina else {"batch_size": 256, "max_length": 256}
        kw_q = {"task": "query", "max_length": 512} if is_jina else {"batch_size": 256, "max_length": 256}
        kw_n = {"task": "passage", "max_length": 1024} if is_jina else {"batch_size": 256, "max_length": 512}
        E_p = encoder.encode(p_texts, **kw)
        E_n = encoder.encode(n_texts, **kw_n)
        Q = encoder.encode([it["q"] for it in items], **kw_q)
        return E_p, E_n, Q, offsets

    val_Ep, _, val_Q, val_off = encode_papers_and_items(val_papers, val_items)
    # Grid search (alpha, w) on val for SpanSelection
    best_cfg = (0.3, 3)
    best_val_score = -1.0
    for alpha in (0.0, 0.3, 0.6):
        for w in (2, 3):
            vals = []
            for qi, it in enumerate(val_items):
                a, b = val_off[it["pid"]]
                sc = (val_Ep[a:b] @ val_Q[qi]).numpy()
                r = span_select_doc(sc, val_papers[it["pid"]]["tok_lens"], set(it["gold"]), alpha, w, BUDGETS)
                vals.append(np.mean([r[B] for B in BUDGETS]))
            m = float(np.mean(vals))
            if m > best_val_score:
                best_val_score = m
                best_cfg = (alpha, w)
    log(f"  Val tuned SpanSelection cfg: alpha={best_cfg[0]}, w={best_cfg[1]} (val mean={best_val_score:.4f})")

    # Evaluate held-out test
    test_Ep, test_En, test_Q, test_off = encode_papers_and_items(test_papers, test_items)
    methods = ["Flat", "Span", "Placebo", "MultiRep", "Oracle"]
    scores_by = {m: {B: [] for B in BUDGETS} for m in methods}

    for qi, it in enumerate(test_items):
        pid = it["pid"]
        a, b = test_off[pid]
        tok_lens = test_papers[pid]["tok_lens"]
        gset = set(it["gold"])
        s_self = (test_Ep[a:b] @ test_Q[qi]).numpy()
        s_nbr = (test_En[a:b] @ test_Q[qi]).numpy()
        # Multi-rep match-time calibrated soft max (in-doc z-score max)
        z_self = (s_self - s_self.mean()) / max(float(s_self.std()), 1e-6)
        z_nbr = (s_nbr - s_nbr.mean()) / max(float(s_nbr.std()), 1e-6)
        s_multi = np.maximum(z_self, z_nbr)

        r_flat = flat_select_doc(s_self, tok_lens, gset, BUDGETS)
        r_span = span_select_doc(s_self, tok_lens, gset, best_cfg[0], best_cfg[1], BUDGETS)
        r_plac = span_select_doc(s_self, tok_lens, gset, best_cfg[0], best_cfg[1], BUDGETS, random_nbr_seed=123 + qi)
        r_multi = flat_select_doc(s_multi, tok_lens, gset, BUDGETS)
        r_orac = oracle_select_doc(tok_lens, gset, BUDGETS)

        for B in BUDGETS:
            scores_by["Flat"][B].append(r_flat[B])
            scores_by["Span"][B].append(r_span[B])
            scores_by["Placebo"][B].append(r_plac[B])
            scores_by["MultiRep"][B].append(r_multi[B])
            scores_by["Oracle"][B].append(r_orac[B])

    out = {"tuned_cfg": {"alpha": best_cfg[0], "w": best_cfg[1]}, "n_test": len(test_items), "by_budget": {}}
    for B in BUDGETS:
        b_res = {}
        f_arr = np.array(scores_by["Flat"][B])
        for m in methods:
            arr = np.array(scores_by[m][B])
            b_res[m] = round(float(arr.mean()), 4)
        b_res["Span_minus_Flat"] = bootstrap_ci(np.array(scores_by["Span"][B]) - f_arr)
        b_res["MultiRep_minus_Flat"] = bootstrap_ci(np.array(scores_by["MultiRep"][B]) - f_arr)
        b_res["Placebo_minus_Flat"] = bootstrap_ci(np.array(scores_by["Placebo"][B]) - f_arr)
        out["by_budget"][str(B)] = b_res
        log(
            f"  QASPER test B={B}: Flat={b_res['Flat']:.3f} | Span={b_res['Span']:.3f} ({b_res['Span_minus_Flat']['diff']:+.3f}) | Placebo={b_res['Placebo']:.3f} | MultiRep={b_res['MultiRep']:.3f} ({b_res['MultiRep_minus_Flat']['diff']:+.3f}) | Oracle={b_res['Oracle']:.3f}"
        )
    return out


# ---------------------------------------------------------------------------
# Part B: ConTEB 5 + NitiBench with jina-v3
# ---------------------------------------------------------------------------
def load_6set(name: str):
    if name == "niti":
        N = json.loads((DATA / "niti_chunk.json").read_text(encoding="utf-8"))
        docs = [[s["text"] for s in law["sections"]] for law in N["laws"]]
        labels = [s["idx"] for law in N["laws"] for s in law["sections"]]
        return docs, labels, [q["q"] for q in N["questions"]], [set(q["gold"]) for q in N["questions"]]
    D = json.loads((DATA / "conteb.json").read_text(encoding="utf-8"))[name]
    by: dict[str, list] = {}
    for r in D["docs"]:
        d, c = r["chunk_id"].rsplit("_", 1)
        by.setdefault(d, []).append((int(c), r["chunk_id"], r["chunk"]))
    docs, labels = [], []
    for items in by.values():
        items.sort()
        docs.append([ch for _, _, ch in items])
        labels += [cid for _, cid, _ in items]
    qs = D["queries"]
    if len(qs) > MAXQ:
        idx = np.random.default_rng(0).choice(len(qs), MAXQ, replace=False)
        qs = [qs[i] for i in sorted(idx)]
    return docs, labels, [q["query"] for q in qs], [{q["chunk_id"]} for q in qs]


def score_ranking(S: torch.Tensor, labels: np.ndarray, gold: list[set], kind: str) -> np.ndarray:
    top = S.topk(min(10, S.shape[1]), dim=1).indices.cpu().numpy()
    out = np.zeros(len(gold), dtype=np.float64)
    for qi, (r, g) in enumerate(zip(top, gold)):
        if kind == "mrr":
            for rank, idx in enumerate(r, 1):
                if labels[idx] in g:
                    out[qi] = 1.0 / rank
                    break
        else:
            dcg = sum(1.0 / math.log2(rank + 1) for rank, idx in enumerate(r, 1) if labels[idx] in g)
            idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(10, len(g)) + 1))
            out[qi] = dcg / idcg if idcg > 0 else 0.0
    return out


def zmax_sampled(S1: torch.Tensor, S2: torch.Tensor, n_samp: int = 1000, seed: int = 0) -> torch.Tensor:
    """Identical z-max protocol to REPORT 4.3 (random 1,000 global + union top-100)."""
    Q, M = S1.shape
    rng = np.random.default_rng(seed)
    samp = torch.tensor(rng.choice(M, size=min(n_samp, M), replace=False), device=S1.device)
    top1 = S1.topk(min(100, M), dim=1).indices
    top2 = S2.topk(min(100, M), dim=1).indices

    out = torch.full_like(S1, -1e9)
    for q in range(Q):
        idx = torch.unique(torch.cat([samp, top1[q], top2[q]]))
        a = S1[q, idx]
        b = S2[q, idx]
        za = (a - a.mean()) / a.std(unbiased=False).clamp(min=1e-6)
        zb = (b - b.mean()) / b.std(unbiased=False).clamp(min=1e-6)
        out[q, idx] = torch.maximum(za, zb)
    return out


def run_6set_jina3(jina: LocalJina3) -> dict:
    log("Part B: ConTEB 5 + NitiBench with jina-v3 (Naive vs SpanScore vs MultiRep ±1 z-max)...")
    res = {}
    for name in ALL6:
        t0 = time.time()
        docs, labels_list, queries, gold = load_6set(name)
        labels = np.array(labels_list, dtype=object)
        kind = "mrr" if name == "niti" else "ndcg"

        # Flatten chunks + build ±1 neighbor concatenated text (within same doc)
        flat_self, flat_nbr, doc_slices = [], [], []
        off = 0
        for d in docs:
            m = len(d)
            doc_slices.append((off, off + m))
            for i, txt in enumerate(d):
                flat_self.append(txt)
                lo, hi = max(0, i - 1), min(m, i + 2)
                flat_nbr.append("\n".join(d[lo:hi]))
            off += m

        Q_e = jina.encode(queries, task="query", max_length=512).to(DEV)
        E_self = jina.encode(flat_self, task="passage", max_length=1024).to(DEV)
        E_nbr = jina.encode(flat_nbr, task="passage", max_length=2048).to(DEV)

        S_self = Q_e @ E_self.T
        S_nbr = Q_e @ E_nbr.T

        # Method 1: Naive
        m_naive = 100.0 * score_ranking(S_self, labels, gold, kind)

        # Method 2: Frag-SpanScore (apply in-doc neighbor smoothing r_i = z_doc(s_i) + 0.3*(z_{i-1}+z_{i+1}),
        # then z-fuse 0.5*z_glob(s_self) + 0.5*r_i so cross-doc scale is preserved)
        S_span = torch.empty_like(S_self)
        s_glob_z = (S_self - S_self.mean(dim=1, keepdim=True)) / S_self.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
        for a, b in doc_slices:
            blk = S_self[:, a:b]
            if b - a <= 1:
                S_span[:, a:b] = s_glob_z[:, a:b]
                continue
            z_d = (blk - blk.mean(dim=1, keepdim=True)) / blk.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
            r_d = z_d.clone()
            r_d[:, 1:] += 0.3 * z_d[:, :-1]
            r_d[:, :-1] += 0.3 * z_d[:, 1:]
            S_span[:, a:b] = 0.5 * s_glob_z[:, a:b] + 0.5 * r_d
        m_span = 100.0 * score_ranking(S_span, labels, gold, kind)

        # Method 3: MultiRep ±1 z-max
        S_multi = zmax_sampled(S_self, S_nbr, 1000)
        m_multi = 100.0 * score_ranking(S_multi, labels, gold, kind)

        c_span = bootstrap_ci(m_span - m_naive)
        c_multi = bootstrap_ci(m_multi - m_naive)
        elapsed = time.time() - t0
        res[name] = {
            "metric": "MRR@10" if kind == "mrr" else "nDCG@10",
            "n_chunks": len(flat_self),
            "n_queries": len(queries),
            "Naive": round(float(m_naive.mean()), 2),
            "Frag_SpanScore": round(float(m_span.mean()), 2),
            "Frag_MultiRep_zmax": round(float(m_multi.mean()), 2),
            "SpanScore_minus_Naive": c_span,
            "MultiRep_minus_Naive": c_multi,
            "elapsed_sec": round(elapsed, 1),
        }
        log(
            f"  {name:14s}: Naive={res[name]['Naive']:5.1f} | SpanScore={res[name]['Frag_SpanScore']:5.1f} ({c_span['diff']:+.1f}) | MultiRep(±1 zmax)={res[name]['Frag_MultiRep_zmax']:5.1f} ({c_multi['diff']:+.1f}) | {elapsed:.1f}s"
        )
        del Q_e, E_self, E_nbr, S_self, S_nbr, S_span, S_multi
        torch.cuda.empty_cache()

    res["summary"] = {
        "conteb5_mean": {
            k: round(float(np.mean([res[s][k] for s in CONTEB5])), 2)
            for k in ("Naive", "Frag_SpanScore", "Frag_MultiRep_zmax")
        },
        "all6_mean": {
            k: round(float(np.mean([res[s][k] for s in ALL6])), 2)
            for k in ("Naive", "Frag_SpanScore", "Frag_MultiRep_zmax")
        },
    }
    log(f"  ALL6 Mean: Naive={res['summary']['all6_mean']['Naive']:.1f} | SpanScore={res['summary']['all6_mean']['Frag_SpanScore']:.1f} | MultiRep={res['summary']['all6_mean']['Frag_MultiRep_zmax']:.1f}")
    return res


def main():
    log(f"Start R68 Evidence Fragmentation repro (part={PART}) on device={DEV}")
    out = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else {}
    out["paper"] = "fragmentation2026 (Aloteibi, Information 2026, doi:10.3390/info17111129)"

    if PART in ("all", "prep_minilm"):
        tok_minilm = AutoTokenizer.from_pretrained(MINILM_ID, local_files_only=True)
        val_papers, val_items = load_qasper_split("qasper_validation.parquet", tok_minilm)
        test_papers, test_items = load_qasper_split("qasper_test.parquet", tok_minilm)
        log(f"Loaded QASPER: val=({len(val_papers)} docs, {len(val_items)} >=2-gold Q), test=({len(test_papers)} docs, {len(test_items)} >=2-gold Q)")
        Q_CACHE.write_text(json.dumps({"val_papers": val_papers, "val_items": val_items, "test_papers": test_papers, "test_items": test_items}, ensure_ascii=False), encoding="utf-8")

        all_papers = val_papers + test_papers
        all_items = val_items + [{**it, "pid": it["pid"] + len(val_papers)} for it in test_items]
        out["stage2_bm25_qasper"] = run_stage2_bm25(all_papers, all_items)

        minilm = LocalMiniLM()
        out["stage2_minilm_qasper_val"] = run_stage2_minilm(val_papers, val_items, minilm)
        out["stage4_minilm_qasper"] = run_stage4_qasper(val_papers, val_items, test_papers, test_items, minilm, "all-MiniLM-L6-v2", is_jina=False)
        out["minilm_elapsed_sec"] = round(time.time() - T0, 1)
        del minilm
        gc.collect()
        torch.cuda.empty_cache()
        OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    if PART in ("all", "jina3"):
        qc = json.loads(Q_CACHE.read_text(encoding="utf-8"))
        val_papers, val_items, test_papers, test_items = qc["val_papers"], qc["val_items"], qc["test_papers"], qc["test_items"]
        jina3 = LocalJina3()
        out["stage4_jina3_qasper"] = run_stage4_qasper(val_papers, val_items, test_papers, test_items, jina3, "jina-embeddings-v3", is_jina=True)
        out["bench_6set_jina3"] = run_6set_jina3(jina3)
        out["jina3_elapsed_sec"] = round(time.time() - T0, 1)
        del jina3
        gc.collect()
        torch.cuda.empty_cache()
        if Q_CACHE.exists():
            Q_CACHE.unlink()

    out["total_elapsed_sec"] = round(float(out.get("minilm_elapsed_sec", 0)) + float(out.get("jina3_elapsed_sec", 0)), 1)
    OUT_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    mode = "a" if PART == "jina3" and LOG_FILE.exists() else "w"
    with LOG_FILE.open(mode, encoding="utf-8") as lf:
        lf.write("\n".join(_log_lines) + "\n")
    log(f"Saved {OUT_FILE} and {LOG_FILE}")


if __name__ == "__main__":
    main()
