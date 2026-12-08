"""Reproduction of "Late Chunking" (Günther et al., arXiv:2409.04701v3).

โค้ดนี้ทำตาม repo ทางการ github.com/jina-ai/late-chunking (commit 1d3bb02) ให้ใกล้ที่สุด
แต่เขียนใหม่ให้ batch บน GPU ได้ และไม่ต้องพึ่ง mteb รุ่นเก่า จุดที่ต่างจาก repo ทางการเขียนไว้ใน
docstring ของแต่ละฟังก์ชัน (ค้นคำว่า "ต่างจาก official")

ส่วนประกอบ
  - Embedder          : โหลดโมเดล 3 ตัวใน paper (J2s, J3, Nom) + encode แบบ naive / late / long late
  - chunkers          : fixed / sentences / semantic (คืน token span เหมือน chunking.py ทางการ)
  - data loaders      : BeIR (mteb/*) และ LongEmbed (dwzhu/LongEmbed) ที่ revision เดียวกับ repo ทางการ
  - evaluate_ndcg     : chunk ranking -> doc ranking (max) -> nDCG@10 แบบ trec_eval / pytrec_eval
  - run_retrieval     : รวมทุกอย่าง + cache ผลเป็น JSON ใน results/
"""
from __future__ import annotations

import bisect
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from benchmarks.common.paths import CACHE_DIR, RESULTS_DIR

RESULTS = RESULTS_DIR / "late_chunking"  # per-config result cache of run_retrieval()
CACHE = CACHE_DIR / "late_chunking"      # semantic-chunker boundaries
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# โมเดล
# ---------------------------------------------------------------------------
# instruction prefix ตาม wrappers.py ทางการ (J2s ไม่มี, Nom ใช้ search_*, J3 ใช้ task instruction ของโมเดล)
MODELS = {
    "J2s": dict(name="jinaai/jina-embeddings-v2-small-en", q_instr="", d_instr=""),
    "J2b": dict(name="jinaai/jina-embeddings-v2-base-en", q_instr="", d_instr=""),  # ใช้ใน Table 1 เท่านั้น
    "Nom": dict(name="nomic-ai/nomic-embed-text-v1", q_instr="search_query: ", d_instr="search_document: "),
    "J3": dict(
        name="jinaai/jina-embeddings-v3",
        q_instr="Represent the query for retrieving evidence documents: ",
        d_instr="Represent the document for retrieval: ",
    ),
}
# งบ token ต่อ batch (padding รวม) ปรับตามขนาดโมเดลให้พอดี VRAM 16GB
TOKEN_BUDGET = {"J2s": 65536, "J2b": 32768, "Nom": 32768, "J3": 16384}


class Embedder:
    def __init__(self, key: str):
        cfg = MODELS[key]
        self.key, self.name = key, cfg["name"]
        self.q_instr, self.d_instr = cfg["q_instr"], cfg["d_instr"]
        self.tok = AutoTokenizer.from_pretrained(self.name, trust_remote_code=True)
        assert self.tok.is_fast
        # โหลดแบบเดียวกับ repo ทางการ (ไม่กำหนด dtype): J2s/Nom ได้ fp32, J3 ได้ bf16 ตาม config ของโมเดล
        self.model = AutoModel.from_pretrained(self.name, trust_remote_code=True).to(DEVICE).eval()
        self.budget = TOKEN_BUDGET[key]
        self.n_instr = len(self.tok(self.d_instr, add_special_tokens=False)["input_ids"]) if self.d_instr else 0

    # -- forward ------------------------------------------------------------
    @torch.no_grad()
    def forward(self, input_ids, attention_mask, task="passage"):
        kw = {}
        if self.key == "J3":  # J3 เลือก LoRA adapter ตาม task (wrappers.py: forward ใช้ retrieval.passage)
            tid = self.model._adaptation_map["retrieval.query" if task == "query" else "retrieval.passage"]
            kw["adapter_mask"] = torch.full((input_ids.shape[0],), tid, dtype=torch.int32, device=input_ids.device)
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, **kw)
        return out[0].float()

    def _batches(self, lengths):
        # จัด batch ตามความยาว (เรียงยาวไปสั้น) ไม่ให้เกินงบ token
        # และจำกัด B*L^2 เพราะโมเดล jina/nomic คำนวณ attention แบบเต็ม (หน่วยความจำโต L^2)
        order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
        batch, mx = [], 0
        for i in order:
            m = max(mx, lengths[i])
            if batch and (m * (len(batch) + 1) > self.budget or m * m * (len(batch) + 1) > 8192 * 8192):
                yield batch
                batch, m = [], lengths[i]
            batch.append(i)
            mx = m
        if batch:
            yield batch

    def _pad(self, seqs):
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s)
            mask[j, : len(s)] = 1
        return ids.to(DEVICE), mask.to(DEVICE)

    # -- naive / query: mean pooling ทั้งข้อความ (เหมือน model.encode ของแต่ละโมเดล) -----------
    @torch.no_grad()
    def encode(self, texts, task="passage", max_length=8192):
        """embedding ปกติ: instr + text, มี special token, mean pool ทุก token แล้ว normalize"""
        instr = self.q_instr if task == "query" else self.d_instr
        ids = []
        for i in range(0, len(texts), 4096):
            ids += self.tok([instr + t for t in texts[i : i + 4096]], truncation=True, max_length=max_length)["input_ids"]
        out = None
        for b in self._batches([len(x) for x in ids]):
            inp, mask = self._pad([ids[i] for i in b])
            h = self.forward(inp, mask, task)
            m = mask.unsqueeze(-1).float()
            e = F.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu()
            if out is None:
                out = torch.empty((len(texts), e.shape[1]))
            out[b] = e
        return out

    # -- late chunking -------------------------------------------------------
    @torch.no_grad()
    def late_chunking(self, texts, spans_per_doc, truncate=None, llc_embed_size=0, llc_overlap=256):
        """Late chunking ตาม mteb_chunked_eval.py ทางการ

        texts         : ข้อความเอกสาร (ยังไม่ใส่ instruction)
        spans_per_doc : token span ของ chunk (นับบน text อย่างเดียว ไม่มี special token) จาก chunker
        truncate      : None = ไม่ตัด, ตัวเลข = truncation=True, max_length=truncate (ใช้ใน Figure 3)
        llc_embed_size: > 0 = Long Late Chunking แบบ _embed_with_overlap ทางการ

        ขยาย span ตาม _extend_special_tokens ทางการ: chunk แรกรวม [CLS] + instruction, chunk สุดท้ายรวม [SEP]
        คืน list ของ tensor [n_chunks_i, dim] (normalize แล้ว) ต่อเอกสาร

        ต่างจาก official: ถ้า truncate=None และไม่ใช้ long late chunking เราตัดที่ 8192 token
        (ทางการไม่ตัด แต่ ALiBi ของ jina-v2 สร้างไว้แค่ 8192 ตำแหน่ง จึงรันเอกสารที่ยาวกว่านี้ไม่ได้
        มีผลเฉพาะ TRECCOVID ซึ่งมีไม่กี่เอกสารที่ยาวเกิน 8192)
        """
        if truncate is None and llc_embed_size == 0:
            truncate = 8192
        ids = []
        for i in range(0, len(texts), 2048):
            ids += self.tok(
                [self.d_instr + t for t in texts[i : i + 2048]],
                truncation=truncate is not None,
                max_length=truncate,
            )["input_ids"]
        ann = [extend_special_tokens(s, self.n_instr) for s in spans_per_doc]
        out = [None] * len(texts)

        def pool(h, spans, n_tok):
            # chunked_pooling ทางการ: ถ้ามี max_length ให้ตัด span ที่เกินทิ้ง / หด end ลง
            if truncate is not None:
                spans = [(s, min(e, truncate - 1)) for s, e in spans if s < truncate - 1]
            spans = [(s, min(e, n_tok)) for s, e in spans]  # กัน span เกินจริง (ต่างจาก official เล็กน้อย: official จะได้ nan)
            spans = [(s, e) for s, e in spans if e - s >= 1]
            if not spans:
                return torch.empty((0, h.shape[-1]))
            cs = torch.cat([torch.zeros_like(h[:1]), h.cumsum(0)])  # prefix sum ทำ mean ทุก span ได้ในครั้งเดียว
            s = torch.tensor([a for a, _ in spans], device=h.device)
            e = torch.tensor([b for _, b in spans], device=h.device)
            return F.normalize((cs[e] - cs[s]) / (e - s).unsqueeze(-1), dim=-1).cpu()

        if llc_embed_size > 0:
            # Long Late Chunking ทางการ (_embed_with_overlap): หน้าต่าง llc_embed_size ขยับทีละ embed-overlap
            # หน้าต่างแรกเก็บทั้งหมด หน้าต่างถัดไปทิ้ง overlap token แรก ไม่มีการเติม [CLS]/[SEP] ให้หน้าต่างกลาง
            for d, x in enumerate(ids):
                n = len(x)
                if n > llc_embed_size:
                    idx = [(i, min(i + llc_embed_size, n)) for i in range(0, n, llc_embed_size - llc_overlap)]
                else:
                    idx = [(0, n)]
                parts = []
                for a, b in idx:
                    inp = torch.tensor([x[a:b]], device=DEVICE)
                    h = self.forward(inp, torch.ones_like(inp))[0]
                    parts.append(h[llc_overlap:] if a > 0 else h)
                h = torch.cat(parts)
                out[d] = pool(h, ann[d], h.shape[0])
            return out

        for b in self._batches([len(x) for x in ids]):
            inp, mask = self._pad([ids[i] for i in b])
            h = self.forward(inp, mask)
            for j, d in enumerate(b):
                out[d] = pool(h[j], ann[d], len(ids[d]))
        return out


def extend_special_tokens(annotations, n_instruction_tokens=0):
    """_extend_special_tokens ทางการ (include_prefix=True, include_sep=True)"""
    new = []
    for i, (s, e) in enumerate(annotations):
        left_offset = 1 + n_instruction_tokens
        left = s + (left_offset if i > 0 else 0)
        right = e + left_offset + (1 if i + 1 == len(annotations) else 0)
        new.append((left, right))
    return new


# ---------------------------------------------------------------------------
# Chunkers (คืน token span บนข้อความที่ไม่มี special token เหมือน chunking.py ทางการ)
# ---------------------------------------------------------------------------
def encode_offsets(tok, texts):
    """tokenize ทีละก้อน คืน list ของ encoding (มี .ids, .offsets, .tokens)"""
    encs = []
    for i in range(0, len(texts), 4096):
        encs += tok(texts[i : i + 4096], add_special_tokens=False, return_offsets_mapping=True).encodings
    return encs


def chunk_fixed(enc, chunk_size, overlap=0):
    """chunk_by_tokens ทางการ (overlap=0) / overlap > 0 ใช้กับ Table 6

    overlap: repo ทางการไม่มีโค้ดส่วนนี้ เรานิยามเอง: chunk ที่ i (i > 0) เริ่มก่อนขอบเดิม `overlap` token
    """
    n = len(enc.ids)
    return [(max(0, i - overlap) if i > 0 else 0, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def chunk_sentences(enc, n_sentences=5):
    """chunk_by_sentences ทางการ: จบประโยคที่ token '.', '!', '?' ที่ตามด้วยช่องว่าง/ท้ายข้อความ"""
    toks, offs = enc.tokens, enc.offsets
    n = len(toks)
    spans, start, count = [], 0, 0
    for i in range(n):
        if toks[i] in (".", "!", "?") and (n == i + 1 or offs[i][1] != offs[i + 1][0]):
            count += 1
            if count == n_sentences:
                spans.append((start, i + 1))
                start, count = i + 1, 0
    if n - start > 1:
        spans.append((start, n))
    return spans


def chunk_semantic(enc, char_spans):
    """chunk_semantically ทางการ: แปลง char span ของ node -> token span ด้วย bisect"""
    starts = [o[0] for o in enc.offsets]
    ends = [o[1] for o in enc.offsets]
    out = []
    for cs, ce in char_spans:
        a, b = bisect.bisect_left(starts, cs), bisect.bisect_right(ends, ce)
        if a < len(starts) and b <= len(starts):
            out.append((a, b))
        else:
            break
    return out


def semantic_char_spans(texts, embedder: Embedder, cache_name=None):
    """SemanticSplitterNodeParser ของ llama-index 0.11.10 (ค่า default: buffer_size=1, percentile 95)

    ต่างจาก official: ทางการเรียก splitter ทีละเอกสารและ embed ทีละประโยค (batch 1) ผ่าน HuggingFaceEmbedding
    ที่นี่ใช้ฟังก์ชันภายในตัวเดียวกันของ llama-index (sentence_splitter, _build_sentence_groups,
    _build_node_chunks) แต่ embed ประโยครวมทุกเอกสารเป็น batch เดียว ผลลัพธ์ควรเท่ากัน
    paper ระบุว่าใช้ jina-embeddings-v2-small คำนวณความคล้าย จึงใช้ J2s กับทุกโมเดล
    """
    path = CACHE / f"semantic_{cache_name}.pkl" if cache_name else None
    if path and path.exists():
        return pickle.load(open(path, "rb"))
    from llama_index.core.node_parser import SemanticSplitterNodeParser
    from llama_index.core.embeddings import MockEmbedding

    sp = SemanticSplitterNodeParser(embed_model=MockEmbedding(embed_dim=1))
    groups = []
    for t in texts:
        groups.append(sp._build_sentence_groups(sp.sentence_splitter(t)))
    flat = [g["combined_sentence"] for gs in groups for g in gs]
    print(f"  semantic: embed {len(flat):,} sentence groups with {embedder.key}")
    embs = embedder.encode(flat, "passage").numpy()
    out, k = [], 0
    for t, gs in zip(texts, groups):
        e = embs[k : k + len(gs)]
        k += len(gs)
        dist = [1 - float(np.dot(e[i], e[i + 1])) for i in range(len(gs) - 1)]  # cosine (normalize แล้ว)
        chunks = sp._build_node_chunks(gs, dist)
        # node.start_char_idx / end_char_idx: หาตำแหน่ง chunk ในข้อความตามลำดับ
        spans, pos = [], 0
        for c in chunks:
            a = t.find(c, pos)
            if a < 0:
                a = t.find(c)
            if a < 0:
                continue
            spans.append((a, a + len(c)))
            pos = a + len(c)
        out.append(spans)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(out, open(path, "wb"))
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
BEIR = {
    "SciFact": ("mteb/scifact", "0228b52cf27578f30900b9e5271d331663a030d7"),
    "NFCorpus": ("mteb/nfcorpus", "ec0fa4fe99da2ff19ca1214b7966684033a58814"),
    "FiQA": ("mteb/fiqa", "27a168819829fe9bcd655c2df245fb19452e8e06"),
    "TRECCOVID": ("mteb/trec-covid", "bb9466bac8153a0349341eb1b22e06409e78ef4e"),
}
LONGEMBED = {  # ชื่อใน paper -> (โฟลเดอร์ใน dwzhu/LongEmbed, revision, context_length)
    "NarrativeQA": ("narrativeqa", "10039a580487dacecf79db69166e17ace3ede392", None),
    "2WikiMultiHopQA": ("2wikimqa", "10039a580487dacecf79db69166e17ace3ede392", None),
    "SummScreenFD": ("summ_screen_fd", "10039a580487dacecf79db69166e17ace3ede392", None),
    "QMSum": ("qmsum", "10039a580487dacecf79db69166e17ace3ede392", None),
    "Needle-8192": ("needle", "6e346642246bfb4928c560ee08640dc84d074e8c", 8192),
    "Passkey-8192": ("passkey", "6e346642246bfb4928c560ee08640dc84d074e8c", 8192),
}


def _jsonl(repo, path, rev):
    with open(hf_hub_download(repo, path, repo_type="dataset", revision=rev), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_dataset(name):
    """คืน dict: doc_ids, titles (None ถ้าไม่มี), texts, queries {qid: text}, qrels {qid: {doc: rel}}"""
    if name in BEIR:
        repo, rev = BEIR[name]
        corpus = _jsonl(repo, "corpus.jsonl", rev)
        qrels = {}
        for r in _jsonl(repo, "qrels/test.jsonl", rev):
            qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
        queries = {str(r["_id"]): r["text"] for r in _jsonl(repo, "queries.jsonl", rev) if str(r["_id"]) in qrels}
        return dict(
            doc_ids=[str(d["_id"]) for d in corpus],
            titles=[d.get("title", "") for d in corpus],
            texts=[d["text"] for d in corpus],
            queries=queries,
            qrels=qrels,
        )
    folder, rev, ctx = LONGEMBED[name]
    keep = (lambda r: r.get("context_length") == ctx) if ctx else (lambda r: True)
    corpus = [r for r in _jsonl("dwzhu/LongEmbed", f"{folder}/corpus.jsonl", rev) if keep(r)]
    queries = {r["qid"]: r["text"] for r in _jsonl("dwzhu/LongEmbed", f"{folder}/queries.jsonl", rev) if keep(r)}
    qrels = {}
    for r in _jsonl("dwzhu/LongEmbed", f"{folder}/qrels.jsonl", rev):
        if keep(r):
            qrels[r["qid"]] = {r["doc_id"]: 1}
    return dict(doc_ids=[r["doc_id"] for r in corpus], titles=None, texts=[r["text"] for r in corpus],
                queries=queries, qrels=qrels)


def doc_texts(ds, tok=None, truncate=None):
    """ข้อความเอกสารที่ใช้จริง: BeIR = f"{title} {text}" (เหมือนทางการ), ตัดตาม _truncate_documents ถ้ามี truncate"""
    titles, texts = ds["titles"], list(ds["texts"])
    if truncate:
        # _truncate_documents ทางการ: นับ token ของ title + ' ' (รวม special) แล้วตัด text ให้เหลือ truncate - title_tokens
        title_tok = [0] * len(texts)
        if titles is not None:
            title_tok = [len(x) for x in tok([t + " " for t in titles], truncation=True, max_length=truncate)["input_ids"]]
        new = []
        for t, n in zip(texts, title_tok):
            enc = tok(t, return_offsets_mapping=True, truncation=True, max_length=truncate - n)
            new.append(t[: enc["offset_mapping"][-2][1]] if len(enc["offset_mapping"]) >= 2 else "")
        texts = new
    if titles is not None:
        return [f"{a} {b}" for a, b in zip(titles, texts)]
    return texts


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_ndcg(chunk_embs, chunk_doc, doc_ids, query_embs, qids, qrels, k=10):
    """chunk -> doc ranking (คะแนน doc = คะแนน chunk สูงสุด เหมือน get_doc_results ทางการ) แล้วคิด nDCG@k

    nDCG แบบ trec_eval (pytrec_eval 'ndcg_cut'): gain = relevance (ไม่ใช่ 2^rel-1), discount log2(rank+1),
    ideal จาก qrels ที่ rel > 0 ทุกตัว, ข้าม doc ที่ id ซ้ำกับ query (ignore_identical_ids=True)
    """
    C = chunk_embs.to(DEVICE)
    cd = chunk_doc.to(DEVICE)
    nd = len(doc_ids)
    did_index = {d: i for i, d in enumerate(doc_ids)}
    scores = []
    for a in range(0, len(qids), 64):
        Q = query_embs[a : a + 64].to(DEVICE)
        s = torch.full((Q.shape[0], nd), -float("inf"), device=DEVICE)
        for c in range(0, C.shape[0], 200_000):
            sim = Q @ C[c : c + 200_000].T
            s.scatter_reduce_(1, cd[c : c + 200_000].expand(Q.shape[0], -1), sim, reduce="amax")
        for j, q in enumerate(qids[a : a + 64]):
            if q in did_index:
                s[j, did_index[q]] = -float("inf")
        top = s.topk(min(k, nd), dim=1)
        for j, q in enumerate(qids[a : a + 64]):
            rel = qrels.get(q, {})
            got = [doc_ids[i] for i, v in zip(top.indices[j].tolist(), top.values[j].tolist()) if v > -float("inf")]
            dcg = sum(rel.get(d, 0) / math.log2(r + 2) for r, d in enumerate(got))
            ideal = sorted([v for v in rel.values() if v > 0], reverse=True)[:k]
            idcg = sum(v / math.log2(r + 2) for r, v in enumerate(ideal))
            scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Runner + cache
# ---------------------------------------------------------------------------
_EMB: dict[str, Embedder] = {}
_DS: dict[str, dict] = {}


def get_embedder(key):
    if key not in _EMB:
        for k in list(_EMB):  # เก็บไว้ทีละโมเดล ประหยัด VRAM
            del _EMB[k]
        torch.cuda.empty_cache()
        _EMB[key] = Embedder(key)
    return _EMB[key]


def get_dataset(name):
    if name not in _DS:
        _DS[name] = load_dataset(name)
    return _DS[name]


def result_path(exp, **cfg):
    tag = "_".join(f"{k}={v}" for k, v in cfg.items())
    return RESULTS / exp / f"{tag}.json"


def run_retrieval(exp, dataset, model, method, chunker, chunk_size=256, n_sentences=5, overlap=0,
                  truncate=None, llc_embed_size=0, llc_overlap=256, force=False, verbose=True):
    """รัน 1 config แล้ว cache ผลไว้ที่ results/<exp>/...json คืน dict ผล (nDCG@10 เป็น %)

    method : "naive" | "late"
    chunker: "fixed" | "sentences" | "semantic" | "none" (ไม่ chunk = ทั้งเอกสารเป็น chunk เดียว)
    """
    cfg = dict(dataset=dataset, model=model, method=method, chunker=chunker)
    if chunker == "fixed":
        cfg["size"] = chunk_size
    if chunker == "sentences":
        cfg["n"] = n_sentences
    if overlap:
        cfg["overlap"] = overlap
    if truncate:
        cfg["trunc"] = truncate
    if llc_embed_size:
        cfg["llc"] = f"{llc_embed_size}-{llc_overlap}"
    path = result_path(exp, **cfg)
    if path.exists() and not force:
        return json.load(open(path, encoding="utf-8"))

    t0 = time.time()
    ds, emb = get_dataset(dataset), get_embedder(model)
    texts = doc_texts(ds, emb.tok, truncate)
    encs = encode_offsets(emb.tok, texts)
    if chunker == "fixed":
        spans = [chunk_fixed(e, chunk_size, overlap) for e in encs]
    elif chunker == "sentences":
        spans = [chunk_sentences(e, n_sentences) for e in encs]
    elif chunker == "semantic":
        if model == "J2s":
            char_spans = semantic_char_spans(texts, emb, cache_name=f"{dataset}_{truncate}")
        else:  # ขอบ semantic คิดด้วย J2s เสมอ (cache ไว้แล้วจากรอบ J2s)
            char_spans = pickle.load(open(CACHE / f"semantic_{dataset}_{truncate}.pkl", "rb"))
        spans = [chunk_semantic(e, c) for e, c in zip(encs, char_spans)]
    elif chunker == "none":
        spans = [[(0, len(e.ids))] if len(e.ids) else [] for e in encs]
    else:
        raise ValueError(chunker)

    if method == "late":
        per_doc = emb.late_chunking(texts, spans, truncate=truncate, llc_embed_size=llc_embed_size, llc_overlap=llc_overlap)
        chunk_doc = torch.cat([torch.full((len(p),), i, dtype=torch.long) for i, p in enumerate(per_doc)])
        chunk_embs = torch.cat([p for p in per_doc if len(p)])
    else:
        # naive ทางการ: ข้อความ chunk = tokenizer.decode(token ของ chunk) แล้ว encode แยกทีละ chunk
        flat_ids, chunk_doc = [], []
        for i, (e, sp) in enumerate(zip(encs, spans)):
            for a, b in sp:
                if b > a:
                    flat_ids.append(e.ids[a:b])
                    chunk_doc.append(i)
        chunk_texts = []
        for i in range(0, len(flat_ids), 8192):
            chunk_texts += emb.tok.batch_decode(flat_ids[i : i + 8192])
        chunk_embs = emb.encode(chunk_texts, "passage")
        chunk_doc = torch.tensor(chunk_doc, dtype=torch.long)

    qids = list(ds["queries"])
    q_embs = emb.encode([ds["queries"][q] for q in qids], "query")
    ndcg = evaluate_ndcg(chunk_embs, chunk_doc, ds["doc_ids"], q_embs, qids, ds["qrels"])
    res = {**cfg, "ndcg@10": round(100 * ndcg, 2), "n_docs": len(texts), "n_chunks": int(chunk_embs.shape[0]),
           "n_queries": len(qids), "minutes": round((time.time() - t0) / 60, 2)}
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1)
    if verbose:
        print(f"  {path.parent.name}/{path.stem}: nDCG@10={res['ndcg@10']:.2f} ({res['n_chunks']:,} chunks, {res['minutes']:.1f} min)")
    return res


def load_results(exp):
    d = RESULTS / exp
    return [json.load(open(p, encoding="utf-8")) for p in sorted(d.glob("*.json"))] if d.exists() else []


# ---------------------------------------------------------------------------
# Table 1 (Berlin) และ Table 4 (ACME): ทำตาม examples.ipynb / explanatory_contextual_retrieval.py ทางการ
# ---------------------------------------------------------------------------
BERLIN = ("Berlin is the capital and largest city of Germany, both by area and by population. "
          "Its more than 3.85 million inhabitants make it the European Union's most populous city, "
          "as measured by population within city limits. The city is also one of the states of Germany, "
          "and is the third smallest state in the country in terms of area.")

# explanatory_contextual_retrieval.py: """...""".strip().replace("\n", "") ช่องว่างย่อหน้าจึงติดมาด้วย
ACME = (
    "The recent SEC filing provided insights into ACME Corp's performance for Q2 2023. "
    "    It highlighted a 3% revenue growth over the previous quarter. "
    "    The company, which had a revenue of $314 million in the prior quarter, showed steady progress. "
    "    They attributed this growth to strategic initiatives and operational efficiencies. "
    "    The report emphasized the company's resilience and ability to navigate market challenges, "
    "reflecting positively on their financial health and future prospects."
)
ACME_QUERY = "What is ACME Corp's revenue growth for Q2 2023?"


def _official_chunk_by_sentences(text, tok):
    """chunk_by_sentences ใน chunked_pooling/__init__.py (ใช้ใน examples.ipynb)
    span นับรวม [CLS] แล้ว และ chunk ที่ 2 เป็นต้นไปเริ่มที่ token '.' ของประโยคก่อนหน้า (พฤติกรรมของโค้ดทางการ)"""
    inputs = tok(text, return_offsets_mapping=True)
    dot, sep = tok.convert_tokens_to_ids("."), tok.sep_token_id
    offs, ids = inputs["offset_mapping"], inputs["input_ids"]
    pos = [(i, int(s + 1)) for i, (t, (s, e)) in enumerate(zip(ids, offs))
           if t == dot and (offs[i + 1][0] - offs[i][1] > 0 or ids[i + 1] == sep)]
    chunks = [text[x[1]:y[1]] for x, y in zip([(1, 0)] + pos[:-1], pos)]
    spans = [(x[0], y[0]) for x, y in zip([(1, 0)] + pos[:-1], pos)]
    return chunks, spans


@torch.no_grad()
def berlin_table(model_key):
    emb = get_embedder(model_key)
    chunks, spans = _official_chunk_by_sentences(BERLIN, emb.tok)
    inp = emb.tok(BERLIN, return_tensors="pt").to(DEVICE)
    h = emb.forward(inp["input_ids"], inp["attention_mask"])[0]
    late = F.normalize(torch.stack([h[s:e].mean(0) for s, e in spans]), dim=-1).cpu()
    naive = emb.encode(chunks, "passage")
    q = emb.encode(["Berlin"], "passage")[0]  # examples.ipynb ใช้ model.encode('Berlin') ไม่มี prefix
    return [dict(text=c.strip(), naive=float(n @ q), late=float(l @ q)) for c, n, l in zip(chunks, naive, late)]


CONTEXT_PROMPT = (
    "<document> \n        {{WHOLE_DOCUMENT}} \n        </document> \n"
    "        Here is the chunk we want to situate within the whole document \n"
    "        <chunk> \n        {{CHUNK_CONTENT}} \n        </chunk> \n"
    "        Please give a short succinct context to situate this chunk within the overall document "
    "for the purposes of improving search retrieval of the chunk. Answer only with the succinct context and nothing else."
)


@torch.no_grad()
def acme_table(model_key="J2s", llm_name=None):
    """Table 4: late / naive (และ contextual ถ้าให้ llm_name)

    late ตาม LateChunkingEmbedder ทางการ: Chunker('sentences', n_sentences=1) แล้ว pool span ตรงๆ
    บน output ที่มี [CLS] นำหน้า (ไม่ขยาย span) จึงเลื่อนไป 1 token เหมือนโค้ดทางการ
    contextual: paper ใช้ claude-3-haiku; โค้ดทางการ default เป็น microsoft/Phi-3.5-mini-instruct (local)
    ต่างจาก official: ถอดรหัสเฉพาะ token ที่ generate ใหม่และตัด special token ทิ้ง
    """
    emb = get_embedder(model_key)
    enc = encode_offsets(emb.tok, [ACME])[0]
    spans = chunk_sentences(enc, 1)
    chunks = [ACME[enc.offsets[a][0]:enc.offsets[b - 1][1]] for a, b in spans]
    inp = emb.tok(ACME, return_tensors="pt", truncation=True, max_length=8192).to(DEVICE)
    h = emb.forward(inp["input_ids"], inp["attention_mask"])[0]
    late = F.normalize(torch.stack([h[s:e].mean(0) for s, e in spans]), dim=-1).cpu()
    naive = emb.encode(chunks, "passage")
    q = emb.encode([ACME_QUERY], "query")[0]
    rows = [dict(chunk=c, late=float(l @ q), naive=float(n @ q)) for c, l, n in zip(chunks, late, naive)]
    if llm_name:
        from transformers import AutoModelForCausalLM
        ltok = AutoTokenizer.from_pretrained(llm_name)
        llm = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype=torch.bfloat16).to(DEVICE).eval()
        ctx_chunks = []
        for c in chunks:
            prompt = CONTEXT_PROMPT.replace("{{WHOLE_DOCUMENT}}", ACME).replace("{{CHUNK_CONTENT}}", c)
            ids = ltok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_tensors="pt").to(DEVICE)
            out = llm.generate(ids, max_new_tokens=512, do_sample=False)
            ctx = ltok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            ctx_chunks.append(ctx + " " + c)
        del llm
        torch.cuda.empty_cache()
        cemb = emb.encode(ctx_chunks, "passage")
        for r, e, cc in zip(rows, cemb, ctx_chunks):
            r["contextual"] = float(e @ q)
            r["context_text"] = cc
    return rows
