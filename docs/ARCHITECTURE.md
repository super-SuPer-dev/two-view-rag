# Architecture, Library API & Usage Guide (`two-view-rag`)

เอกสารนี้อธิบายโครงสร้างกลไกของ **`two-view-rag`**, วิธีใช้งานโมดูลใน `src/two_view_rag/` และวิธีรันตัวอย่างทดลองจริง

---

## 1. System Architecture

```text
Document ──▶ Tokenize chunks
               ├── View 1 (naive): [CLS] instr + chunk [SEP]            ──▶ E_naive (1x)
               └── View 2 (N2)   : [CLS] instr + head(128) [SEP] +-32   ──▶ E_n2    (1x)  (pool chunk tokens only)
                                                                              │
Query ──▶ Stage-1: z-max(Q·E_naive, Q·E_n2)  ─────────────────────────────────┤
            │                                                                 │
            ├─▶ [Standard Production] BM25 + z(naive,N2) → RRF top-50 → Cross-Encoder zsum(c, n2)
            │
            └─▶ [Pilot Extension] Auto-Gate margin(q) > 0 ? N2Tok : NaiveTok ─▶ Disk SQ4 mmap MaxSim (3–4.5 ms)
```

### Core Components

1. **Bounded Context (`N2`) + Chunk-Only Pooling (`context.py`, `encoder.py`)**
   - Builds `[CLS] + instr + head[:H] + [SEP] + doc[s-m : e+m] + [SEP]` (`H=128`, `m=32` by default; seamlessly merges into a contiguous prefix `doc[0 : e+m]` when `s - m <= H`).
   - Mean-pools **only the chunk's own token span `[ps : pe]`**, preventing document-head tokens from diluting self-contained chunks.

2. **Parameter-Free Dual-View Fusion (`fusion.py`)**
   - **`zmax_full(scores_naive, scores_n2)`**: Per-query z-score standardization of both similarity lists followed by elementwise `max(z_naive, z_n2)`.
   - **`zmax_sampled(..., sample_k=1000, pool_n=100)`**: Large-corpus version that estimates `(mean, std)` from `1,000` random vectors and evaluates only the union of top-`100` candidates from each index.
   - **`rerank_fuse([chunk_logits, n2_logits], mode="zsum")`**: Sums query-normalized Cross-Encoder logits (`zsum(c, n2)`), requiring both views to agree before promoting a chunk.

3. **Pilot Stage-2 Extension: `Auto-Gate + Disk SQ4 mmap` (`autogate.py`)**
   - Uses Stage-1's margin `margin(q) = mean(z_n2[top10] - z_naive[top10])` (`> 0 → N2Tok`, `≤ 0 → NaiveTok`) with zero tuned weights.
   - Stores bit-packed per-dimension `SQ4` token embeddings in a flat binary file (`DiskSQ4TokenStore` via `np.memmap`), keeping GPU VRAM fixed at `2x` single-vector without building a token HNSW index.

---

## 2. Python API Reference & Snippets

### Stage-1 Retrieval (`TwoViewEncoder` + `z-max`)

```python
from two_view_rag import TwoViewEncoder, zmax_full, zmax_sampled

enc = TwoViewEncoder("jinaai/jina-embeddings-v3")
corpus = enc.encode_corpus_two_views(
    docs=docs,
    chunk_char_spans_per_doc=spans_per_doc,
    head_tokens=128,
    margin_tokens=32,
)
q_embs = enc.encode_queries(queries)

s_naive = q_embs @ corpus["naive_embs"].T
s_n2 = q_embs @ corpus["n2_embs"].T

# Exact (small/medium corpora) or sampled (large corpora)
scores = zmax_full(s_naive, s_n2)
scores_large = zmax_sampled(s_naive, s_n2, sample_k=1000, pool_n=100)
```

### Stage-2a Cross-Encoder (`build_n2_rerank_text` + `rerank_fuse`)

```python
from two_view_rag import build_n2_rerank_text, rerank_fuse

# Build bounded-context text (`head + margin +- chunk`) for cross-encoders or LLM prompts
n2_text = build_n2_rerank_text(doc_text, char_start, char_end, head_chars=512, margin_chars=160)

# Fuse logits from chunk-only pass and n2-context pass
ce_scores = rerank_fuse([chunk_logits, n2_logits], mode="zsum")
```

### Stage-2b Pilot Token Reranking (`autogate_margin` + `DiskSQ4TokenStore`)

```python
from two_view_rag import (
    DiskSQ4TokenStore,
    autogate_margin,
    confidence_gate_skip,
    sparse_maxsim_score,
    z_normalize,
)

zn, z2 = z_normalize(s_naive, axis=1), z_normalize(s_n2, axis=1)
margins, route_n2 = autogate_margin(zn, z2, top_m=10)
skip_mask = confidence_gate_skip(scores, tau=0.5)  # optional early-exit when top1-top2 >= tau

# Store bit-packed SQ4 tokens on disk (run once at index time)
store_n2 = DiskSQ4TokenStore("./sq4_index", name="n2").write(corpus["n2_tokens"])

with DiskSQ4TokenStore("./sq4_index", name="n2") as store:
    h_cand, local_ids = store.read_candidates(top_k_chunk_ids)
    cand_list = [h_cand[local_ids == i] for i in range(len(top_k_chunk_ids))]
    tok_scores = sparse_maxsim_score(q_tokens, cand_list, k=64)
```

---

## 3. Running Demos & Tests

### Synthetic CPU Demo & Unit Tests (no downloads)

```bash
# With uv (Recommended)
uv sync
uv run python -m unittest discover -s tests -v
uv run python examples/demo_synthetic.py

# Standard venv + pip fallback
python -m venv .venv
pip install -e .
python -m unittest discover -s tests -v
python examples/demo_synthetic.py
```

### Offline `jina-embeddings-v3` Real Model Demo

Requires locally cached HuggingFace weights and `transformers==4.43.4` (`[jina]` extra):

```bash
# With uv:
uv sync --extra jina
HF_HUB_OFFLINE=1 uv run python examples/demo_jina_local.py

# Standard venv + pip:
pip install -e ".[jina]"
HF_HUB_OFFLINE=1 python examples/demo_jina_local.py
```
