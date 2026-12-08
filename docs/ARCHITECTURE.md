# Architecture, Library API & Usage Guide (`two-view-rag`)

เอกสารนี้อธิบายสถาปัตยกรรมและชื่อวิธีอย่างเป็นทางการในงานวิจัย **`two-view-rag`**:
- **`HL-Pool`** (*Head-Local Contextual Pooling*) — มุมมองบริบทจำกัด (`head 128 + ±32`, mean-pool เฉพาะ token ของ chunk; ชื่อ key ดิบในไฟล์ผล JSON คือ `N2`)
- **`TVR`** (*Two-View Retrieval*) — การรวมคะแนนด่านค้นระหว่าง `naive` กับ `HL-Pool` ด้วย per-query `z-max`
- **`TVR-Light`** — โหมดเบาสำหรับระบบที่มี Hybrid+Reranker อยู่แล้ว (เปลี่ยนเฉพาะ Dense เป็น `TVR`)
- **`TVR-Rerank`** — โหมดเต็มใน Hybrid Pipeline (ใช้ Cross-Encoder 2 มุมมองแล้วรวมด้วย `z-sum`: `zsum(c, HL-Pool)`)
- **`TVR-Gate`** — ส่วนต่อยอดนำร่อง (`Auto-Gate + Disk SQ4 mmap`) ที่ใช้สัญญาณจาก `TVR` คัดสลับ Token-level Rerank แทน Cross-Encoder

---

## 1. System Architecture

```text
Document ──▶ Tokenize chunks
               ├── View 1 (naive)  : [CLS] instr + chunk [SEP]            ──▶ E_naive (1x)
               └── View 2 (HL-Pool): [CLS] instr + head(128) [SEP] +-32   ──▶ E_hl    (1x)  (pool chunk tokens only)
                                                                                │
Query ──▶ Stage-1 (`TVR`): z-max(Q·E_naive, Q·E_hl)  ───────────────────────────┤
            │                                                                   │
            ├─▶ [`TVR-Light` / `TVR-Rerank`] BM25 + TVR → RRF top-50 → Cross-Encoder zsum(c, HL-Pool)
            │
            └─▶ [`TVR-Gate` (Pilot)] margin(q) > 0 ? HL-Tok : NaiveTok ─▶ Disk SQ4 mmap MaxSim (3–4.5 ms)
```

### Core Components

1. **`HL-Pool` — Head-Local Contextual Pooling (`context.py`, `encoder.py`)**
   - สร้างลำดับ token `[CLS] + instr + head[:H] + [SEP] + doc[s-m : e+m] + [SEP]` (`H=128`, `m=32`; ถ้า `s - m <= H` จะเชื่อมเป็นช่วงต่อเนื่อง `doc[0 : e+m]` โดยอัตโนมัติ)
   - คำนวณ mean pooling **เฉพาะช่วง token ของตัว chunk `[ps : pe]`** เพื่อป้องกันไม่ให้หัวเอกสารทำให้ chunk ที่ครบในตัวกลืนกัน

2. **`TVR` & `TVR-Rerank` — Parameter-Free Dual-View Fusion (`fusion.py`)**
   - **`tvr_score(scores_naive, scores_hl_pool)`**: ปรับสเกลแบบ z-score ต่อคำถามแล้วเลือก `max(z_naive, z_hl_pool)`
   - **`tvr_score_sampled(..., sample_k=1000, pool_n=100)`**: รุ่นสำหรับคลังใหญ่ ประมาณ `(mean, std)` จากเวกเตอร์สุ่ม `1,000` ตัวและจัดอันดับเฉพาะ union top-`100`
   - **`tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")`**: รวม logit จาก Cross-Encoder 2 มุมมองด้วย `z-sum` เพื่อลดปัญหา chunk สถิติที่เด่นผิดตัว

3. **`TVR-Gate` — Pilot Stage-2 Extension (`autogate.py`)**
   - ใช้สัญญาณส่วนต่างจาก Stage-1 `margin(q) = mean(z_hl[top10] - z_naive[top10])` (`> 0 → HL-Tok`, `≤ 0 → NaiveTok`) โดยไม่ใช้พารามิเตอร์ที่ต้องเทรน
   - เก็บ token embeddings แบบ bit-packed Per-Dim `SQ4` ในไฟล์ flat (`DiskSQ4TokenStore` ผ่าน `np.memmap`) คง GPU VRAM ไว้ที่ `2x` และไม่ต้องสร้าง token HNSW

---

## 2. Python API Reference & Snippets

### Stage-1 Retrieval (`TwoViewEncoder` + `tvr_score`)

```python
from two_view_rag import TwoViewEncoder, tvr_score, tvr_score_sampled

enc = TwoViewEncoder("jinaai/jina-embeddings-v3")
corpus = enc.encode_corpus_two_views(
    docs=docs,
    chunk_char_spans_per_doc=spans_per_doc,
    head_tokens=128,
    margin_tokens=32,
)
q_embs = enc.encode_queries(queries)

s_naive = q_embs @ corpus["naive_embs"].T
s_hl = q_embs @ corpus["hl_pool_embs"].T

# Exact (small/medium corpora) or sampled (large corpora)
scores = tvr_score(s_naive, s_hl)
scores_large = tvr_score_sampled(s_naive, s_hl, sample_k=1000, pool_n=100)
```

### Stage-2a Cross-Encoder (`TVR-Rerank`: `build_hl_rerank_text` + `tvr_rerank_fuse`)

```python
from two_view_rag import build_hl_rerank_text, tvr_rerank_fuse

# Build HL-Pool passage text (`head + margin +- chunk`) for cross-encoders or LLM prompts
hl_text = build_hl_rerank_text(doc_text, char_start, char_end, head_chars=512, margin_chars=160)

# Fuse logits from chunk-only pass and HL-Pool pass
ce_scores = tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")
```

### Stage-2b Pilot Token Reranking (`TVR-Gate`: `tvr_gate_margin` + `DiskSQ4TokenStore`)

```python
from two_view_rag import (
    DiskSQ4TokenStore,
    confidence_gate_skip,
    sparse_maxsim_score,
    tvr_gate_margin,
    z_normalize,
)

zn, z2 = z_normalize(s_naive, axis=1), z_normalize(s_hl, axis=1)
margins, route_hl = tvr_gate_margin(zn, z2, top_m=10)
skip_mask = confidence_gate_skip(scores, tau=0.5)  # optional early-exit when top1-top2 >= tau

# Store bit-packed SQ4 tokens on disk (run once at index time)
DiskSQ4TokenStore("./sq4_index", name="hl_pool").write(corpus["hl_pool_tokens"])

with DiskSQ4TokenStore("./sq4_index", name="hl_pool") as store:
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
