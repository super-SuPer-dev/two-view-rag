# Architecture, Decision Guide & Library API (`two-view-rag`)

เอกสารนี้อธิบายสถาปัตยกรรม วิธีเลือกโหมดใช้งานจริง และตัวอย่างโค้ดของ **`two-view-rag`**:
- **`HL-Pool`** (*Head-Local Contextual Pooling*) — มุมมองบริบทจำกัด (`head 128 + ±32`, mean-pool เฉพาะ token ของ chunk; ชื่อ key ดิบในไฟล์ผล JSON คือ `N2`)
- **`TVR`** (*Two-View Retrieval*) — การรวมคะแนนด่านค้นระหว่าง `naive` กับ `HL-Pool` ด้วย per-query `z-max`
- **`TVR-Light`** — โหมดเบาสำหรับระบบ Hybrid+Reranker เดิม (เปลี่ยนเฉพาะ Dense เป็น `TVR`)
- **`TVR-Rerank`** — โหมดเต็มใน Hybrid Pipeline (ใช้ Cross-Encoder 2 มุมมองแล้วรวมด้วย `z-sum`: `zsum(c, HL-Pool)`)
- **`TVR-Gate`** — ส่วนต่อยอดนำร่อง (`Auto-Gate + Disk SQ4 mmap`) ที่ใช้สัญญาณจาก `TVR` คัดสลับ Token-level Rerank แทน Cross-Encoder

![Two-View RAG Architecture](assets/architecture.png)

---

## 1. Which Mode Should I Use? (เลือกใช้โหมดไหนดี?)

| สถานการณ์ / งบ Infra ที่คุณมี | โหมดที่แนะนำ | ความแม่นยำจริง | พื้นที่ & Latency |
|---|---|---|---|
| **อยากเริ่มทันที / ยังไม่มี Cross-Encoder** | **`TVR`** (`TwoViewRetriever`) | 22 ชุด `68.1` *(+11.4 เหนือ Naive)* | VRAM `2×`, `< 1 ms` |
| **มี `BM25 + Dense + Reranker` อยู่แล้ว และห้ามเพิ่มเวลาตอบ** | **`TVR-Light`** (เปลี่ยนแค่ Dense) | 22 ชุด `70.6` *(แพ้ `0` ชุด)* | VRAM `2×`, **`+0.3 ms`** |
| **มี Hybrid + Reranker และต้องการความแม่น + คำตอบ E2E สูงสุด** | **`TVR-Rerank`** (`zsum(c, HL-Pool)`) | 22 ชุด **`78.7`** (`+8.9` BGE / `+10.9` GTE), Insurance **`99.2%`** | VRAM `2×` + CE, `~243–432 ms` |
| **อยากได้ความแม่นระดับ SOTA โดยตัด Cross-Encoder ทิ้ง (มี SSD)** | **`TVR-Gate`** (`Disk SQ4 mmap`, *Pilot*) | 6 ชุด **`78.11–78.65`** *(แซง `SitEmb-8B`)* | VRAM `2×` + Disk flat `SQ4`, **`3.1–4.5 ms`** |

![Benchmark Results Overview](assets/results_overview.png)

---

## 2. How Each Component Works

1. **`HL-Pool` — Head-Local Contextual Pooling (`context.py`, `encoder.py`)**
   - สร้างลำดับ token `[CLS] + instr + head[:H] + [SEP] + doc[s-m : e+m] + [SEP]` (`H=128`, `m=32`; ถ้า `s - m <= H` จะเชื่อมเป็นช่วงต่อเนื่อง `doc[0 : e+m]` โดยอัตโนมัติ)
   - คำนวณ mean pooling **เฉพาะช่วง token ของตัว chunk `[ps : pe]`** เพื่อป้องกันไม่ให้หัวเอกสารทำให้ chunk ที่ครบในตัวกลืนกัน

2. **`TVR` & `TVR-Rerank` — Parameter-Free Dual-View Fusion (`fusion.py`)**
   - **`tvr_score(scores_naive, scores_hl_pool)`**: ปรับสเกลแบบ z-score ต่อคำถามแล้วเลือก `max(z_naive, z_hl_pool)`
   - **`tvr_score_sampled(..., sample_k=1000, pool_n=100)`**: รุ่นสำหรับคลังใหญ่ ประมาณ `(mean, std)` จากเวกเตอร์สุ่ม `1,000` ตัวและจัดอันดับเฉพาะ union top-`100`
   - **`tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")`**: รวม logit จาก Cross-Encoder 2 มุมมองด้วย `z-sum`

3. **`TVR-Gate` — Pilot Stage-2 Extension (`autogate.py`)**
   - ใช้สัญญาณส่วนต่างจาก Stage-1 `margin(q) = mean(z_hl[top10] - z_naive[top10])` (`> 0 → HL-Tok`, `≤ 0 → NaiveTok`) โดยไม่ใช้พารามิเตอร์ที่ต้องเทรน
   - เก็บ token embeddings แบบ bit-packed Per-Dim `SQ4` ในไฟล์ flat (`DiskSQ4TokenStore` ผ่าน `np.memmap`) คง GPU VRAM ไว้ที่ `2x` และไม่ต้องสร้าง token HNSW

---

## 3. Python API Guide

### High-Level 4-Line API (`TwoViewRetriever`)

เหมาะสำหรับผู้ที่ต้องการโยนรายการเอกสารเข้าไปแล้วค้นหาทันที (ตัด chunk ให้อัตโนมัติด้วย `chunk_document`):

```python
from two_view_rag import TwoViewRetriever

retriever = TwoViewRetriever(
    model_name="jinaai/jina-embeddings-v3",
    head_tokens=128,
    margin_tokens=32,
).index(docs, chunk_chars=500)

hits = retriever.search("What is the deductible in Switzerland?", top_k=5)
for h in hits:
    print(h.doc_id, h.chunk_id, round(h.score, 3), h.text[:80])
```

*(ใช้ `h.hl_text` เพื่อส่งบริบท `head + ±32 + chunk` ให้ Cross-Encoder หรือ LLM เหมือนใน Group 5 ที่ช่วยเพิ่มความถูกต้อง `insurance` จาก `19.2% → 99.2%`; ดูสเปกพารามิเตอร์ทั้งหมดได้ใน [`docs/API.md`](API.md))*

### Low-Level API (`TwoViewEncoder`, `TVR`, `TVR-Rerank`, `TVR-Gate`)

```python
from two_view_rag import (
    DiskSQ4TokenStore,
    TwoViewEncoder,
    build_hl_rerank_text,
    confidence_gate_skip,
    sparse_maxsim_score,
    tvr_gate_margin,
    tvr_rerank_fuse,
    tvr_score,
    tvr_score_sampled,
    z_normalize,
)

enc = TwoViewEncoder("jinaai/jina-embeddings-v3")
corpus = enc.encode_corpus_two_views(docs, spans_per_doc, head_tokens=128, margin_tokens=32)
q_embs = enc.encode_queries(queries)

s_naive = q_embs @ corpus["naive_embs"].T
s_hl = q_embs @ corpus["hl_pool_embs"].T

# Stage-1: TVR (or tvr_score_sampled for huge corpora)
scores = tvr_score(s_naive, s_hl)

# Stage-2a (TVR-Rerank): build bounded-context text and fuse Cross-Encoder logits
hl_text = build_hl_rerank_text(docs[0], char_start=500, char_end=800)
ce_scores = tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")

# Stage-2b (Pilot TVR-Gate): route tokens via margin(q) + Disk SQ4 mmap
zn, z2 = z_normalize(s_naive, axis=1), z_normalize(s_hl, axis=1)
margins, route_hl = tvr_gate_margin(zn, z2, top_m=10)
skip_mask = confidence_gate_skip(scores, tau=0.5)
```

---

## 4. Running Demos & Tests

### Synthetic CPU Demo & Unit Tests (no downloads)

```bash
# With uv (Recommended)
uv sync
uv run python -m unittest discover -s tests -v
uv run python examples/demo_synthetic.py

# Standard venv + pip fallback
python -m venv .venv
source .venv/bin/activate           # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .
python -m unittest discover -s tests -v
python examples/demo_synthetic.py
```

### Offline `jina-embeddings-v3` Real Model Demo

Requires locally cached HuggingFace weights and `transformers==4.43.4` (`[jina]` extra):

```bash
# Linux/macOS (uv):
uv sync --extra jina
HF_HUB_OFFLINE=1 uv run python examples/demo_jina_local.py

# Windows PowerShell (uv):
uv sync --extra jina
$env:HF_HUB_OFFLINE="1"; uv run python examples/demo_jina_local.py

# Standard venv + pip:
pip install -e ".[jina]"
HF_HUB_OFFLINE=1 python examples/demo_jina_local.py
```
