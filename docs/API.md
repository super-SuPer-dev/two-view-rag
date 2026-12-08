# Python API Reference (`two_view_rag`)

เอกสารอ้างอิงฟังก์ชันและคลาสทั้งหมดใน `src/two_view_rag/` พร้อมพารามิเตอร์และตัวอย่างการใช้งานแบบกระชับ

```python
import two_view_rag  # เบามาก: ไม่โหลด torch/transformers จนกว่าจะสร้าง TwoViewEncoder
```

---

## 1. High-Level Interface (`two_view_rag.retriever`)

เหมาะสำหรับผู้ที่ต้องการโยนเอกสารดิบเข้าไปแล้วค้นหาใน 4 บรรทัด:

### `TwoViewRetriever`
```python
TwoViewRetriever(
    model_name: str = "jinaai/jina-embeddings-v3",
    head_tokens: int = 128,
    margin_tokens: int = 32,
    local_files_only: bool = False,
    query_instruction: str = "",
    passage_instruction: str = "",
    encoder: Any | None = None,
)
```

| Method | พารามิเตอร์หลัก | คืนค่า | คำอธิบาย |
|---|---|---|---|
| `.index(docs, ...)` | `docs: Sequence[str]`, `spans_per_doc=None`, `chunk_chars=500`, `overlap_chars=0`, `head_chars=512`, `margin_chars=160`, `batch_size=8` | `self` | ถ้าไม่ส่ง `spans_per_doc` จะตัด chunk ให้อัตโนมัติด้วย `chunk_document` แล้ว encode ทั้ง `naive` และ `HL-Pool` |
| `.search(query, ...)` | `query: str`, `top_k: int = 5`, `mode: str = "tvr"`, `sample_k: int | None = None`, `pool_n: int = 100` | `list[SearchResult]` | `mode` รองรับ `"tvr"` (ค่าเริ่มต้น `z-max`), `"naive"`, `"hl_pool"`; ใส่ `sample_k=1000` สำหรับคลังใหญ่ |

### `SearchResult` (dataclass)
| Field | Type | คำอธิบาย |
|---|---|---|
| `doc_id`, `chunk_id` | `int` | ดัชนีเอกสารต้นทางและลำดับ chunk ภายในเอกสาร |
| `score` | `float` | คะแนนหลังรวมมุมมอง (`TVR` z-score หรือ cosine similarity) |
| `text` | `str` | ข้อความของตัว chunk เดี่ยว |
| `hl_text` | `str` | ข้อความพร้อมบริบท `head + ±32 + chunk` (พร้อมส่งให้ Cross-Encoder หรือ LLM) |

### Document Chunkers
- **`chunk_document(text, max_chars=500, overlap_chars=0) -> list[tuple[int, int]]`**: ตัดข้อความเป็น `(char_start, char_end)` โดยพยายามตัดที่ขอบย่อหน้า (`\n\n`), ประโยค (`. `), หรือช่องว่าง
- **`chunk_by_paragraphs(text, min_chars=40) -> list[tuple[int, int]]`**: ตัดตามย่อหน้า (`\n\n`) และรวมเศษย่อหน้าสั้นกว่า `min_chars` เข้ากับย่อหน้าถัดไป/ก่อนหน้า

---

## 2. Dual-View Encoder & `HL-Pool` Context (`encoder.py`, `context.py`)

### `TwoViewEncoder`
```python
TwoViewEncoder(
    model_name: str = "jinaai/jina-embeddings-v3",
    device: str | None = None,
    local_files_only: bool = False,
    query_instruction: str = "",
    passage_instruction: str = "",
)
```
รองรับทั้ง `jina-v3` (เลือก LoRA task adapter `retrieval.query` / `retrieval.passage` อัตโนมัติ) และโมเดล HuggingFace ทั่วไป (`multilingual-e5-large`, `bge-m3`):
- **`.encode_queries(queries, max_length=512, batch_size=16, return_tokens=False)`** → `np.ndarray` หรือ `(embs, token_states)`
- **`.encode_corpus_two_views(docs, chunk_char_spans_per_doc, head_tokens=128, margin_tokens=32, max_length=8192, batch_size=8, return_tokens=False)`** → `dict`:
  - `"naive_embs"`: `np.ndarray [N_chunks, dim]`
  - `"hl_pool_embs"`: `np.ndarray [N_chunks, dim]` *(mean-pool เฉพาะ token ของ chunk)*
  - *(เมื่อ `return_tokens=True`)*: `"naive_tokens"`, `"hl_pool_tokens"` (`list[np.ndarray]`)

### Sequence & Text Builders (`context.py`)
- **`build_hl_pool_sequence(doc_token_ids, chunk_start, chunk_end, cls_id, sep_id, instr_ids=(), head_tokens=128, margin_tokens=32, max_length=8192)`** → `(seq_ids, pool_start, pool_end)`
  สร้าง `[CLS] + instr + head[:H] + [SEP] + doc[s-m : e+m] + [SEP]` และ merge ต่อเนื่องอัตโนมัติถ้า `s - m <= H`
- **`build_hl_rerank_text(doc_text, char_start, char_end, head_chars=512, margin_chars=160, separator="\n...\n")`** → `str`

---

## 3. Dual-View Fusion (`fusion.py`)

| Function | Signature | ใช้เมื่อไหร่ |
|---|---|---|
| **`tvr_score`** | `(scores_naive, scores_hl_pool, eps=1e-9) -> np.ndarray` | รวมคะแนน `naive` และ `HL-Pool` ต่อ query ด้วย `max(z_naive, z_hl)` (คลังเล็ก/กลาง) |
| **`tvr_score_sampled`** | `(scores_naive, scores_hl_pool, sample_k=1000, pool_n=100, seed=0) -> np.ndarray` | สำหรับคลังใหญ่ — ประมาณ `mean/std` จากตัวอย่างสุ่ม `1,000` ตัว และให้คะแนน union top-`100` |
| **`tvr_rerank_fuse`** | `(score_views, mode="zsum", eps=1e-6) -> np.ndarray` | รวม logit จาก Cross-Encoder หลายมุมมอง (`mode`: `"zsum"` แนะนำ, `"zmax"`, `"rrf"`, `"first"`) |
| **`rrf_fuse`** | `(score_lists, k=60) -> np.ndarray` | Reciprocal Rank Fusion สำหรับรวม BM25 + Dense |
| **`z_normalize`** | `(scores, axis=-1, eps=1e-9) -> np.ndarray` | Standardize คะแนนต่อ query (`ddof=0`) |

---

## 4. Pilot Stage-2 `TVR-Gate` & Disk SQ4 (`gate.py`, `sq4.py`, `maxsim.py`)

### Routing & Token Matching
- **`tvr_gate_margin(z_naive, z_hl_pool, top_m=10) -> (margins, route_hl_mask)`**  
  คำนวณ `margin(q) = mean(z_hl[top_m] - z_naive[top_m])`; ถ้า `margin > 0` ให้เลือก token มุมมอง `HL-Pool` มิฉะนั้นใช้ `naive`
- **`confidence_gate_skip(stage1_scores, tau=0.5) -> np.ndarray`**  
  คืน `True` เมื่อ `top1 - top2 >= tau` เพื่อข้าม Stage-2 บนคำถามที่ด่าน 1 มั่นใจแล้ว
- **`sparse_maxsim_score(q_tokens, cand_tokens_list, k=64, use_floor=True) -> np.ndarray`**  
  จับคู่ token-level แบบ sparse `top-k` พร้อม fallback floor

### `DiskSQ4TokenStore` & Quantization
```python
from two_view_rag import DiskSQ4TokenStore

# บันทึกลง SSD แบบ flat bit-packed 4-bit (ไม่ต้องสร้าง HNSW)
DiskSQ4TokenStore("./sq4_idx", name="hl_pool").write(corpus["hl_pool_tokens"])

# โหลดเฉพาะ Top-K ผู้สมัครผ่าน np.memmap
with DiskSQ4TokenStore("./sq4_idx", name="hl_pool") as store:
    h_cand, local_ids = store.read_candidates(top_k_ids)
```
- Helper ระดับล่าง: `sq4_quantize_per_dim`, `sq4_dequantize_per_dim`, `pack_uint4`, `unpack_uint4`

---

## 5. ประกอบทุกส่วนเป็น pipeline เดียว (Low-Level)

ใช้เมื่อต้องการคุมแต่ละขั้นเอง เช่น ต่อเข้ากับ BM25 / Cross-Encoder ที่มีอยู่แล้ว
(`docs`, `spans_per_doc`, `queries`, `chunk_logits`, `hl_logits` เป็นข้อมูลของผู้ใช้):

```python
from two_view_rag import (
    TwoViewEncoder,
    build_hl_rerank_text,
    confidence_gate_skip,
    tvr_gate_margin,
    tvr_rerank_fuse,
    tvr_score,
    z_normalize,
)

enc = TwoViewEncoder("jinaai/jina-embeddings-v3")
corpus = enc.encode_corpus_two_views(docs, spans_per_doc, head_tokens=128, margin_tokens=32)
q_embs = enc.encode_queries(queries)

s_naive = q_embs @ corpus["naive_embs"].T
s_hl = q_embs @ corpus["hl_pool_embs"].T

# Stage-1: TVR (ใช้ tvr_score_sampled กับคลังใหญ่)
scores = tvr_score(s_naive, s_hl)

# Stage-2a (TVR-Rerank): ข้อความแบบมีบริบทจำกัดสำหรับ Cross-Encoder แล้วรวม logit สองมุมมอง
hl_text = build_hl_rerank_text(docs[0], char_start=500, char_end=800)
ce_scores = tvr_rerank_fuse([chunk_logits, hl_logits], mode="zsum")

# Stage-2b (TVR-Gate, pilot): เลือกมุมมอง token ด้วย margin(q) และข้ามคำถามที่ด่าน 1 มั่นใจแล้ว
zn, z2 = z_normalize(s_naive, axis=1), z_normalize(s_hl, axis=1)
margins, route_hl = tvr_gate_margin(zn, z2, top_m=10)
skip_mask = confidence_gate_skip(scores, tau=0.5)
```

`SearchResult.hl_text` ของ `TwoViewRetriever` คือข้อความแบบเดียวกับ `build_hl_rerank_text` ส่งให้ Cross-Encoder หรือ LLM ได้ทันที
(ใน Group 5 ข้อความนี้ทำให้คำตอบ `insurance` ถูกจาก `19.2%` เป็น `99.2%`)

---

## 6. Legacy Aliases

เพื่อความเข้ากันได้กับสคริปต์ทดลองเดิม ชื่อเก่าเหล่านี้ยังคง import ได้และชี้ไปยังฟังก์ชันหลักตัวเดียวกัน:
- `build_n2_sequence` → `build_hl_pool_sequence`
- `build_n2_rerank_text` → `build_hl_rerank_text`
- `zmax_full` / `zmax_sampled` → `tvr_score` / `tvr_score_sampled`
- `rerank_fuse` → `tvr_rerank_fuse`
- `autogate_margin` → `tvr_gate_margin`
- key `"n2_embs"` / `"n2_tokens"` ใน `TwoViewEncoder` → ชี้ตรงกับ `"hl_pool_embs"` / `"hl_pool_tokens"`
