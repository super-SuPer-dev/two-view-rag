# ทดลองซ้ำ GraLC-RAG (arXiv:2603.22633) ด้วย pipeline แบบย่อ

เป้าหมาย: เขียน method ของ paper ใหม่แบบง่าย แล้วดูว่าได้ "ปัญหาเดียวกัน" กับที่ paper รายงานหรือไม่
ปัญหาที่ว่าคือ precision–breadth trade-off: content-only ได้ MRR สูงแต่ SecCov = 1.0,
structure-aware ได้ SecCov สูงกว่าถึง 15.6× และ CS Recall = 0 ทุกวิธี

## สิ่งที่ทำ

| ส่วน | paper | ที่ทำที่นี่ |
|---|---|---|
| corpus | PMC OA 2,359 บทความ (IMRaD filter) | PMC OA 300 บทความ, query และ filter เดียวกัน (โหลด 882 ผ่าน filter 621 ใช้ 300) |
| conditions | intro / partial / full | intro 713 คำ, partial 4,500 คำ, full 6,096 คำ (ค่าเฉลี่ย) |
| คำถาม | template 5 แบบ, 2,033 ข้อ | template ข้อความเดียวกัน, 1,479 ข้อ |
| embedder | all-MiniLM-L6-v2 | เหมือนกัน |
| 6 strategies | naive / semantic / late / structure-aware / +KG / +graph | เหมือนกัน, hyper-parameter ตาม paper และ repo (α=0.5/0.3/1.0, γ=0.5, τ=0.3, λ=0.1, β=0.7) |
| entity / KG | MeSH 41,774 terms + SapBERT → PCA 384 | MeSH 2026 61,486 terms + SapBERT → PCA 384 |
| generation (GPT-4o-mini) | 50 คำถาม | **ไม่ได้ทำ** (ไม่มี API และ metric F1 ของเขาวัด overlap กับ *คำถาม* ไม่ใช่คำตอบ) |
| PubMedQA abstract (Table 1) | MRR > 0.95 ทุกวิธี | ไม่ได้ทำ (ผลชนเพดาน ไม่เกี่ยวกับปัญหาที่ทดสอบ) |

KG infusion ทำตามโค้ดใน repo ของผู้เขียน (`08_evaluate_fulltext_retrieval.py`): บวก `0.1 × mean(entity emb)`
เข้าไปที่ระดับ chunk ไม่ใช่ GAT + MLP ระดับ token ตามที่เขียนใน Sect. 3.1.4 ส่วนใน paper ไม่ได้บอกว่า GAT ถูก train อย่างไร

## ข้อค้นพบสำคัญก่อนรัน

repo ของผู้เขียนมี commit `af50cde` (2026-08-10) ที่ออกหลัง paper เขียนไว้ใน `section_labels.py` ว่า

> An unlabelled chunk is a missing value, not a section count of 1.

> Comparing raw JATS headings against canonical gold labels silently forces both metrics to degenerate values

แปลว่า SecCov = 1.0 ของ content-only และ CS Recall = 0.000 ทุกช่องใน Table 5 เกิดจาก bug ของ metric
จึงวัดผล 3 แบบ:

- **paper_v1**: เลียนแบบโค้ดตอนออก paper คือ content-only ไม่มี section label (นับ `""` เป็น 1 section),
  structure-aware ใช้หัวข้อ JATS ดิบ และ CS Recall เทียบ `"Methods"` กับ `"methods"`
- **fixed**: แบบที่ผู้เขียนแก้ คือทุก chunk ได้ label จากจุดกึ่งกลาง chunk แล้ว normalize หัวข้อ
- **imrad / gold-doc**: แบบที่เพิ่มเอง ทุก chunk ได้ IMRaD label ตัวเดียวกับที่ใช้สร้างคำถาม,
  gold-doc นับเฉพาะ chunk ที่มาจากบทความที่ถูกต้อง (ความหมายของ "cross-section" จริงๆ)

Oracle check (oracle.py ของผู้เขียน): ส่งคืน *ทุก* chunk ของบทความที่ถูก ซึ่ง CS Recall ต้องได้ ≈ 1.0 บน full-text

| metric | oracle CS Recall (full-text) |
|---|---|
| paper_v1 | **0.000** → metric พัง |
| fixed (ของผู้เขียน) | **0.392** → ยังพัง เพราะหัวข้อ subsection เช่น "Patient cohort" ไม่ถูก map เป็น methods |
| imrad (ที่นี่) | **0.991** → ใช้ได้ |

## ผลลัพธ์ (full-text, 300 บทความ, 1,479 คำถาม)

### 1. ใช้ metric แบบ paper (v1): ได้ปัญหาเดียวกับ paper

| strategy | SecCov@5 | SecCov@20 | CS Recall@20 | paper SecCov@5 / @20 |
|---|---|---|---|---|
| naive | 1.00 | 1.00 | 0.000 | 1.00 / 1.00 |
| semantic | 1.00 | 1.00 | 0.000 | 1.00 / 1.00 |
| late chunking | 1.00 | 1.00 | 0.000 | 1.00 / 1.00 |
| structure-aware | 4.05 | 13.37 | 0.000 | 4.26 / 14.43 |
| GraLC (KG) | 4.02 | 13.28 | 0.000 | 4.46 / 15.57 |
| GraLC (+graph) | 4.03 | 13.28 | 0.000 | 4.36 / 15.57 |

ทิศทางตรงกับ Table 5 และตัวเลขก็ใกล้กันด้วย แต่ content-only ได้ 1.00 *โดยนิยาม*:
ทุก chunk มี label ว่างเหมือนกัน จึงนับได้ 1 ค่าเสมอ ไม่ว่า retriever จะดึงอะไรมา
ส่วน 13–15 ของ structure-aware คือจำนวนหัวข้อดิบที่ไม่ซ้ำกันจาก *หลายบทความ* ใน top-20
ไม่ใช่จำนวน section ของบทความเดียว (บทความมีเฉลี่ยไม่กี่ section)

### 2. ใช้ metric ที่ถูกต้อง: ความต่างหายไป

| strategy | MRR | R@1 | SecCov@20 fixed | SecCov@20 imrad | GoldSec@5 | GoldCSR@20 |
|---|---|---|---|---|---|---|
| naive | 0.659 | 0.596 | 13.17 | 3.72 | 1.56 | 0.512 |
| semantic | 0.671 | 0.612 | 13.12 | 3.70 | 1.53 | 0.508 |
| late chunking | 0.648 | 0.586 | 11.92 | 3.64 | 1.49 | 0.481 |
| structure-aware | 0.683 | 0.625 | 11.90 | 3.60 | 1.58 | 0.525 |
| GraLC (KG) | 0.675 | 0.613 | 11.79 | 3.64 | 1.57 | 0.520 |
| GraLC (+graph) | **0.730** | **0.684** | 11.79 | 3.64 | **1.62** | 0.520 |

- เมื่อทุก strategy ได้ label เท่าเทียมกัน content-only ครอบคลุม section **ไม่น้อยกว่า** structure-aware
  (fixed 13.2 เทียบ 11.9, imrad 3.7 เทียบ 3.6) ข้อได้เปรียบ "4.5× / 15.6×" ไม่มีจริง
- CS Recall ไม่ใช่ 0 แต่ 0.43–0.48 (fixed) และ 0.93–0.98 (imrad) ซึ่ง imrad สูงเพราะ top-20 มาจากหลายบทความ
  จึงมี section ครบโดยบังเอิญ ตัวที่มีความหมายคือ **GoldCSR@20 ≈ 0.48–0.53** สำหรับทุกวิธี
- structure-aware ดีกว่าเล็กน้อยใน GoldSec/GoldCSR (+0.01 ถึง +0.04) ยังไม่ได้ทดสอบนัยสำคัญ

### 3. MRR: ทิศทางต่างจาก paper บางส่วน

| ข้อสรุปของ paper | ที่นี่ | ตรงไหม |
|---|---|---|
| semantic ได้ MRR สูงสุดทุก condition (full 0.517 เทียบ naive 0.344) | semantic ≈ naive (0.671 เทียบ 0.659), structure-aware สูงกว่าทั้งคู่ | ✗ |
| KG infusion ทำ MRR ลดลง | 0.683 → 0.675 (−0.008) | ✓ |
| graph rerank บน full-text เพิ่ม MRR เล็กน้อย (0.323 → 0.332) | 0.675 → 0.730 (+0.055) | ✓ ทิศเดียวกัน แต่ขนาดใหญ่กว่ามาก |
| late chunking ≤ naive | 0.648 < 0.659 | ✓ |

ค่า MRR สัมบูรณ์สูงกว่า paper เพราะ corpus เล็กกว่า (300 เทียบ 2,359 บทความ ทำให้มีบทความหลอกน้อยกว่า)
ช่องว่างของ semantic ใน paper (+0.17) ยังอธิบายไม่ได้จากการทดลองนี้

## สรุป

ใช่ เมื่อวัดแบบเดียวกับ paper ผลออกมา **ทิศทางเดียวกันและตัวเลขใกล้กัน** (1.0 เทียบ ~4 / ~13–15, CS Recall = 0)
แต่ "ปัญหา" นั้นเป็นผลของ metric ไม่ใช่พฤติกรรมของ retriever:

1. content-only = 1.0 เพราะไม่มี section label
2. CS Recall = 0 เพราะเทียบตัวพิมพ์ใหญ่/เล็กและคำพ้องไม่ตรงกัน (oracle ได้ 0.000)
3. 15.57 คือการนับหัวข้อดิบข้ามบทความ

เมื่อแก้ metric แล้ว precision–breadth trade-off ที่เป็นข้อสรุปหลักของ paper หายไป
ส่วนที่ยังจริงอยู่คือ KG infusion แบบบวก SapBERT ที่ PCA แล้วเข้าไปตรงๆ ไม่ช่วย
(เป็นคนละ embedding space กับ MiniLM จึงเหมือนเพิ่ม noise)

## ไฟล์

- `build_corpus.py` — ดาวน์โหลด PMC, parse JATS, IMRaD filter, conditions, template QA, MeSH
- `run_experiment.py` — 6 strategies × 3 conditions, metric 3 แบบ, oracle check
- `results/summary.json` — ผลทั้งหมด (ทุก condition, k = 5 และ 20), `results_log.txt` — log
- รันซ้ำ: `uv run python build_corpus.py` แล้ว `uv run python run_experiment.py` (GPU ใช้เวลา ~12 นาที)
