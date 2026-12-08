# PRISMA — การทบทวนวรรณกรรมเป็นระบบ (สร้างอัตโนมัติด้วย `tools/litreview.py prisma`; ค้นเมื่อ 2026-11-28)

## การค้น

| คำค้น | แหล่ง | คำค้นจริง | จำนวนที่แหล่งรายงาน | เก็บ (ตั้งแต่ 2019-01-01) |
|---|---|---|---|---|
| Q01 | arxiv | `abs:"late chunking"` | 12 | 12 |
| Q01 | openalex | `"late chunking"` | 36 | 36 |
| Q02 | arxiv | `abs:"chunk embeddings" AND abs:context` | 18 | 18 |
| Q02 | openalex | `"chunk embeddings" context` | 73 | 73 |
| Q03 | arxiv | `abs:"contextualized chunk" OR abs:"contextual chunk"` | 12 | 12 |
| Q03 | openalex | `"contextual chunk" OR "contextualized chunk"` | 31 | 31 |
| Q04 | arxiv | `abs:"document-aware" AND abs:passage AND abs:retrieval` | 2 | 2 |
| Q04 | openalex | `"document-aware" passage retrieval` | 4 | 4 |
| Q05 | arxiv | `abs:"document context" AND abs:"passage retrieval"` | 1 | 1 |
| Q05 | openalex | `"document context" "passage retrieval"` | 1 | 1 |
| Q06 | arxiv | `abs:"contextual retrieval" AND abs:chunk` | 8 | 8 |
| Q06 | openalex | `"contextual retrieval" chunk` | 35 | 35 |
| Q07 | arxiv | `abs:"long-context" AND abs:"embedding model" AND abs:retrieval` | 19 | 19 |
| Q07 | openalex | `"long-context" "embedding model" retrieval` | 37 | 37 |
| Q08 | arxiv | `abs:"score normalization" AND abs:fusion AND abs:retrieval` | 2 | 2 |
| Q08 | openalex | `"score normalization" fusion retrieval` | 9 | 9 |
| Q09 | arxiv | `abs:"rank fusion" AND abs:dense AND abs:retrieval` | 54 | 54 |
| Q09 | openalex | `"rank fusion" dense retrieval` | 297 | 297 |
| Q10 | arxiv | `abs:"chunking strategies" AND abs:retrieval` | 57 | 57 |
| Q10 | openalex | `"chunking strategies" retrieval` | 284 | 284 |
| Q11 | arxiv | `ti:chunking` | 459 | 417 |
| Q12 | arxiv | `ti:chunk AND (abs:retrieval OR abs:RAG)` | 108 | 105 |
| Q13 | arxiv | `ti:segmentation AND abs:"retrieval-augmented"` | 30 | 30 |
| S01 | openalex-cites | `cites:W4403882995 (Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models)` | 154 | 154 |
| S02 | openalex-cites | `cites:W4416035839 (Context is Gold to find the Gold Passage: Evaluating and Training Contextual Document Embeddings)` | 24 | 24 |
| S03 | openalex-cites | `cites:W4402671753 (DAPR: A Benchmark on Document-Aware Passage Retrieval)` | 20 | 20 |

## จำนวนแต่ละขั้น

| ขั้น | จำนวน |
|---|---|
| ระเบียนจากทุกแหล่ง (ก่อนตัดซ้ำ) | 1,742 |
| ตัดซ้ำ | 475 |
| ระเบียนไม่ซ้ำ | 1,267 |
| — คัดกรองขั้นแรกด้วยชื่อเรื่อง (มาจากคำค้นกว้างเท่านั้น) | 916 |
| — คัดออกที่ขั้นชื่อเรื่อง | 714 |
| คัดกรองด้วย abstract | 553 (ค้าง 0) |
| — คัดออกที่ขั้น abstract | 319 |
| — ไม่แน่ใจ (maybe) | 3 |
| **ผ่านเกณฑ์** | **231** (ในนั้นมีในรายการเดิมของเว็บ 33) |

## เหตุผลที่คัดออก

| เกณฑ์ | ขั้นชื่อเรื่อง | ขั้น abstract |
|---|---|---|
| E1 | 354 | 53 |
| E2 | 72 | 43 |
| E3 | 275 | 67 |
| E4 | 13 | 15 |
| E5 | 0 | 6 |
| E6 | 0 | 18 |
| E8 | 0 | 117 |

## งานที่ผ่านตามเกณฑ์และสายวิธี

| เกณฑ์ | จำนวน |
|---|---|
| E7 | 6 |
| I1 | 57 |
| I2 | 138 |
| I3 | 55 |
| I4 | 8 |

| สายวิธี | จำนวน |
|---|---|
| chunk-boundary | 126 |
| fusion | 51 |
| text-context | 25 |
| train-context | 10 |
| benchmark | 8 |
| embedder | 8 |
| late-chunking | 7 |

## ตรวจความสม่ำเสมอ: ตัดสินซ้ำ 32 ระเบียนที่คัดออกในขั้น abstract (ไม่ดูผลเดิม) → ตรงกัน 31 / 32
