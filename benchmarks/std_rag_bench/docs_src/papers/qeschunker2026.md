<!--meta
short: QESChunker
title: QESChunker: A Single Objective Unifies Overlapping and Non-Overlapping Chunking for RAG
authors: Yifan Zhao, Qianyang Zhao, Xinyu Guan, Kai Wei, Yuming Deng
year: 2026
venue: arXiv
arxiv: 2610.36557
doi: 10.48550/arXiv.2610.36557
url:
pdf: ../../Papers/04_Chunk_Boundary/2026_QESChunker.pdf
role: related
status: read
reproduced: partial
our_R: 46, 47
links:
tags: chunk-boundary, optimization, ใช้เฉลย
lineage: chunk-boundary
contribution: หาขอบ chunk จากคู่คำถาม-หลักฐาน ด้วย DP / greedy
related_order: 13
cite: QESChunker (2610.36557)
what: หาขอบ chunk ที่ทำให้ evidence ถูกค้นเจอมากที่สุด (DP / greedy) จากคู่คำถาม-evidence
needs: ไม่ train, ใช้เฉลย
relation: ชนะการตัดตาม paragraph แค่ {{calc [paper_reported.json :: qeschunker2026 :: QESChunker :: 0] - [paper_reported.json :: qeschunker2026 :: paragraph :: 0] | +.3f}} บน QASPER — เพดานของการปรับขอบต่ำ ตรงกับ [R17]
summary_by: claude
summary_checked: no
-->
## สรุป abstract
การตัด chunk ใน RAG ส่วนใหญ่ใช้กฎ heuristic งานนี้เสนอ **QESChunker** ซึ่งหาขอบ chunk ของแต่ละเอกสารจากคู่คำถาม-หลักฐาน (เขียนโดยคนหรือสร้างด้วย LLM) โดยไม่ใช้คำถามทดสอบ
ตั้งเป็นปัญหาหาค่าสูงสุดของ utility เดียว: ถ้า chunk ไม่ซ้อนกันแก้ได้ตรงด้วย dynamic programming, ถ้าซ้อนกันใช้ greedy ที่รับประกันขอบเขตการประมาณ
ทดสอบบนชุดข้อมูลที่สร้างเอง 2 ชุดและชุดสาธารณะ 3 ชุด ทั้งสองแบบชนะวิธีตัด chunk เดิมเกือบทุกกรณีใน complete-evidence recall (ใช้ hybrid retriever ตัวเดียวกัน)

## เกี่ยวกับงานเรา
เป็นตัวแทนแนว "ปรับขอบ chunk" — ใน paper ชนะการตัดตาม paragraph แค่
{{calc [paper_reported.json :: qeschunker2026 :: QESChunker :: 0] - [paper_reported.json :: qeschunker2026 :: paragraph :: 0] | +.3f}} บน QASPER
ซึ่งเล็กเทียบกับการเติมบริบทแบบงานเรา (ปัญหาคนละส่วน)

## การทำซ้ำ
paper ไม่ปล่อยโค้ด เราเขียนใหม่ตามสูตรใน paper [R47]; paper fit ขอบด้วยคำถามจาก LLM ซึ่งผิดเงื่อนไขงานนี้ จึงทำ oracle (fit ด้วยคำถามทดสอบเอง) และ cv (fit ด้วยคำถามอื่นของ paper เดียวกัน)

{{table r47_qes}}

- แม้รู้เฉลย การปรับขอบได้เพิ่มแค่ราว {{calc [qes_chunker.json :: J2s :: QES-oracle|naive :: EvRecall@300] - [qes_chunker.json :: J2s :: paragraph|naive :: EvRecall@300] | .1f}} จุด และแบบยุติธรรมไม่ได้อะไร — ขอบ paragraph จริงเกือบดีที่สุดอยู่แล้ว
- ผลทำซ้ำ: **ทำซ้ำได้บางส่วน** — ทิศทางตรงกับ paper (ปรับขอบได้เพิ่มน้อย) แต่ไม่ได้ใช้คำถามจาก LLM ตามต้นฉบับ
