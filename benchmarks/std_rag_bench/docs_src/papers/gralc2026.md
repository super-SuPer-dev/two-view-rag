<!--meta
short: GraLC-RAG
title: Graph-Aware Late Chunking for Retrieval-Augmented Generation in Biomedical Literature
authors: Pouria Mortezaagha, Arya Rahgozar
year: 2026
venue: arXiv
arxiv: 2603.22633
doi:
url:
pdf: ../gralc_repro/paper/2603.22633v1_GraLC-RAG.pdf
role: core
status: read
reproduced: no
our_R:
links: extends=gunther2024
tags: late-chunking, structure, knowledge-graph, biomedical
lineage: late-chunking
contribution: late chunking + กราฟโครงสร้างเอกสาร + ความรู้จาก UMLS
summary_by: claude
summary_checked: no
-->
## สรุป abstract
ระบบ RAG สำหรับบทความชีวการแพทย์มักวัดด้วย MRR ซึ่งดูแค่ว่าเจอ chunk ที่ถูกที่สุดหรือไม่ ผู้เขียนแย้งว่าสำหรับบทความฉบับเต็ม ควรวัดด้วยว่าดึงหลักฐานได้จากหลาย section หรือไม่
จึงเสนอ **GraLC-RAG** ที่รวม late chunking กับกราฟโครงสร้างเอกสาร: หาขอบ chunk ตามโครงสร้าง, ใส่ความรู้จาก UMLS และค้นแบบ hybrid ตามกราฟ
ทดสอบ 6 วิธีบนบทความ PubMed Central ด้วยตัววัดสองกลุ่ม (MRR / Recall@k และตัววัดการครอบคลุม section)
ผล: semantic chunking ได้ MRR สูงสุดแต่ดึงจาก section เดียวเสมอ ส่วนวิธีที่รู้โครงสร้างได้ MRR ต่ำกว่าแต่ดึงจาก section มากกว่าถึง {{v paper_reported.json :: gralc2026 :: section_coverage_ratio | .1f}} เท่า
และการใส่ KG ช่วยลดช่องว่างคุณภาพคำตอบได้บางส่วน — สรุปว่าตัววัดมาตรฐานประเมินค่าวิธีที่ดึงข้ามโครงสร้างต่ำเกินไป

## เกี่ยวกับงานเรา
เป็นจุดเริ่มของโครงงาน (REPORT หัวข้อ 1): เราทำซ้ำแล้วพบว่าตัวเลขเด่นมาจาก bug ของตัววัด เมื่อวัดให้ถูกความต่างหายไป จึงหันมาศึกษา late chunking เอง

## การทำซ้ำ
ทำซ้ำใน `gralc_repro/` (รายละเอียด `gralc_repro/RESULTS.md`) — ตรวจตัววัดด้วย oracle (ระบบที่ดึง section ถูกทุกครั้ง ควรได้ค่าเต็ม)

| ตัววัด CS Recall ของ oracle (fulltext) | ค่า |
|---|---|
| ตัววัดตามโค้ดของ paper | {{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_v1 | .3f}} |
| ตัวที่ผู้เขียนแก้ภายหลังใน repo | {{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_fixed | .3f}} |
| ตัวที่เราแก้ (จับคู่ชื่อ section แบบไม่สนตัวพิมพ์) | {{v ../gralc_repro/results/summary.json :: oracle :: fulltext :: oracle_CSR_imrad | .3f}} |

- ตัวเลข {{v paper_reported.json :: gralc2026 :: section_coverage_ratio | .1f}} เท่ามาจาก bug: chunk ที่ไม่มี label ถูกนับเป็น 1 section และเทียบ "Methods" กับ "methods" ไม่ตรงกัน
- ผลทำซ้ำ: **ข้อสรุปหลักทำซ้ำไม่ได้** — เมื่อวัดให้ถูก ความต่างระหว่างวิธีหายไป
