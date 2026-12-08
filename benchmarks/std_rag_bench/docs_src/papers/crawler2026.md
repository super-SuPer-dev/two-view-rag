<!--meta
short: CRAwLeR
title: CRAwLeR -- Cross-Reference Aware Legal Retrieval
authors: Maciej Jalocha, William Michelsen
year: 2026
venue: arXiv
arxiv: 2606.21676
doi: 10.48550/arXiv.2606.21676
url:
pdf: ../../Papers/07_Benchmarks_Other/2026_CRAwLeR.pdf
role: dataset
status: read
reproduced: not-attempted
our_R: 35, 48, 49
links: compares=anthropic2024
tags: benchmark, legal, neighbour-context
lineage: benchmark
contribution: benchmark ที่คำถามต้องใช้ chunk ที่ถูกอ้างถึงจริง (ตรวจด้วยคน)
summary_by: claude
summary_checked: no
-->
## สรุป abstract
benchmark สำหรับค้น chunk ที่ต้องใช้บริบทส่วนใหญ่นำงานเดิมมาใช้ซ้ำ และไม่ได้แสดงว่าคำถามต้องใช้บริบทจริง
งานนี้เจาะเฉพาะ **การอ้างอิงข้ามมาตราในกฎหมาย**: หาการอ้างอิง เลือกตัวอย่าง ผูก chunk เป้าหมายกับ chunk บริบท ให้ LLM สร้างคำถามที่ต้องใช้บริบท
แล้วกรองด้วยตัวค้นที่ไม่ใช้บริบทและ prompt ตรวจซ้ำ ได้ชุด CRAwLeR-DK (เดนมาร์ก) และ CRAwLeR-PL (โปแลนด์)
ตรวจด้วยคนพบว่าคำถามส่วนใหญ่ต้องใช้บริบทจริง วิธีที่ดีที่สุด (Contextual Retrieval แบบใช้ LLM) ได้ Recall@10 ราว {{v paper_reported.json :: crawler2026 :: bge_m3_contextual_R@10 | %.0f}}% บน DK
— ยังห่างจากการแก้ได้ และช่องว่างที่เหลือมาจาก LLM ที่ใส่บริบทมากกว่าตัวค้น

## เกี่ยวกับงานเรา
ใช้เป็นชุดยืนยันว่า "บริบทข้างๆ จำเป็นเมื่อข้อมูลอยู่ chunk ที่ถูกอ้างถึง" [R35] (ไม่ได้ทำซ้ำตัวเลขของ paper — ใช้ข้อมูลของเขาทดสอบวิธีเรา)

{{table r35_crawler}}

ข้างๆ ±32 เพิ่มผลเป็นราวสองเท่าโดยไม่ใช้ LLM; หัวเอกสารของกฎหมายยาวไม่ใช่ข้อมูลที่ chunk ขาด
