<!--meta
short: Late Chunking
title: Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models
authors: Michael Günther, Isabelle Mohr, Daniel James Williams, Bo Wang, Han Xiao
year: 2024
venue: arXiv (v3 ก.ค. 2025)
arxiv: 2409.04701
doi: 10.48550/arXiv.2409.04701
url:
pdf: ../../Papers/01_Late_Chunking/2024_Late_Chunking.pdf
role: core
status: read
reproduced: yes
our_R: 3, 4, 5, 8, 18
links: uses-model=jinav22023
tags: late-chunking, long-context, ไม่ train
lineage: late-chunking
contribution: encode ทั้งเอกสารก่อน แล้วค่อยแบ่ง token เป็น chunk ตอน pooling
summary_by: claude
summary_checked: no
-->
## สรุป abstract
การตัดเอกสารเป็น chunk สั้นแล้ว embed ทีละ chunk ช่วยให้ค้นหาได้แม่นขึ้น แต่แต่ละ chunk จะเสียบริบทจาก chunk รอบข้าง
งานนี้เสนอ **late chunking**: ให้โมเดล embedding ที่รับข้อความยาวได้อ่านทั้งเอกสารก่อน แล้วค่อยแบ่ง token เป็น chunk ตอนท้าย (ก่อน mean pooling)
embedding ของแต่ละ chunk จึงมีข้อมูลจากทั้งเอกสาร วิธีนี้ใช้กับโมเดล long-context ได้ทั่วไปโดยไม่ต้อง train เพิ่ม
และผู้เขียนเสนอวิธี fine-tune เพิ่มเพื่อให้ late chunking ดีขึ้นอีก ผลคือดีกว่าการ embed แยกในงานค้นหาหลายแบบ (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
เป็นจุดเริ่มของงานนี้ เราพบว่า late ทั้งเอกสารทำร้ายงานที่ต้องเลือก chunk ที่ถูกภายในเอกสาร
(NitiBench jina-v3 MRR@10 {{v head_local.json :: niti_J3 :: naive :: score | .3f}} → {{v head_local.json :: niti_J3 :: ทั้งเอกสาร :: score | .3f}})
แต่ช่วยเมื่อ chunk ขาดข้อมูล (ConTEB football {{v head_local.json :: conteb_football_J3 :: naive :: score | .1f}} → {{v head_local.json :: conteb_football_J3 :: ทั้งเอกสาร :: score | .1f}}) — REPORT หัวข้อ 3

## การทำซ้ำ
ทำซ้ำใน `paper_repro/` ([notebook](../../paper_repro/reproduce_late_chunking.ipynb)) ด้วยโค้ดของเราเองตามคำอธิบายใน paper

{{table repro_gunther_t1}}

- **Table 1 ของ paper มาจาก jina-v2-base** ไม่ใช่ v2-small ตามที่เนื้อหาเขียน — ตัวเลขตรงทุกหลัก
- ข้อสรุปของ paper เป็นจริงทั้งสองโมเดล: ประโยคที่ไม่มีคำว่า Berlin ได้ cosine สูงขึ้นมากด้วย late chunking
- Table 2 (BEIR) ทำซ้ำได้ใกล้เคียง: late ดีกว่า naive แทบทุกกรณี; Table 6 คอลัมน์ overlap ของ paper ดูเหมือนสลับกัน (รายละเอียดใน notebook)
- ผลทำซ้ำ: **ทำซ้ำได้** — แต่ benchmark ของ paper วัดระดับเอกสาร จึงมองไม่เห็นด้านลบที่เราพบ (REPORT หัวข้อ 7)
