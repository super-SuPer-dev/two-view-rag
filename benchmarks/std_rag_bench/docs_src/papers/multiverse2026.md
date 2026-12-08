<!--meta
short: Chunking verdict multiverse
title: Chunking Verdicts in Retrieval-Augmented Generation Depend on the Evaluation Protocol: A Multiverse Analysis
authors: Swaroop Chand J C
year: 2026
venue: Zenodo (ชุดข้อมูล + โค้ดของ manuscript)
doi: 10.5281/zenodo.24053940
pdf: ../../Papers/04_Chunk_Boundary/2026_Chunking_verdict_multiverse.pdf
role: related
tags: evaluation, chunking, reproducibility
lineage: chunk-boundary
contribution: ข้อสรุปว่า chunking แบบไหนดีกลับด้านได้ตามโปรโตคอลการประเมิน
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
(ระเบียนนี้เป็นชุดเผยแพร่โค้ดและผลของ manuscript — สรุปจากคำอธิบายชุดเผยแพร่) ศึกษาว่าข้อสรุปเรื่องวิธี chunking ใน RAG เปลี่ยนไปอย่างไร
เมื่อประเมินแบบ**ดึงจำนวน chunk เท่ากัน** เทียบกับ**ดึงปริมาณข้อความเท่ากัน** ด้วยการวิเคราะห์แบบ multiverse พร้อมแผนวิเคราะห์ การตรวจสถิติอิสระ
และการโยงทุกข้ออ้างกลับไปหาผล (claim-to-result tracing)

## เกี่ยวกับงานเรา
ตรงกับเหตุผลที่เราวัด Qasper ด้วยงบคำเท่ากัน (EvRecall@B) แทนจำนวน chunk เท่ากัน — ถ้าไม่คุมงบ วิธีที่ chunk ยาวจะได้เปรียบ
