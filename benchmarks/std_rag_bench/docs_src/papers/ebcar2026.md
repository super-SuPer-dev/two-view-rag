<!--meta
short: EBCAR
title: Embedding-Based Context-Aware Reranker
authors: Ye Yuan, Mohammad Amin Shabani, Siqi Liu
year: 2026
venue: ICLR 2026
arxiv: 2510.13329
pdf: ../../Papers/02_Train_Context/2026_EBCAR.pdf
role: related
links: uses-dataset=conti2025
tags: reranker, cross-passage, train
lineage: train-context
contribution: reranker เบาที่ทำงานบน embedding ของ passage และใช้บริบทข้าม passage
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
การตัดเอกสารยาวเป็น passage ช่วยให้ค้นละเอียดขึ้น แต่ทำให้คำถามที่ต้องอนุมานข้าม passage (แก้ coreference, แยก entity, รวมหลักฐานหลายที่) ยากขึ้น
และ reranker ชั้นนำแม้ใช้ LM ใหญ่ก็ยังมองข้ามปัญหานี้ งานนี้เสนอ **EBCAR** reranker เบาที่ทำงานตรงบน embedding ของ passage ที่ค้นได้
ใช้ข้อมูลโครงสร้างของ passage และ attention แบบผสม (ระหว่างเอกสาร + ภายในเอกสาร) ผลบน ConTEB ดีกว่า reranker ชั้นนำทั้งความแม่นและความเร็ว

## เกี่ยวกับงานเรา
แก้ปัญหาเดียวกับเราที่ชั้น reranker (เทียบ zR / zsum(c, n2) ใน 5.1) แต่ต้อง train; ใช้ ConTEB เหมือนเรา
