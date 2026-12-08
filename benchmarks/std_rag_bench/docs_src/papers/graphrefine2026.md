<!--meta
short: Graph embedding refinement
title: Bridging Context Gaps in Chunked Retrieval with Graph-Based Embedding Refinement
authors: Xintong Tan, Ruitao Wang, Liuxing Lu
year: 2026
venue: EIECT 2026
doi: 10.1109/eiect71327.2026.11771757
role: related
links: related=gunther2024
tags: training-free, neighbour-context, post-hoc
lineage: late-chunking
contribution: เติมบริบทให้ embedding ของ chunk หลัง encode ด้วยกราฟ passage (ไม่ encode ใหม่)
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
RAG ค้นระดับ chunk ที่ encode แยกกัน ทำให้ความต่อเนื่องข้ามขอบ chunk หายไป งานนี้เสนอการปรับ embedding ของ chunk **หลัง encode โดยไม่ train และไม่ encode ใหม่**
สร้างกราฟ passage จากลำดับต่อเนื่อง (แกนหลัก) ความคล้ายทางความหมาย และ entity ร่วม แล้วกระจายข้อมูลแบบคงที่ + residual ให้ได้เวกเตอร์ที่มีบริบท
ไม่เปลี่ยน query encoder หรือการค้น บน Natural Questions / TriviaQA Recall@5 และ Hit@5 ดีกว่า BGE-M3 เดิม และส่วนที่ช่วยมากที่สุดคือความต่อเนื่องตามลำดับ

## เกี่ยวกับงานเรา
ต่างจากผลของเรา [R6–R7] ที่การผสม embedding หลัง encode ไม่ช่วยงานค้นภายในเอกสาร — งานนี้วัดการค้นทั้งคลัง (NQ / TriviaQA) ซึ่งบริบทร่วมมักช่วย
