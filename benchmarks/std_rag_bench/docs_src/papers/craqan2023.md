<!--meta
short: CRaQAn
title: Releasing the CRaQAn (Coreference Resolution in Question-Answering): An open-source dataset and dataset creation methodology using instruction-following models
authors: Rob Grzywinski, Joshua D'Arcy, Rob Naidoff, Ashish Shukla, Alex Browne, Ren Gibbons, et al.
year: 2023
venue: arXiv
arxiv: 2311.16338
pdf: ../../Papers/07_Benchmarks_Other/2023_CRaQAn.pdf
role: dataset
tags: benchmark, coreference, neighbour-context
lineage: benchmark
contribution: ชุด QA ที่ต้องแก้ coreference ข้าม chunk
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ความท้าทายหลักของการค้นเพื่อ QA บนเอกสารยาวคือการแก้ coreference เมื่อข้อความถูกตัดเป็น chunk แต่ไม่มีชุดข้อมูลเปิดสำหรับทดลอง
งานนี้ปล่อยชุด **CRaQAn** มากกว่า {{v paper_reported.json :: craqan2023 :: n_qa_min | d}} คู่คำถาม-คำตอบที่ต้องแก้ coreference พร้อมวิธีสร้างชุดข้อมูลด้วย GPT-4 และวงจรวิจารณ์-ปรับปรุงซ้ำ

## เกี่ยวกับงานเรา
ผู้สมัครชุดที่สี่สำหรับกรณีข้อมูลอยู่ chunk ข้างๆ (todo #11) — ดาวน์โหลดต้องขออนุญาตก่อน
