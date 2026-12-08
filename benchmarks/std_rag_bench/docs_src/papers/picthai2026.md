<!--meta
short: PIC-Thai
title: PIC-Thai: Morphologically-Aware Dynamic Chunking for Semantic Integrity in Thai Retrieval-Augmented Generation
authors: Phongsakon Sriwicha, Thanayot Monthichachat, Pichamon Muroh, Santitham Prom-on
year: 2026
venue: JCSSE 2026
doi: 10.1109/jcsse68839.2026.11596807
role: related
tags: thai, legal, chunking
lineage: chunk-boundary
contribution: ตัด chunk ภาษาไทยแบบรู้ morphology + pseudo-instruction
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ภาษาไทยไม่มีช่องว่างระหว่างคำ ขอบประโยคไม่ชัด และมาตรากฎหมายยาว การตัดตามจำนวนตัวอักษรจึงไม่น่าเชื่อถือ
**PIC-Thai** ปรับวิธี chunking ที่นำทางด้วย pseudo-instruction ให้รู้ morphology ของไทย (ตัดหน่วยย่อยแบบไทย, สร้าง instruction ด้วย mT5, ติดตามความคล้ายประโยค-instruction)
บน {{v paper_reported.json :: picthai2026 :: n_pairs | d}} คู่คำถาม-บริบททางกฎหมาย ได้ Recall@3 {{v paper_reported.json :: picthai2026 :: recall3 | .3f}} และ MRR@3 {{v paper_reported.json :: picthai2026 :: mrr3 | .3f}} ดีกว่าตัวตัดพื้นฐานที่เทียบ
แต่บน Wikipedia ไทยตัวตัดแบบง่ายยังแข่งได้ — จึงเหมาะกับกฎหมายไทยที่โครงสร้างซับซ้อนมากกว่าเป็นตัวตัดทั่วไป

## เกี่ยวกับงานเรา
เราใช้หน่วย "มาตรา" ของ NitiBench ตรงๆ (ครบในตัว) — งานนี้ช่วยตอนเอกสารไทยไม่มีโครงสร้างให้ตัด
