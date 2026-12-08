<!--meta
short: Chunking Is Not the Bottleneck
title: Chunking Is Not the Bottleneck: Why RAG Evaluation Must Look beyond Segmentation Strategy
authors: Aaditya Chauhan, Nivas Hegde
year: 2026
venue: DATA 2026
doi: 10.5220/0015150400004091
pdf: ../../Papers/04_Chunk_Boundary/2026_Chunking_Is_Not_the_Bottleneck.pdf
role: related
tags: evaluation, variance-decomposition
lineage: chunk-boundary
contribution: แยกความแปรปรวน: ชุดข้อมูลและ embedding สำคัญกว่าวิธี chunking มาก
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ทดลองแบบ factorial (chunking 4 แบบ × embedding 2 × ขนาด chunk 2 × ชุด QA 2) แล้วแยกความแปรปรวนของคุณภาพการค้น
พบว่าชุดข้อมูล ({{v paper_reported.json :: notbottleneck2026 :: dataset_pct :: 0 | d}}–{{v paper_reported.json :: notbottleneck2026 :: dataset_pct :: 1 | d}}%) และ embedding ({{v paper_reported.json :: notbottleneck2026 :: embedding_pct :: 0 | d}}–{{v paper_reported.json :: notbottleneck2026 :: embedding_pct :: 1 | d}}%) อธิบายได้ส่วนใหญ่
ขณะที่วิธี chunking อธิบายได้แค่ {{v paper_reported.json :: notbottleneck2026 :: chunking_pct :: 0 | d}}–{{v paper_reported.json :: notbottleneck2026 :: chunking_pct :: 1 | d}}% และไม่มีนัยสำคัญ; ผลไม่ส่งถึงคุณภาพคำตอบด้วย
จึงเสนอให้ benchmark รายงานการแยกความแปรปรวนคู่กับตัวเลขรวม

## เกี่ยวกับงานเรา
สอดคล้องกับ 3.3 ของเรา: ตำแหน่งตัดสำคัญน้อยกว่า "ข้อมูลที่ chunk ขาด" — และชี้ว่าผลขึ้นกับชุดข้อมูลมาก (เราจึงแยกชุดเลือกค่ากับชุดยืนยัน)
