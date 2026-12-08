<!--meta
short: LumberChunker
title: LumberChunker: Long-Form Narrative Document Segmentation
authors: André V. Duarte, João Marques, Miguel Graça, Miguel Freire, Lei Li, Arlindo L. Oliveira
year: 2024
venue: arXiv
arxiv: 2406.17526
url: https://github.com/joaodsmarques/LumberChunker
pdf: ../../Papers/04_Chunk_Boundary/2024_LumberChunker.pdf
role: technique
status: cited-only
reproduced: not-attempted
tags: chunking, LLM
lineage: chunk-boundary
contribution: ให้ LLM หาจุดที่เนื้อหาเริ่มเปลี่ยนเพื่อตัด chunk
summary_by: claude
summary_checked: no
-->
## สรุป abstract
การค้นควรใช้ส่วนของเอกสารที่ยาวไม่เท่ากันตามการเปลี่ยนความหมาย LumberChunker ให้ LLM ดูกลุ่ม passage ที่ติดกันแล้วถามซ้ำๆ ว่าเนื้อหาเริ่มเปลี่ยนที่ไหน
สร้าง GutenQA (คู่คำถาม-คำตอบ {{v paper_reported.json :: lumberchunker2024 :: gutenqa_pairs | ,d}} คู่จากหนังสือ {{v paper_reported.json :: lumberchunker2024 :: gutenqa_books | d}} เล่มใน Project Gutenberg)
ผล: DCG@20 ดีกว่า baseline ที่แรงที่สุด {{v paper_reported.json :: lumberchunker2024 :: dcg20_gain_pct | .2f}}% และใน RAG ชนะตัวตัดอื่น; ปล่อยโค้ดและข้อมูล

## เกี่ยวกับงานเรา
เป็น baseline ในงาน chunking ที่เราเทียบ (LitSeg, Zhou 2026)
