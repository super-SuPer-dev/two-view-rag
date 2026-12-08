<!--meta
short: LitSeg
title: LitSeg: Narrative-Aware Document Segmentation for Literary RAG
authors: Ruikang Zhang, Zhanni Chen, Yiqiao Cai, Qi Su
year: 2026
venue: arXiv
arxiv: 2605.27156
pdf: ../../Papers/04_Chunk_Boundary/2026_LitSeg.pdf
role: related
status: read
reproduced: not-attempted
our_R: 46
links: compares=lumberchunker2024
tags: chunking, LLM, distillation, literature
lineage: chunk-boundary
contribution: ตัด chunk ตามโครงเรื่องด้วย LLM แล้ว distill ลงโมเดลเล็ก
related_order: 12
cite: LitSeg / LitSeg-Lite (2605.27156)
what: ตัด chunk วรรณกรรมด้วย LLM หลายขั้น แล้ว distill ลงโมเดลเล็กด้วย SFT + GRPO
needs: RL + LLM teacher
relation: GutenQA MRR {{v paper_reported.json :: litseg2026 :: LitSeg-Lite :: 0 | .3f}} vs LumberChunker + Merge {{v paper_reported.json :: litseg2026 :: LumberChunker + Merge :: 0 | .3f}} (6.3)
summary_by: claude
summary_checked: no
-->
## สรุป abstract
การตัด chunk วรรณกรรมสำหรับ RAG มักตัดกลางเหตุการณ์และทำให้การอ้างอิงขาด เพราะตัวตัดเดิมไม่รู้โครงเรื่อง
LitSeg ใช้ LLM หลายขั้นดึงเหตุการณ์ ทำความเข้าใจโครงเรื่อง และหาจุดเปลี่ยนก่อนตัด แล้วสร้าง LitSeg-Lite ที่ตัดในรอบเดียวโดย train จากผลของ LitSeg (distillation สองขั้น)
ผล: chunk ต่อเนื่องกว่า ค้นแม่นกว่า และ QA ดีกว่า baseline; LitSeg-Lite ได้ใกล้ตัวครูด้วยต้นทุนต่ำกว่ามาก (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
แนวปรับขอบ chunk ด้วย LLM — ผิดเงื่อนไขงานนี้ ใช้เป็นตัวเทียบตัวเลขเท่านั้น (6.3)
