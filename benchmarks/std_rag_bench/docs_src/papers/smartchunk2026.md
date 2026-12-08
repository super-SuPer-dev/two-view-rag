<!--meta
short: SmartChunk
title: SmartChunk Retrieval: Query-Aware Chunk Compression with Planning for Efficient Document RAG
authors: Xuechen Zhang, Koustava Goswami, Samet Oymak, Jiasi Chen, Nedim Lipka
year: 2025
venue: arXiv (REPORT อ้าง ICLR 2026)
arxiv: 2602.22225
pdf: ../../Papers/04_Chunk_Boundary/2025_SmartChunk.pdf
role: related
status: read
reproduced: not-attempted
our_R: 46
tags: chunking, RL, planner
lineage: chunk-boundary
contribution: planner ที่ train ด้วย RL เลือกระดับความละเอียดของ chunk ต่อ query
related_order: 11
cite: SmartChunk / STITCH (Zhang et al., 2602.22225; ICLR 2026)
what: planner 1.5B ที่ train ด้วย RL เลือกระดับความละเอียดของ chunk ต่อ query
needs: RL + LLM ตอน inference
relation: ได้คุณภาพเท่าวิธีลำดับชั้นเดิม (QA acc {{v paper_reported.json :: smartchunk2026 :: SmartChunk :: 0 | .3f}} vs MAL RAG {{v paper_reported.json :: smartchunk2026 :: MAL RAG :: 0 | .3f}}) แต่ถูกกว่า ~{{v paper_reported.json :: smartchunk2026 :: cost_ratio | d}} เท่า (6.3)
summary_by: claude
summary_checked: no
-->
## สรุป abstract
chunk ขนาดตายตัวและการค้นแบบแบนทำให้ RAG ไวต่อขนาด chunk มีสัญญาณรบกวน และขยายไปคลังใหญ่ได้ไม่ดี
SmartChunk ปรับความละเอียดของการค้นต่อคำถาม: planner เลือกระดับของ chunk (train ด้วยวิธี RL ใหม่ชื่อ STITCH) และโมดูลบีบอัดสร้าง embedding ของ chunk ระดับสูงโดยไม่ต้องสรุปซ้ำ
ทดสอบบน QA 5 ชุดและชุดนอกโดเมน 1 ชุด: ชนะ baseline ชั้นนำโดยใช้ต้นทุนต่ำกว่า และขยายไปคลังใหญ่ได้ดี (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
แนว RL chunking — ปรับระดับ / ขอบ chunk ซึ่งแก้ปัญหาคนละส่วนกับการเติมบริบทของเรา (6.3)
