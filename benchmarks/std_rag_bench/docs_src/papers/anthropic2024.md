<!--meta
short: Contextual Retrieval
title: Introducing Contextual Retrieval
authors: Anthropic
year: 2024
venue: blog
url: https://www.anthropic.com/news/contextual-retrieval
role: technique
status: read
reproduced: not-attempted
tags: contextual-retrieval, LLM, BM25
lineage: text-context
contribution: ให้ LLM เขียนบริบทสั้นต่อหน้า chunk ก่อน embed และก่อนทำ BM25
summary_by: claude
summary_checked: no
-->
## สรุป abstract
(บทความ blog ไม่มี abstract — สรุปจากเนื้อหา) chunk ใน RAG เสียบริบทเมื่อถูกแยกจากเอกสาร Contextual Retrieval ให้ LLM อ่านทั้งเอกสารแล้วเขียนบริบทสั้นๆ ต่อหน้าแต่ละ chunk
ทั้งก่อน embed (Contextual Embeddings) และก่อนทำ index BM25 (Contextual BM25) แล้วรวมผลด้วย rank fusion
อัตราค้นไม่เจอใน top-20 ลดลง {{v paper_reported.json :: anthropic2024 :: failure_reduction_pct :: contextual_embeddings | d}}% (embedding อย่างเดียว), {{v paper_reported.json :: anthropic2024 :: failure_reduction_pct :: plus_contextual_bm25 | d}}% (รวม BM25) และ {{v paper_reported.json :: anthropic2024 :: failure_reduction_pct :: plus_rerank | d}}% (เพิ่ม reranker)

## เกี่ยวกับงานเรา
ตัวเทียบที่ใช้ LLM — ผิดเงื่อนไขงานนี้ จึงไม่ได้ทดสอบเอง; ใน ConTEB และ CRAwLeR ใช้เป็น baseline ที่แรง
