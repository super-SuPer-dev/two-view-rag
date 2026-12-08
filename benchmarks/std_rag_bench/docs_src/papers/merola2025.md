<!--meta
short: Reconstructing Context
title: Reconstructing Context: Evaluating Advanced Chunking Strategies for Retrieval-Augmented Generation
authors: Carlo Merola, Jaspinder Singh
year: 2025
venue: ECIR 2025 workshop (KEIR)
arxiv: 2504.19754
pdf: ../../Papers/01_Late_Chunking/2025_Reconstructing_Context.pdf
role: related
status: read
reproduced: not-attempted
links: compares=gunther2024,anthropic2024
tags: late-chunking, contextual-retrieval
lineage: late-chunking
contribution: เทียบ late chunking กับ Contextual Retrieval ทั้งคุณภาพและราคา
related_order: 5
cite: Merola & Singh 2025, *Reconstructing Context* (2504.19754)
what: late vs Contextual Retrieval บน NFCorpus
needs: LLM
relation: late แพ้ early ในบางโมเดล แต่ไม่ได้อธิบายกลไก; ไม่ได้ทดสอบ late แบบจำกัดบริบท
summary_by: claude
summary_checked: no
-->
## สรุป abstract
การตัด chunk แบบขนาดตายตัวทำให้บริบทขาดตอน งานนี้เทียบสองทางแก้สำหรับ RAG: late chunking และ Contextual Retrieval (ให้ LLM เขียนบริบทให้ chunk)
ผลคือ Contextual Retrieval รักษาความต่อเนื่องของความหมายได้ดีกว่าแต่ใช้การคำนวณมากกว่า ส่วน late chunking ถูกกว่าแต่เสียความเกี่ยวข้องและความครบถ้วน (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
เห็นด้านลบของ late เหมือนเรา แต่ไม่ได้หาสาเหตุ — เราแสดงว่าเกิดจากบริบทส่วนเกิน และแก้ได้โดยไม่ใช้ LLM
