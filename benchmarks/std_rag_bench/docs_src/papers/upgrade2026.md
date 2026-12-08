<!--meta
short: Upgrade the Retriever First
title: Upgrade the Retriever First: What an LLM Call per Chunk Buys in RAG
authors: Bhavik Mangla
year: 2026
venue: arXiv
arxiv: 2603.23533
pdf: ../../Papers/03_Text_Context/2026_Upgrade_the_Retriever_First.pdf
role: related
links: compares=anthropic2024,gunther2024; uses-dataset=qasper2021
tags: contextual-retrieval, enrichment, preregistered
lineage: text-context
contribution: เทียบการเรียก LLM ต่อ chunk กับ prefix โครงสร้างที่ได้ฟรี (ลงทะเบียนแผนก่อน)
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ระบบ RAG จำนวนมากเรียก LLM หนึ่งครั้งต่อ chunk ตอนทำ index เพื่อเติมชื่อเรื่อง / สรุป / คำถาม หรือบริบทของเอกสาร (contextual retrieval)
งานนี้ลงทะเบียนแผนก่อนสร้าง index แล้วเทียบกับ prefix เส้นทางหัวข้อที่ได้ฟรีและตัวค้นที่ดีกว่า: บน Qasper การเติมด้วย LLM 7B ชนะ prefix ฟรี
{{v paper_reported.json :: upgrade2026 :: enrich_vs_prefix_recall_gain | +.1f}} จุด recall ภายใต้ hybrid แต่เมื่อใช้ตัวค้นที่แข็งที่สุดผลเทียบเท่ากัน ส่วน contextual retrieval ใช้ token มากกว่า {{v paper_reported.json :: upgrade2026 :: cr_token_ratio :: 0 | .1f}}–{{v paper_reported.json :: upgrade2026 :: cr_token_ratio :: 1 | .1f}} เท่า
คำแนะนำ: อัปเกรดตัวค้นก่อน ตัด chunk ตาม header และเติมข้อมูลด้วย LLM เพื่อการค้นแบบ lexical เป็นหลัก — และ **late chunking ทำให้ recall บน Qasper ลดลง**

## เกี่ยวกับงานเรา
ยืนยันผล 3.1 ของเรา (late chunking ทำร้าย Qasper) อย่างอิสระ และสนับสนุนว่าบริบทแบบไม่ใช้ LLM (prefix โครงสร้าง) แข่งได้กับแบบใช้ LLM
