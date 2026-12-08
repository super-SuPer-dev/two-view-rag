<!--meta
short: The Fusion Tax
title: The Fusion Tax: A Diagnostic Analysis of When Hybrid Retrieval Hurts
authors: Aaditya Chauhan, Arun Agarwal
year: 2026
venue: IEEE Access
arxiv: 2610.30612
pdf: ../../Papers/05_Fusion/2026_The_Fusion_Tax.pdf
role: related
links: related=rrf2009
tags: fusion, risk, per-query
lineage: fusion
contribution: วัดว่า hybrid ทำให้ query จำนวนมากแย่กว่าตัวค้นเดี่ยวที่ดีกว่า
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
hybrid (sparse + dense) ถูกแนะนำทั่วไปเพราะผลรวมดีขึ้น งานนี้ถามว่าต่อ query แต่ละข้อเสียอะไร โดยถือว่า "ไม่รวม" เป็นทางเลือกหนึ่ง
ทดลองกับ BM25, dense 5 ตัว, SPLADE และ cross-encoder บน BEIR 7 ชุด: แม้วิธีที่ดีที่สุดก็จัดเอกสารที่ถูกต่ำกว่าตัวค้นเดี่ยวที่ดีกว่าใน
{{v paper_reported.json :: fusiontax2026 :: below_better_component_pct :: 0 | d}}–{{v paper_reported.json :: fusiontax2026 :: below_better_component_pct :: 1 | d}}% ของ query และต่ำกว่า dense อย่างเดียวใน {{v paper_reported.json :: fusiontax2026 :: below_dense_only_pct :: 0 | d}}–{{v paper_reported.json :: fusiontax2026 :: below_dense_only_pct :: 1 | d}}%
เรียกการเสียนี้ว่า "fusion tax" — RRF เสียมากเมื่อ dense แข็งกว่าชัด และคาดการณ์ข้ามคลังได้ไม่ดี

## เกี่ยวกับงานเรา
ตรงกับที่เราวัด "เสียเทียบตัวที่ดีกว่า" (regret) ของการรวมคะแนน — และเหตุผลที่เราเลือก z-max ที่ปกป้องกรณีแย่
