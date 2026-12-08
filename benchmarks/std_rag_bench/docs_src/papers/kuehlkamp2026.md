<!--meta
short: Structure placebo
title: Does Document Structure Help Dense Retrieval? A Placebo-Controlled Ablation of Four Mechanisms Across Two Corpora
authors: Andrey Kuehlkamp, Priscila Correa Saboia Moreira, Samuel Rund
year: 2026
venue: arXiv (initial draft)
arxiv: 2610.10170
pdf: ../../Papers/03_Text_Context/2026_Structure_placebo.pdf
role: related
status: read
reproduced: not-attempted
links: compares=anthropic2024,dapr2024
tags: heading-prefix, placebo, evaluation
lineage: text-context
contribution: ใช้ placebo (heading สับเปลี่ยน) แยกผลของเนื้อหาออกจากผลของการแปะข้อความ
related_order: 7
cite: Kuehlkamp et al. 2026, *Does Document Structure Help?* (2610.10170)
what: ต่อ heading path หน้า chunk + กลุ่มควบคุม heading สับเปลี่ยน
needs: LLM บางส่วน
relation: heading จริงช่วยเล็กน้อยแต่มีนัยสำคัญ; ผลมาจากเนื้อหา ไม่ใช่จำนวน token
summary_by: claude
summary_checked: no
-->
## สรุป abstract
งานก่อนหน้าที่ใช้โครงสร้างเอกสารช่วย RAG ไม่ได้ควบคุมว่าการแปะข้อความใดๆ หน้า chunk ก็ทำให้ embedding เปลี่ยนอยู่แล้ว
งานนี้ทดสอบสี่กลไก (ตัดตามโครงสร้าง, บริบทที่ LLM เขียน, heading path, ค้นสองขั้น) ภายใต้โปรโตคอลเดียว ใช้ chunk ขนาดเท่ากัน และกลุ่มควบคุม placebo (heading สับเปลี่ยน)
บน Wikipedia และ QASPER: heading จริงชนะ placebo ราว {{v paper_reported.json :: kuehlkamp2026 :: real_minus_placebo :: 0 | .3f}}–{{v paper_reported.json :: kuehlkamp2026 :: real_minus_placebo :: 1 | .3f}} cov-nDCG@10
ผลเล็กแต่มีนัยสำคัญทั้งสองชุด ส่วนการค้นสองขั้นแบบง่ายทำให้แย่ลง

## เกี่ยวกับงานเรา
วิธีควบคุมแบบ placebo ตรงกับแนวของเรา (P-text vs P-pool แยกผลของ token ที่เฉลี่ยรวมออกจากผลของข้อมูล)
