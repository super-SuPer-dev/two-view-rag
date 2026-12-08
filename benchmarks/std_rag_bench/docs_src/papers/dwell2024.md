<!--meta
short: Dwell in the Beginning
title: Dwell in the Beginning: How Language Models Embed Long Documents for Dense Retrieval
authors: João Coelho, Bruno Martins, João Magalhães, Jamie Callan, Chenyan Xiong
year: 2024
venue: ACL 2024
arxiv: 2404.04163
pdf: ../../Papers/06_Embedders/2024_Dwell_in_the_Beginning.pdf
role: related
tags: positional-bias, long-document
lineage: embedder
contribution: พบว่า embedding ของเอกสารยาวเอนไปทางต้นเอกสาร
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ศึกษา positional bias ของโมเดลภาษาเมื่อใช้ทำ embedding เอกสารยาวสำหรับค้นเว็บ ต่อยอดจากงานที่พบว่าโมเดลแบบ causal "ลืม" ส่วนกลางของข้อความ
ตรวจทุกขั้นของการ train ตัวค้น (pre-train LM, contrastive pre-train, fine-tune) บน MS-MARCO document
พบว่าหลัง contrastive pre-train embedding ก็จับต้นเอกสารได้ดีกว่าส่วนอื่นแล้ว และการ fine-tune ทำให้เอนหนักขึ้นอีก (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
อธิบายส่วนหนึ่งของปัญหา "chunk แรกดูดคะแนน" (4.6): ต้นเอกสารถูกให้น้ำหนักเกินในตัว encoder เอง
