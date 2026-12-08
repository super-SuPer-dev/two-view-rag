<!--meta
short: Name bias
title: What is in a name? Mitigating Name Bias in Text Embeddings via Anonymization
authors: Sahil Manchanda, Pannaga Shivaswamy
year: 2025
venue: arXiv
arxiv: 2502.02903
pdf: ../../Papers/07_Benchmarks_Other/2025_Name_bias.pdf
role: technique
status: read
reproduced: not-attempted
our_R: 42
tags: name-bias, anonymization, ไม่ train
contribution: ตัดชื่อเฉพาะออกจากข้อความตอน inference ลด bias ของชื่อใน embedding
summary_by: claude
summary_checked: no
-->
## สรุป abstract
พบ bias ใน text embedding ที่ผูกกับชื่อเฉพาะ (คน สถานที่ องค์กร): ชื่อทำให้ข้อความที่ไม่เกี่ยวกันดูคล้ายกัน หรือข้อความที่ตรงกันดูต่างกัน
แสดง bias นี้ในโมเดล embedding หลายตัว แล้วเสนอ anonymization ตอน inference ที่ตัดการอ้างถึงชื่อแต่คงใจความ ไม่ต้อง train และช่วยได้อย่างมีนัยสำคัญในสองงาน

## เกี่ยวกับงานเรา
เราลองตัดชื่อจาก query ตอนค้น naive เพื่อแก้ chunk แรกดูดคะแนน — แก้ชุดชีวประวัติได้แต่ทำร้ายชุดอื่น [R42]
