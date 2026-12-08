<!--meta
short: ConTEB / InSeNT
title: Context is Gold to find the Gold Passage: Evaluating and Training Contextual Document Embeddings
authors: Max Conti, Manuel Faysse, Gautier Viaud, Antoine Bosselut, Céline Hudelot, Pierre Colombo
year: 2025
venue: arXiv (หน้า arXiv เขียน Under Review; REPORT อ้าง EMNLP 2025)
arxiv: 2505.24782
doi: 10.48550/arXiv.2505.24782
url: https://github.com/illuin-tech/contextual-embeddings
pdf: ../../Papers/02_Train_Context/2025_ConTEB_InSeNT.pdf
role: core
status: read
reproduced: no
our_R: 18, 28
links: extends=gunther2024
tags: benchmark, contextual-embedding, train
lineage: train-context, benchmark
contribution: benchmark ConTEB + train ให้ embedding ใช้บริบทของเอกสาร (InSeNT)
related_order: 2
cite: Conti et al. 2025, ConTEB / InSeNT (2505.24782)
what: benchmark ที่ chunk ต้องใช้บริบท + train ให้ใช้บริบทข้าง chunk
needs: train
relation: late {{v paper_reported.json :: conti2025_insent :: late_minus_naive :: covid-qa | .0f}} บน CovidQA; แก้ด้วยการ train
summary_by: claude
summary_checked: no
-->
## สรุป abstract
วิธี embed เอกสารทั่วไป encode แต่ละ chunk แยกกัน จึงไม่ได้ใช้ข้อมูลจากส่วนอื่นของเอกสาร
งานนี้สร้าง benchmark **ConTEB** เพื่อวัดว่าตัวค้นหาใช้บริบทของทั้งเอกสารได้หรือไม่ และพบว่าโมเดล embedding ชั้นนำทำได้ไม่ดีเมื่อคำถามต้องอาศัยบริบท
จากนั้นเสนอ **InSeNT** ซึ่ง post-train แบบ contrastive โดยใช้ negative จากภายในลำดับเดียวกัน ร่วมกับการ pool แบบ late chunking
ผลคือค้นบน ConTEB ดีขึ้นมากโดยไม่เสียความสามารถเดิมของโมเดล และ embedding ทนต่อการตัด chunk ที่ไม่ดีและคลังที่ใหญ่ขึ้น; ปล่อยโค้ดและข้อมูลทั้งหมด

## เกี่ยวกับงานเรา
ConTEB เป็นชุดหลักที่เราใช้ทดสอบ (21 ชุด) และ InSeNT เป็น SOTA แบบ train ที่เราเทียบ — วิธีของเราไม่ train แต่ได้สูงกว่าโมเดลที่ปล่อยมาใน 4 / 5 ชุด

## การทำซ้ำ
ประเมินโมเดล InSeNT ที่ปล่อยบน HF ด้วยข้อมูลและโค้ดประเมินของผู้เขียน [R28]

{{table r28_insent}}

- ผลทำซ้ำ: **ทำซ้ำตัวเลขใน paper ไม่ได้** (football {{v paper_reported.json :: conti2025_insent :: InSeNT :: football | .1f}} ใน paper vs {{v insent_eval_p1_e1.json :: football :: InSeNT-late | .1f}} จากโมเดลที่ปล่อย)
- ตรวจแล้วว่าไม่ใช่ prefix, attention, ความละเอียด หรือเวอร์ชัน transformers; อาจมาจากข้อมูลรุ่นก่อน แต่ยืนยันไม่ได้
- จึงยังอ้างว่าวิธีของเราดีกว่า SOTA ไม่ได้ — อ้างได้แค่ "ดีกว่าโมเดลที่ปล่อยออกมา บนข้อมูลเดียวกัน"
