<!--meta
short: Qasper
title: A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers
authors: Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, Matt Gardner
year: 2021
venue: NAACL 2021
arxiv: 2105.03011
url: https://allenai.org/project/qasper
pdf: ../../Papers/07_Benchmarks_Other/2021_Qasper.pdf
role: dataset
status: cited-only
reproduced: not-attempted
our_R: 1, 3, 47
tags: benchmark, scientific-papers
lineage: benchmark
contribution: QA บน paper ฉบับเต็ม พร้อมหลักฐาน
summary_by: claude
summary_checked: no
-->
## สรุป abstract
QASPER มีคำถาม {{v paper_reported.json :: qasper2021 :: n_questions | ,d}} ข้อบน paper NLP {{v paper_reported.json :: qasper2021 :: n_papers | ,d}} ฉบับ ผู้ตั้งคำถามเห็นแค่ชื่อเรื่องและ abstract แต่คำถามถามถึงเนื้อหาเต็ม
ผู้ตอบอีกกลุ่มตอบพร้อมระบุหลักฐาน โมเดลที่เก่งงาน QA อื่นทำได้แย่ที่นี่ ห่างจากคนอย่างน้อย {{v paper_reported.json :: qasper2021 :: human_gap_f1 | d}} จุด F1 เมื่ออ่านทั้ง paper

## เกี่ยวกับงานเรา
ชุดค้นภายใน paper ของเรา (evidence เป็น paragraph) — ชุดที่ late ทั้งเอกสารทำร้ายชัด
