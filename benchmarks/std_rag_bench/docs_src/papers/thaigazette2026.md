<!--meta
short: Thai Royal Gazette retrieval
title: An Empirical Study of Evidence Retrieval for Retrieval Augmented Generation over the Thai Royal Gazette
authors: Pantai Suyasri, Pawitsapak Akarajaradwong, Chompakorn Chaksangchaichot
year: 2026
venue: NLLP 2026
doi: 10.18653/2026.nllp-1.19
pdf: ../../Papers/04_Chunk_Boundary/2026_Thai_Royal_Gazette_retrieval.pdf
role: related
links: related=nitibench2025
tags: thai, legal, retrieval-unit
lineage: chunk-boundary, benchmark
contribution: ชุดข้อมูลราชกิจจานุเบกษา + เทียบหน่วยค้นแบบไม่ขึ้นกับหน่วย
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
การเลือกหน่วยค้น (retrieval unit) ของเอกสารกฎหมายไทยยังศึกษาน้อย ทั้งที่ภาษาและโครงสร้างไม่ตรงกับสมมติฐานการตัด chunk ทั่วไป
สร้างชุดข้อมูลราชกิจจานุเบกษา {{v paper_reported.json :: thaigazette2026 :: n_questions | ,d}} คำถาม (single-hop / multi-hop) ที่ระบุหลักฐานเป็นช่วงตัวอักษร จึงประเมินได้ไม่ขึ้นกับหน่วย แล้วเทียบ {{v paper_reported.json :: thaigazette2026 :: n_configs | d}} การตั้งค่า
(ขนาด chunk, วิธีหาขอบ, contextual chunk, atomic fact, ทั้งเอกสาร, วิธีค้น) พบว่า contextual chunk 200 คำ + hybrid สมดุลที่สุด
และคุณภาพคำตอบสัมพันธ์กับ recall ของหลักฐานมาก แต่แทบไม่สัมพันธ์กับ precision

## เกี่ยวกับงานเรา
งานภาษาไทยที่ใกล้เราที่สุด (กลุ่มผู้เขียนเดียวกับ NitiBench); ใช้ contextual chunk แบบต่อข้อความ — ยังไม่มีแบบ P-pool / N2 / z-max
