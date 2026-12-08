<!--meta
short: Evidence Fragmentation
title: Evidence Fragmentation Is a Distinct Failure Mode in Chunked Retrieval: A Controlled Study Across Three Corpora and Seven Encoders
authors: Saad Aloteibi
year: 2026
venue: Information (MDPI)
doi: 10.3390/info17111129
pdf: ../../Papers/04_Chunk_Boundary/2026_Evidence_Fragmentation.pdf
role: related
links: uses-dataset=qasper2021
tags: chunk-size, controlled-study, neighbour-context
lineage: chunk-boundary
contribution: แสดงแบบควบคุมว่าการกระจายหลักฐานข้าม chunk เป็นโหมดล้มเหลวแยก
status: read
reproduced: partial
our_R: 68
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ทดลองแบบควบคุม: คงคำถาม หลักฐาน และความยาวเอกสารไว้ เปลี่ยนแค่การจัดวางหลักฐาน พบว่าการกระจายหลักฐานทำให้ค้นได้หลักฐานครบลดลงสูงสุด
{{v paper_reported.json :: fragmentation2026 :: max_drop | .3f}} (สัญญาณรบกวนไม่เกิน {{v paper_reported.json :: fragmentation2026 :: noise_floor | .4f}}) บน {{v paper_reported.json :: fragmentation2026 :: n_questions | ,d}} คำถาม {{v paper_reported.json :: fragmentation2026 :: n_encoders | d}} encoder
สาเหตุคือการรวมหลาย passage เป็น chunk เดียว (ผลโตตาม chunk size และหายไปเมื่อ chunk = 1 passage) และ encoder ใหญ่ขึ้นไม่ช่วย
ในวิธีแก้เก้าแบบ ตัวที่ได้ผลคือ**ประเมิน passage ร่วมกับข้างเคียง** — แบบง่ายที่สุด (ส่งช่วงต่อเนื่องที่จัดอันดับตามหลักฐานต่อ token) เพิ่มได้ถึง {{v paper_reported.json :: fragmentation2026 :: best_remedy_gain | .3f}}

## เกี่ยวกับงานเรา
สนับสนุนหลักของเราว่าการดู chunk ร่วมกับข้างเคียงช่วยเมื่อข้อมูลกระจาย (±32 / N2, CRAwLeR) และเตือนว่า reranker ทำร้ายได้ในบางคลัง

## การทำซ้ำ
ทำซ้ำด้วย clean implementation ใน [R68] (`exp/06_analysis/frag_repro.py`, ผลใน `results/fragmentation_repro.json`, แบบออฟไลน์ไม่โหลดโมเดลเพิ่มจึงเป็น `reproduced: partial`):
- **Stage 2 Controlled Fragmentation (QASPER):** ทำซ้ำได้ตรงเกือบทุกตัวเลข — placebo max `0.0087` (BM25) และ `0.0000` (`all-MiniLM-L6-v2` val), dose-response `r = +0.910` (BM25) และ `+0.942` (`all-MiniLM`), peak drop ที่ `c=1024, B=2048` `-0.330` (BM25, paper `-0.319`) และ `-0.313` (`all-MiniLM`, paper `-0.315`) โดย `Complete@B` ตกแรงกว่า `Recall@B` `3.18×`
- **Stage 4 Mitigation (QASPER held-out `n=575`):** ทั้ง Span selection และ MultiRep ชนะ Flat และ Placebo อย่างมีนัยสำคัญที่ `B=1024, 2048` บน `all-MiniLM` (+0.045..+0.049) และบน `jina-v3` ตัว `MultiRep` ชนะทุก budget (`+0.050..+0.052`)
- **เทียบข้ามโดเมนกับ `N2 / z-max` บน ConTEB 5 ชุด + NitiBench (`jina-v3`):** `Frag_SpanScore` รวมเพื่อนบ้าน ±1 ตกเหลือ `46.4` (ต่ำกว่า Naive `48.1`) ส่วน `Frag_MultiRep_zmax` ได้ `53.6` (insurance พุ่ง `14.0 → 63.4`) แต่ยังแพ้ `J3 z(n, N2)` ของเราชัดเจนบน `football` (`18.3` vs `65.1`) และ `geography` (`55.2` vs `max(n,N2) 90.1`) เพราะ ±1 ไม่มีหมุดหัวเอกสาร (`head 128`) และยังตกกว่า Naive เล็กน้อยบน `covid-qa / narrative-qa / niti`
