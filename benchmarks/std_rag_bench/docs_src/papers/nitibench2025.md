<!--meta
short: NitiBench
title: NitiBench: A Comprehensive Study of LLM Framework Capabilities for Thai Legal Question Answering
authors: Pawitsapak Akarajaradwong, Pirat Pothavorn, Chompakorn Chaksangchaichot, Panuthep Tasawong, Thitiwat Nopparatbundit, Keerakiat Pratai, et al.
year: 2025
venue: arXiv
arxiv: 2502.10868
pdf: ../../Papers/07_Benchmarks_Other/2025_NitiBench.pdf
role: dataset
status: read
reproduced: partial
our_R: 2
tags: benchmark, thai, legal
lineage: benchmark
contribution: benchmark QA กฎหมายไทย (CCL, Tax) + เทียบ RAG กับ LLM context ยาว
summary_by: claude
summary_checked: no
-->
## สรุป abstract
QA กฎหมายไทยยังไม่มี benchmark มาตรฐาน และโครงสร้างกฎหมายไทยซับซ้อน NitiBench มีสองชุด: NitiBench-CCL (กฎหมายการเงินทั่วไป) และ NitiBench-Tax (คดีภาษีจริงที่ต้องให้เหตุผล)
เทียบ RAG กับ LLM context ยาว พบว่าการตัด chunk ตามมาตราช่วยชัด ตัวค้นปัจจุบันยังลำบากกับคำถามซับซ้อน และ LLM context ยาวยังแพ้ RAG; ปล่อยโค้ดและข้อมูล

## เกี่ยวกับงานเรา
ชุดภาษาไทยหลักของเรา (NitiBench-CCL) — ลำดับ baseline ที่เราวัดตรงกับ paper [R2]

## การทำซ้ำ
วัด baseline บน NitiBench-CCL ด้วยโค้ดของเรา [R2]: ลำดับของวิธี (BGE-M3 > hybrid > BM25) ตรงกับ paper

- BGE-M3 MRR@10 {{v nitibench.json :: rows :: method=BGE-M3 :: MRR@10 | .3f}}, hybrid {{v nitibench.json :: rows :: method=Hybrid (BM25+BGE-M3, RRF) :: MRR@10 | .3f}}, BM25 {{v nitibench.json :: rows :: method=BM25 (newmm) :: MRR@10 | .3f}}
- ผลทำซ้ำ: **ได้บางส่วน** — เทียบเฉพาะลำดับ (ยังไม่ได้จับคู่ตัวเลขกับตารางของ paper)
