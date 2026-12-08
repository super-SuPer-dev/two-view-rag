<!--meta
short: MARS-Gate
title: MARS-Gate: Per-Query Gating of BM25 and Dense Retrievers via Distribution-Shape Features
authors: Ved Prakash Chutani
year: 2026
venue: Zenodo (preprint)
doi: 10.5281/zenodo.20174037
pdf: ../../Papers/05_Fusion/2026_MARS_Gate.pdf
role: related
links: related=rrf2009
tags: fusion, per-query, ไม่ train
lineage: fusion
contribution: ถ่วง BM25 / dense ต่อ query จากรูปการกระจายของคะแนน
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
เสนอสูตร fusion ที่ถ่วงน้ำหนัก BM25 กับ dense **ต่อ query** จากสองลักษณะของผลค้นเอง: ความแหลมของการกระจายคะแนน dense ใน top-10
และการซ้อนกันของ top-10 สองตัวค้น (สูตรมีพารามิเตอร์ 10 ตัว ไม่ใช้ข้อมูลที่มี label ตอนใช้งาน)
บน BEIR {{v paper_reported.json :: marsgate2026 :: n_datasets | d}} ชุด ดีกว่า RRF {{v paper_reported.json :: marsgate2026 :: n_improved | d}} ชุด (มีนัยสำคัญ {{v paper_reported.json :: marsgate2026 :: n_sig | d}}) เฉลี่ย {{v paper_reported.json :: marsgate2026 :: mean_ndcg10_gain | +.3f}} nDCG@10
ค่าสัมประสิทธิ์ใช้ข้ามไปโมเดลใหญ่กว่าในตระกูลเดียวกันได้ และรายงานชุดที่แย่ลง (Touché-2020) ตรงไปตรงมา

## เกี่ยวกับงานเรา
ใกล้ z-max ที่สุดในแนวคิด (ตัดสินต่อ query จากรูปการกระจายคะแนน) แต่รวม BM25 กับ dense — ไม่ใช่ index มี / ไม่มีบริบทของ chunk ชุดเดียวกัน
