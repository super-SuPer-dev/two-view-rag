<!--meta
short: CombSUM / CombMAX
title: Combination of Multiple Searches
authors: Edward A. Fox, Joseph A. Shaw
year: 1994
venue: TREC-2 (NIST SP 500-215)
url: https://trec.nist.gov/pubs/trec2/papers/txt/23.txt
role: technique
status: read
reproduced: not-attempted
our_R: 20, 21
tags: fusion, metasearch
lineage: fusion
contribution: รวมคะแนนหลายระบบค้น: CombSUM / CombMAX / CombMNZ
summary_by: claude
summary_checked: no
-->
## สรุป abstract
(ไม่มี abstract แยก — สรุปจากเนื้อหาในหน้า proceedings) รวมค่าความคล้าย (ไม่ใช่อันดับ) จากการค้นห้าแบบ (vector space และ extended boolean แบบ P-norm)
นิยามกฎรวมหกแบบ (CombMAX, CombMIN, CombSUM, CombANZ, CombMNZ, CombMED) และพบว่า CombSUM ดีที่สุด:
average precision {{v paper_reported.json :: foxshaw1994 :: combsum_ap | .4f}} เทียบการค้นเดี่ยวที่ดีที่สุด {{v paper_reported.json :: foxshaw1994 :: best_single_ap | .4f}}

## เกี่ยวกับงานเรา
z-max ของเราคือ CombMAX บนคะแนนที่ปรับ scale ต่อ query แล้ว [R20]
