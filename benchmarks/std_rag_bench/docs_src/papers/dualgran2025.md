<!--meta
short: Dual-granularity index
title: Enhancing Retrieval-Augmented Generation via Dual-Granularity Document Indexing
authors: R. Uma Mahesh, Kumar Abhishek, G M Pradeepkumar
year: 2025
venue: COMP-SIF 2025
doi: 10.1109/comp-sif65618.2025.10969878
role: related
tags: fusion, multi-granularity
lineage: fusion
contribution: index สองความละเอียดของ chunk แล้วรวมผลแบบ ensemble
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
เสนอการตัดสองแบบพร้อมกัน — chunk กว้างที่ซ้อนกัน (บริบทกว้าง) และ chunk แคบที่แม่นกว่า — เก็บ embedding ใน index แยกกัน
ตอนค้นดึงจากทั้งสอง index แล้วรวมเป็นบริบทสองชั้นให้ LLM เพื่อแก้ trade-off ระหว่าง recall กับ precision พร้อมสูตรทางคณิตศาสตร์และการวิเคราะห์ความซับซ้อน
รายงานว่าตัววัดการค้นดีขึ้น (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
โครงสร้างใกล้ z(naive, N2) ที่สุดที่พบ (สอง index ของเนื้อหาเดียวกันที่บริบทต่างกัน) แต่ต่างความยาว chunk ไม่ใช่บริบทตอน encode และรวมผลแบบ ensemble ไม่ใช่ z-max ต่อ query
