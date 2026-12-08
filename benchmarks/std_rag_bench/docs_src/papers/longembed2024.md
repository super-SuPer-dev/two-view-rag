<!--meta
short: LongEmbed
title: LongEmbed: Extending Embedding Models for Long Context Retrieval
authors: Dawei Zhu, Liang Wang, Nan Yang, Yifan Song, Wenhao Wu, Furu Wei, et al.
year: 2024
venue: EMNLP 2024
arxiv: 2404.12096
pdf: ../../Papers/06_Embedders/2024_LongEmbed.pdf
role: baseline
status: read
reproduced: not-attempted
our_R: 8
tags: long-context, benchmark
lineage: embedder, benchmark
contribution: ขยาย context ของ embedding เป็น 32k โดยไม่ train + benchmark
summary_by: claude
summary_checked: no
-->
## สรุป abstract
โมเดล embedding มักรับได้ราว 8k token ซึ่งไม่พอสำหรับเอกสารยาวอย่างสัญญากฎหมาย งานนี้ขยาย context ของโมเดลเดิมเป็น 32k โดยไม่ต้อง train เพิ่ม
และสร้าง benchmark LongEmbed (งานสังเคราะห์ 2 งาน + งานจริง 4 งาน) พบว่าโมเดลปัจจุบันยังพัฒนาได้อีกมาก
วิธีขยายแบบไม่ train (เช่น position interpolation) ขยายได้หลายเท่า และโมเดลแบบ RoPE ขยายได้ดีกว่าแบบ absolute position; ปล่อย E5-Base-4k และ E5-RoPE-Base

## เกี่ยวกับงานเรา
ผล late chunking บน QMSum ของ paper นี้สอดคล้องกับหัวข้อ 3.2: chunk เล็กได้ประโยชน์ ({{v paper_reported.json :: longembed2024 :: qmsum_late_minus_naive :: 8 | +.1f}}) chunk ใหญ่ไม่ได้ ({{v paper_reported.json :: longembed2024 :: qmsum_late_minus_naive :: 512 | +.1f}})
