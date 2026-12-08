<!--meta
short: DcLBC
title: Calibrating Document-Local Boundaries for Contextual Chunk Retrieval
authors: Yuanxiang Wang, Hui Jiang, Da Zhu, Zhihua Chang
year: 2026
venue: arXiv
arxiv: 2611.12097
pdf: ../../Papers/02_Train_Context/2026_DcLBC.pdf
role: related
status: read
reproduced: not-attempted
links: extends=conti2025
tags: contextual-embedding, train
lineage: train-context
contribution: ปรับ scale ของ contrastive loss จาก margin ภายในเอกสาร + ให้ attention เห็นขอบ chunk
related_order: 3
cite: DcLBC (2611.12097)
what: ปรับขอบเขตบริบทระดับเอกสาร
needs: train
relation: {{v paper_reported.json :: dclbc2026 :: error_same_doc_pct | d}}% ของความผิดพลาดมาจาก chunk อื่นในเอกสารเดียวกัน
summary_by: claude
summary_checked: no
-->
## สรุป abstract
late chunking และการ post-train ระดับ chunk ยังแยก chunk ที่ถูกออกจาก chunk ที่คล้ายที่สุดในเอกสารเดียวกันได้ยาก
งานนี้ต่อยอดจาก InSeNT: วิเคราะห์ gradient ภายในเอกสารแล้วพบว่าเมื่อเพิ่ม scaling factor การกระจายน้ำหนักไปยัง negative จะแคบลงเรื่อยๆ
จึงเสนอ (1) ปรับ scale ตาม margin ภายในเอกสารแบบอัตโนมัติ และ (2) ให้ attention ตอน encode เอกสารรู้ขอบของ chunk
ทดสอบบน ConTEB และ NanoBEIR: ค้น chunk ตามบริบทดีขึ้นในทุก encoder ที่ลอง และยังค้นระดับ passage ได้ใกล้เคียงเดิม (abstract ไม่ระบุตัวเลข)

## เกี่ยวกับงานเรา
ปัญหาเดียวกับที่เราพบ (chunk ในเอกสารเดียวกันแยกกันไม่ออก) แต่แก้ด้วยการ train
