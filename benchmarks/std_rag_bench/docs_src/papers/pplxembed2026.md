<!--meta
short: pplx-embed (v1)
title: Diffusion-Pretrained Dense and Contextual Embeddings
authors: Sedigheh Eslami, Maksim Gaiduk, Markus Krimmel, Louis Milliken, Bo Wang, Denis Bykov, et al.
year: 2026
venue: arXiv
arxiv: 2602.11151
pdf: ../../Papers/02_Train_Context/2026_pplx_embed_v1.pdf
role: related
links: related=gunther2024; uses-dataset=conti2025
tags: contextual-embedding, train, commercial
lineage: train-context
contribution: embedding จาก LM แบบ diffusion (attention สองทาง) + late chunking
status: skimmed
reproduced: not-attempted
our_R:
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
รายงานโมเดล **pplx-embed** หลายภาษาที่ train แบบ contrastive หลายขั้นบน backbone ที่ pre-train แบบ diffusion
attention สองทางทำให้ใช้ mean pooling และ late chunking เก็บบริบทของเอกสารยาวได้ ปล่อยสองแบบ: pplx-embed-v1 (ค้นทั่วไป)
และ pplx-embed-context-v1 (embedding ของ passage ที่รวมบริบทของทั้งเอกสาร) ซึ่งทำสถิติใหม่บน ConTEB

## เกี่ยวกับงานเรา
รุ่นแรกของ pplx-embed-v2-context; ตัวเทียบเชิงพาณิชย์ที่ train มา (todo #10)
