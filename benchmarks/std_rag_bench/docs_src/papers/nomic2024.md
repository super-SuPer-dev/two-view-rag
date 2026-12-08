<!--meta
short: nomic-embed
title: Nomic Embed: Training a Reproducible Long Context Text Embedder
authors: Zach Nussbaum, John X. Morris, Brandon Duderstadt, Andriy Mulyar
year: 2024
venue: TMLR
arxiv: 2402.01613
url: https://github.com/nomic-ai/contrastors
pdf: ../../Papers/06_Embedders/2024_nomic_embed.pdf
role: baseline
status: cited-only
reproduced: not-attempted
our_R: 5, 36
tags: embedding-model, long-context, open-data
lineage: embedder
contribution: embedding 8k ที่ทำซ้ำได้ทั้งหมด (โค้ด + น้ำหนัก + ข้อมูล)
summary_by: claude
summary_checked: no
-->
## สรุป abstract
nomic-embed-text-v1 เป็นโมเดล embedding ภาษาอังกฤษ context 8,192 token ที่เปิดทั้งโค้ด น้ำหนัก และข้อมูล train จึงทำซ้ำได้ทั้งหมด
ชนะ OpenAI Ada-002 และ text-embedding-3-small บน MTEB (ข้อความสั้น) และ LoCo (ข้อความยาว)

## เกี่ยวกับงานเรา
ใช้ทดลอง late chunking; เราพบ bug ใน nomic-embed-text-v1 ที่ทำให้ embedding เพี้ยนหลังเจอข้อความยาว (REPORT หัวข้อ 8)
