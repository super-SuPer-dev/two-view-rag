<!--meta
short: SitEmb
title: SitEmb-v1.5: Improved Context-Aware Dense Retrieval for Semantic Association and Long Story Comprehension
authors: Junjie Wu, Jiangnan Li, Yuqing Li, Lemao Liu, Liyan Xu, Jiwei Li, et al.
year: 2025
venue: ACL 2025
arxiv: 2508.01959
url: https://huggingface.co/SituatedEmbedding
pdf: ../../Papers/02_Train_Context/2025_SitEmb.pdf
role: related
status: read
reproduced: partial
our_R: 67
links: extends=bgem32024
tags: contextual-embedding, train, long-story
lineage: train-context
contribution: embed chunk สั้นโดยมีหน้าต่างบริบทกว้างรอบตัว (situated embedding)
related_order: 4
cite: SitEmb (2508.01959)
what: embed chunk โดยมีประโยครอบๆ เป็นบริบท
needs: train
relation: โมเดลสำเร็จรูปใช้บริบทรอบตัวได้ไม่ดี จึงต้อง train
summary_by: claude
summary_checked: no
-->
## สรุป abstract
chunk สั้นเสียความหมายเมื่อไม่มีบริบทรอบข้าง แต่ chunk ยาวก็เกินความสามารถของ embedding
งานนี้ embed chunk สั้นโดยให้เห็นหน้าต่างบริบทที่กว้างกว่า (situated embedding, SitEmb) พร้อมวิธี train แบบใหม่ และสร้าง benchmark ค้นโครงเรื่องในหนังสือ
SitEmb-v1 (สร้างบน BGE-M3, ขนาด 1B) ชนะโมเดล embedding ชั้นนำหลายตัวที่ใหญ่กว่า (7–8B) และรุ่น 8B (v1.5) ดีขึ้นอีก ทั้งยังได้ผลดีหลายภาษา; ปล่อยโมเดลให้ดาวน์โหลด

## เกี่ยวกับงานเรา
แนวคิดใกล้กับ ±m / N2 ของเรา (เห็นบริบทรอบตัวตอน encode) แต่ต้อง train — ทดสอบรุ่น `SitEmb-v1.5-Qwen3` (8B, 4-bit NF4, `ctx=1536`) บน ConTEB 5 ชุด + NitiBench แล้วใน [R67]: checkpoint ทำงานได้จริง (`SitEmb-res0.5` เฉลี่ย 6 ชุด {{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-res0.5 | .1f}}, insurance {{v sitemb_eval_c1536.json :: insurance :: SitEmb-res0.5 | .1f}}, NitiBench {{v sitemb_eval_c1536.json :: niti :: SitEmb-res0.5 | .1f}}) แต่บริบทล้วน (`SitEmb-ctx`) ยังทำร้าย `covid-qa` และ `niti`, แพ้วิธีไม่ train ของเราบน `football` เพราะหน้าต่างสมมาตรครอบไม่ถึงหัวเอกสารในบทความยาว และใช้เวลาสร้าง index สูง (~2.4 ชม. สำหรับ {{v sitemb_eval_c1536.json :: summary :: total_chunks | d}} chunk); ทำซ้ำตัวเลขตารางหลักของ paper (`NDP-v1`) ไม่ได้เพราะผู้เขียนไม่ได้ปล่อยชุดข้อมูลสาธารณะ

## การทำซ้ำ
ประเมิน checkpoint ที่ผู้เขียนปล่อย (`SituatedEmbedding/SitEmb-v1.5-Qwen3` LoRA บน `Qwen/Qwen3-Embedding-8B`, 4-bit NF4, `ctx=1536`) ตามโค้ด README ของผู้เขียน บน 6 ชุดเดียวกับ R28 ([R67]) — ทำซ้ำตารางหลักใน paper (`NDP-v1`) ไม่ได้เพราะชุดข้อมูลไม่ได้ปล่อยสาธารณะ

| ชุด | SitEmb-chunk | SitEmb-ctx | SitEmb-res0.5 | SitEmb-zmax | ของเรา (ไม่ train) |
|---|---|---|---|---|---|
| football | {{v sitemb_eval_c1536.json :: football :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: football :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: football :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: football :: SitEmb-zmax | .1f}} | J3 {{v zpool.json :: A :: ConTEB football / J3 :: z(n,N2) | .1f}} / Nom15 {{v strong_models.json :: football/Nom15 :: z(n,N2) | .1f}} |
| geography | {{v sitemb_eval_c1536.json :: geography :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: geography :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: geography :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: geography :: SitEmb-zmax | .1f}} | Nom15 {{v strong_models.json :: geography/Nom15 :: z(n,N2) | .1f}} / mE5L {{v strong_models.json :: geography/ME5L :: z(n,N2) | .1f}} |
| insurance | {{v sitemb_eval_c1536.json :: insurance :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: insurance :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: insurance :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: insurance :: SitEmb-zmax | .1f}} | J3 {{v zpool.json :: A :: ConTEB insurance / J3 :: z(n,N2) | .1f}} / mE5L {{v strong_models.json :: insurance/ME5L :: z(n,N2) | .1f}} |
| covid-qa | {{v sitemb_eval_c1536.json :: covid-qa :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: covid-qa :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: covid-qa :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: covid-qa :: SitEmb-zmax | .1f}} | J3 {{v zpool.json :: A :: ConTEB covid-qa / J3 :: z(n,N2) | .1f}} / mE5L {{v strong_models.json :: covid-qa/ME5L :: z(n,N2) | .1f}} |
| narrative-qa | {{v sitemb_eval_c1536.json :: narrative-qa :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: narrative-qa :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: narrative-qa :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: narrative-qa :: SitEmb-zmax | .1f}} | J2s {{v zpool.json :: A :: ConTEB narrative-qa / J2s :: z(n,N2) | .1f}} |
| NitiBench (ไทย) | {{v sitemb_eval_c1536.json :: niti :: SitEmb-chunk | .1f}} | {{v sitemb_eval_c1536.json :: niti :: SitEmb-ctx | .1f}} | {{v sitemb_eval_c1536.json :: niti :: SitEmb-res0.5 | .1f}} | {{v sitemb_eval_c1536.json :: niti :: SitEmb-zmax | .1f}} | J3 {{v zpool.json :: A :: NitiBench / J3 :: z(n,N2) | .1f}} / mE5L {{v strong_models.json :: niti/ME5L :: z(n,N2) | .1f}} |

- ผลทำซ้ำ: **ได้บางส่วน** — checkpoint ที่ปล่อยมาทำงานได้จริง (เฉลี่ย 6 ชุด {{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-chunk | .1f}} → {{v sitemb_eval_c1536.json :: summary :: all6_mean :: SitEmb-res0.5 | .1f}}) แต่ไม่สามารถตรวจเทียบตัวเลขตารางใน paper โดยตรงได้เพราะชุด `NDP-v1` ไม่ได้ปล่อยสาธารณะ
