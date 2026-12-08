<!--meta
short: Beyond Final Embedding
title: Beyond the Final Embedding: Retrieving Memories from Token-Level Evidence
authors: Han Luo, Zhan Zhuang, Xu He, Jujia Zhao, Yu Li, Suqin Yuan, Dong Li, 郝建业
year: 2026
venue: arXiv
arxiv: 2610.13277
doi: 10.48550/arXiv.2610.13277
pdf: ../../Papers/01_Late_Chunking/2026_Beyond_Final_Embedding.pdf
role: related
status: read
reproduced: partial
our_R: 69
links: related=gunther2024,conti2025
tags: late-chunking, token-level, training-free, ไม่ train
lineage: late-chunking
needs: ไม่ train (โหมดหลัก)
contribution: จับคู่ query กับ contextual token representations เดิมแบบ sparse แทนการยุบเหลือเวกเตอร์เดียว (ไม่ train)
summary_by: claude
summary_checked: no
source: litreview 2026-11-28
-->
## สรุป abstract
ตัวค้นความจำที่ใช้ embedding มักเทียบเวกเตอร์รวมตัวเดียวของ query กับเอกสาร แม้คำตอบจะขึ้นกับข้อความเพียงช่วงสั้นๆ
งานนี้ใช้ **contextual token representations** ที่โมเดล embedding คำนวณไว้อยู่แล้วมาทำ **sparse token matching** โดยให้แต่ละ token ของ query ดึงกลุ่ม token ที่ตรงกันเพียงเล็กน้อยจากคลัง แล้วรวมคะแนนระดับ token เข้ากับความคล้ายระดับเวกเตอร์รวม **โดยไม่ต้อง train เพิ่ม**
นอกจากนี้มีตัวเลือกเสริมคือ train low-rank query adapter โดยตรึงตัว encoder และเวกเตอร์ที่เก็บไว้คงเดิม ผลคือโหมดไม่ train ช่วยให้การค้นดีขึ้นข้ามแปดชุดทดสอบและหลายตระกูลโมเดล และส่งผลให้การตอบคำถามความจำระยะยาวแม่นขึ้น (abstract ระบุส่วนเพิ่มเพิ่มเติมเมื่อใช้ query adapter)

## เกี่ยวกับงานเรา
แก้ปัญหาการยุบ/กลืนกันตอน pooling ของ late chunking แบบ **ไม่ train** คนละขั้นกับเรา: เราแก้ก่อน pool ด้วยการจำกัดบริบท (`N2 / P-pool`) + `z-max` ส่วนงานนี้ไม่ยุบเหลือเวกเตอร์เดียวแต่จับคู่ที่ระดับ token แทน (แลกกับต้นทุนการเก็บและค้นระดับ token)

## การทำซ้ำ
ทำซ้ำด้วย clean implementation ใน [R69] (`exp/05_rule_extend/beyondfinal_eval.py`, ผลใน `results/beyondfinal_repro.json`, แบบออฟไลน์ไม่โหลดเพิ่มจึงเป็น `reproduced: partial`):
- **Part A (`Qwen3-8B` 4-bit + `Jina-v3` บน LMEB overlap):** บน `covid-qa` ทำซ้ำผลได้สอดคล้อง (`Orig 78.6/63.8 → BF-FP16 83.0/67.1`, `+4.4 R@10 / +3.3 N@10`), การตัด `floor t_i=0` ทำให้ตกจริง, และ per-dimension `SQ4` ลดขนาด index ~74.5% โดยเสีย NDCG < 0.7 จุด (ส่วน `esg-reports` ของ ConTEB 3,702 chunks ที่ไม่มี title: `Jina-v3` พุ่ง `39.3 → 51.3` (`+12.0`), แต่ `Qwen3-8B` แบบ causal ลดลง `46.0 → 33.1`)
- **Part B (`Jina-v3` บน ConTEB 5 ชุด + NitiBench เทียบกับ `z(n, N2)`):** จุดเด่นและจุดอ่อนแยกทางกับเราชัดเจน — **BeyondFinal** แก้ pooling dilution ภายใน chunk ได้ดีเยี่ยมบน `covid-qa` (`51.4 → 68.4`), `narrative-qa` (`74.0 → 82.2`), `niti` (`68.8 → 78.0`, เฉลี่ย 6 ชุด `48.1 → 56.4`, `SQ4 56.4`) แต่ช่วยแทบไม่ได้เมื่อคำตอบขาด entity context นอก chunk (`football 27.1` vs `z(n,N2) 65.1`, `insurance 14.4` vs `86.0`, `geography 68.6` vs `90.1`) และต้องเก็บ token index ใหญ่กว่า single-vector ~80–180× ใน FP16 (~21–45× ใน SQ4) เทียบกับ `2×` ของ `z(n, N2)`; การลอง `Late-BF` ดึง `football` ขึ้นได้ `53.6 → 63.6` แต่ยังติด truncation/dilution บน `insurance` (`27.4`) และ `niti` (`52.2`)
