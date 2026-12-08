<!--meta
name: STD + ours + zsum(c, n2) — แบบหลัก
group: 3. pipeline RAG มาตรฐาน
order: 24
stages: query → BM25 ‖ dense z(naive, N2) → RRF top-50 → reranker(chunk) ‖ reranker(หัว + ±32 + chunk) → ผลรวม z → top-5 (+ ±32 ให้ LLM)
needs: ไม่ train, LLM เป็นผู้ตอบ
our_R: 51, 52, 53
paper: 
-->
## ทำอะไร
reranker ให้คะแนนแบบ chunk อย่างเดียว และแบบเห็นหัวเอกสาร + ±32 แล้วรวมด้วยผลรวม z-score (แทน max); ส่ง ±32 ให้ LLM ด้วย

## ข้อดี
- ครอบคลุมทั้งข้อมูลต้นเอกสารและ chunk ข้างๆ; ยืนยันแบบล็อกล่วงหน้ากับ reranker ตัวที่สอง

## ข้อเสีย
- เลือกจาก 10 แบบบน 22 ชุดเดียวกันก่อนยืนยัน; ชุดชีวประวัติกับ gte ได้ zmax(c, h) ดีกว่า

## ใช้เมื่อ
**pipeline มาตรฐานที่แนะนำ** เมื่อไม่รู้ว่าข้อมูลที่ขาดอยู่ที่ไหน

## ผลของเรา
- bge: {{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 | .1f}} ({{v rerank_confirm.json :: summary :: bge :: STD+ours+zsumN2 − STD :: mean | +.1f}} เทียบ STD)
- gte (ยืนยันแบบล็อก): {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: mean | +.1f}} เทียบ STD, ดีขึ้น {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_up | d}} / แย่ลง {{v rerank_confirm.json :: summary :: gte :: STD+ours+zsumN2 − STD :: sig_down | d}} ชุด
- insurance ครบวงจร ตอบถูก {{v e2e_more_scores_n2.json :: insurance :: STD+ours+zsumN2 :: score | %.0f}}% vs STD {{v e2e_more_scores_n2.json :: insurance :: STD :: score | %.0f}}%
