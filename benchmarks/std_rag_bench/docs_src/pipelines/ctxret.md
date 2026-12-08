<!--meta
name: Contextual Retrieval (LLM เขียนบริบท)
group: 4. วิธีที่ train / ใช้ LLM (ตัวเทียบ)
order: 31
stages: ทั้งเอกสาร + chunk → LLM เขียนบริบทสั้น → ต่อหน้า chunk → encoder → top-k
needs: ไม่ train, ใช้ LLM ทุก chunk
our_R: 
paper: crawler2026
-->
## ทำอะไร
ให้ LLM อ่านเอกสารแล้วเขียนประโยคบริบทให้แต่ละ chunk ก่อน embed (แนวของ Anthropic)

## ข้อดี
- บริบทยืดหยุ่น เขียนได้ตรงกับสิ่งที่ chunk ขาด

## ข้อเสีย
- แพงและช้า: {{v paper_reported.json :: conti2025_insent :: contextual_retrieval_ms_per_doc | ,d}} ms ต่อเอกสาร (ตาม paper ConTEB)
- ใช้ LLM ปรับข้อมูล — **ผิดเงื่อนไขงานนี้ จึงไม่ได้ทดสอบเอง**

## ใช้เมื่อ
มีงบเรียก LLM ตอนสร้าง index

## ผลของเรา
- ไม่ได้ทดสอบ; บน CRAwLeR-DK paper รายงาน Recall@10 {{v paper_reported.json :: crawler2026 :: bge_m3_contextual_R@10 | .3f}}
