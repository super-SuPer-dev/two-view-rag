<!--meta
name: naive (chunk อย่างเดียว)
group: 1. embedding ของ chunk (dense)
order: 1
stages: chunk → encoder → mean pool → cosine กับ query → top-k
needs: ไม่ train, ไม่ใช้ LLM, index 1 ชุด
our_R: 1, 2, 3
paper: 
-->
## ทำอะไร
encode แต่ละ chunk แยกกันโดยไม่เห็นส่วนอื่นของเอกสาร — แบบที่ระบบ RAG ทั่วไปใช้

## ข้อดี
- ง่าย เร็ว ใช้กับ embedding API ใดก็ได้
- chunk ที่ครบในตัว (paragraph, มาตรากฎหมาย) แยกจากกันได้ชัด

## ข้อเสีย
- chunk ที่อ้างถึงสิ่งที่อยู่ที่อื่น (ชื่อคนต้นเอกสาร, ข้อกำหนดก่อนหน้า) ค้นไม่เจอ

## ใช้เมื่อ
รู้ว่าหน่วยของเอกสารครบในตัว

## ผลของเรา
- NitiBench (jina-v3) MRR@10 {{v head_local.json :: niti_J3 :: naive :: score | .3f}} — ดีกว่าทุกแบบที่เติมบริบท
- ConTEB football {{v head_local.json :: conteb_football_J3 :: naive :: score | .1f}} — ต่ำมากเพราะ chunk ไม่มีชื่อนักเตะ
