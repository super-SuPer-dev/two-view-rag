<!--meta
name: late chunking ทั้งเอกสาร
group: 1. embedding ของ chunk (dense)
order: 2
stages: ทั้งเอกสาร → encoder (long-context) → ตัด token ตาม chunk → mean pool → top-k
needs: ไม่ train, ไม่ใช้ LLM, index 1 ชุด
our_R: 3, 4, 5, 18
paper: gunther2024
-->
## ทำอะไร
encode ทั้งเอกสารครั้งเดียว แล้วเฉลี่ยเฉพาะ token ของแต่ละ chunk — chunk จึงเห็นบริบทของทั้งเอกสาร

## ข้อดี
- เติมข้อมูลที่ chunk ขาด (เช่นชื่อที่อยู่ต้นเอกสาร) โดยไม่ต้อง train และ encode เอกสารครั้งเดียว
- ดีบน benchmark ระดับเอกสาร (BEIR) ที่คะแนนเอกสาร = max ของ chunk

## ข้อเสีย
- chunk ในเอกสารเดียวกันกลืนกัน: cosine ระหว่างมาตราติดกัน {{v diag_late_niti.json :: short (<= 8,192 token) :: late-self :: adj_cos | .2f}} → {{v diag_late_niti.json :: short (<= 8,192 token) :: late-law :: adj_cos | .2f}}
- ทำร้ายงานที่ต้องเลือก chunk ที่ถูกภายในเอกสาร; เอกสารยาวเกิน window ต้องแบ่งหน้าต่าง

## ใช้เมื่อ
ต้องการแค่เอกสารที่ถูก (ไม่ใช่ chunk ที่ถูก) — อย่าใช้กับงานที่ต้องเลือก chunk

## ผลของเรา
- NitiBench MRR@10 {{v head_local.json :: niti_J3 :: naive :: score | .3f}} → {{v head_local.json :: niti_J3 :: ทั้งเอกสาร :: score | .3f}} (แย่ลง)
- ConTEB football {{v head_local.json :: conteb_football_J3 :: naive :: score | .1f}} → {{v head_local.json :: conteb_football_J3 :: ทั้งเอกสาร :: score | .1f}} (ดีขึ้น)
