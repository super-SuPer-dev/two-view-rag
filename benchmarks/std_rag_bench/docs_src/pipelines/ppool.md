<!--meta
name: P-pool (เห็นหัว แต่เฉลี่ยเฉพาะ chunk)
group: 1. embedding ของ chunk (dense)
order: 5
stages: [หัวเอกสาร] [chunk] → encoder → pool เฉพาะ token ของ chunk → top-k
needs: ไม่ train, ไม่ใช้ LLM, index 1 ชุด
our_R: 27, 29
paper: 
-->
## ทำอะไร
ให้ chunk เห็นหัวเอกสารตอน encode แต่เฉลี่ยเฉพาะ token ของ chunk — ข้อมูลหัวเข้าไปทาง attention ไม่ใช่ทางค่าเฉลี่ย

## ข้อดี
- ได้ข้อมูลต้นเอกสารเหมือน P-text แต่ทนกว่ามากเมื่อ chunk ครบในตัว

## ข้อเสีย
- ต้องคุม encoder เอง (ใช้กับ API ที่คืนแค่เวกเตอร์ไม่ได้)
- ไม่ช่วยเมื่อข้อมูลอยู่ chunk ข้างๆ

## ใช้เมื่อ
ข้อมูลที่ขาดอยู่ต้นเอกสาร และไม่มีกรณีข้อมูลอยู่ chunk ข้างๆ

## ผลของเรา
- NitiBench (jina-v3): {{v prefix_baseline.json :: NitiBench / J3 :: P-pool | .1f}} vs P-text {{v prefix_baseline.json :: NitiBench / J3 :: P-text | .1f}}
