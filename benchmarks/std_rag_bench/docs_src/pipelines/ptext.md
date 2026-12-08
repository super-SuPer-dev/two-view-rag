<!--meta
name: P-text (ต่อหัวเอกสารเป็นข้อความ)
group: 1. embedding ของ chunk (dense)
order: 4
stages: หัวเอกสาร + chunk (ต่อข้อความ) → encoder → pool ทุก token → top-k
needs: ไม่ train, ไม่ใช้ LLM, index 1 ชุด
our_R: 27
paper: 
-->
## ทำอะไร
แปะหัวเอกสาร (ชื่อเรื่อง / H token แรก) หน้า chunk เป็นข้อความ แล้ว embed ทั้งก้อน — แบบ DAPR / title-chain

## ข้อดี
- ง่ายที่สุด ใช้กับ embedding API ทั่วไปได้
- ดีมากเมื่อข้อมูลที่ขาดอยู่ต้นเอกสาร

## ข้อเสีย
- token ของหัวถูกเฉลี่ยรวม chunk ในเอกสารเดียวกันจึงคล้ายกันขึ้น — ทำร้ายเมื่อ chunk ครบในตัว

## ใช้เมื่อ
รู้ว่า chunk อ้างถึงสิ่งที่อยู่ต้นเอกสาร (ชีวประวัติ, บทความเกี่ยวกับ entity)

## ผลของเรา
- NitiBench (jina-v3): P-text {{v prefix_baseline.json :: NitiBench / J3 :: P-text | .1f}} vs P-pool {{v prefix_baseline.json :: NitiBench / J3 :: P-pool | .1f}}
- football (jina-v2-small): P-text {{v prefix_baseline.json :: ConTEB football / J2s :: P-text | .1f}} vs P-pool {{v prefix_baseline.json :: ConTEB football / J2s :: P-pool | .1f}}
