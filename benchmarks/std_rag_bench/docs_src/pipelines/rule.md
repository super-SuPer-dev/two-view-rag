<!--meta
name: กฎระดับคลัง (z-max + re-N2)
group: 2. รวมคะแนนสองแบบ (งานนี้)
order: 11
stages: สถิติ first_gap ของคลัง → z-max ‖ z-max เลือกเอกสาร + N2 เรียง chunk → top-k
needs: ไม่ train, ไม่ใช้ LLM, ไม่ใช้เฉลย
our_R: 44, 45
paper: 
-->
## ทำอะไร
วัด first_gap ของคลัง (ไม่ใช้เฉลย) ถ้าสูงกว่าเกณฑ์ ให้ z-max เลือกเอกสารแต่ใช้ N2 เรียง chunk ภายในเอกสาร

## ข้อดี
- แก้ปัญหา chunk แรกดูดคะแนนของ z-max ได้บางส่วน

## ข้อเสีย
- ขอบของเกณฑ์ไม่นิ่ง: ชุดที่ห้ามเปลี่ยนอยู่ต่ำกว่าเกณฑ์เพียง {{calc 0.30 - [validate_rule.json :: C|mldr-conteb-eval|Nom :: stats :: first_gap] | .3f}}
- ยืนยันข้ามโมเดลแล้ว แต่ยังไม่ข้ามชุดข้อมูล

## ใช้เมื่อ
ตัวเลือกเสริม เมื่อคลังน่าจะเป็นเอกสารเกี่ยวกับ entity

## ผลของเรา
- ค่าเฉลี่ย nDCG@10 บน {{v metrics_ext.json :: * | count d}} การทดลอง: กฎ {{v metrics_ext.json :: * :: กฎ :: nDCG@10 | mean .1f}} vs z-max {{v metrics_ext.json :: * :: z :: nDCG@10 | mean .1f}}
