<!--meta
name: InSeNT (train ให้ใช้บริบท)
group: 4. วิธีที่ train / ใช้ LLM (ตัวเทียบ)
order: 30
stages: ทั้งเอกสาร → encoder ที่ fine-tune (InSeNT) → pool ตาม chunk → top-k
needs: ต้อง train, ไม่ใช้ LLM
our_R: 28
paper: conti2025
-->
## ทำอะไร
post-train encoder แบบ contrastive ให้ใช้บริบทในเอกสาร ร่วมกับ late chunking

## ข้อดี
- index ชุดเดียว; paper รายงานผลสูงบน ConTEB

## ข้อเสีย
- ต้อง train (ผิดเงื่อนไขงานนี้) และตัวเลขใน paper ทำซ้ำจากโมเดลที่ปล่อยไม่ได้

## ใช้เมื่อ
train ได้ และมีข้อมูลแบบเดียวกับที่ใช้ train

## ผลของเรา
- football: paper {{v paper_reported.json :: conti2025_insent :: InSeNT :: football | .1f}} vs โมเดลที่ปล่อย {{v insent_eval_p1_e1.json :: football :: InSeNT-late | .1f}}
