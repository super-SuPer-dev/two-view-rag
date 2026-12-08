# สายวิธีสำหรับ tab Evolution (เว็บ #18)
# หนึ่งส่วนต่อสาย: "## <id>" แล้ว key: value
#   name   ชื่อที่แสดง          order  ลำดับบนแผนภาพ (บน → ล่าง)
#   tried  กลุ่มนี้ลองทำอะไร (1–2 บรรทัด, simple view)
#   from   สายที่มาก่อน — เหตุผลสั้น (หลายสายคั่นด้วย ;)
#   trend  ทิศทางล่าสุด (เว้นได้)
# paper อยู่ในสายไหน = meta "lineage" ของ paper; ช่วงปีและจำนวน paper คำนวณเอง (ไม่พิมพ์)
# ข้อความในไฟล์นี้เป็นการสรุปของเราจากสรุป abstract ของ paper ในสายนั้น

## fusion
name: รวมคะแนนหลายแหล่ง
order: 1
tried: รวมผลจากหลายระบบค้นหาเข้าด้วยกัน — บวกหรือเอา max ของคะแนน, ปรับ scale ด้วย z-score ก่อนรวม, หรือรวมเฉพาะอันดับ (RRF)
trend: hybrid BM25 + dense แล้วเรียงใหม่ด้วย reranker กลายเป็น pipeline มาตรฐาน

## chunk-boundary
name: หาขอบ chunk
order: 2
tried: หาตำแหน่งตัด chunk ที่ดีขึ้น — จากการเปลี่ยนคำศัพท์ (TextTiling) ไปสู่การถาม LLM และ RL / optimization
trend: ใช้ LLM / RL ตัดหรือเลือกระดับ chunk ต่อคำถาม แต่ได้เพิ่มน้อยเมื่อเทียบกับขอบ paragraph จริง

## embedder
name: โมเดล embedding (ข้อความยาว / หลายภาษา)
order: 3
tried: train encoder ให้รับข้อความยาว (8k token ขึ้นไป) และหลายภาษา — ฐานที่ทำให้ encode ทั้งเอกสารครั้งเดียวได้
trend: หลายภาษา + adapter ต่องาน + ขยาย context โดยไม่ train

## benchmark
name: ชุดทดสอบที่ต้องใช้บริบท
order: 4
tried: สร้างชุดทดสอบที่วัดการค้น passage / chunk ภายในเอกสาร และคำถามที่ต้องใช้บริบทของเอกสาร
from: embedder — โมเดลรับเอกสารยาวได้แล้ว จึงต้องมีชุดที่วัดการค้นภายในเอกสาร
trend: ตรวจว่าคำถามต้องใช้บริบทจริง (ไม่ใช่แค่นำชุดเดิมมาใช้)

## text-context
name: แปะบริบทเป็นข้อความหน้า chunk
order: 5
tried: ต่อชื่อเรื่อง / heading / ประโยคบริบทที่ LLM เขียน ไว้หน้า chunk แล้ว embed ตามปกติ
from: benchmark — DAPR พบว่าความผิดพลาดส่วนใหญ่มาจากการไม่รู้บริบทของเอกสาร
trend: วัดให้แยกได้ว่าข้อความที่แปะช่วยเพราะเนื้อหา หรือแค่ทำให้ embedding เปลี่ยน (placebo)

## late-chunking
name: late chunking
order: 6
tried: encode ทั้งเอกสารครั้งเดียวแล้วค่อยตัด token ตาม chunk — chunk รู้บริบทโดยไม่ต้อง train
from: embedder — โมเดลรับข้อความยาวได้แล้ว จึงอ่านทั้งเอกสารก่อนตัดได้
trend: หลายงานพบตรงกันว่าทำร้ายการเลือก chunk ภายในเอกสาร

## train-context
name: train ให้ใช้บริบท
order: 7
tried: train encoder ให้ใช้บริบทรอบ chunk เอง — negative จากเอกสารเดียวกัน, หน้าต่างบริบทรอบตัว, ความเกี่ยวข้องหลาย chunk
from: late-chunking — late chunking แบบไม่ train แยก chunk ในเอกสารเดียวกันไม่ออก
trend: โมเดลใหญ่ขึ้น (หลาย B) และไม่พึ่ง label chunk เฉลยตัวเดียว

## ours
name: งานนี้
order: 8
tried: ให้ chunk เห็นเฉพาะบริบทที่ขาดโดยไม่ train ไม่ใช้ LLM แล้วให้ z-max เลือกต่อ query ว่าจะใช้แบบมีหรือไม่มีบริบท
from: late-chunking — ใช้กลไกเดียวกันแต่จำกัดบริบท; text-context — แปะหัวเอกสาร แต่เฉลี่ยเฉพาะ chunk; fusion — z-score + max ต่อ query
