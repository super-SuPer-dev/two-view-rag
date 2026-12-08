<!--meta
name: z(naive, N2) — z-max
group: 2. รวมคะแนนสองแบบ (งานนี้)
order: 10
stages: query → naive index ‖ N2 index → z-score ต่อ query → max → top-k
needs: ไม่ train, ไม่ใช้ LLM, index 2 ชุด
our_R: 20, 21, 22, 23, 24, 25, 34
paper: 
-->
## ทำอะไร
ค้นทั้ง index แบบ naive และแบบ N2 แปลงคะแนนเป็น z-score ต่อ query แล้วให้ chunk ใช้คะแนนที่สูงกว่า — ไม่ต้องรู้ล่วงหน้าว่า chunk ขาดบริบทหรือไม่

## ข้อดี
- ได้ประโยชน์ของบริบทเมื่อ chunk ขาดข้อมูล และกลับไปใช้ naive เมื่อ chunk ครบในตัว
- ไม่มีค่าที่ต้องปรับ; คลังใหญ่ประมาณ mean / std จากตัวอย่างสุ่มได้

## ข้อเสีย
- index สองชุด (ราคาสร้าง index ราว {{calc min([(a + b) / a for a, b in zip([cost_bench.json :: * :: naive_s], [cost_bench.json :: * :: N2_s])]) | .1f}}–{{calc max([(a + b) / a for a, b in zip([cost_bench.json :: * :: naive_s], [cost_bench.json :: * :: N2_s])]) | .1f}} เท่าของ naive)
- ชุดชีวประวัติ: naive ให้คะแนนโดดเด่นกับ chunk แรกที่มีชื่อ จึงเลือกผิด chunk ในเอกสารที่ถูก

## ใช้เมื่อ
ไม่รู้ว่า chunk ครบในตัวหรือไม่ (กรณีทั่วไป) — **วิธีที่แนะนำของงานนี้**

## ผลของเรา
- บน {{v zpool.json :: summary :: held-out รวม B+C :: n | d}} การทดลองที่ไม่ได้ใช้เลือกค่า: ดีกว่า naive ได้ถึง {{calc max([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | +.1f}}, แย่สุด {{calc min([v["z(n,N2)"] - v["naive"] for v in [zpool.json :: B :: *] + [zpool.json :: C :: *]]) | .1f}}
- ห่างจากตัวที่ดีกว่าระหว่าง naive กับ N2 ได้ถึง {{calc max([max(v["naive"], v["N2"]) - v["z(n,N2)"] for v in [zpool.json :: B :: *]]) | .0f}} จุด (ชุดชีวประวัติ)
